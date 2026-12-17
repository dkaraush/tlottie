//! Sparse cell/span rasterizer. FreeType-style edges deposit (cover, area)
//! records into per-scanline cell buckets; the sweep sorts each row's
//! cells by x and walks them left→right, emitting horizontal spans of
//! UNIFORM coverage. Cost is proportional to edge crossings, not covered
//! area — interior pixels are free until the blend.
//!
//! Numerics: input points snap to 24.8 fixed point; every deposit is an
//! exact i32. Each segment is normalized top→bottom before splitting, so
//! a segment and its reversal produce identical magnitudes with opposite
//! sign and cancel EXACTLY after same-cell merge (the seam-exactness
//! contract the f32 accumulator provides in mode D, but integral).
//!
//! It is not bit-identical to the dense rasterizer because it uses different
//! summation and 1/256-coordinate snapping. Selection is based on paint size.

#[cfg(not(feature = "std"))]
use crate::compat::FloatExt as _;
use crate::geometry::Contour;
use crate::model::FillRule;
use alloc::vec::Vec;

const MAX_RETAINED_CELL_BYTES: usize = 4 << 20;
/// Max canvas width for the L1-resident O(N) bitmask scatter-collect sweep
/// (`4096 * 8 + 64 * 8 = 33 KB` worst case, `5.8 KB` at 720px).
const SCATTER_MAX_W: usize = 4096;
/// Row cell-count threshold above which bitmask scatter-collect beats the
/// inline sorting network. Narrow canvases (`w <= 1024`, <= 16 bitmask words)
/// win at `>= 9`; wide canvases (`w > 1024`, up to 64 words) win at `>= 17`
/// while still staying 100% inline in `slab_inline` up to `INLINE_CELLS = 16`.
#[inline(always)]
const fn scatter_min_for_width(w: usize) -> usize {
  if w <= 1024 { 9 } else { INLINE_CELLS + 1 }
}
/// Max canvas dimensions for the 16-bit-`x` 8-byte `SlabCell` flat slab
/// (`x: i16, cover: i16, area: i32` — single 64-bit register per cell,
/// `lsl #3` indexing with zero `* 12` `madd` and 33% less memory bandwidth).
const SMALL_MAX_W: usize = 16384;
const SMALL_MAX_H: usize = 8192;
/// Inline `SlabCell` capacity per scanline (`16 * 8 = 128` bytes = 2 cache lines).
/// Rows with `1..=16` cells stay 100% contiguous inline with zero overflow chunk
/// allocations; rows with `10..=16` cells scatter directly from inline with zero
/// chunk pointer chasing.
const INLINE_CELLS: usize = 16;
/// Cells per linked overflow chunk (`15 * 8 + 4 + 4 = 128` bytes = 2 cache lines).
const OVERFLOW_CHUNK_CAP: usize = 15;
/// Sentinel chunk index indicating no further overflow chunks.
const OVERFLOW_NONE: u32 = u32::MAX;

/// Subpixel bits (24.8 fixed point, FreeType's PIXEL_BITS = 8).
const PIX_B: i32 = 8;
/// One pixel in fixed-point units.
const ONE: i32 = 1 << PIX_B;

/// `ceil(2^32 / d)` for `d ∈ [2, 513]` (2 KB L1-resident table).
/// Exact unsigned floor division `(num * RECIP_Q32_CEIL[d]) >> 32 == num / d`
/// for all `0 <= num <= 65536` and `2 <= d <= 513` (used by `scanline_two_col_small`
/// and `draw_line_multi_small`'s `fast_two_col`, with zero L1D eviction).
const RECIP_Q32_MAX: usize = 513;
const RECIP_Q32_CEIL: [u32; RECIP_Q32_MAX + 1] = {
  let mut tbl = [0u32; RECIP_Q32_MAX + 1];
  let mut d = 2usize;
  while d <= RECIP_Q32_MAX {
    let du = d as u64;
    tbl[d] = (((1u64 << 32) + du - 1) / du) as u32;
    d += 1;
  }
  tbl
};

/// Exact IEEE-754 `4294967296.0 / d` for `d ∈ [1, 1024]` (8 KB `.rodata`).
/// Bit-identical to runtime `divsd` / `fdiv` while turning the ~18-cycle
/// `cvtsi2sd + divsd` stall in `draw_line_multi_small` and `scanline_multi_small`
/// into a 4-cycle L1 load for short edges (`<= 4 px`).
const INV_Q32_F64_MAX: usize = 1024;
const INV_Q32_F64: [f64; INV_Q32_F64_MAX + 1] = {
  let mut tbl = [0.0f64; INV_Q32_F64_MAX + 1];
  let mut d = 1usize;
  while d <= INV_Q32_F64_MAX {
    tbl[d] = 4294967296.0f64 / (d as f64);
    d += 1;
  }
  tbl
};

#[inline(always)]
fn inv_q32_f64(d: u32) -> f64 {
  let du = d as usize;
  if du <= INV_Q32_F64_MAX {
    // SAFETY: `du <= INV_Q32_F64_MAX < INV_Q32_F64.len()`.
    #[allow(unsafe_code)]
    unsafe {
      *INV_Q32_F64.get_unchecked(du)
    }
  } else {
    4294967296.0 / (d as f64)
  }
}

/// Truncating `f64 -> i64` for finite `0 <= |x| < 2^62` on 32-bit ARM, equal to
/// `x.to_int_unchecked::<i64>()` but using two hardware `vcvt.u32.f64` instead of the
/// soft-float `__aeabi_d2lz` call. Exactness: with `a = |x|`, `hi = trunc(a * 2^-32)`
/// (`< 2^30`; scaling by a power of two is exact), `hi * 2^32` is exact and
/// `rem = a - hi * 2^32 ∈ [0, 2^32)` is exact (both operands are multiples of `ulp(a)`
/// and `rem / ulp(a) < 2^53`), so `hi * 2^32 + trunc(rem) = trunc(a)`; the sign is
/// reapplied by negation (truncation is odd-symmetric). Safe code: `as u32` is the
/// saturating (here never saturating) hardware conversion.
#[cfg(any(target_arch = "arm", test))]
#[inline(always)]
fn arm_trunc_f64_i64(x: f64) -> i64 {
  let a = if x < 0.0 { -x } else { x };
  let hi = (a * (1.0 / 4_294_967_296.0)) as u32;
  let rem = a - f64::from(hi) * 4_294_967_296.0;
  let lo = rem as u32;
  let m = ((u64::from(hi) << 32) | u64::from(lo)) as i64;
  if x < 0.0 { m.wrapping_neg() } else { m }
}

#[cfg(test)]
mod arm_trunc_tests {
  #[test]
  fn arm_trunc_f64_i64_matches_to_int_unchecked() {
    let mut st = 0x9e37_79b9_7f4a_7c15u64;
    let mut check = |x: f64| {
      assert!(x.is_finite() && x.abs() < 4_611_686_018_427_387_904.0);
      // SAFETY: finite and `|x| < 2^62`.
      #[allow(unsafe_code)]
      let want = unsafe { x.to_int_unchecked::<i64>() };
      assert_eq!(super::arm_trunc_f64_i64(x), want, "x={x:e}");
    };
    for &x in &[0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 4294967295.999, 4294967296.0, -4294967296.0, 4294967296.5, -4294967296.5, 4.6e18, -4.6e18, 4294967295.0 * 4294967296.0 / 8.0] {
      check(x);
    }
    for _ in 0..2_000_000 {
      st ^= st << 13;
      st ^= st >> 7;
      st ^= st << 17;
      let mant = (st >> 11) as f64 / (1u64 << 53) as f64;
      let e = (st & 63) as i32 - 2;
      let x = mant * 2f64.powi(e.min(61));
      check(if st & (1 << 40) != 0 { -x } else { x });
      // Values near multiples of 2^32 (carry boundaries).
      let k = ((st >> 20) & 0x3fff_ffff) as f64 * 4294967296.0;
      check(k - mant);
      check(-(k + mant));
    }
  }
}

/// Chunk size for SIMD contour vertex snapping (2 KB on stack, zero heap alloc).
const SNAP_CHUNK: usize = 256;

/// Batch-snaps `pts` into 24.8 fixed-point `[x, y]` pairs clamped to `[0, wf] × [0, hf]`
/// using AVX2 (4 vertices/iter), returning `Some((y_min, y_max))` if all translated
/// coordinates are finite or `None` if any coordinate is NaN/Inf.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
/// # Safety
/// No pointer precondition: every load/store is bounded by `n = min(pts.len(), out.len())`. The running
/// CPU must support AVX2 (checked by `use_avx2()`).
unsafe fn snap_points_chunk_avx2(
  pts: &[crate::math::Vec2],
  tx: f32,
  ty: f32,
  wf: f32,
  hf: f32,
  out: &mut [core::mem::MaybeUninit<[i32; 2]>],
) -> Option<(i32, i32)> {
  use core::arch::x86_64::*;
  const _: () = assert!(core::mem::size_of::<crate::math::Vec2>() == 8 && core::mem::align_of::<crate::math::Vec2>() == 4);
  let n = pts.len().min(out.len());
  let src = pts.as_ptr().cast::<f32>();
  let dst = out.as_mut_ptr().cast::<i32>();
  let v_t = _mm256_setr_ps(tx, ty, tx, ty, tx, ty, tx, ty);
  let v_scale = _mm256_set1_ps(ONE as f32);
  let v_zero = _mm256_setzero_ps();
  let v_hi = _mm256_setr_ps(wf, hf, wf, hf, wf, hf, wf, hf);
  let v_exp = _mm256_set1_epi32(0x7f80_0000);
  let mut any_bad = _mm256_setzero_si256();
  let mut vmin = _mm256_set1_epi32(i32::MAX);
  let mut vmax = _mm256_set1_epi32(i32::MIN);
  let mut i = 0usize;
  // SAFETY: `Vec2` is `#[repr(C)]` `(f32, f32)`; `i + 4 <= n` keeps every 8-f32 load
  // within `pts` and every 8-i32 store within `out`.
  unsafe {
    while i + 4 <= n {
      let p = _mm256_loadu_ps(src.add(i * 2));
      let shifted = _mm256_add_ps(p, v_t);
      let bad = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(shifted), v_exp), v_exp);
      any_bad = _mm256_or_si256(any_bad, bad);
      let scaled = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(shifted, v_scale), v_zero), v_hi);
      let iv = _mm256_cvttps_epi32(scaled);
      vmin = _mm256_min_epi32(vmin, iv);
      vmax = _mm256_max_epi32(vmax, iv);
      _mm256_storeu_si256(dst.add(i * 2).cast(), iv);
      i += 4;
    }
    if _mm256_testz_si256(any_bad, any_bad) == 0 {
      return None;
    }
    // Extract min/max of odd lanes (y coordinates: lanes 1, 3, 5, 7).
    let mut y_min = i32::MAX;
    let mut y_max = i32::MIN;
    if i > 0 {
      let lo_min = _mm256_castsi256_si128(vmin);
      let hi_min = _mm256_extracti128_si256::<1>(vmin);
      let m4 = _mm_min_epi32(lo_min, hi_min);
      let m2 = _mm_min_epi32(m4, _mm_shuffle_epi32::<0xEE>(m4));
      y_min = _mm_extract_epi32::<1>(m2);
      let lo_max = _mm256_castsi256_si128(vmax);
      let hi_max = _mm256_extracti128_si256::<1>(vmax);
      let x4 = _mm_max_epi32(lo_max, hi_max);
      let x2 = _mm_max_epi32(x4, _mm_shuffle_epi32::<0xEE>(x4));
      y_max = _mm_extract_epi32::<1>(x2);
    }
    let scale = ONE as f32;
    while i < n {
      let pt = *pts.get_unchecked(i);
      let xf = pt.x + tx;
      let yf = pt.y + ty;
      if ((xf.to_bits() & 0x7f80_0000) == 0x7f80_0000) || ((yf.to_bits() & 0x7f80_0000) == 0x7f80_0000) {
        return None;
      }
      let xi = clamp_and_trunc_i32(xf * scale, wf);
      let yi = clamp_and_trunc_i32(yf * scale, hf);
      y_min = y_min.min(yi);
      y_max = y_max.max(yi);
      out.get_unchecked_mut(i).write([xi, yi]);
      i += 1;
    }
    Some((y_min, y_max))
  }
}

/// Batch-snaps `pts` on ARM64 NEON (4 vertices/iter unrolled, zero inner branches).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
/// # Safety
/// No pointer precondition: every load/store is bounded by `n = min(pts.len(), out.len())`. NEON must
/// be available (architecturally mandatory on aarch64).
unsafe fn snap_points_chunk_neon(
  pts: &[crate::math::Vec2],
  tx: f32,
  ty: f32,
  wf: f32,
  hf: f32,
  out: &mut [core::mem::MaybeUninit<[i32; 2]>],
) -> Option<(i32, i32)> {
  use core::arch::aarch64::*;
  const _: () = assert!(core::mem::size_of::<crate::math::Vec2>() == 8 && core::mem::align_of::<crate::math::Vec2>() == 4);
  let n = pts.len().min(out.len());
  let src = pts.as_ptr().cast::<f32>();
  let dst = out.as_mut_ptr().cast::<i32>();
  let t_arr: [f32; 4] = [tx, ty, tx, ty];
  let hi_arr: [f32; 4] = [wf, hf, wf, hf];
  // SAFETY: `t_arr` and `hi_arr` have 4 elements; `i + 2 <= n` keeps every 4-lane
  // load/store strictly within `pts` and `out`.
  unsafe {
    let v_t = vld1q_f32(t_arr.as_ptr());
    let v_scale = vdupq_n_f32(ONE as f32);
    let v_zero = vdupq_n_f32(0.0);
    let v_hi = vld1q_f32(hi_arr.as_ptr());
    let v_exp = vdupq_n_u32(0x7f80_0000);
    let mut any_bad = vdupq_n_u32(0);
    let mut vmin = vdupq_n_s32(i32::MAX);
    let mut vmax = vdupq_n_s32(i32::MIN);
    let mut i = 0usize;
    while i + 4 <= n {
      let p0 = vld1q_f32(src.add(i * 2));
      let p1 = vld1q_f32(src.add(i * 2 + 4));
      let s0 = vaddq_f32(p0, v_t);
      let s1 = vaddq_f32(p1, v_t);
      let b0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(s0), v_exp), v_exp);
      let b1 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(s1), v_exp), v_exp);
      any_bad = vorrq_u32(any_bad, vorrq_u32(b0, b1));
      let c0 = vminq_f32(vmaxq_f32(vmulq_f32(s0, v_scale), v_zero), v_hi);
      let c1 = vminq_f32(vmaxq_f32(vmulq_f32(s1, v_scale), v_zero), v_hi);
      let iv0 = vcvtq_s32_f32(c0);
      let iv1 = vcvtq_s32_f32(c1);
      vmin = vminq_s32(vmin, vminq_s32(iv0, iv1));
      vmax = vmaxq_s32(vmax, vmaxq_s32(iv0, iv1));
      vst1q_s32(dst.add(i * 2), iv0);
      vst1q_s32(dst.add(i * 2 + 4), iv1);
      i += 4;
    }
    while i + 2 <= n {
      let p0 = vld1q_f32(src.add(i * 2));
      let s0 = vaddq_f32(p0, v_t);
      let b0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(s0), v_exp), v_exp);
      any_bad = vorrq_u32(any_bad, b0);
      let c0 = vminq_f32(vmaxq_f32(vmulq_f32(s0, v_scale), v_zero), v_hi);
      let iv0 = vcvtq_s32_f32(c0);
      vmin = vminq_s32(vmin, iv0);
      vmax = vmaxq_s32(vmax, iv0);
      vst1q_s32(dst.add(i * 2), iv0);
      i += 2;
    }
    if vmaxvq_u32(any_bad) != 0 {
      return None;
    }
    let mut y_min = i32::MAX;
    let mut y_max = i32::MIN;
    if i > 0 {
      y_min = vgetq_lane_s32::<1>(vmin).min(vgetq_lane_s32::<3>(vmin));
      y_max = vgetq_lane_s32::<1>(vmax).max(vgetq_lane_s32::<3>(vmax));
    }
    let scale = ONE as f32;
    while i < n {
      let pt = *pts.get_unchecked(i);
      let xf = pt.x + tx;
      let yf = pt.y + ty;
      if ((xf.to_bits() & 0x7f80_0000) == 0x7f80_0000) || ((yf.to_bits() & 0x7f80_0000) == 0x7f80_0000) {
        return None;
      }
      let xi = clamp_and_trunc_i32(xf * scale, wf);
      let yi = clamp_and_trunc_i32(yf * scale, hf);
      y_min = y_min.min(yi);
      y_max = y_max.max(yi);
      out.get_unchecked_mut(i).write([xi, yi]);
      i += 1;
    }
    Some((y_min, y_max))
  }
}

/// Batch-snaps `pts` on WASM `simd128` (4 vertices/iter unrolled, zero inner branches).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code)]
fn snap_points_chunk_wasm(
  pts: &[crate::math::Vec2],
  tx: f32,
  ty: f32,
  wf: f32,
  hf: f32,
  out: &mut [core::mem::MaybeUninit<[i32; 2]>],
) -> Option<(i32, i32)> {
  use core::arch::wasm32::*;
  const _: () = assert!(core::mem::size_of::<crate::math::Vec2>() == 8 && core::mem::align_of::<crate::math::Vec2>() == 4);
  let n = pts.len().min(out.len());
  let src = pts.as_ptr().cast::<f32>();
  let dst = out.as_mut_ptr().cast::<i32>();
  let v_t = f32x4(tx, ty, tx, ty);
  let v_scale = f32x4_splat(ONE as f32);
  let v_zero = f32x4_splat(0.0);
  let v_hi = f32x4(wf, hf, wf, hf);
  let v_exp = u32x4_splat(0x7f80_0000);
  let mut any_bad = u32x4_splat(0);
  let mut vmin = i32x4_splat(i32::MAX);
  let mut vmax = i32x4_splat(i32::MIN);
  let mut i = 0usize;
  // SAFETY: `Vec2` is `#[repr(C)]` `(f32, f32)`; `i + 4 <= n` and `i + 2 <= n` keep
  // every 16-byte `v128_load` / `v128_store` strictly within `pts` and `out`.
  unsafe {
    while i + 4 <= n {
      let p0 = v128_load(src.add(i * 2).cast::<v128>());
      let p1 = v128_load(src.add(i * 2 + 4).cast::<v128>());
      let s0 = f32x4_add(p0, v_t);
      let s1 = f32x4_add(p1, v_t);
      let b0 = u32x4_eq(v128_and(s0, v_exp), v_exp);
      let b1 = u32x4_eq(v128_and(s1, v_exp), v_exp);
      any_bad = v128_or(any_bad, v128_or(b0, b1));
      let c0 = f32x4_pmin(f32x4_pmax(f32x4_mul(s0, v_scale), v_zero), v_hi);
      let c1 = f32x4_pmin(f32x4_pmax(f32x4_mul(s1, v_scale), v_zero), v_hi);
      let iv0 = i32x4_trunc_sat_f32x4(c0);
      let iv1 = i32x4_trunc_sat_f32x4(c1);
      vmin = i32x4_min(vmin, i32x4_min(iv0, iv1));
      vmax = i32x4_max(vmax, i32x4_max(iv0, iv1));
      v128_store(dst.add(i * 2).cast::<v128>(), iv0);
      v128_store(dst.add(i * 2 + 4).cast::<v128>(), iv1);
      i += 4;
    }
    while i + 2 <= n {
      let p0 = v128_load(src.add(i * 2).cast::<v128>());
      let s0 = f32x4_add(p0, v_t);
      let b0 = u32x4_eq(v128_and(s0, v_exp), v_exp);
      any_bad = v128_or(any_bad, b0);
      let c0 = f32x4_pmin(f32x4_pmax(f32x4_mul(s0, v_scale), v_zero), v_hi);
      let iv0 = i32x4_trunc_sat_f32x4(c0);
      vmin = i32x4_min(vmin, iv0);
      vmax = i32x4_max(vmax, iv0);
      v128_store(dst.add(i * 2).cast::<v128>(), iv0);
      i += 2;
    }
    if v128_any_true(any_bad) {
      return None;
    }
    let mut y_min = i32::MAX;
    let mut y_max = i32::MIN;
    if i > 0 {
      y_min = i32x4_extract_lane::<1>(vmin).min(i32x4_extract_lane::<3>(vmin));
      y_max = i32x4_extract_lane::<1>(vmax).max(i32x4_extract_lane::<3>(vmax));
    }
    let scale = ONE as f32;
    while i < n {
      let pt = *pts.get_unchecked(i);
      let xf = pt.x + tx;
      let yf = pt.y + ty;
      if ((xf.to_bits() & 0x7f80_0000) == 0x7f80_0000) || ((yf.to_bits() & 0x7f80_0000) == 0x7f80_0000) {
        return None;
      }
      let xi = clamp_and_trunc_i32(xf * scale, wf);
      let yi = clamp_and_trunc_i32(yf * scale, hf);
      y_min = y_min.min(yi);
      y_max = y_max.max(yi);
      out.get_unchecked_mut(i).write([xi, yi]);
      i += 1;
    }
    Some((y_min, y_max))
  }
}

#[inline(always)]
fn snap_points_chunk(
  pts: &[crate::math::Vec2],
  tx: f32,
  ty: f32,
  wf: f32,
  hf: f32,
  out: &mut [core::mem::MaybeUninit<[i32; 2]>],
) -> Option<(i32, i32)> {
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    return unsafe { snap_points_chunk_neon(pts, tx, ty, wf, hf, out) };
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    return snap_points_chunk_wasm(pts, tx, ty, wf, hf, out);
  }
  #[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
  {
    #[cfg(target_arch = "x86_64")]
    if pts.len() >= 4 && crate::simd::use_avx2() {
      // SAFETY: `use_avx2()` verified runtime AVX2 support.
      #[allow(unsafe_code)]
      return unsafe { snap_points_chunk_avx2(pts, tx, ty, wf, hf, out) };
    }
    let n = pts.len().min(out.len());
    let scale = ONE as f32;
    let mut y_min = i32::MAX;
    let mut y_max = i32::MIN;
    for i in 0..n {
      // SAFETY: `i < n <= pts.len(), out.len()`.
      #[allow(unsafe_code)]
      let pt = unsafe { *pts.get_unchecked(i) };
      let xf = pt.x + tx;
      let yf = pt.y + ty;
      if ((xf.to_bits() & 0x7f80_0000) == 0x7f80_0000) || ((yf.to_bits() & 0x7f80_0000) == 0x7f80_0000) {
        return None;
      }
      let xi = clamp_and_trunc_i32(xf * scale, wf);
      let yi = clamp_and_trunc_i32(yf * scale, hf);
      y_min = y_min.min(yi);
      y_max = y_max.max(yi);
      // SAFETY: `i < n <= out.len()`.
      #[allow(unsafe_code)]
      unsafe {
        out.get_unchecked_mut(i).write([xi, yi]);
      }
    }
    Some((y_min, y_max))
  }
}

#[cfg(target_arch = "arm")]
#[inline(always)]
fn arm32_has_neon() -> bool {
  // Miri: no getauxval; force the NEON paths so their Rust models are exercised.
  if cfg!(miri) {
    return true;
  }
  #[cfg(target_feature = "neon")]
  {
    true
  }
  #[cfg(all(not(target_feature = "neon"), any(target_os = "android", target_os = "linux")))]
  {
    use core::sync::atomic::{AtomicU8, Ordering};
    static NEON_STATE: AtomicU8 = AtomicU8::new(0);
    let state = NEON_STATE.load(Ordering::Relaxed);
    if state != 0 {
      return state == 2;
    }
    // SAFETY: `getauxval(AT_HWCAP)` is a read-only Bionic/glibc ABI query
    // (`AT_HWCAP = 16`, `HWCAP_NEON = 1 << 12`).
    #[allow(unsafe_code)]
    let has = unsafe {
      extern "C" {
        fn getauxval(type_: usize) -> usize;
      }
      (getauxval(16) & (1 << 12)) != 0
    };
    NEON_STATE.store(if has { 2 } else { 1 }, Ordering::Relaxed);
    has
  }
  #[cfg(not(any(target_feature = "neon", target_os = "android", target_os = "linux")))]
  {
    false
  }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[inline(always)]
fn use_bmi2() -> bool {
  static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
  *CACHE.get_or_init(|| std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2"))
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[inline(always)]
fn use_avx512_bmi2() -> bool {
  static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
  *CACHE.get_or_init(|| crate::simd::use_avx512() && use_bmi2())
}

#[inline(always)]
fn clamp_0_hi(v: f32, hi: f32) -> f32 {
  let v = if v > 0.0 { v } else { 0.0 };
  if v < hi { v } else { hi }
}

/// Largest snap bound `clamp_and_trunc_i32` accepts (`2^30`, exactly representable).
/// Real callers pass `w * ONE` / `h * ONE` with `w, h < 2^22`, i.e. `< 2^30`.
const SNAP_HI_MAX: f32 = (1u32 << 30) as f32;

/// Clamps `v` into `[0.0, hi]` and truncates to `i32` with a single `cvttss2si`
/// instruction. Sound for every `(v, hi)`: `hi` itself is first clamped into
/// `[0.0, SNAP_HI_MAX]` (NaN -> 0.0), which is the identity for all real callers
/// and is hoisted out of the per-vertex loops (`hi` is loop-invariant).
#[inline(always)]
fn clamp_and_trunc_i32(v: f32, hi: f32) -> i32 {
  let hi = clamp_0_hi(hi, SNAP_HI_MAX);
  let c = clamp_0_hi(v, hi);
  // SAFETY: `hi ∈ [0.0, 2^30]` (line above; `clamp_0_hi` maps NaN/negative to 0.0),
  // and `clamp_0_hi(v, hi)` maps NaN/negative `v` to 0.0 and `> hi` to `hi`, so `c` is
  // finite in `[0.0, 2^30]`, strictly inside `(i32::MIN - 1, i32::MAX + 1)`.
  #[allow(unsafe_code)]
  unsafe {
    c.to_int_unchecked::<i32>()
  }
}

#[derive(Clone, Copy)]
struct Cell {
  x: i32,
  cover: i32,
  area: i32,
}

/// Compact 8-byte cell packed into a single `u64` with `x: i16` in bits
/// `48..64`, `cover: i16` in bits `32..48`, and `area: i32` in bits `0..32`.
/// Packing as `u64` guarantees a single 64-bit store/load (zero partial-store
/// forwarding stalls) and lets signed `i64` comparison order cells by `x` in
/// one instruction with branchless `cmov`/`csel` swaps!
#[derive(Clone, Copy)]
#[repr(transparent)]
struct SlabCell(u64);

const ZERO_SLAB_CELL: SlabCell = SlabCell(0);

impl SlabCell {
  #[inline(always)]
  const fn new(x: i16, cover: i16, area: i32) -> Self {
    Self(((x as u16 as u64) << 48) | ((cover as u16 as u64) << 32) | (area as u32 as u64))
  }

  #[inline(always)]
  const fn x(self) -> i16 {
    (self.0 >> 48) as i16
  }

  #[inline(always)]
  const fn x_i32(self) -> i32 {
    ((self.0 as i64) >> 48) as i32
  }

  #[inline(always)]
  const fn cover(self) -> i16 {
    (self.0 >> 32) as i16
  }

  #[inline(always)]
  const fn cover_i32(self) -> i32 {
    (((self.0 as i64) << 16) >> 48) as i32
  }

  #[inline(always)]
  const fn area(self) -> i32 {
    self.0 as i32
  }

  #[inline(always)]
  const fn to_cell(self) -> Cell {
    Cell {
      x: self.x_i32(),
      cover: self.cover_i32(),
      area: self.area(),
    }
  }
}

/// Linked bump-pool overflow chunk for scanlines exceeding [`INLINE_CELLS`]
/// (`15 * 8 + 4 + 4 = 128` bytes = 2 cache lines). Uses `MaybeUninit` so
/// allocating a chunk only writes the first cell + header (16 bytes, zero
/// 128-byte zero-fill!).
#[repr(C)]
struct OverflowChunk {
  cells: [core::mem::MaybeUninit<SlabCell>; OVERFLOW_CHUNK_CAP],
  next: u32,
  len: u32,
}

impl OverflowChunk {
  /// Returns the initialized prefix slice `&self.cells[..len]`.
  #[inline(always)]
  fn as_slice(&self) -> &[SlabCell] {
    let n = (self.len as usize).min(OVERFLOW_CHUNK_CAP);
    // SAFETY: `OverflowChunk` always initializes `cells[0..self.len]` before
    // exposing `self.len`, and `SlabCell` has identical layout to `MaybeUninit<SlabCell>`.
    #[allow(unsafe_code)]
    unsafe {
      core::slice::from_raw_parts(self.cells.as_ptr().cast::<SlabCell>(), n)
    }
  }
}

#[cold]
#[inline(never)]
fn collect_slab_row_to_vec(
  inline_row: &[SlabCell; INLINE_CELLS],
  mut chunk_idx: u32,
  overflow_chunks: &[OverflowChunk],
  total_len: usize,
  dst: &mut Vec<SlabCell>,
) {
  dst.clear();
  if dst.try_reserve(total_len).is_err() {
    return;
  }
  dst.extend_from_slice(inline_row);
  while chunk_idx != OVERFLOW_NONE {
    let Some(chunk) = overflow_chunks.get(chunk_idx as usize) else {
      break;
    };
    dst.extend_from_slice(chunk.as_slice());
    chunk_idx = chunk.next;
  }
}

#[inline(always)]
fn cmp_swap_slab(a: &mut SlabCell, b: &mut SlabCell) {
  let av = a.0 as i64;
  let bv = b.0 as i64;
  let lo = av.min(bv) as u64;
  let hi = av.max(bv) as u64;
  *a = SlabCell(lo);
  *b = SlabCell(hi);
}

#[inline(never)]
fn sort_slab_cells_9_16(row: &mut [SlabCell]) {
  macro_rules! cs {
    ($row:expr, $i:expr, $j:expr) => {{
      // SAFETY: caller matches exact slice length `9..=16`, so `$i, $j < row.len()`.
      #[allow(unsafe_code)]
      unsafe {
        let p = $row.as_mut_ptr();
        let av = (*p.add($i)).0 as i64;
        let bv = (*p.add($j)).0 as i64;
        *p.add($i) = SlabCell(av.min(bv) as u64);
        *p.add($j) = SlabCell(av.max(bv) as u64);
      }
    }};
  }
  match row.len() {
    9 => {
      // Optimal 25-comparator branchless sorting network for N = 9.
      cs!(row, 0, 1); cs!(row, 3, 4); cs!(row, 6, 7); cs!(row, 1, 2); cs!(row, 4, 5);
      cs!(row, 7, 8); cs!(row, 0, 1); cs!(row, 3, 4); cs!(row, 6, 7); cs!(row, 0, 3);
      cs!(row, 3, 6); cs!(row, 0, 3); cs!(row, 1, 4); cs!(row, 4, 7); cs!(row, 1, 4);
      cs!(row, 2, 5); cs!(row, 5, 8); cs!(row, 2, 5); cs!(row, 1, 3); cs!(row, 5, 7);
      cs!(row, 2, 6); cs!(row, 4, 6); cs!(row, 2, 4); cs!(row, 2, 3); cs!(row, 5, 6);
    }
    10 => {
      // Optimal 29-comparator branchless sorting network for N = 10.
      cs!(row, 4, 9); cs!(row, 3, 8); cs!(row, 2, 7); cs!(row, 1, 6); cs!(row, 0, 5);
      cs!(row, 1, 4); cs!(row, 6, 9); cs!(row, 0, 3); cs!(row, 5, 8); cs!(row, 0, 2);
      cs!(row, 3, 6); cs!(row, 7, 9); cs!(row, 0, 1); cs!(row, 2, 4); cs!(row, 5, 7);
      cs!(row, 8, 9); cs!(row, 1, 2); cs!(row, 4, 6); cs!(row, 7, 8); cs!(row, 3, 5);
      cs!(row, 2, 5); cs!(row, 6, 8); cs!(row, 1, 3); cs!(row, 4, 7); cs!(row, 2, 3);
      cs!(row, 6, 7); cs!(row, 3, 4); cs!(row, 5, 6); cs!(row, 4, 5);
    }
    11 => {
      // Optimal 35-comparator branchless sorting network for N = 11.
      cs!(row, 0, 1); cs!(row, 2, 3); cs!(row, 4, 5); cs!(row, 6, 7); cs!(row, 8, 9);
      cs!(row, 1, 3); cs!(row, 5, 7); cs!(row, 0, 2); cs!(row, 4, 6); cs!(row, 8, 10);
      cs!(row, 1, 2); cs!(row, 5, 6); cs!(row, 9, 10); cs!(row, 0, 4); cs!(row, 3, 7);
      cs!(row, 1, 5); cs!(row, 6, 10); cs!(row, 4, 8); cs!(row, 5, 9); cs!(row, 2, 6);
      cs!(row, 0, 4); cs!(row, 3, 8); cs!(row, 1, 5); cs!(row, 6, 10); cs!(row, 2, 3);
      cs!(row, 8, 9); cs!(row, 1, 4); cs!(row, 7, 10); cs!(row, 3, 5); cs!(row, 6, 8);
      cs!(row, 2, 4); cs!(row, 7, 9); cs!(row, 5, 6); cs!(row, 3, 4); cs!(row, 7, 8);
    }
    12 => {
      // Optimal 39-comparator branchless sorting network for N = 12.
      cs!(row, 0, 1); cs!(row, 2, 3); cs!(row, 4, 5); cs!(row, 6, 7); cs!(row, 8, 9); cs!(row, 10, 11);
      cs!(row, 1, 3); cs!(row, 5, 7); cs!(row, 9, 11); cs!(row, 0, 2); cs!(row, 4, 6); cs!(row, 8, 10);
      cs!(row, 1, 2); cs!(row, 5, 6); cs!(row, 9, 10); cs!(row, 0, 4); cs!(row, 7, 11); cs!(row, 1, 5);
      cs!(row, 6, 10); cs!(row, 3, 7); cs!(row, 4, 8); cs!(row, 5, 9); cs!(row, 2, 6); cs!(row, 0, 4);
      cs!(row, 7, 11); cs!(row, 3, 8); cs!(row, 1, 5); cs!(row, 6, 10); cs!(row, 2, 3); cs!(row, 8, 9);
      cs!(row, 1, 4); cs!(row, 7, 10); cs!(row, 3, 5); cs!(row, 6, 8); cs!(row, 2, 4); cs!(row, 7, 9);
      cs!(row, 5, 6); cs!(row, 3, 4); cs!(row, 7, 8);
    }
    13 => {
      // Optimal 45-comparator branchless sorting network for N = 13.
      cs!(row, 1, 7); cs!(row, 9, 11); cs!(row, 3, 4); cs!(row, 5, 8); cs!(row, 0, 12); cs!(row, 2, 6);
      cs!(row, 0, 1); cs!(row, 2, 3); cs!(row, 4, 6); cs!(row, 8, 11); cs!(row, 7, 12); cs!(row, 5, 9);
      cs!(row, 0, 2); cs!(row, 3, 7); cs!(row, 10, 11); cs!(row, 1, 4); cs!(row, 6, 12); cs!(row, 7, 8);
      cs!(row, 11, 12); cs!(row, 4, 9); cs!(row, 6, 10); cs!(row, 3, 4); cs!(row, 5, 6); cs!(row, 8, 9);
      cs!(row, 10, 11); cs!(row, 1, 7); cs!(row, 2, 6); cs!(row, 9, 11); cs!(row, 1, 3); cs!(row, 4, 7);
      cs!(row, 8, 10); cs!(row, 0, 5); cs!(row, 2, 5); cs!(row, 6, 8); cs!(row, 9, 10); cs!(row, 1, 2);
      cs!(row, 3, 5); cs!(row, 7, 8); cs!(row, 4, 6); cs!(row, 2, 3); cs!(row, 4, 5); cs!(row, 6, 7);
      cs!(row, 8, 9); cs!(row, 3, 4); cs!(row, 5, 6);
    }
    14 => {
      // 51-comparator branchless sorting network for N = 14 (Green prefix).
      cs!(row, 0, 1); cs!(row, 2, 3); cs!(row, 4, 5); cs!(row, 6, 7); cs!(row, 8, 9); cs!(row, 10, 11);
      cs!(row, 12, 13); cs!(row, 0, 2); cs!(row, 4, 6); cs!(row, 8, 10); cs!(row, 1, 3); cs!(row, 5, 7);
      cs!(row, 9, 11); cs!(row, 0, 4); cs!(row, 8, 12); cs!(row, 1, 5); cs!(row, 9, 13); cs!(row, 2, 6);
      cs!(row, 3, 7); cs!(row, 0, 8); cs!(row, 1, 9); cs!(row, 2, 10); cs!(row, 3, 11); cs!(row, 4, 12);
      cs!(row, 5, 13); cs!(row, 5, 10); cs!(row, 6, 9); cs!(row, 3, 12); cs!(row, 7, 11); cs!(row, 1, 2);
      cs!(row, 4, 8); cs!(row, 1, 4); cs!(row, 7, 13); cs!(row, 2, 8); cs!(row, 2, 4); cs!(row, 5, 6);
      cs!(row, 9, 10); cs!(row, 11, 13); cs!(row, 3, 8); cs!(row, 7, 12); cs!(row, 6, 8); cs!(row, 10, 12);
      cs!(row, 3, 5); cs!(row, 7, 9); cs!(row, 3, 4); cs!(row, 5, 6); cs!(row, 7, 8); cs!(row, 9, 10);
      cs!(row, 11, 12); cs!(row, 6, 7); cs!(row, 8, 9);
    }
    15 => {
      // 56-comparator branchless sorting network for N = 15 (Green prefix).
      cs!(row, 0, 1); cs!(row, 2, 3); cs!(row, 4, 5); cs!(row, 6, 7); cs!(row, 8, 9); cs!(row, 10, 11);
      cs!(row, 12, 13); cs!(row, 0, 2); cs!(row, 4, 6); cs!(row, 8, 10); cs!(row, 12, 14); cs!(row, 1, 3);
      cs!(row, 5, 7); cs!(row, 9, 11); cs!(row, 0, 4); cs!(row, 8, 12); cs!(row, 1, 5); cs!(row, 9, 13);
      cs!(row, 2, 6); cs!(row, 10, 14); cs!(row, 3, 7); cs!(row, 0, 8); cs!(row, 1, 9); cs!(row, 2, 10);
      cs!(row, 3, 11); cs!(row, 4, 12); cs!(row, 5, 13); cs!(row, 6, 14); cs!(row, 5, 10); cs!(row, 6, 9);
      cs!(row, 3, 12); cs!(row, 13, 14); cs!(row, 7, 11); cs!(row, 1, 2); cs!(row, 4, 8); cs!(row, 1, 4);
      cs!(row, 7, 13); cs!(row, 2, 8); cs!(row, 11, 14); cs!(row, 2, 4); cs!(row, 5, 6); cs!(row, 9, 10);
      cs!(row, 11, 13); cs!(row, 3, 8); cs!(row, 7, 12); cs!(row, 6, 8); cs!(row, 10, 12); cs!(row, 3, 5);
      cs!(row, 7, 9); cs!(row, 3, 4); cs!(row, 5, 6); cs!(row, 7, 8); cs!(row, 9, 10); cs!(row, 11, 12);
      cs!(row, 6, 7); cs!(row, 8, 9);
    }
    16 => {
      // Optimal 60-comparator branchless sorting network for N = 16 (Green).
      cs!(row, 0, 1); cs!(row, 2, 3); cs!(row, 4, 5); cs!(row, 6, 7); cs!(row, 8, 9); cs!(row, 10, 11);
      cs!(row, 12, 13); cs!(row, 14, 15); cs!(row, 0, 2); cs!(row, 4, 6); cs!(row, 8, 10); cs!(row, 12, 14);
      cs!(row, 1, 3); cs!(row, 5, 7); cs!(row, 9, 11); cs!(row, 13, 15); cs!(row, 0, 4); cs!(row, 8, 12);
      cs!(row, 1, 5); cs!(row, 9, 13); cs!(row, 2, 6); cs!(row, 10, 14); cs!(row, 3, 7); cs!(row, 11, 15);
      cs!(row, 0, 8); cs!(row, 1, 9); cs!(row, 2, 10); cs!(row, 3, 11); cs!(row, 4, 12); cs!(row, 5, 13);
      cs!(row, 6, 14); cs!(row, 7, 15); cs!(row, 5, 10); cs!(row, 6, 9); cs!(row, 3, 12); cs!(row, 13, 14);
      cs!(row, 7, 11); cs!(row, 1, 2); cs!(row, 4, 8); cs!(row, 1, 4); cs!(row, 7, 13); cs!(row, 2, 8);
      cs!(row, 11, 14); cs!(row, 2, 4); cs!(row, 5, 6); cs!(row, 9, 10); cs!(row, 11, 13); cs!(row, 3, 8);
      cs!(row, 7, 12); cs!(row, 6, 8); cs!(row, 10, 12); cs!(row, 3, 5); cs!(row, 7, 9); cs!(row, 3, 4);
      cs!(row, 5, 6); cs!(row, 7, 8); cs!(row, 9, 10); cs!(row, 11, 12); cs!(row, 6, 7); cs!(row, 8, 9);
    }
    _ => {}
  }
}

/// AVX-512 8-lane `i64` bitonic sort (ascending) in a single ZMM register
/// (6 stages × 3 instructions = 18 instructions, zero branches).
#[cfg(target_arch = "x86_64")]
#[inline]
#[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
#[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
fn sort8_i64_asc_avx512(mut v: core::arch::x86_64::__m512i) -> core::arch::x86_64::__m512i {
  use core::arch::x86_64::{_mm512_mask_max_epi64, _mm512_min_epi64, _mm512_permutex_epi64, _mm512_shuffle_epi32, _mm512_shuffle_i64x2};
  macro_rules! cswap {
    ($v:expr, $p:expr, $mask:expr) => {{
      let lo = _mm512_min_epi64($v, $p);
      _mm512_mask_max_epi64(lo, $mask, $v, $p)
    }};
  }
  // Stage 1: pairs [0,1] asc, [2,3] desc, [4,5] asc, [6,7] desc.
  v = cswap!(v, _mm512_shuffle_epi32::<0x4E>(v), 0b0110_0110);
  // Stage 2: quads [0..3] asc, [4..7] desc.
  v = cswap!(v, _mm512_permutex_epi64::<0x4E>(v), 0b0011_1100);
  v = cswap!(v, _mm512_shuffle_epi32::<0x4E>(v), 0b0101_1010);
  // Stage 3: merge 8 ascending.
  v = cswap!(v, _mm512_shuffle_i64x2::<0x4E>(v, v), 0b1111_0000);
  v = cswap!(v, _mm512_permutex_epi64::<0x4E>(v), 0b1100_1100);
  cswap!(v, _mm512_shuffle_epi32::<0x4E>(v), 0b1010_1010)
}

/// AVX-512 8-lane `i64` bitonic sort (descending) in a single ZMM register
/// (6 stages × 3 instructions = 18 instructions, zero branches, zero constant pool).
#[cfg(target_arch = "x86_64")]
#[inline]
#[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
#[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
fn sort8_i64_desc_avx512(mut v: core::arch::x86_64::__m512i) -> core::arch::x86_64::__m512i {
  use core::arch::x86_64::{_mm512_mask_max_epi64, _mm512_min_epi64, _mm512_permutex_epi64, _mm512_shuffle_epi32, _mm512_shuffle_i64x2};
  macro_rules! cswap {
    ($v:expr, $p:expr, $mask:expr) => {{
      let lo = _mm512_min_epi64($v, $p);
      _mm512_mask_max_epi64(lo, $mask, $v, $p)
    }};
  }
  // Stage 1: pairs [0,1] asc, [2,3] desc, [4,5] asc, [6,7] desc.
  v = cswap!(v, _mm512_shuffle_epi32::<0x4E>(v), 0b0110_0110);
  // Stage 2: quads [0..3] asc, [4..7] desc.
  v = cswap!(v, _mm512_permutex_epi64::<0x4E>(v), 0b0011_1100);
  v = cswap!(v, _mm512_shuffle_epi32::<0x4E>(v), 0b0101_1010);
  // Stage 3: merge 8 descending (max in lower lanes, min in upper lanes).
  v = cswap!(v, _mm512_shuffle_i64x2::<0x4E>(v, v), 0b0000_1111);
  v = cswap!(v, _mm512_permutex_epi64::<0x4E>(v), 0b0011_0011);
  cswap!(v, _mm512_shuffle_epi32::<0x4E>(v), 0b0101_0101)
}

/// AVX-512 9..=16-element `SlabCell` bitonic sort in 2 ZMM registers (zero
/// branches, zero scalar memory-to-memory swaps, unmasked store for `0..8` so
/// the caller's immediate `row[0]` load store-forwards cleanly).
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
#[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
#[allow(unsafe_code)]
/// # Safety
/// `ptr..ptr.add(len)` must be valid, exclusively accessed `SlabCell`s with `9 <= len <= 16`. The
/// running CPU must support every feature in the `#[target_feature]` set above (checked by
/// `use_avx512_bmi2()` / `use_avx512()`).
unsafe fn sort_slab_cells_9_16_avx512(ptr: *mut SlabCell, len: usize) {
  use core::arch::x86_64::{
    _mm512_loadu_si512, _mm512_mask_loadu_epi64, _mm512_mask_max_epi64, _mm512_mask_storeu_epi64, _mm512_max_epi64, _mm512_min_epi64,
    _mm512_permutex_epi64, _mm512_set1_epi64, _mm512_shuffle_epi32, _mm512_shuffle_i64x2, _mm512_storeu_si512,
  };
  macro_rules! cswap {
    ($v:expr, $p:expr, $mask:expr) => {{
      let lo = _mm512_min_epi64($v, $p);
      _mm512_mask_max_epi64(lo, $mask, $v, $p)
    }};
  }
  let mask_b = ((1u32 << (len - 8)) - 1) as u8;
  let vmax = _mm512_set1_epi64(i64::MAX);
  // SAFETY: caller guarantees `ptr..ptr.add(len)` is valid mutable memory with `9 <= len <= 16`.
  unsafe {
    let a = sort8_i64_asc_avx512(_mm512_loadu_si512(ptr.cast()));
    let b_desc = sort8_i64_desc_avx512(_mm512_mask_loadu_epi64(vmax, mask_b, ptr.add(8).cast()));
    let mut lo = _mm512_min_epi64(a, b_desc);
    let mut hi = _mm512_max_epi64(a, b_desc);
    lo = cswap!(lo, _mm512_shuffle_i64x2::<0x4E>(lo, lo), 0b1111_0000);
    hi = cswap!(hi, _mm512_shuffle_i64x2::<0x4E>(hi, hi), 0b1111_0000);
    lo = cswap!(lo, _mm512_permutex_epi64::<0x4E>(lo), 0b1100_1100);
    hi = cswap!(hi, _mm512_permutex_epi64::<0x4E>(hi), 0b1100_1100);
    lo = cswap!(lo, _mm512_shuffle_epi32::<0x4E>(lo), 0b1010_1010);
    hi = cswap!(hi, _mm512_shuffle_epi32::<0x4E>(hi), 0b1010_1010);
    _mm512_storeu_si512(ptr.cast(), lo);
    _mm512_mask_storeu_epi64(ptr.add(8).cast(), mask_b, hi);
  }
}

/// AVX-512 `SlabCell` sort: `1..=8` always inlined via GPR branchless networks
/// (zero function call, zero `vzeroupper`, zero masked-ZMM store-forwarding
/// stall), `9..=16` via outlined 2-ZMM bitonic sort (`sort_slab_cells_9_16_avx512`).
///
/// # Safety
/// Caller must run on a CPU supporting the full `#[target_feature]` set of
/// `sort_slab_cells_9_16_avx512` (AVX2 + AVX-512F/BW/DQ/VL, plus BMI1/BMI2 when `std`), i.e.
/// `use_avx512_bmi2()` (std) / `use_avx512()` (no_std) returned true. Every caller is an
/// AVX-512 kernel whose own `#[target_feature]` set is identical.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn sort_slab_cells_by_x_avx512(row: &mut [SlabCell]) {
  match row {
    [] | [_] => {}
    [a, b] => {
      cmp_swap_slab(a, b);
    }
    [a, b, c] => {
      cmp_swap_slab(a, b);
      cmp_swap_slab(b, c);
      cmp_swap_slab(a, b);
    }
    [a, b, c, d] => {
      cmp_swap_slab(a, b);
      cmp_swap_slab(c, d);
      cmp_swap_slab(a, c);
      cmp_swap_slab(b, d);
      cmp_swap_slab(b, c);
    }
    [a, b, c, d, e] => {
      cmp_swap_slab(a, b);
      cmp_swap_slab(d, e);
      cmp_swap_slab(c, e);
      cmp_swap_slab(c, d);
      cmp_swap_slab(b, e);
      cmp_swap_slab(a, d);
      cmp_swap_slab(a, c);
      cmp_swap_slab(b, d);
      cmp_swap_slab(b, c);
    }
    [a, b, c, d, e, f] => {
      cmp_swap_slab(b, c);
      cmp_swap_slab(e, f);
      cmp_swap_slab(a, c);
      cmp_swap_slab(d, f);
      cmp_swap_slab(a, b);
      cmp_swap_slab(d, e);
      cmp_swap_slab(c, f);
      cmp_swap_slab(a, d);
      cmp_swap_slab(b, e);
      cmp_swap_slab(c, e);
      cmp_swap_slab(b, d);
      cmp_swap_slab(c, d);
    }
    [a, b, c, d, e, f, g] => {
      cmp_swap_slab(b, c);
      cmp_swap_slab(d, e);
      cmp_swap_slab(f, g);
      cmp_swap_slab(a, c);
      cmp_swap_slab(d, f);
      cmp_swap_slab(e, g);
      cmp_swap_slab(a, b);
      cmp_swap_slab(e, f);
      cmp_swap_slab(c, g);
      cmp_swap_slab(a, e);
      cmp_swap_slab(b, f);
      cmp_swap_slab(a, d);
      cmp_swap_slab(c, f);
      cmp_swap_slab(b, d);
      cmp_swap_slab(c, e);
      cmp_swap_slab(c, d);
    }
    [a, b, c, d, e, f, g, h] => {
      cmp_swap_slab(a, b);
      cmp_swap_slab(c, d);
      cmp_swap_slab(e, f);
      cmp_swap_slab(g, h);
      cmp_swap_slab(a, c);
      cmp_swap_slab(b, d);
      cmp_swap_slab(e, g);
      cmp_swap_slab(f, h);
      cmp_swap_slab(b, c);
      cmp_swap_slab(f, g);
      cmp_swap_slab(a, e);
      cmp_swap_slab(d, h);
      cmp_swap_slab(b, f);
      cmp_swap_slab(c, g);
      cmp_swap_slab(b, e);
      cmp_swap_slab(d, g);
      cmp_swap_slab(c, e);
      cmp_swap_slab(d, f);
      cmp_swap_slab(d, e);
    }
    _ if row.len() <= 16 => {
      let len = row.len();
      // SAFETY: `9 <= len <= 16`, `row` is valid mutable memory, and caller guarantees AVX-512.
      unsafe {
        sort_slab_cells_9_16_avx512(row.as_mut_ptr(), len);
      }
    }
    _ => sort_slab_cells_by_x(row),
  }
}

#[inline(always)]
fn sort_slab_cells_by_x(row: &mut [SlabCell]) {
  match row {
    [] | [_] => {}
    [a, b] => {
      cmp_swap_slab(a, b);
    }
    [a, b, c] => {
      cmp_swap_slab(a, b);
      cmp_swap_slab(b, c);
      cmp_swap_slab(a, b);
    }
    [a, b, c, d] => {
      cmp_swap_slab(a, b);
      cmp_swap_slab(c, d);
      cmp_swap_slab(a, c);
      cmp_swap_slab(b, d);
      cmp_swap_slab(b, c);
    }
    [a, b, c, d, e] => {
      // Optimal 9-comparator branchless sorting network for N = 5.
      cmp_swap_slab(a, b);
      cmp_swap_slab(d, e);
      cmp_swap_slab(c, e);
      cmp_swap_slab(c, d);
      cmp_swap_slab(b, e);
      cmp_swap_slab(a, d);
      cmp_swap_slab(a, c);
      cmp_swap_slab(b, d);
      cmp_swap_slab(b, c);
    }
    [a, b, c, d, e, f] => {
      // Optimal 12-comparator branchless sorting network for N = 6.
      cmp_swap_slab(b, c);
      cmp_swap_slab(e, f);
      cmp_swap_slab(a, c);
      cmp_swap_slab(d, f);
      cmp_swap_slab(a, b);
      cmp_swap_slab(d, e);
      cmp_swap_slab(c, f);
      cmp_swap_slab(a, d);
      cmp_swap_slab(b, e);
      cmp_swap_slab(c, e);
      cmp_swap_slab(b, d);
      cmp_swap_slab(c, d);
    }
    [a, b, c, d, e, f, g] => {
      // Optimal 16-comparator branchless sorting network for N = 7.
      cmp_swap_slab(b, c);
      cmp_swap_slab(d, e);
      cmp_swap_slab(f, g);
      cmp_swap_slab(a, c);
      cmp_swap_slab(d, f);
      cmp_swap_slab(e, g);
      cmp_swap_slab(a, b);
      cmp_swap_slab(e, f);
      cmp_swap_slab(c, g);
      cmp_swap_slab(a, e);
      cmp_swap_slab(b, f);
      cmp_swap_slab(a, d);
      cmp_swap_slab(c, f);
      cmp_swap_slab(b, d);
      cmp_swap_slab(c, e);
      cmp_swap_slab(c, d);
    }
    [a, b, c, d, e, f, g, h] => {
      // Optimal 19-comparator branchless sorting network for N = 8.
      cmp_swap_slab(a, b);
      cmp_swap_slab(c, d);
      cmp_swap_slab(e, f);
      cmp_swap_slab(g, h);
      cmp_swap_slab(a, c);
      cmp_swap_slab(b, d);
      cmp_swap_slab(e, g);
      cmp_swap_slab(f, h);
      cmp_swap_slab(b, c);
      cmp_swap_slab(f, g);
      cmp_swap_slab(a, e);
      cmp_swap_slab(d, h);
      cmp_swap_slab(b, f);
      cmp_swap_slab(c, g);
      cmp_swap_slab(b, e);
      cmp_swap_slab(d, g);
      cmp_swap_slab(c, e);
      cmp_swap_slab(d, f);
      cmp_swap_slab(d, e);
    }
    _ if row.len() <= 16 => {
      sort_slab_cells_9_16(row);
    }
    _ if row.len() <= 24 => {
      // Raw-pointer 64-bit insertion sort on packed `SlabCell(u64)` (5..=8 elements = 1 cache line).
      let len = row.len();
      let ptr = row.as_mut_ptr();
      // SAFETY: Every pointer stays strictly within `[ptr, ptr.add(len))`.
      #[allow(unsafe_code)]
      unsafe {
        let end = ptr.add(len);
        let mut cur = ptr.add(1);
        while cur < end {
          let prev = cur.sub(1);
          let key = *cur;
          let key_i = key.0 as i64;
          if ((*prev).0 as i64) > key_i {
            let mut dst = cur;
            let mut src = prev;
            loop {
              *dst = *src;
              dst = src;
              if dst == ptr {
                break;
              }
              src = dst.sub(1);
              if ((*src).0 as i64) <= key_i {
                break;
              }
            }
            *dst = key;
          }
          cur = cur.add(1);
        }
      }
    }
    _ => row.sort_unstable_by_key(|c| c.x()),
  }
}

#[inline(always)]
fn sort_cells_by_x(row: &mut [Cell]) {
  match row {
    [] | [_] => {}
    [a, b] => {
      if a.x > b.x {
        core::mem::swap(a, b);
      }
    }
    [a, b, c] => {
      if a.x > b.x {
        core::mem::swap(a, b);
      }
      if b.x > c.x {
        core::mem::swap(b, c);
      }
      if a.x > b.x {
        core::mem::swap(a, b);
      }
    }
    [a, b, c, d] => {
      if a.x > b.x {
        core::mem::swap(a, b);
      }
      if c.x > d.x {
        core::mem::swap(c, d);
      }
      if a.x > c.x {
        core::mem::swap(a, c);
      }
      if b.x > d.x {
        core::mem::swap(b, d);
      }
      if b.x > c.x {
        core::mem::swap(b, c);
      }
    }
    _ if row.len() <= 24 => {
      // Raw-pointer insertion sort eliminates `madd * 12` index scaling on
      // every outer step and fast-skips already-ordered cells.
      let len = row.len();
      let ptr = row.as_mut_ptr();
      // SAFETY: Every pointer stays strictly within `[ptr, ptr.add(len))`.
      #[allow(unsafe_code)]
      unsafe {
        let end = ptr.add(len);
        let mut cur = ptr.add(1);
        while cur < end {
          let prev = cur.sub(1);
          if (*prev).x > (*cur).x {
            let key = *cur;
            let mut dst = cur;
            let mut src = prev;
            loop {
              *dst = *src;
              dst = src;
              if dst == ptr {
                break;
              }
              src = dst.sub(1);
              if (*src).x <= key.x {
                break;
              }
            }
            *dst = key;
          }
          cur = cur.add(1);
        }
      }
    }
    _ => row.sort_unstable_by_key(|c| c.x),
  }
}

/// One uniform-coverage horizontal span emitted by [`CellRaster::sweep_rows`],
/// packed into 8 bytes (`x0: 24 | len: 24 | cov: 8`) to eliminate 12-byte
/// `madd`/divide-by-12 indexing and shrink L1D footprint by 33%.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct RowSpan(u64);

impl RowSpan {
  #[inline(always)]
  pub(crate) const fn new(x0: u32, len: u32, cov: u8) -> Self {
    Self(((x0 as u64) << 32) | ((len as u64) << 8) | (cov as u64))
  }

  #[inline(always)]
  pub(crate) const fn x0(self) -> usize {
    (self.0 >> 32) as usize
  }

  #[inline(always)]
  pub(crate) const fn len(self) -> usize {
    ((self.0 >> 8) & 0x00ff_ffff) as usize
  }

  #[inline(always)]
  pub(crate) const fn cov(self) -> u8 {
    (self.0 & 0xff) as u8
  }
}

/// Sparse cell rasterizer; pooled and reused like `raster::Rasterizer`.
pub(crate) struct CellRaster {
  w: usize,
  h: usize,
  /// Per-scanline fallback cell buckets (used for giant canvases `> 16384×8192`
  /// and direct unit-test injection).
  rows: Vec<Vec<Cell>>,
  /// Flat contiguous inline 8-cell slab per scanline (64 bytes = 1 cache line
  /// per row, zero per-row heap allocations, zero pointer chasing).
  slab_inline: Vec<[SlabCell; INLINE_CELLS]>,
  /// Per-scanline total cell count (`0..=8` inline; `> 8` overflows into
  /// `overflow_chunks` starting at `slab_overflow[y]`).
  slab_lens: Vec<u32>,
  /// Per-scanline head chunk index into `overflow_chunks` (valid iff
  /// `slab_lens[y] > INLINE_CELLS`).
  slab_overflow: Vec<u32>,
  /// Bump-allocated overflow chunks for scanlines exceeding `INLINE_CELLS`;
  /// reset in O(1) via `clear()`.
  overflow_chunks: Vec<OverflowChunk>,
  /// Cold sort buffer for rows with `len >= SCATTER_MIN_CELLS` on canvases
  /// wider than `SCATTER_MAX_W` (`4097..=16384`).
  sort_scratch: Vec<SlabCell>,
  /// Whether the flat slab is active for the current shape.
  use_small: bool,
  /// Reusable scratch buffer holding one row's merged spans.
  row_spans: Vec<RowSpan>,
  /// Reusable 1-row scatter-collect buffers for O(N) cell merging/sorting.
  /// Always all-zero on entry to each row (cleared as set bits are walked).
  scatter_cells: Vec<(i32, i32)>,
  scatter_mask: Vec<u64>,
  /// Upper bound on total retained cell bytes across `rows`.
  cap_upper_bound: usize,
  min_y: usize,
  max_y: usize,
}

/// Compact context passed by single-register reference into the outlined
/// architecture-specialized scatter sweep helpers (4 register args total,
/// zero stack arguments!).
struct ScatterSolidCtx<'a> {
  sc_ptr: *mut (i32, i32),
  mk_ptr: *mut u64,
  overflow_chunks: &'a [OverflowChunk],
  w: usize,
  full_px: u32,
  sa: u32,
  rb_src: u32,
  ga_src: u32,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use crate::simd::{
  focal_row_spans_hoisted, linear_row_spans_hoisted, radial_row_spans_hoisted, src_px_premult, FocalHoisted, LinearHoisted, LinearRowPlan,
  RadialHoisted,
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(crate) fn src_px_premult(cov: u8, src: u32) -> u32 {
  if (src >> 24) == 0 {
    return 0;
  }
  let covu = u32::from(cov);
  crate::simd::div255_round_pair(src & 0x00ff_00ff, covu) | crate::simd::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn radial_lut_flat_bounds_wasm(lut: &[u32]) -> (usize, usize) {
  let len = lut.len();
  if len < 2 {
    return (len, 0);
  }
  let inner = lut[0];
  let mut first_vary = 1usize;
  while first_vary < len && lut[first_vary] == inner {
    first_vary += 1;
  }
  if first_vary == len {
    return (len, 0);
  }
  let outer = lut[len - 1];
  let mut last_vary = len - 2;
  while last_vary > 0 && lut[last_vary] == outer {
    last_vary -= 1;
  }
  (first_vary, last_vary)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code)]
fn lut_smooth_step_range_wasm(lut: &[u32], start: usize, a_per_px: f32, max_lsb: u8, allow_32: bool) -> u8 {
  use core::arch::wasm32::{i8x16_shuffle, u8x16_extract_lane, u8x16_max, u8x16_splat, u8x16_sub_sat, v128, v128_load, v128_or};
  if lut.len() != 1024 || start >= 1016 {
    return 1;
  }
  let base = lut.as_ptr().cast::<u8>();
  let max_diff_stride = |stride_px: usize| -> u8 {
    if stride_px == 0 || start + stride_px >= 1024 {
      return 0;
    }
    let n = 1024 - stride_px;
    let mut acc = u8x16_splat(0);
    let stride_b = stride_px * 4;
    let mut i = start;
    // SAFETY: `i + 4 <= n == 1024 - stride_px`, so `i*4 + 16 <= 4096` and `i*4 + stride_b + 16 <= 4096`.
    unsafe {
      while i + 4 <= n {
        let a = v128_load(base.add(i * 4).cast::<v128>());
        let b = v128_load(base.add(i * 4 + stride_b).cast::<v128>());
        let abd = v128_or(u8x16_sub_sat(a, b), u8x16_sub_sat(b, a));
        acc = u8x16_max(acc, abd);
        i += 4;
      }
      let m8 = u8x16_max(acc, i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(acc, acc));
      let m4 = u8x16_max(m8, i8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0>(m8, m8));
      let m2 = u8x16_max(m4, i8x16_shuffle::<2, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(m4, m4));
      let m1 = u8x16_max(m2, i8x16_shuffle::<1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(m2, m2));
      let mut mx = u8x16_extract_lane::<0>(m1);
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
  if max_diff_stride(1) > max_lsb {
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

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn lut_all_opaque_wasm(lut: &[u32]) -> bool {
  if lut.len() != 1024 {
    return false;
  }
  use core::arch::wasm32::{u32x4_all_true, u32x4_eq, u32x4_splat, v128, v128_and, v128_load};
  let mask = u32x4_splat(0xff00_0000);
  let mut acc = mask;
  let ptr = lut.as_ptr();
  // SAFETY: `lut.len() == 1024`, so `i + 4 <= 1024` keeps every 16-byte load within `lut`.
  #[allow(unsafe_code)]
  unsafe {
    let mut i = 0usize;
    while i < 1024 {
      acc = v128_and(acc, v128_load(ptr.add(i).cast::<v128>()));
      i += 4;
    }
  }
  u32x4_all_true(u32x4_eq(acc, mask))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn lut_smooth_step_from_meta_wasm(lut: &[u32], max_delta_1_2_4_8: [u8; 4], a_per_px: f32, max_lsb: u8, allow_32: bool) -> u8 {
  let max_a = if allow_32 { 16.0 } else { 32.0 };
  if lut.len() != 1024 || !a_per_px.is_finite() || a_per_px < 0.0 || a_per_px > max_a || max_delta_1_2_4_8[0] > max_lsb {
    return 1;
  }
  let fallback = || lut_smooth_step_range_wasm(lut, 0, a_per_px, max_lsb, allow_32);
  let bound_for = |step: usize, limit: u8| -> Option<u8> {
    match step {
      0 => Some(0),
      1 => Some(max_delta_1_2_4_8[0]),
      2 => Some(max_delta_1_2_4_8[1]),
      3 if max_delta_1_2_4_8[1].saturating_add(max_delta_1_2_4_8[0]) <= limit => Some(limit),
      4 => Some(max_delta_1_2_4_8[2]),
      5 if max_delta_1_2_4_8[2].saturating_add(max_delta_1_2_4_8[0]) <= limit => Some(limit),
      6 if max_delta_1_2_4_8[2].saturating_add(max_delta_1_2_4_8[1]) <= limit => Some(limit),
      7 if max_delta_1_2_4_8[2].saturating_add(max_delta_1_2_4_8[1]).saturating_add(max_delta_1_2_4_8[0]) <= limit => Some(limit),
      8 => Some(max_delta_1_2_4_8[3]),
      9..=16 if max_delta_1_2_4_8[3].saturating_add(max_delta_1_2_4_8[3]) <= limit => Some(limit),
      _ => None,
    }
  };
  let step2 = (0.5 * a_per_px).ceil() as usize;
  if step2 >= 96 {
    return 1;
  }
  match bound_for(step2, max_lsb) {
    Some(d) if d > max_lsb => return 1,
    None => return fallback(),
    Some(_) => {}
  }
  let step4 = (1.5 * a_per_px).ceil() as usize;
  if step4 >= 96 {
    return 2;
  }
  match bound_for(step4, max_lsb) {
    Some(d) if d > max_lsb => return 2,
    None => return fallback(),
    Some(_) => {}
  }
  let step8 = (3.5 * a_per_px).ceil() as usize;
  if step8 >= 96 {
    return 4;
  }
  match bound_for(step8, max_lsb) {
    Some(d) if d > max_lsb => return 4,
    None => return fallback(),
    Some(_) => {}
  }
  let step16 = (7.5 * a_per_px).ceil() as usize;
  if step16 >= 96 {
    return 8;
  }
  match bound_for(step16, max_lsb) {
    Some(d) if d <= max_lsb => {
      if allow_32 && d <= max_lsb {
        let step32 = (15.5 * a_per_px).ceil() as usize;
        if step32 < 96 {
          return match bound_for(step32, max_lsb) {
            Some(d32) if d32 <= max_lsb => 32,
            Some(_) => 16,
            None => fallback(),
          };
        }
      }
      16
    }
    Some(_) => 8,
    None => fallback(),
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[derive(Clone, Copy)]
pub(crate) enum LinearRowPlan {
  Skip,
  Uniform(u32),
  Vary { vary_lo: usize, vary_hi: usize },
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[derive(Clone, Copy)]
pub(crate) struct LinearHoisted {
  pub(crate) s_base0: f32,
  pub(crate) s_dx: f32,
  pub(crate) s_dy: f32,
  pub(crate) inv_s_dx: f32,
  pub(crate) lo_thresh: f32,
  pub(crate) hi_thresh: f32,
  pub(crate) pre_px: u32,
  pub(crate) post_px: u32,
  pub(crate) is_constant: bool,
  pub(crate) smooth_step: u8,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl LinearHoisted {
  #[allow(clippy::too_many_arguments)]
  fn from_parts(
    lut: &[u32],
    w: usize,
    h: usize,
    inv_a: f32,
    inv_b: f32,
    inv_c: f32,
    inv_d: f32,
    inv_tx: f32,
    inv_ty: f32,
    sx: f32,
    sy: f32,
    dx: f32,
    dy: f32,
    inv_len_sq: f32,
    first_vary: usize,
    last_vary: usize,
    max_delta_1_2_4_8: Option<[u8; 4]>,
    is_opaque: bool,
  ) -> Option<Self> {
    if lut.len() != 1024 || w == 0 || h == 0 || w > (1 << 22) || h > (1 << 22) || !inv_len_sq.is_finite() {
      return None;
    }
    let dt_x = (inv_a * dx + inv_b * dy) * inv_len_sq;
    let dt_y = (inv_c * dx + inv_d * dy) * inv_len_sq;
    let base_t0 = ((inv_a * 0.5 + inv_tx - sx) * dx + (inv_b * 0.5 + inv_ty - sy) * dy) * inv_len_sq;
    if !dt_x.is_finite() || !dt_y.is_finite() || !base_t0.is_finite() {
      return None;
    }
    let max_abs_t = base_t0.abs() + (w as f32) * dt_x.abs() + (h as f32) * dt_y.abs();
    if !(max_abs_t < 1e6) {
      return None;
    }
    let s_base0 = base_t0 * 1023.0;
    let s_dx = dt_x * 1023.0;
    let s_dy = dt_y * 1023.0;
    let is_constant = first_vary == 1024;
    let (pre_px, post_px) = if s_dx >= 0.0 { (lut[0], lut[1023]) } else { (lut[1023], lut[0]) };
    let abs_sdx = s_dx.abs();
    let inv_s_dx = if abs_sdx > 1e-12 { 1.0 / s_dx } else { 0.0 };
    let max_lsb = if is_opaque { 2 } else { 0 };
    let smooth_step = if is_constant || abs_sdx == 0.0 || w < 64 {
      1
    } else if let Some(deltas) = max_delta_1_2_4_8 {
      lut_smooth_step_from_meta_wasm(lut, deltas, abs_sdx, max_lsb, false)
    } else if abs_sdx <= 32.0 {
      lut_smooth_step_range_wasm(lut, 0, abs_sdx, max_lsb, false)
    } else {
      1
    };
    Some(Self {
      s_base0,
      s_dx,
      s_dy,
      inv_s_dx,
      lo_thresh: (first_vary as f32) - 0.5,
      hi_thresh: (last_vary as f32) + 0.5,
      pre_px,
      post_px,
      is_constant,
      smooth_step,
    })
  }

  #[allow(clippy::too_many_arguments)]
  pub(crate) fn new(
    lut: &[u32],
    w: usize,
    h: usize,
    inv_a: f32,
    inv_b: f32,
    inv_c: f32,
    inv_d: f32,
    inv_tx: f32,
    inv_ty: f32,
    sx: f32,
    sy: f32,
    dx: f32,
    dy: f32,
    inv_len_sq: f32,
  ) -> Option<Self> {
    if lut.len() != 1024 {
      return None;
    }
    let (first_vary, last_vary) = radial_lut_flat_bounds_wasm(lut);
    let is_opaque = lut_all_opaque_wasm(lut);
    Self::from_parts(lut, w, h, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, sx, sy, dx, dy, inv_len_sq, first_vary, last_vary, None, is_opaque)
  }

  #[allow(clippy::too_many_arguments)]
  pub(crate) fn new_with_meta(
    lut: &crate::renderer::frame::GradientLut,
    w: usize,
    h: usize,
    inv_a: f32,
    inv_b: f32,
    inv_c: f32,
    inv_d: f32,
    inv_tx: f32,
    inv_ty: f32,
    sx: f32,
    sy: f32,
    dx: f32,
    dy: f32,
    inv_len_sq: f32,
  ) -> Option<Self> {
    Self::from_parts(
      lut.as_ref(),
      w,
      h,
      inv_a,
      inv_b,
      inv_c,
      inv_d,
      inv_tx,
      inv_ty,
      sx,
      sy,
      dx,
      dy,
      inv_len_sq,
      lut.first_vary() as usize,
      lut.last_vary() as usize,
      Some(lut.max_delta_1_2_4_8()),
      lut.is_opaque(),
    )
  }

  #[inline(always)]
  pub(crate) fn row_plan(&self, w: usize, row_s0: f32, lut: &[u32; 1024]) -> LinearRowPlan {
    if self.is_constant {
      return if self.pre_px == 0 { LinearRowPlan::Skip } else { LinearRowPlan::Uniform(self.pre_px) };
    }
    let w_f = (w as i32) as f32;
    let s_left = row_s0;
    let s_right = row_s0 + ((w.saturating_sub(1) as i32) as f32) * self.s_dx;
    let c_l = if s_left > 0.0 {
      if s_left < 1023.0 { s_left } else { 1023.0 }
    } else {
      0.0
    };
    let c_r = if s_right > 0.0 {
      if s_right < 1023.0 { s_right } else { 1023.0 }
    } else {
      0.0
    };
    // SAFETY: `c_l, c_r` are finite in `[0.0, 1023.0]`, so `c + 0.5 ∈ [0.5, 1023.5]`.
    #[allow(unsafe_code)]
    let (idx_l, idx_r) = unsafe { ((c_l + 0.5).to_int_unchecked::<i32>() as usize, (c_r + 0.5).to_int_unchecked::<i32>() as usize) };
    if idx_l == idx_r {
      let px = lut[idx_l & 1023];
      return if px == 0 { LinearRowPlan::Skip } else { LinearRowPlan::Uniform(px) };
    }
    if self.inv_s_dx == 0.0 {
      return LinearRowPlan::Vary { vary_lo: 0, vary_hi: w };
    }
    let (x_lo, x_hi) = if self.s_dx > 0.0 {
      if s_right < self.lo_thresh {
        return if self.pre_px == 0 { LinearRowPlan::Skip } else { LinearRowPlan::Uniform(self.pre_px) };
      }
      if s_left > self.hi_thresh {
        return if self.post_px == 0 { LinearRowPlan::Skip } else { LinearRowPlan::Uniform(self.post_px) };
      }
      ((self.lo_thresh - row_s0) * self.inv_s_dx, (self.hi_thresh - row_s0) * self.inv_s_dx)
    } else {
      if s_right > self.hi_thresh {
        return if self.pre_px == 0 { LinearRowPlan::Skip } else { LinearRowPlan::Uniform(self.pre_px) };
      }
      if s_left < self.lo_thresh {
        return if self.post_px == 0 { LinearRowPlan::Skip } else { LinearRowPlan::Uniform(self.post_px) };
      }
      ((self.hi_thresh - row_s0) * self.inv_s_dx, (self.lo_thresh - row_s0) * self.inv_s_dx)
    };
    let vary_lo = if x_lo > 1.0 && x_lo < w_f {
      // SAFETY: `1.0 < x_lo < w_f` and `w_f = (w as i32) as f32 <= 2^31`, so `x_lo` is finite
      // and `x_lo <= 2147483520.0` (largest f32 below 2^31): the truncation fits `i32` for every `w`.
      #[allow(unsafe_code)]
      let t = unsafe { x_lo.to_int_unchecked::<i32>() };
      (t as usize) - 1
    } else if x_lo >= w_f {
      w
    } else {
      0
    };
    let vary_hi = if x_hi > 0.0 && x_hi < w_f - 1.0 {
      // SAFETY: `0.0 < x_hi < w_f - 1.0 <= 2^31`, so `x_hi` is finite and its truncation fits `i32`.
      #[allow(unsafe_code)]
      let t = unsafe { x_hi.to_int_unchecked::<i32>() };
      ((t as usize) + 2).min(w)
    } else if x_hi <= 0.0 {
      0
    } else {
      w
    };
    if vary_lo >= vary_hi {
      let lo = vary_lo.min(w);
      return LinearRowPlan::Vary { vary_lo: lo, vary_hi: (lo + 2).min(w) };
    }
    LinearRowPlan::Vary { vary_lo, vary_hi }
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[derive(Clone, Copy)]
pub(crate) struct RadialHoisted {
  pub(crate) sda: f32,
  pub(crate) sdb: f32,
  pub(crate) sdc: f32,
  pub(crate) sdd: f32,
  pub(crate) base_sx0: f32,
  pub(crate) base_sy0: f32,
  pub(crate) inv_a_sq: f32,
  pub(crate) r_safe_sq: f32,
  pub(crate) r_inner_sq: f32,
  pub(crate) r_core_sq: f32,
  pub(crate) outer_px: u32,
  pub(crate) inner_px: u32,
  pub(crate) db_zero: bool,
  pub(crate) outer_zero: bool,
  pub(crate) has_inner: bool,
  pub(crate) is_constant: bool,
  pub(crate) smooth_step: u8,
  pub(crate) tail_smooth_step: u8,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl RadialHoisted {
  #[allow(clippy::too_many_arguments)]
  fn from_parts(
    lut: &[u32],
    w: usize,
    h: usize,
    inv_a: f32,
    inv_b: f32,
    inv_c: f32,
    inv_d: f32,
    inv_tx: f32,
    inv_ty: f32,
    sx: f32,
    sy: f32,
    inv_r: f32,
    first_vary: usize,
    last_vary: usize,
    max_delta_1_2_4_8: Option<[u8; 4]>,
    is_opaque: bool,
  ) -> Option<Self> {
    if lut.len() != 1024 || !(inv_r > 1e-15 && inv_r < 1e15) || w == 0 || h == 0 {
      return None;
    }
    let k_scale = inv_r * 1023.0;
    let bx = (inv_tx.abs() + sx.abs() + (w as f32) * inv_a.abs() + (h as f32) * inv_c.abs()) * k_scale;
    let by = (inv_ty.abs() + sy.abs() + (w as f32) * inv_b.abs() + (h as f32) * inv_d.abs()) * k_scale;
    if !(bx < 1e15 && by < 1e15 && k_scale < 1e12) {
      return None;
    }
    let sda = inv_a * k_scale;
    let sdb = inv_b * k_scale;
    let a_sq = sda * sda + sdb * sdb;
    let a_per_px = a_sq.sqrt();
    let inv_a_sq = if a_sq > 1e-12 { 1.0 / a_sq } else { 0.0 };
    let r_safe = (last_vary as f32) + 1.5;
    let has_inner = first_vary >= 16 && first_vary < 1024 && inv_a_sq > 0.0;
    let r_inner = if has_inner { (first_vary as f32) - 1.5 } else { 0.0 };
    let max_lsb = if is_opaque { 2 } else { 0 };
    let smooth_step = if first_vary == 1024 || w < 128 {
      1
    } else if let Some(deltas) = max_delta_1_2_4_8 {
      lut_smooth_step_from_meta_wasm(lut, deltas, a_per_px, max_lsb, true)
    } else if a_per_px <= 16.0 {
      lut_smooth_step_range_wasm(lut, 0, a_per_px, max_lsb, true)
    } else {
      1
    };
    let mut tail_smooth_step = smooth_step;
    let mut r_core_sq = 0.0f32;
    if smooth_step == 1 && first_vary < 512 && last_vary > 528 && w >= 128 && inv_a_sq > 0.0 && a_per_px <= 16.0 {
      let ts = lut_smooth_step_range_wasm(lut, 512, a_per_px, max_lsb, true);
      if ts > 1 {
        tail_smooth_step = ts;
        let rc = 513.5f32;
        r_core_sq = rc * rc;
      } else if last_vary > 656 {
        let ts2 = lut_smooth_step_range_wasm(lut, 640, a_per_px, max_lsb, true);
        if ts2 > 1 {
          tail_smooth_step = ts2;
          let rc = 641.5f32;
          r_core_sq = rc * rc;
        }
      }
    }
    Some(Self {
      sda,
      sdb,
      sdc: inv_c * k_scale,
      sdd: inv_d * k_scale,
      base_sx0: (inv_a * 0.5 + inv_tx - sx) * k_scale,
      base_sy0: (inv_b * 0.5 + inv_ty - sy) * k_scale,
      inv_a_sq,
      r_safe_sq: r_safe * r_safe,
      r_inner_sq: r_inner * r_inner,
      r_core_sq,
      outer_px: lut[1023],
      inner_px: lut[0],
      db_zero: inv_b == 0.0,
      outer_zero: lut[1023] == 0,
      has_inner,
      is_constant: first_vary == 1024,
      smooth_step,
      tail_smooth_step,
    })
  }

  #[allow(clippy::too_many_arguments)]
  pub(crate) fn new(lut: &[u32], w: usize, h: usize, inv_a: f32, inv_b: f32, inv_c: f32, inv_d: f32, inv_tx: f32, inv_ty: f32, sx: f32, sy: f32, inv_r: f32) -> Option<Self> {
    if lut.len() != 1024 {
      return None;
    }
    let (first_vary, last_vary) = radial_lut_flat_bounds_wasm(lut);
    let is_opaque = lut_all_opaque_wasm(lut);
    Self::from_parts(lut, w, h, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, sx, sy, inv_r, first_vary, last_vary, None, is_opaque)
  }

  #[allow(clippy::too_many_arguments)]
  pub(crate) fn new_with_meta(
    lut: &crate::renderer::frame::GradientLut,
    w: usize,
    h: usize,
    inv_a: f32,
    inv_b: f32,
    inv_c: f32,
    inv_d: f32,
    inv_tx: f32,
    inv_ty: f32,
    sx: f32,
    sy: f32,
    inv_r: f32,
  ) -> Option<Self> {
    Self::from_parts(
      lut.as_ref(),
      w,
      h,
      inv_a,
      inv_b,
      inv_c,
      inv_d,
      inv_tx,
      inv_ty,
      sx,
      sy,
      inv_r,
      lut.first_vary() as usize,
      lut.last_vary() as usize,
      Some(lut.max_delta_1_2_4_8()),
      lut.is_opaque(),
    )
  }

  #[inline(always)]
  pub(crate) fn core_bounds(&self, row_sx0: f32, row_sy0: f32, row_lo: usize, row_hi: usize) -> (usize, usize) {
    if self.tail_smooth_step <= self.smooth_step || self.inv_a_sq <= 0.0 || row_lo >= row_hi {
      return (row_lo, row_lo);
    }
    let cross = row_sx0 * self.sdb - row_sy0 * self.sda;
    let g_min = (cross * cross) * self.inv_a_sq;
    if g_min >= self.r_core_sq {
      return (row_lo, row_lo);
    }
    let b_lin = row_sx0 * self.sda + row_sy0 * self.sdb;
    let x_star = -b_lin * self.inv_a_sq;
    let half_c = ((self.r_core_sq - g_min) * self.inv_a_sq).sqrt();
    let c_lo = x_star - half_c;
    let c_hi = x_star + half_c;
    let lo_f = (row_lo as i32) as f32;
    let hi_f = (row_hi as i32) as f32;
    if c_hi < lo_f || c_lo > hi_f {
      return (row_lo, row_lo);
    }
    let clo = if c_lo > lo_f + 1.0 { (c_lo.floor() - 1.0).min(hi_f) as usize } else { row_lo };
    let chi = if c_hi < hi_f - 1.0 { (c_hi.ceil() + 1.0).max(lo_f).min(hi_f) as usize } else { row_hi };
    if chi > clo { (clo, chi) } else { (row_lo, row_lo) }
  }

  #[inline(always)]
  pub(crate) fn row_splits(&self, w: usize, row_sx0: f32, row_sy0: f32) -> Option<(usize, usize, usize, usize)> {
    if self.is_constant {
      return if self.outer_zero { None } else { Some((w, w, 0, 0)) };
    }
    if self.inv_a_sq > 0.0 {
      let cross = row_sx0 * self.sdb - row_sy0 * self.sda;
      let g_min = (cross * cross) * self.inv_a_sq;
      if g_min >= self.r_safe_sq {
        return if self.outer_zero { None } else { Some((w, w, 0, 0)) };
      }
      let b_lin = row_sx0 * self.sda + row_sy0 * self.sdb;
      let x_star = -b_lin * self.inv_a_sq;
      let half_w = ((self.r_safe_sq - g_min) * self.inv_a_sq).sqrt();
      let w_f = (w as i32) as f32;
      let r_lo = x_star - half_w;
      let r_hi = x_star + half_w;
      let (ilo, ihi) = if r_hi < -1.0 || r_lo > w_f {
        if self.outer_zero {
          return None;
        }
        (w, w)
      } else {
        let lo = if r_lo > 1.0 { (r_lo.floor() - 1.0).min(w_f) as usize } else { 0 };
        let hi = if r_hi < w_f - 1.0 { (r_hi.ceil() + 1.0).max(0.0).min(w_f) as usize } else { w };
        (lo, hi)
      };
      let (flo, fhi) = if self.has_inner && g_min < self.r_inner_sq {
        let half_in = ((self.r_inner_sq - g_min) * self.inv_a_sq).sqrt();
        let f_lo = x_star - half_in;
        let f_hi = x_star + half_in;
        if f_hi > f_lo + 8.0 {
          let fl = (f_lo.ceil() + 1.0).max(ilo as f32).min(ihi as f32) as usize;
          let fh = (f_hi.floor() - 1.0).max(ilo as f32).min(ihi as f32) as usize;
          if fh >= fl + 8 { (fl, fh) } else { (0, 0) }
        } else {
          (0, 0)
        }
      } else {
        (0, 0)
      };
      Some((ilo, ihi, flo, fhi))
    } else {
      Some((0, w, 0, 0))
    }
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[derive(Clone, Copy)]
pub(crate) struct FocalHoisted {
  pub(crate) base_b0: f32,
  pub(crate) b_da: f32,
  pub(crate) b_dc: f32,
  pub(crate) base_gx0: f32,
  pub(crate) bar_sa: f32,
  pub(crate) bar_sc: f32,
  pub(crate) base_gy0: f32,
  pub(crate) bar_sb: f32,
  pub(crate) bar_sd: f32,
  pub(crate) u_a: f32,
  pub(crate) u_b: f32,
  pub(crate) u_c: f32,
  pub(crate) u_d: f32,
  pub(crate) inv_u_sq: f32,
  pub(crate) base_uout_x0: f32,
  pub(crate) base_uout_y0: f32,
  pub(crate) r_out_sq: f32,
  pub(crate) base_uin_x0: f32,
  pub(crate) base_uin_y0: f32,
  pub(crate) r_in_sq: f32,
  pub(crate) outer_px: u32,
  pub(crate) inner_px: u32,
  pub(crate) db_zero: bool,
  pub(crate) outer_zero: bool,
  pub(crate) has_inner: bool,
  pub(crate) is_constant: bool,
  pub(crate) smooth_step: u8,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl FocalHoisted {
  #[allow(clippy::too_many_arguments)]
  fn from_parts(
    lut: &[u32],
    w: usize,
    h: usize,
    inv_a: f32,
    inv_b: f32,
    inv_c: f32,
    inv_d: f32,
    inv_tx: f32,
    inv_ty: f32,
    fx: f32,
    fy: f32,
    dx: f32,
    dy: f32,
    a: f32,
    r: f32,
    first_vary: usize,
    last_vary: usize,
    max_delta_1_2_4_8: Option<[u8; 4]>,
    is_opaque: bool,
  ) -> Option<Self> {
    if lut.len() != 1024 || w == 0 || h == 0 || w > (1 << 22) || h > (1 << 22) {
      return None;
    }
    if !(r > 1e-12 && r < 1e12 && a > 1e-9 && a.is_finite() && fx.is_finite() && fy.is_finite() && dx.is_finite() && dy.is_finite()) {
      return None;
    }
    if !(inv_a.is_finite() && inv_b.is_finite() && inv_c.is_finite() && inv_d.is_finite() && inv_tx.is_finite() && inv_ty.is_finite()) {
      return None;
    }
    let r64 = r as f64;
    let inv_r64 = 1.0 / r64;
    let a64 = a as f64;
    let a_hat = a64 * inv_r64 * inv_r64;
    if !(a_hat >= 1e-4 && a_hat <= 1.0001) {
      return None;
    }
    let dx64 = dx as f64;
    let dy64 = dy as f64;
    let d_hat_x = dx64 * inv_r64;
    let d_hat_y = dy64 * inv_r64;
    let d_len = (dx64 * dx64 + dy64 * dy64).sqrt();
    let k_g = (1023.0 / a_hat) * inv_r64;
    let k_bar = k_g * a_hat.sqrt();

    let ia = inv_a as f64;
    let ib = inv_b as f64;
    let ic = inv_c as f64;
    let id = inv_d as f64;
    let gx0_raw = ia * 0.5 + (inv_tx as f64) - (fx as f64);
    let gy0_raw = ib * 0.5 + (inv_ty as f64) - (fy as f64);

    let base_b0 = ((gx0_raw * d_hat_x + gy0_raw * d_hat_y) * k_g) as f32;
    let b_da = ((ia * d_hat_x + ib * d_hat_y) * k_g) as f32;
    let b_dc = ((ic * d_hat_x + id * d_hat_y) * k_g) as f32;

    let base_gx0 = (gx0_raw * k_bar) as f32;
    let bar_sa = (ia * k_bar) as f32;
    let bar_sc = (ic * k_bar) as f32;
    let base_gy0 = (gy0_raw * k_bar) as f32;
    let bar_sb = (ib * k_bar) as f32;
    let bar_sd = (id * k_bar) as f32;

    let wf = w as f32;
    let hf = h as f32;
    let max_b = base_b0.abs() + wf * b_da.abs() + hf * b_dc.abs();
    let max_gx = base_gx0.abs() + wf * bar_sa.abs() + hf * bar_sc.abs();
    let max_gy = base_gy0.abs() + wf * bar_sb.abs() + hf * bar_sd.abs();
    if !(max_b < 1e15 && max_gx < 1e15 && max_gy < 1e15) {
      return None;
    }

    let u_a = (ia * inv_r64) as f32;
    let u_b = (ib * inv_r64) as f32;
    let u_c = (ic * inv_r64) as f32;
    let u_d = (id * inv_r64) as f32;
    let u_sq = u_a * u_a + u_b * u_b;
    let inv_u_sq = if u_sq > 1e-18 { 1.0 / u_sq } else { 0.0 };

    let t_out_safe = ((last_vary as f64) + 1.5) / 1023.0 + 1e-3;
    let base_uout_x0 = (gx0_raw * inv_r64 - t_out_safe * d_hat_x) as f32;
    let base_uout_y0 = (gy0_raw * inv_r64 - t_out_safe * d_hat_y) as f32;
    let r_out_sq = (t_out_safe * t_out_safe) as f32;

    let has_inner = first_vary >= 16 && first_vary < 1024 && inv_u_sq > 0.0;
    let (base_uin_x0, base_uin_y0, r_in_sq) = if has_inner {
      let t_in_safe = (((first_vary as f64) - 1.5) / 1023.0 - 1e-3).max(0.0);
      (
        (gx0_raw * inv_r64 - t_in_safe * d_hat_x) as f32,
        (gy0_raw * inv_r64 - t_in_safe * d_hat_y) as f32,
        (t_in_safe * t_in_safe) as f32,
      )
    } else {
      (0.0, 0.0, 0.0)
    };
    let has_inner = has_inner && r_in_sq > 0.0;

    let s_len = (ia * ia + ib * ib).sqrt();
    let lip_per_px = (1023.0 * s_len * (r64 + d_len) / a64) as f32;
    let is_constant = first_vary == 1024;
    let max_lsb = if is_opaque { 2 } else { 0 };
    let smooth_step = if is_constant || w < 64 || !lip_per_px.is_finite() {
      1
    } else if let Some(deltas) = max_delta_1_2_4_8 {
      lut_smooth_step_from_meta_wasm(lut, deltas, lip_per_px, max_lsb, false)
    } else if lip_per_px <= 32.0 {
      lut_smooth_step_range_wasm(lut, 0, lip_per_px, max_lsb, false)
    } else {
      1
    };
    Some(Self {
      base_b0,
      b_da,
      b_dc,
      base_gx0,
      bar_sa,
      bar_sc,
      base_gy0,
      bar_sb,
      bar_sd,
      u_a,
      u_b,
      u_c,
      u_d,
      inv_u_sq,
      base_uout_x0,
      base_uout_y0,
      r_out_sq,
      base_uin_x0,
      base_uin_y0,
      r_in_sq,
      outer_px: lut[1023],
      inner_px: lut[0],
      db_zero: inv_b == 0.0,
      outer_zero: lut[1023] == 0,
      has_inner,
      is_constant,
      smooth_step,
    })
  }

  #[allow(clippy::too_many_arguments)]
  pub(crate) fn new(
    lut: &[u32],
    w: usize,
    h: usize,
    inv_a: f32,
    inv_b: f32,
    inv_c: f32,
    inv_d: f32,
    inv_tx: f32,
    inv_ty: f32,
    fx: f32,
    fy: f32,
    dx: f32,
    dy: f32,
    a: f32,
    r: f32,
  ) -> Option<Self> {
    if lut.len() != 1024 {
      return None;
    }
    let (first_vary, last_vary) = radial_lut_flat_bounds_wasm(lut);
    let is_opaque = lut_all_opaque_wasm(lut);
    Self::from_parts(lut, w, h, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, fx, fy, dx, dy, a, r, first_vary, last_vary, None, is_opaque)
  }

  #[allow(clippy::too_many_arguments)]
  pub(crate) fn new_with_meta(
    lut: &crate::renderer::frame::GradientLut,
    w: usize,
    h: usize,
    inv_a: f32,
    inv_b: f32,
    inv_c: f32,
    inv_d: f32,
    inv_tx: f32,
    inv_ty: f32,
    fx: f32,
    fy: f32,
    dx: f32,
    dy: f32,
    a: f32,
    r: f32,
  ) -> Option<Self> {
    Self::from_parts(
      lut.as_ref(),
      w,
      h,
      inv_a,
      inv_b,
      inv_c,
      inv_d,
      inv_tx,
      inv_ty,
      fx,
      fy,
      dx,
      dy,
      a,
      r,
      lut.first_vary() as usize,
      lut.last_vary() as usize,
      Some(lut.max_delta_1_2_4_8()),
      lut.is_opaque(),
    )
  }

  #[inline(always)]
  pub(crate) fn row_splits(&self, w: usize, yf: f32) -> Option<(usize, usize, usize, usize)> {
    if self.is_constant {
      return if self.outer_zero { None } else { Some((w, w, 0, 0)) };
    }
    if self.inv_u_sq > 0.0 {
      let uox = self.base_uout_x0 + yf * self.u_c;
      let uoy = self.base_uout_y0 + yf * self.u_d;
      let cross = uox * self.u_b - uoy * self.u_a;
      let g_min = (cross * cross) * self.inv_u_sq;
      if g_min >= self.r_out_sq {
        return if self.outer_zero { None } else { Some((w, w, 0, 0)) };
      }
      let b_lin = uox * self.u_a + uoy * self.u_b;
      let x_star = -b_lin * self.inv_u_sq;
      let half_w = ((self.r_out_sq - g_min) * self.inv_u_sq).sqrt();
      let w_f = (w as i32) as f32;
      let r_lo = x_star - half_w;
      let r_hi = x_star + half_w;
      let (ilo, ihi) = if r_hi < -1.0 || r_lo > w_f {
        if self.outer_zero {
          return None;
        }
        (w, w)
      } else {
        let lo = if r_lo > 1.0 { (r_lo.floor() - 1.0).min(w_f) as usize } else { 0 };
        let hi = if r_hi < w_f - 1.0 { (r_hi.ceil() + 1.0).max(0.0).min(w_f) as usize } else { w };
        (lo, hi)
      };
      let (flo, fhi) = if self.has_inner && ilo < ihi {
        let uix = self.base_uin_x0 + yf * self.u_c;
        let uiy = self.base_uin_y0 + yf * self.u_d;
        let cross_i = uix * self.u_b - uiy * self.u_a;
        let g_min_i = (cross_i * cross_i) * self.inv_u_sq;
        if g_min_i < self.r_in_sq {
          let x_star_i = -(uix * self.u_a + uiy * self.u_b) * self.inv_u_sq;
          let half_in = ((self.r_in_sq - g_min_i) * self.inv_u_sq).sqrt();
          let f_lo = x_star_i - half_in;
          let f_hi = x_star_i + half_in;
          if f_hi > f_lo + 8.0 {
            let fl = (f_lo.ceil() + 1.0).max(ilo as f32).min(ihi as f32) as usize;
            let fh = (f_hi.floor() - 1.0).max(ilo as f32).min(ihi as f32) as usize;
            if fh >= fl + 8 { (fl, fh) } else { (0, 0) }
          } else {
            (0, 0)
          }
        } else {
          (0, 0)
        }
      } else {
        (0, 0)
      };
      Some((ilo, ihi, flo, fhi))
    } else {
      Some((0, w, 0, 0))
    }
  }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
struct LinearRowCtx<'a> {
  lut_ptr: *const u32,
  ctx: &'a LinearHoisted,
  row_s0: f32,
  vary_lo: usize,
  vary_hi: usize,
  w: usize,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
struct ScatterLinearCtx<'a> {
  sc_ptr: *mut (i32, i32),
  mk_ptr: *mut u64,
  overflow_chunks: &'a [OverflowChunk],
  lut_ptr: *const u32,
  ctx: &'a LinearHoisted,
  row_s0: f32,
  vary_lo: usize,
  vary_hi: usize,
  w: usize,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
struct ScatterUniformLinearCtx<'a> {
  sc_ptr: *mut (i32, i32),
  mk_ptr: *mut u64,
  overflow_chunks: &'a [OverflowChunk],
  w: usize,
  px: u32,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
struct RadialRowCtx<'a> {
  lut_ptr: *const u32,
  ctx: &'a RadialHoisted,
  row_sx0: f32,
  row_sy0: f32,
  row_lo: usize,
  row_hi: usize,
  flat_lo: usize,
  flat_hi: usize,
  core_lo: usize,
  core_hi: usize,
  w: usize,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
struct ScatterRadialCtx<'a> {
  sc_ptr: *mut (i32, i32),
  mk_ptr: *mut u64,
  overflow_chunks: &'a [OverflowChunk],
  lut_ptr: *const u32,
  ctx: &'a RadialHoisted,
  row_sx0: f32,
  row_sy0: f32,
  row_lo: usize,
  row_hi: usize,
  flat_lo: usize,
  flat_hi: usize,
  core_lo: usize,
  core_hi: usize,
  w: usize,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
struct FocalRowCtx<'a> {
  lut_ptr: *const u32,
  ctx: &'a FocalHoisted,
  row_b0: f32,
  row_gx0: f32,
  row_gy0: f32,
  row_lo: usize,
  row_hi: usize,
  flat_lo: usize,
  flat_hi: usize,
  w: usize,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
struct ScatterFocalCtx<'a> {
  sc_ptr: *mut (i32, i32),
  mk_ptr: *mut u64,
  overflow_chunks: &'a [OverflowChunk],
  lut_ptr: *const u32,
  ctx: &'a FocalHoisted,
  row_b0: f32,
  row_gx0: f32,
  row_gy0: f32,
  row_lo: usize,
  row_hi: usize,
  flat_lo: usize,
  flat_hi: usize,
  w: usize,
}

/// Generates the body of a compact sorted-row `LinearRowPlan::Uniform(px)` sweep.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! sweep_row_linear_uniform_sorted_slab_body {
  (
    $row_ptr:expr,
    $row_len:expr,
    $row_px_ptr:expr,
    $w:expr,
    $px:expr,
    $OPAQUE_LUT:ident,
    $fill_full:ident,
    $fill_partial:ident,
    $blend_edge_px:ident
  ) => {{
    let w = $w;
    let row_px_ptr: *mut u32 = $row_px_ptr;
    let px_col = $px;
    let row_len = $row_len;
    let w_u32 = w.min(i32::MAX as usize) as u32;
    if row_len == 0 || w == 0 {
      return (usize::MAX, 0);
    }
    // SAFETY: caller guarantees `$row_ptr..$row_ptr.add(row_len)` is sorted and
    // `row_px_ptr..row_px_ptr.add(w)` is valid writable memory.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      let first_x = (*$row_ptr).x_i32();
      let last_x = (*$row_ptr.add(row_len - 1)).x_i32();
      if !((first_x as u32) < w_u32 && (last_x as u32) < w_u32) {
        return Self::sweep_row_linear_uniform_sorted_clipped_slab($row_ptr, row_len, row_px_ptr, w, px_col, $OPAQUE_LUT);
      }
      let mut pend_x0 = 0usize;
      let mut pend_x1 = 0usize;
      let mut row_x0 = usize::MAX;
      let mut row_x1 = 0usize;

      macro_rules! flush_full {
        () => {{
          if pend_x0 < pend_x1 {
            $fill_full!(row_px_ptr.add(pend_x0), pend_x1 - pend_x0);
          }
        }};
      }

      let mut cp: *const SlabCell = $row_ptr;
      let cend = cp.add(row_len);
      let mut cover: i32 = 0;
      let mut prev_end: i32 = i32::MAX;
      while cp < cend {
        let first = *cp;
        cp = cp.add(1);
        let x = first.x_i32();
        let mut cell_cover = first.cover_i32();
        let mut cell_area = first.area();
        if cover != 0 && x > prev_end {
          let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
            255u8
          } else {
            Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
          };
          if cov != 0 {
            let gx0 = prev_end as usize;
            let gx1 = x as usize;
            if row_x0 == usize::MAX {
              row_x0 = gx0;
            }
            row_x1 = gx1;
            if cov == 255 {
              if pend_x1 == gx0 && pend_x0 < pend_x1 {
                pend_x1 = gx1;
              } else {
                flush_full!();
                pend_x0 = gx0;
                pend_x1 = gx1;
              }
            } else {
              flush_full!();
              pend_x0 = 0;
              pend_x1 = 0;
              $fill_partial!(row_px_ptr.add(gx0), gx1 - gx0, cov);
            }
          }
        }
        while cp < cend {
          let c = *cp;
          if c.x_i32() != x {
            break;
          }
          cell_cover = cell_cover.wrapping_add(c.cover_i32());
          cell_area = cell_area.wrapping_add(c.area());
          cp = cp.add(1);
        }
        cover = cover.wrapping_add(cell_cover);
        let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
        if area != 0 {
          let cov = Self::coverage_const::<true, true>(area);
          if cov != 0 {
            let px = x as usize;
            if row_x0 == usize::MAX {
              row_x0 = px;
            }
            row_x1 = px + 1;
            if cov == 255 {
              if pend_x1 == px && pend_x0 < pend_x1 {
                pend_x1 = px + 1;
              } else {
                flush_full!();
                pend_x0 = px;
                pend_x1 = px + 1;
              }
            } else {
              $blend_edge_px!(row_px_ptr.add(px), cov);
            }
          }
        }
        prev_end = x + 1;
      }
      flush_full!();
      (row_x0, row_x1)
    }
  }};
}

/// Generates the body of an O(N) bitmask scatter `LinearRowPlan::Uniform(px)` sweep.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! sweep_row_linear_uniform_scatter_slab_body {
  (
    $inline_ptr:expr,
    $inline_len:expr,
    $overflow_head:expr,
    $row_px_ptr:expr,
    $ctx:expr,
    $fill_full:ident,
    $fill_partial:ident,
    $blend_edge_px:ident
  ) => {{
    let row_px_ptr: *mut u32 = $row_px_ptr;
    let w = $ctx.w;
    let sc_ptr = $ctx.sc_ptr;
    let mk_ptr = $ctx.mk_ptr;
    let overflow_chunks = $ctx.overflow_chunks;
    let w_u32 = w.min(i32::MAX as usize) as u32;
    let mut pend_x0 = 0usize;
    let mut pend_x1 = 0usize;
    let mut row_x0 = usize::MAX;
    let mut row_x1 = 0usize;

    macro_rules! flush_full {
      () => {{
        if pend_x0 < pend_x1 {
          // SAFETY: `pend_x0 < pend_x1 <= w` (every `pend_*` value is a set-bit column `xu < w`,
          // `xu + 1`, a gap start `prev_end <= xu`, or `w`), and the caller guarantees
          // `row_px_ptr..row_px_ptr.add(w)` is one valid writable row.
          #[allow(unsafe_code, unused_unsafe)]
          let dp = unsafe { row_px_ptr.add(pend_x0) };
          $fill_full!(dp, pend_x1 - pend_x0);
        }
      }};
    }

    // SAFETY: caller guarantees `sc_ptr` has `>= w` zeroed slots, `mk_ptr` has
    // `>= (w + 63) >> 6` zeroed words, and all touched slots are zeroed before returning.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      let (min_word, max_word, mut cover, mut prev_end, has_right_clip) =
        scatter_slab_row($inline_ptr, $inline_len, $overflow_head, overflow_chunks, sc_ptr, mk_ptr, w_u32);
      if min_word <= max_word {
        let mut mk_cur = mk_ptr.add(min_word);
        let mk_end = mk_ptr.add(max_word + 1);
        let mut base_x = min_word << 6;
        while mk_cur < mk_end {
          let mut bits = *mk_cur;
          if bits != 0 {
            *mk_cur = 0;
            while bits != 0 {
              let tz = bits.trailing_zeros() as usize;
              bits &= bits - 1;
              let xu = base_x + tz;
              let x = xu as i32;
              let slot = sc_ptr.add(xu);
              let (cell_cover, cell_area) = *slot;
              *slot = (0, 0);
              if cover != 0 && x > prev_end {
                let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
                  255u8
                } else {
                  Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
                };
                if cov != 0 {
                  let gx0 = prev_end as usize;
                  if row_x0 == usize::MAX {
                    row_x0 = gx0;
                  }
                  row_x1 = xu;
                  if cov == 255 {
                    if pend_x1 == gx0 && pend_x0 < pend_x1 {
                      pend_x1 = xu;
                    } else {
                      flush_full!();
                      pend_x0 = gx0;
                      pend_x1 = xu;
                    }
                  } else {
                    flush_full!();
                    pend_x0 = 0;
                    pend_x1 = 0;
                    $fill_partial!(row_px_ptr.add(gx0), xu - gx0, cov);
                  }
                }
              }
              cover = cover.wrapping_add(cell_cover);
              let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
              if area != 0 {
                let cov = Self::coverage_const::<true, true>(area);
                if cov != 0 {
                  if row_x0 == usize::MAX {
                    row_x0 = xu;
                  }
                  row_x1 = xu + 1;
                  if cov == 255 {
                    if pend_x1 == xu && pend_x0 < pend_x1 {
                      pend_x1 = xu + 1;
                    } else {
                      flush_full!();
                      pend_x0 = xu;
                      pend_x1 = xu + 1;
                    }
                  } else {
                    $blend_edge_px!(row_px_ptr.add(xu), cov);
                  }
                }
              }
              prev_end = x + 1;
            }
          }
          mk_cur = mk_cur.add(1);
          base_x += 64;
        }
      }
      if has_right_clip && cover != 0 && (w as i32) > prev_end {
        let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
          255u8
        } else {
          Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
        };
        if cov != 0 {
          let gx0 = prev_end as usize;
          if row_x0 == usize::MAX {
            row_x0 = gx0;
          }
          row_x1 = w;
          if cov == 255 {
            if pend_x1 == gx0 && pend_x0 < pend_x1 {
              pend_x1 = w;
            } else {
              flush_full!();
              pend_x0 = gx0;
              pend_x1 = w;
            }
          } else {
            flush_full!();
            pend_x0 = 0;
            pend_x1 = 0;
            $fill_partial!(row_px_ptr.add(gx0), w - gx0, cov);
          }
        }
      }
      flush_full!();
    }
    (row_x0, row_x1)
  }};
}

/// Generates the body of a clipped sorted-row vary sweep (for rows with left/right
/// clipped cells such as full-bleed `[0, w]` backgrounds): merges `cov == 255` spans
/// into `pend_x0..pend_x1` and dispatches them to the SAME SIMD `$fill_vary_full`
/// as in-bounds rows (full SIMD speed + bit-exact `smooth_step` block alignment).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! sweep_row_vary_sorted_clipped_slab_body {
  (
    $row_ptr:expr,
    $row_len:expr,
    $row_px_ptr:expr,
    $w:expr,
    $fill_vary_full:ident,
    $fill_vary_partial:ident,
    $blend_vary_edge_px:ident
  ) => {{
    let w = $w;
    let row_px_ptr: *mut u32 = $row_px_ptr;
    let row_len = $row_len;
    let w_u32 = w.min(i32::MAX as usize) as u32;
    let mut pend_x0 = 0usize;
    let mut pend_x1 = 0usize;
    let mut row_x0 = usize::MAX;
    let mut row_x1 = 0usize;
    macro_rules! flush_full {
      () => {{
        if pend_x0 < pend_x1 {
          $fill_vary_full!(row_px_ptr, pend_x0, pend_x1 - pend_x0);
        }
      }};
    }
    // SAFETY: caller guarantees `$row_ptr..$row_ptr.add(row_len)` is sorted and
    // `row_px_ptr..row_px_ptr.add(w)` is valid writable memory.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      let mut cp: *const SlabCell = $row_ptr;
      let cend = cp.add(row_len);
      let mut cover: i32 = 0;
      let mut prev_end: i32 = i32::MAX;
      while cp < cend {
        let first = *cp;
        cp = cp.add(1);
        let x = first.x_i32();
        let mut cell_cover = first.cover_i32();
        let mut cell_area = first.area();
        if cover != 0 && x > prev_end {
          let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
            255u8
          } else {
            Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
          };
          if cov != 0 {
            let gx0 = prev_end.max(0) as usize;
            let gx1 = (x.max(0) as usize).min(w);
            if gx1 > gx0 {
              if row_x0 == usize::MAX {
                row_x0 = gx0;
              }
              row_x1 = gx1;
              if cov == 255 {
                if pend_x1 == gx0 && pend_x0 < pend_x1 {
                  pend_x1 = gx1;
                } else {
                  flush_full!();
                  pend_x0 = gx0;
                  pend_x1 = gx1;
                }
              } else {
                flush_full!();
                pend_x0 = 0;
                pend_x1 = 0;
                $fill_vary_partial!(row_px_ptr, gx0, gx1 - gx0, cov);
              }
            }
          }
        }
        while cp < cend {
          let c = *cp;
          if c.x_i32() != x {
            break;
          }
          cell_cover = cell_cover.wrapping_add(c.cover_i32());
          cell_area = cell_area.wrapping_add(c.area());
          cp = cp.add(1);
        }
        cover = cover.wrapping_add(cell_cover);
        let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
        if area != 0 && (x as u32) < w_u32 {
          let cov = Self::coverage_const::<true, true>(area);
          if cov != 0 {
            let px = x as usize;
            if row_x0 == usize::MAX {
              row_x0 = px;
            }
            row_x1 = px + 1;
            if cov < 255 {
              $blend_vary_edge_px!(row_px_ptr, px, cov);
            } else if pend_x1 == px && pend_x0 < pend_x1 {
              pend_x1 = px + 1;
            } else {
              flush_full!();
              pend_x0 = px;
              pend_x1 = px + 1;
            }
          }
        }
        prev_end = x.saturating_add(1);
      }
      flush_full!();
    }
    (row_x0, row_x1)
  }};
}

/// Generates the body of a compact sorted-row `LinearRowPlan::Vary` sweep:
/// merges adjacent `cov == 255` spans into `pend_x0..pend_x1` (matching `decode_row_spans`
/// block alignment bit-exactly) and blends AA edge pixels directly without `Vec<RowSpan>`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! sweep_row_linear_vary_sorted_slab_body {
  (
    $row_ptr:expr,
    $row_len:expr,
    $row_px_ptr:expr,
    $lctx:expr,
    $OPAQUE_LUT:ident,
    $clipped_fn:ident,
    $fill_vary_full:ident,
    $fill_vary_partial:ident,
    $blend_vary_edge_px:ident
  ) => {{
    let w = $lctx.w;
    let row_px_ptr: *mut u32 = $row_px_ptr;
    let row_len = $row_len;
    let w_u32 = w.min(i32::MAX as usize) as u32;
    if row_len == 0 || w == 0 {
      return (usize::MAX, 0);
    }
    // SAFETY: caller guarantees `$row_ptr..$row_ptr.add(row_len)` is sorted and
    // `row_px_ptr..row_px_ptr.add(w)` is valid writable memory.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      let first_x = (*$row_ptr).x_i32();
      let last_x = (*$row_ptr.add(row_len - 1)).x_i32();
      if !((first_x as u32) < w_u32 && (last_x as u32) < w_u32) {
        return Self::$clipped_fn($row_ptr, row_len, row_px_ptr, $lctx, $OPAQUE_LUT);
      }
      let mut pend_x0 = 0usize;
      let mut pend_x1 = 0usize;
      let mut row_x0 = usize::MAX;
      let mut row_x1 = 0usize;

      macro_rules! flush_full {
        () => {{
          if pend_x0 < pend_x1 {
            $fill_vary_full!(row_px_ptr, pend_x0, pend_x1 - pend_x0);
          }
        }};
      }

      let mut cp: *const SlabCell = $row_ptr;
      let cend = cp.add(row_len);
      let mut cover: i32 = 0;
      let mut prev_end: i32 = i32::MAX;
      let mut cur = *cp;
      let mut x = cur.x_i32();
      loop {
        let mut cell_cover = cur.cover_i32();
        let mut cell_area = cur.area();
        if cover != 0 && x > prev_end {
          let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
            255u8
          } else {
            Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
          };
          if cov != 0 {
            let gx0 = prev_end as usize;
            let gx1 = x as usize;
            if row_x0 == usize::MAX {
              row_x0 = gx0;
            }
            row_x1 = gx1;
            if cov == 255 {
              if pend_x1 == gx0 && pend_x0 < pend_x1 {
                pend_x1 = gx1;
              } else {
                flush_full!();
                pend_x0 = gx0;
                pend_x1 = gx1;
              }
            } else {
              flush_full!();
              pend_x0 = 0;
              pend_x1 = 0;
              $fill_vary_partial!(row_px_ptr, gx0, gx1 - gx0, cov);
            }
          }
        }
        let mut has_next = false;
        let mut next_cell = ZERO_SLAB_CELL;
        let mut next_x = 0i32;
        cp = cp.add(1);
        while cp < cend {
          let c = *cp;
          let cx = c.x_i32();
          if cx != x {
            has_next = true;
            next_cell = c;
            next_x = cx;
            break;
          }
          cell_cover = cell_cover.wrapping_add(c.cover_i32());
          cell_area = cell_area.wrapping_add(c.area());
          cp = cp.add(1);
        }
        cover = cover.wrapping_add(cell_cover);
        let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
        if area != 0 {
          let cov = Self::coverage_const::<true, true>(area);
          if cov != 0 {
            let px = x as usize;
            if row_x0 == usize::MAX {
              row_x0 = px;
            }
            row_x1 = px + 1;
            if cov < 255 {
              $blend_vary_edge_px!(row_px_ptr, px, cov);
            } else if pend_x1 == px && pend_x0 < pend_x1 {
              pend_x1 = px + 1;
            } else {
              flush_full!();
              pend_x0 = px;
              pend_x1 = px + 1;
            }
          }
        }
        if !has_next {
          break;
        }
        prev_end = x + 1;
        cur = next_cell;
        x = next_x;
      }
      flush_full!();
      (row_x0, row_x1)
    }
  }};
}

/// Generates the body of an O(N) bitmask scatter `LinearRowPlan::Vary` sweep.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! sweep_row_linear_vary_scatter_slab_body {
  (
    $inline_ptr:expr,
    $inline_len:expr,
    $overflow_head:expr,
    $row_px_ptr:expr,
    $sctx:expr,
    $fill_vary_full:ident,
    $fill_vary_partial:ident,
    $blend_vary_edge_px:ident
  ) => {{
    let row_px_ptr: *mut u32 = $row_px_ptr;
    let w = $sctx.w;
    let sc_ptr = $sctx.sc_ptr;
    let mk_ptr = $sctx.mk_ptr;
    let overflow_chunks = $sctx.overflow_chunks;
    let w_u32 = w.min(i32::MAX as usize) as u32;
    let mut pend_x0 = 0usize;
    let mut pend_x1 = 0usize;
    let mut row_x0 = usize::MAX;
    let mut row_x1 = 0usize;

    macro_rules! flush_full {
      () => {{
        if pend_x0 < pend_x1 {
          $fill_vary_full!(row_px_ptr, pend_x0, pend_x1 - pend_x0);
        }
      }};
    }

    // SAFETY: caller guarantees `sc_ptr` has `>= w` zeroed slots, `mk_ptr` has
    // `>= (w + 63) >> 6` zeroed words, and all touched slots are zeroed before returning.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      let (min_word, max_word, mut cover, mut prev_end, has_right_clip) =
        scatter_slab_row($inline_ptr, $inline_len, $overflow_head, overflow_chunks, sc_ptr, mk_ptr, w_u32);
      if min_word <= max_word {
        let mut mk_cur = mk_ptr.add(min_word);
        let mk_end = mk_ptr.add(max_word + 1);
        let mut base_x = min_word << 6;
        while mk_cur < mk_end {
          let mut bits = *mk_cur;
          if bits != 0 {
            *mk_cur = 0;
            while bits != 0 {
              let tz = bits.trailing_zeros() as usize;
              bits &= bits - 1;
              let xu = base_x + tz;
              let x = xu as i32;
              let slot = sc_ptr.add(xu);
              let (cell_cover, cell_area) = *slot;
              *slot = (0, 0);
              if cover != 0 && x > prev_end {
                let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
                  255u8
                } else {
                  Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
                };
                if cov != 0 {
                  let gx0 = prev_end as usize;
                  if row_x0 == usize::MAX {
                    row_x0 = gx0;
                  }
                  row_x1 = xu;
                  if cov == 255 {
                    if pend_x1 == gx0 && pend_x0 < pend_x1 {
                      pend_x1 = xu;
                    } else {
                      flush_full!();
                      pend_x0 = gx0;
                      pend_x1 = xu;
                    }
                  } else {
                    flush_full!();
                    pend_x0 = 0;
                    pend_x1 = 0;
                    $fill_vary_partial!(row_px_ptr, gx0, xu - gx0, cov);
                  }
                }
              }
              cover = cover.wrapping_add(cell_cover);
              let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
              if area != 0 {
                let cov = Self::coverage_const::<true, true>(area);
                if cov != 0 {
                  if row_x0 == usize::MAX {
                    row_x0 = xu;
                  }
                  row_x1 = xu + 1;
                  if cov == 255 {
                    if pend_x1 == xu && pend_x0 < pend_x1 {
                      pend_x1 = xu + 1;
                    } else {
                      flush_full!();
                      pend_x0 = xu;
                      pend_x1 = xu + 1;
                    }
                  } else {
                    $blend_vary_edge_px!(row_px_ptr, xu, cov);
                  }
                }
              }
              prev_end = x + 1;
            }
          }
          mk_cur = mk_cur.add(1);
          base_x += 64;
        }
      }
      if has_right_clip && cover != 0 && (w as i32) > prev_end {
        let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
          255u8
        } else {
          Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
        };
        if cov != 0 {
          let gx0 = prev_end as usize;
          if row_x0 == usize::MAX {
            row_x0 = gx0;
          }
          row_x1 = w;
          if cov == 255 {
            if pend_x1 == gx0 && pend_x0 < pend_x1 {
              pend_x1 = w;
            } else {
              flush_full!();
              pend_x0 = gx0;
              pend_x1 = w;
            }
          } else {
            flush_full!();
            pend_x0 = 0;
            pend_x1 = 0;
            $fill_vary_partial!(row_px_ptr, gx0, w - gx0, cov);
          }
        }
      }
      flush_full!();
    }
    (row_x0, row_x1)
  }};
}

/// Generates the compact hoisted `y0..=y1` fused linear-gradient sweep loop inside an
/// architecture-specialized function (`avx512`, `avx2`, `neon`): zero `Vec<RowSpan>`
/// writes/reads, zero per-row closure/CPUID overhead, early `LinearRowPlan::Skip` before
/// cell reads, and inline 2-cell fast path for both `Uniform` and `Vary` scanlines.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! sweep_linear_nz_aa_slab_loop {
  (
    $self:expr,
    $pixels:expr,
    $w:expr,
    $y0:expr,
    $y1:expr,
    $lut:expr,
    $ctx:expr,
    $on_row:expr,
    $OPAQUE_LUT:ident,
    $TRACK_ROWS:ident,
    $fill_uniform_full:ident,
    $fill_uniform_partial:ident,
    $blend_partial_px:ident,
    $over_full_px:ident,
    $linear_idx:ident,
    $fill_vary_full_fn:ident,
    $fill_vary_partial_fn:ident,
    $uniform_sorted_fn:ident,
    $uniform_scatter_fn:ident,
    $vary_sorted_fn:ident,
    $vary_scatter_fn:ident
  ) => {{
    let w = $w;
    let y0 = $y0;
    let lut = $lut;
    let lut_ptr = lut.as_ptr();
    let ctx = $ctx;
    let px_len = $pixels.len();
    let px_base_ptr = $pixels.as_mut_ptr();
    let slab_lens = $self.slab_lens.as_slice();
    let slab_inline = $self.slab_inline.as_mut_slice();
    let slab_overflow = $self.slab_overflow.as_slice();
    let overflow_chunks = $self.overflow_chunks.as_slice();
    let scatter_cells = &mut $self.scatter_cells;
    let scatter_mask = &mut $self.scatter_mask;
    let sort_scratch = &mut $self.sort_scratch;
    let y1 = $y1
      .min(slab_lens.len().saturating_sub(1))
      .min(slab_inline.len().saturating_sub(1))
      .min(slab_overflow.len().saturating_sub(1))
      .min((px_len / w).saturating_sub(1));
    if y0 > y1 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let words = (w + 63) >> 6;
    let scatter_min = scatter_min_for_width(w);
    let mut scatter_ready = scatter_cells.len() >= w && scatter_mask.len() >= words;
    let w_u32 = w.min(i32::MAX as usize) as u32;
    let s_base0 = ctx.s_base0;
    let s_dx = ctx.s_dx;
    let s_dy = ctx.s_dy;
    let pre_px = ctx.pre_px;
    let post_px = ctx.post_px;
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;

    for y in y0..(y1 + 1) {
      // SAFETY: `y <= y1 < slab_lens.len(), slab_inline.len(), slab_overflow.len()`,
      // and `(y + 1) * w <= px_len`.
      #[allow(unsafe_code, unused_unsafe)]
      let len = unsafe { *slab_lens.get_unchecked(y) as usize };
      if len == 0 {
        continue;
      }
      let yf = (y as i32) as f32 + 0.5;
      let row_s0 = s_base0 + s_dy * yf;
      let plan = if s_dx == 0.0 {
        // Vertical gradient fast path: skip horizontal endpoint clamping in `row_plan`.
        // SAFETY: `$linear_idx!` returns a value masked `& 1023 < 1024`.
        #[allow(unsafe_code, unused_unsafe)]
        let px = unsafe { *lut_ptr.add($linear_idx!(row_s0)) };
        if px == 0 {
          continue;
        }
        LinearRowPlan::Uniform(px)
      } else {
        let p = ctx.row_plan(w, row_s0, lut);
        if matches!(p, LinearRowPlan::Skip) {
          continue;
        }
        p
      };
      // SAFETY: `y * w + w <= (y1 + 1) * w <= px_len`.
      #[allow(unsafe_code, unused_unsafe)]
      let row_px_ptr = unsafe { px_base_ptr.add(y * w) };

      let (row_x0, row_x1): (usize, usize) = match plan {
        LinearRowPlan::Skip => (usize::MAX, 0),
        LinearRowPlan::Uniform(px_col) => {
          if len == 2 {
            // SAFETY: `y < slab_inline.len()` and `INLINE_CELLS >= 2`.
            #[allow(unsafe_code, unused_unsafe)]
            let (mut s0, mut s1) = unsafe {
              let ir = slab_inline.get_unchecked(y);
              (*ir.get_unchecked(0), *ir.get_unchecked(1))
            };
            if (s0.0 as i64) > (s1.0 as i64) {
              core::mem::swap(&mut s0, &mut s1);
            }
            let x0_i = s0.x_i32();
            let x1_i = s1.x_i32();
            if x0_i < x1_i && (x0_i as u32) < w_u32 && (x1_i as u32) < w_u32 {
              let x0 = x0_i as usize;
              let x1 = x1_i as usize;
              let cover0 = s0.cover_i32();
              let area0 = cover0.wrapping_mul(ONE * 2).wrapping_sub(s0.area());
              let cov0 = if area0 != 0 { Self::coverage_const::<true, true>(area0) } else { 0 };
              let cov_gap = if x0 + 1 < x1 && cover0 != 0 {
                if cover0.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
                  255u8
                } else {
                  Self::coverage_const::<true, true>(cover0.wrapping_mul(ONE * 2))
                }
              } else {
                0
              };
              let cover1 = cover0.wrapping_add(s1.cover_i32());
              let area1 = cover1.wrapping_mul(ONE * 2).wrapping_sub(s1.area());
              let cov1 = if area1 != 0 { Self::coverage_const::<true, true>(area1) } else { 0 };
              if cov_gap == 255 {
                let mut fill_a = x0 + 1;
                let mut fill_b = x1;
                if cov0 == 255 {
                  fill_a = x0;
                } else if cov0 != 0 {
                  // SAFETY: `x0 < w`.
                  #[allow(unsafe_code, unused_unsafe)]
                  unsafe {
                    $blend_partial_px!(row_px_ptr.add(x0), px_col, cov0);
                  }
                }
                if cov1 == 255 {
                  fill_b = x1 + 1;
                }
                // SAFETY: `x0 <= fill_a < fill_b <= x1 + 1 <= w`.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe {
                  $fill_uniform_full!(row_px_ptr.add(fill_a), fill_b - fill_a, px_col);
                }
                if cov1 != 0 && cov1 != 255 {
                  // SAFETY: `x1 < w`.
                  #[allow(unsafe_code, unused_unsafe)]
                  unsafe {
                    $blend_partial_px!(row_px_ptr.add(x1), px_col, cov1);
                  }
                }
                (if cov0 != 0 { x0 } else { fill_a }, if cov1 != 0 { x1 + 1 } else { fill_b })
              } else {
                let mut rx0 = usize::MAX;
                let mut rx1 = 0usize;
                // SAFETY: `x0 < x1 < w`.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe {
                  if cov0 != 0 {
                    rx0 = x0;
                    rx1 = x0 + 1;
                    if cov0 == 255 {
                      $over_full_px!(row_px_ptr.add(x0), px_col);
                    } else {
                      $blend_partial_px!(row_px_ptr.add(x0), px_col, cov0);
                    }
                  }
                  if cov_gap != 0 {
                    if rx0 == usize::MAX {
                      rx0 = x0 + 1;
                    }
                    rx1 = x1;
                    $fill_uniform_partial!(row_px_ptr.add(x0 + 1), x1 - (x0 + 1), px_col, cov_gap);
                  }
                  if cov1 != 0 {
                    if rx0 == usize::MAX {
                      rx0 = x1;
                    }
                    rx1 = x1 + 1;
                    if cov1 == 255 {
                      $over_full_px!(row_px_ptr.add(x1), px_col);
                    } else {
                      $blend_partial_px!(row_px_ptr.add(x1), px_col, cov1);
                    }
                  }
                }
                (rx0, rx1)
              }
            } else {
              // SAFETY: `y < slab_inline.len()` and `2 <= INLINE_CELLS`.
              #[allow(unsafe_code, unused_unsafe)]
              unsafe {
                Self::$uniform_sorted_fn(slab_inline.get_unchecked_mut(y).as_mut_ptr(), 2, row_px_ptr, w, px_col, $OPAQUE_LUT)
              }
            }
          } else if len < scatter_min {
            // SAFETY: `y < slab_inline.len()` and `len < scatter_min <= INLINE_CELLS`.
            #[allow(unsafe_code, unused_unsafe)]
            unsafe {
              Self::$uniform_sorted_fn(slab_inline.get_unchecked_mut(y).as_mut_ptr(), len, row_px_ptr, w, px_col, $OPAQUE_LUT)
            }
          } else if w <= SCATTER_MAX_W {
            if !scatter_ready {
              if scatter_cells.len() < w {
                scatter_cells.resize(w, (0, 0));
              }
              if scatter_mask.len() < words {
                scatter_mask.resize(words, 0);
              }
              scatter_ready = true;
            }
            let sctx = ScatterUniformLinearCtx {
              sc_ptr: scatter_cells.as_mut_ptr(),
              mk_ptr: scatter_mask.as_mut_ptr(),
              overflow_chunks,
              w,
              px: px_col,
            };
            // SAFETY: `y < slab_inline.len()`, `y < slab_overflow.len()`, and `inline_len <= INLINE_CELLS`.
            #[allow(unsafe_code, unused_unsafe)]
            unsafe {
              let inline_len = len.min(INLINE_CELLS);
              let overflow_head = if len > INLINE_CELLS { *slab_overflow.get_unchecked(y) } else { OVERFLOW_NONE };
              Self::$uniform_scatter_fn(slab_inline.get_unchecked(y).as_ptr(), inline_len, overflow_head, row_px_ptr, &sctx, $OPAQUE_LUT)
            }
          } else {
            // SAFETY: `y < slab_inline.len()` and `y < slab_overflow.len()`.
            #[allow(unsafe_code, unused_unsafe)]
            let (inline_row, overflow_head) = unsafe { (slab_inline.get_unchecked(y), *slab_overflow.get_unchecked(y)) };
            collect_slab_row_to_vec(inline_row, overflow_head, overflow_chunks, len, sort_scratch);
            // SAFETY: `sort_scratch` is a valid mutable slice.
            #[allow(unsafe_code, unused_unsafe)]
            unsafe {
              Self::$uniform_sorted_fn(sort_scratch.as_mut_ptr(), sort_scratch.len(), row_px_ptr, w, px_col, $OPAQUE_LUT)
            }
          }
        }
        LinearRowPlan::Vary { vary_lo, vary_hi } => {
          if len == 2 {
            // SAFETY: `y < slab_inline.len()` and `INLINE_CELLS >= 2`.
            #[allow(unsafe_code, unused_unsafe)]
            let (mut s0, mut s1) = unsafe {
              let ir = slab_inline.get_unchecked(y);
              (*ir.get_unchecked(0), *ir.get_unchecked(1))
            };
            if (s0.0 as i64) > (s1.0 as i64) {
              core::mem::swap(&mut s0, &mut s1);
            }
            let x0_i = s0.x_i32();
            let x1_i = s1.x_i32();
            if x0_i < x1_i && (x0_i as u32) < w_u32 && (x1_i as u32) < w_u32 {
              let x0 = x0_i as usize;
              let x1 = x1_i as usize;
              let cover0 = s0.cover_i32();
              let area0 = cover0.wrapping_mul(ONE * 2).wrapping_sub(s0.area());
              let cov0 = if area0 != 0 { Self::coverage_const::<true, true>(area0) } else { 0 };
              let cov_gap = if x0 + 1 < x1 && cover0 != 0 {
                if cover0.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
                  255u8
                } else {
                  Self::coverage_const::<true, true>(cover0.wrapping_mul(ONE * 2))
                }
              } else {
                0
              };
              let cover1 = cover0.wrapping_add(s1.cover_i32());
              let area1 = cover1.wrapping_mul(ONE * 2).wrapping_sub(s1.area());
              let cov1 = if area1 != 0 { Self::coverage_const::<true, true>(area1) } else { 0 };

              macro_rules! sample_vary_px {
                ($col:expr) => {{
                  let col = $col;
                  if col < vary_lo {
                    pre_px
                  } else if col >= vary_hi {
                    post_px
                  } else {
                    *lut_ptr.add($linear_idx!(row_s0 + (col as i32) as f32 * s_dx))
                  }
                }};
              }

              if cov_gap == 255 {
                let mut fill_a = x0 + 1;
                let mut fill_b = x1;
                // SAFETY: `x0 <= fill_a < fill_b <= x1 + 1 <= w`.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe {
                  if cov0 == 255 {
                    fill_a = x0;
                  } else if cov0 != 0 {
                    let src0 = sample_vary_px!(x0);
                    $blend_partial_px!(row_px_ptr.add(x0), src0, cov0);
                  }
                  if cov1 == 255 {
                    fill_b = x1 + 1;
                  }
                  let flen = fill_b - fill_a;
                  if flen <= 4 {
                    let mut s = row_s0 + (fill_a as i32) as f32 * s_dx;
                    let mut p = row_px_ptr.add(fill_a);
                    let end = p.add(flen);
                    while p < end {
                      let src = *lut_ptr.add($linear_idx!(s));
                      $over_full_px!(p, src);
                      p = p.add(1);
                      s += s_dx;
                    }
                  } else {
                    if $OPAQUE_LUT { Self::$fill_vary_full_fn::<true>(row_px_ptr.add(fill_a), flen, lut_ptr, ctx, row_s0, fill_a, vary_lo, vary_hi) } else { Self::$fill_vary_full_fn::<false>(row_px_ptr.add(fill_a), flen, lut_ptr, ctx, row_s0, fill_a, vary_lo, vary_hi) };
                  }
                  if cov1 != 0 && cov1 != 255 {
                    let src1 = sample_vary_px!(x1);
                    $blend_partial_px!(row_px_ptr.add(x1), src1, cov1);
                  }
                }
                (if cov0 != 0 { x0 } else { fill_a }, if cov1 != 0 { x1 + 1 } else { fill_b })
              } else {
                let mut rx0 = usize::MAX;
                let mut rx1 = 0usize;
                // SAFETY: `x0 < x1 < w`.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe {
                  if cov0 != 0 {
                    rx0 = x0;
                    rx1 = x0 + 1;
                    let src0 = sample_vary_px!(x0);
                    if cov0 == 255 {
                      $over_full_px!(row_px_ptr.add(x0), src0);
                    } else {
                      $blend_partial_px!(row_px_ptr.add(x0), src0, cov0);
                    }
                  }
                  if cov_gap != 0 {
                    if rx0 == usize::MAX {
                      rx0 = x0 + 1;
                    }
                    rx1 = x1;
                    Self::$fill_vary_partial_fn(row_px_ptr.add(x0 + 1), x1 - (x0 + 1), cov_gap, x0 + 1, row_s0, vary_lo, vary_hi, ctx, lut);
                  }
                  if cov1 != 0 {
                    if rx0 == usize::MAX {
                      rx0 = x1;
                    }
                    rx1 = x1 + 1;
                    let src1 = sample_vary_px!(x1);
                    if cov1 == 255 {
                      $over_full_px!(row_px_ptr.add(x1), src1);
                    } else {
                      $blend_partial_px!(row_px_ptr.add(x1), src1, cov1);
                    }
                  }
                }
                (rx0, rx1)
              }
            } else {
              let lctx = LinearRowCtx { lut_ptr, ctx, row_s0, vary_lo, vary_hi, w };
              // SAFETY: `y < slab_inline.len()` and `2 <= INLINE_CELLS`.
              #[allow(unsafe_code, unused_unsafe)]
              unsafe {
                Self::$vary_sorted_fn(slab_inline.get_unchecked_mut(y).as_mut_ptr(), 2, row_px_ptr, &lctx, $OPAQUE_LUT)
              }
            }
          } else if len < scatter_min {
            let lctx = LinearRowCtx { lut_ptr, ctx, row_s0, vary_lo, vary_hi, w };
            // SAFETY: `y < slab_inline.len()` and `len < scatter_min <= INLINE_CELLS`.
            #[allow(unsafe_code, unused_unsafe)]
            unsafe {
              Self::$vary_sorted_fn(slab_inline.get_unchecked_mut(y).as_mut_ptr(), len, row_px_ptr, &lctx, $OPAQUE_LUT)
            }
          } else if w <= SCATTER_MAX_W {
            if !scatter_ready {
              if scatter_cells.len() < w {
                scatter_cells.resize(w, (0, 0));
              }
              if scatter_mask.len() < words {
                scatter_mask.resize(words, 0);
              }
              scatter_ready = true;
            }
            let sctx = ScatterLinearCtx {
              sc_ptr: scatter_cells.as_mut_ptr(),
              mk_ptr: scatter_mask.as_mut_ptr(),
              overflow_chunks,
              lut_ptr,
              ctx,
              row_s0,
              vary_lo,
              vary_hi,
              w,
            };
            // SAFETY: `y < slab_inline.len()`, `y < slab_overflow.len()`, and `inline_len <= INLINE_CELLS`.
            #[allow(unsafe_code, unused_unsafe)]
            unsafe {
              let inline_len = len.min(INLINE_CELLS);
              let overflow_head = if len > INLINE_CELLS { *slab_overflow.get_unchecked(y) } else { OVERFLOW_NONE };
              Self::$vary_scatter_fn(slab_inline.get_unchecked(y).as_ptr(), inline_len, overflow_head, row_px_ptr, &sctx, $OPAQUE_LUT)
            }
          } else {
            // SAFETY: `y < slab_inline.len()` and `y < slab_overflow.len()`.
            #[allow(unsafe_code, unused_unsafe)]
            let (inline_row, overflow_head) = unsafe { (slab_inline.get_unchecked(y), *slab_overflow.get_unchecked(y)) };
            collect_slab_row_to_vec(inline_row, overflow_head, overflow_chunks, len, sort_scratch);
            let lctx = LinearRowCtx { lut_ptr, ctx, row_s0, vary_lo, vary_hi, w };
            // SAFETY: `sort_scratch` is a valid mutable slice.
            #[allow(unsafe_code, unused_unsafe)]
            unsafe {
              Self::$vary_sorted_fn(sort_scratch.as_mut_ptr(), sort_scratch.len(), row_px_ptr, &lctx, $OPAQUE_LUT)
            }
          }
        }
      };

      if row_x0 != usize::MAX {
        min_x = min_x.min(row_x0);
        max_x = max_x.max(row_x1);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        if $TRACK_ROWS {
          $on_row(y, row_x0, row_x1);
        }
      }
    }
    (min_x, max_x, min_y, max_y)
  }};
}

/// Generates the hoisted `y0..=y1` fused radial-gradient sweep loop inside an
/// architecture-specialized function (`avx512`, `avx2`, `neon`): zero `Vec<RowSpan>`
/// writes/reads, zero per-row closure/CPUID overhead, early skip when `row_splits`
/// returns `None` BEFORE touching cells, uniform outer-band reuse, and inline 2-cell fast path.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! sweep_radial_nz_aa_slab_loop {
  (
    $self:expr,
    $pixels:expr,
    $w:expr,
    $y0:expr,
    $y1:expr,
    $lut:expr,
    $ctx:expr,
    $on_row:expr,
    $OPAQUE_LUT:ident,
    $TRACK_ROWS:ident,
    $fill_uniform_full:ident,
    $fill_uniform_partial:ident,
    $blend_partial_px:ident,
    $over_full_px:ident,
    $fill_radial_full:ident,
    $fill_radial_partial:ident,
    $uniform_sorted_fn:ident,
    $uniform_scatter_fn:ident,
    $radial_sorted_fn:ident,
    $radial_scatter_fn:ident
  ) => {{
    let w = $w;
    let y0 = $y0;
    let lut = $lut;
    let lut_ptr = lut.as_ptr();
    let ctx = $ctx;
    let px_len = $pixels.len();
    let px_base_ptr = $pixels.as_mut_ptr();
    let slab_lens = $self.slab_lens.as_slice();
    let slab_inline = $self.slab_inline.as_mut_slice();
    let slab_overflow = $self.slab_overflow.as_slice();
    let overflow_chunks = $self.overflow_chunks.as_slice();
    let scatter_cells = &mut $self.scatter_cells;
    let scatter_mask = &mut $self.scatter_mask;
    let sort_scratch = &mut $self.sort_scratch;
    let y1 = $y1
      .min(slab_lens.len().saturating_sub(1))
      .min(slab_inline.len().saturating_sub(1))
      .min(slab_overflow.len().saturating_sub(1))
      .min((px_len / w).saturating_sub(1));
    if y0 > y1 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let words = (w + 63) >> 6;
    let scatter_min = scatter_min_for_width(w);
    let mut scatter_ready = scatter_cells.len() >= w && scatter_mask.len() >= words;
    let w_u32 = w.min(i32::MAX as usize) as u32;
    let outer_px = ctx.outer_px;
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;

    for y in y0..(y1 + 1) {
      // SAFETY: `y <= y1 < slab_lens.len(), slab_inline.len(), slab_overflow.len()`,
      // and `(y + 1) * w <= px_len`.
      #[allow(unsafe_code, unused_unsafe)]
      let len = unsafe { *slab_lens.get_unchecked(y) as usize };
      if len == 0 {
        continue;
      }
      let yf = (y as i32) as f32 + 0.5;
      let row_sx0 = ctx.base_sx0 + ctx.sdc * yf;
      let row_sy0 = ctx.base_sy0 + ctx.sdd * yf;
      let Some((row_lo, row_hi, flat_lo, flat_hi)) = ctx.row_splits(w, row_sx0, row_sy0) else {
        continue;
      };
      // SAFETY: `y * w + w <= (y1 + 1) * w <= px_len`.
      #[allow(unsafe_code, unused_unsafe)]
      let row_px_ptr = unsafe { px_base_ptr.add(y * w) };

      let (row_x0, row_x1): (usize, usize) = if row_lo >= row_hi {
        if !$OPAQUE_LUT && outer_px == 0 {
          continue;
        }
        if len == 2 {
          // SAFETY: `y < slab_inline.len()` and `INLINE_CELLS >= 2`.
          #[allow(unsafe_code, unused_unsafe)]
          let (mut s0, mut s1) = unsafe {
            let ir = slab_inline.get_unchecked(y);
            (*ir.get_unchecked(0), *ir.get_unchecked(1))
          };
          if (s0.0 as i64) > (s1.0 as i64) {
            core::mem::swap(&mut s0, &mut s1);
          }
          let x0_i = s0.x_i32();
          let x1_i = s1.x_i32();
          if x0_i < x1_i && (x0_i as u32) < w_u32 && (x1_i as u32) < w_u32 {
            let x0 = x0_i as usize;
            let x1 = x1_i as usize;
            let cover0 = s0.cover_i32();
            let area0 = cover0.wrapping_mul(ONE * 2).wrapping_sub(s0.area());
            let cov0 = if area0 != 0 { Self::coverage_const::<true, true>(area0) } else { 0 };
            let cov_gap = if x0 + 1 < x1 && cover0 != 0 {
              if cover0.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
                255u8
              } else {
                Self::coverage_const::<true, true>(cover0.wrapping_mul(ONE * 2))
              }
            } else {
              0
            };
            let cover1 = cover0.wrapping_add(s1.cover_i32());
            let area1 = cover1.wrapping_mul(ONE * 2).wrapping_sub(s1.area());
            let cov1 = if area1 != 0 { Self::coverage_const::<true, true>(area1) } else { 0 };
            if cov_gap == 255 {
              let mut fill_a = x0 + 1;
              let mut fill_b = x1;
              if cov0 == 255 {
                fill_a = x0;
              } else if cov0 != 0 {
                // SAFETY: `x0 < w`.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe {
                  $blend_partial_px!(row_px_ptr.add(x0), outer_px, cov0);
                }
              }
              if cov1 == 255 {
                fill_b = x1 + 1;
              }
              // SAFETY: `x0 <= fill_a < fill_b <= x1 + 1 <= w`.
              #[allow(unsafe_code, unused_unsafe)]
              unsafe {
                $fill_uniform_full!(row_px_ptr.add(fill_a), fill_b - fill_a, outer_px);
              }
              if cov1 != 0 && cov1 != 255 {
                // SAFETY: `x1 < w`.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe {
                  $blend_partial_px!(row_px_ptr.add(x1), outer_px, cov1);
                }
              }
              (if cov0 != 0 { x0 } else { fill_a }, if cov1 != 0 { x1 + 1 } else { fill_b })
            } else {
              let mut rx0 = usize::MAX;
              let mut rx1 = 0usize;
              // SAFETY: `x0 < x1 < w`.
              #[allow(unsafe_code, unused_unsafe)]
              unsafe {
                if cov0 != 0 {
                  rx0 = x0;
                  rx1 = x0 + 1;
                  if cov0 == 255 {
                    $over_full_px!(row_px_ptr.add(x0), outer_px);
                  } else {
                    $blend_partial_px!(row_px_ptr.add(x0), outer_px, cov0);
                  }
                }
                if cov_gap != 0 {
                  if rx0 == usize::MAX {
                    rx0 = x0 + 1;
                  }
                  rx1 = x1;
                  $fill_uniform_partial!(row_px_ptr.add(x0 + 1), x1 - (x0 + 1), outer_px, cov_gap);
                }
                if cov1 != 0 {
                  if rx0 == usize::MAX {
                    rx0 = x1;
                  }
                  rx1 = x1 + 1;
                  if cov1 == 255 {
                    $over_full_px!(row_px_ptr.add(x1), outer_px);
                  } else {
                    $blend_partial_px!(row_px_ptr.add(x1), outer_px, cov1);
                  }
                }
              }
              (rx0, rx1)
            }
          } else {
            // SAFETY: `y < slab_inline.len()` and `2 <= INLINE_CELLS`.
            #[allow(unsafe_code, unused_unsafe)]
            unsafe {
              Self::$uniform_sorted_fn(slab_inline.get_unchecked_mut(y).as_mut_ptr(), 2, row_px_ptr, w, outer_px, $OPAQUE_LUT)
            }
          }
        } else if len < scatter_min {
          // SAFETY: `y < slab_inline.len()` and `len < scatter_min <= INLINE_CELLS`.
          #[allow(unsafe_code, unused_unsafe)]
          unsafe {
            Self::$uniform_sorted_fn(slab_inline.get_unchecked_mut(y).as_mut_ptr(), len, row_px_ptr, w, outer_px, $OPAQUE_LUT)
          }
        } else if w <= SCATTER_MAX_W {
          if !scatter_ready {
            if scatter_cells.len() < w {
              scatter_cells.resize(w, (0, 0));
            }
            if scatter_mask.len() < words {
              scatter_mask.resize(words, 0);
            }
            scatter_ready = true;
          }
          let sctx = ScatterUniformLinearCtx {
            sc_ptr: scatter_cells.as_mut_ptr(),
            mk_ptr: scatter_mask.as_mut_ptr(),
            overflow_chunks,
            w,
            px: outer_px,
          };
          // SAFETY: `y < slab_inline.len()`, `y < slab_overflow.len()`, and `inline_len <= INLINE_CELLS`.
          #[allow(unsafe_code, unused_unsafe)]
          unsafe {
            let inline_len = len.min(INLINE_CELLS);
            let overflow_head = if len > INLINE_CELLS { *slab_overflow.get_unchecked(y) } else { OVERFLOW_NONE };
            Self::$uniform_scatter_fn(slab_inline.get_unchecked(y).as_ptr(), inline_len, overflow_head, row_px_ptr, &sctx, $OPAQUE_LUT)
          }
        } else {
          // SAFETY: `y < slab_inline.len()` and `y < slab_overflow.len()`.
          #[allow(unsafe_code, unused_unsafe)]
          let (inline_row, overflow_head) = unsafe { (slab_inline.get_unchecked(y), *slab_overflow.get_unchecked(y)) };
          collect_slab_row_to_vec(inline_row, overflow_head, overflow_chunks, len, sort_scratch);
          // SAFETY: `sort_scratch` is a valid mutable slice.
          #[allow(unsafe_code, unused_unsafe)]
          unsafe {
            Self::$uniform_sorted_fn(sort_scratch.as_mut_ptr(), sort_scratch.len(), row_px_ptr, w, outer_px, $OPAQUE_LUT)
          }
        }
      } else {
        let (core_lo, core_hi) = if ctx.tail_smooth_step > ctx.smooth_step {
          ctx.core_bounds(row_sx0, row_sy0, row_lo, row_hi)
        } else {
          (0, 0)
        };
        if len == 2 {
          // SAFETY: `y < slab_inline.len()` and `INLINE_CELLS >= 2`.
          #[allow(unsafe_code, unused_unsafe)]
          let (mut s0, mut s1) = unsafe {
            let ir = slab_inline.get_unchecked(y);
            (*ir.get_unchecked(0), *ir.get_unchecked(1))
          };
          if (s0.0 as i64) > (s1.0 as i64) {
            core::mem::swap(&mut s0, &mut s1);
          }
          let x0_i = s0.x_i32();
          let x1_i = s1.x_i32();
          if x0_i < x1_i && (x0_i as u32) < w_u32 && (x1_i as u32) < w_u32 {
            let x0 = x0_i as usize;
            let x1 = x1_i as usize;
            let cover0 = s0.cover_i32();
            let area0 = cover0.wrapping_mul(ONE * 2).wrapping_sub(s0.area());
            let cov0 = if area0 != 0 { Self::coverage_const::<true, true>(area0) } else { 0 };
            let cov_gap = if x0 + 1 < x1 && cover0 != 0 {
              if cover0.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
                255u8
              } else {
                Self::coverage_const::<true, true>(cover0.wrapping_mul(ONE * 2))
              }
            } else {
              0
            };
            let cover1 = cover0.wrapping_add(s1.cover_i32());
            let area1 = cover1.wrapping_mul(ONE * 2).wrapping_sub(s1.area());
            let cov1 = if area1 != 0 { Self::coverage_const::<true, true>(area1) } else { 0 };

            if cov_gap == 255 {
              let mut fill_a = x0 + 1;
              let mut fill_b = x1;
              // SAFETY: `x0 <= fill_a < fill_b <= x1 + 1 <= w` and `lut_ptr` has 1024 entries.
              #[allow(unsafe_code, unused_unsafe)]
              unsafe {
                if cov0 == 255 {
                  fill_a = x0;
                } else if cov0 != 0 {
                  let src0 = Self::sample_radial_px(x0, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
                  $blend_partial_px!(row_px_ptr.add(x0), src0, cov0);
                }
                if cov1 == 255 {
                  fill_b = x1 + 1;
                }
                $fill_radial_full!(row_px_ptr.add(fill_a), fill_b - fill_a, fill_a, row_sx0, row_sy0, row_lo, row_hi, flat_lo, flat_hi, core_lo, core_hi);
                if cov1 != 0 && cov1 != 255 {
                  let src1 = Self::sample_radial_px(x1, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
                  $blend_partial_px!(row_px_ptr.add(x1), src1, cov1);
                }
              }
              (if cov0 != 0 { x0 } else { fill_a }, if cov1 != 0 { x1 + 1 } else { fill_b })
            } else {
              let mut rx0 = usize::MAX;
              let mut rx1 = 0usize;
              // SAFETY: `x0 < x1 < w` and `lut_ptr` has 1024 entries.
              #[allow(unsafe_code, unused_unsafe)]
              unsafe {
                if cov0 != 0 {
                  rx0 = x0;
                  rx1 = x0 + 1;
                  let src0 = Self::sample_radial_px(x0, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
                  if cov0 == 255 {
                    $over_full_px!(row_px_ptr.add(x0), src0);
                  } else {
                    $blend_partial_px!(row_px_ptr.add(x0), src0, cov0);
                  }
                }
                if cov_gap != 0 {
                  if rx0 == usize::MAX {
                    rx0 = x0 + 1;
                  }
                  rx1 = x1;
                  $fill_radial_partial!(row_px_ptr.add(x0 + 1), x1 - (x0 + 1), cov_gap, x0 + 1, row_sx0, row_sy0, row_lo, row_hi);
                }
                if cov1 != 0 {
                  if rx0 == usize::MAX {
                    rx0 = x1;
                  }
                  rx1 = x1 + 1;
                  let src1 = Self::sample_radial_px(x1, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
                  if cov1 == 255 {
                    $over_full_px!(row_px_ptr.add(x1), src1);
                  } else {
                    $blend_partial_px!(row_px_ptr.add(x1), src1, cov1);
                  }
                }
              }
              (rx0, rx1)
            }
          } else {
            let rctx = RadialRowCtx { lut_ptr, ctx, row_sx0, row_sy0, row_lo, row_hi, flat_lo, flat_hi, core_lo, core_hi, w };
            // SAFETY: `y < slab_inline.len()` and `2 <= INLINE_CELLS`.
            #[allow(unsafe_code, unused_unsafe)]
            unsafe {
              Self::$radial_sorted_fn(slab_inline.get_unchecked_mut(y).as_mut_ptr(), 2, row_px_ptr, &rctx, $OPAQUE_LUT)
            }
          }
        } else if len < scatter_min {
          let rctx = RadialRowCtx { lut_ptr, ctx, row_sx0, row_sy0, row_lo, row_hi, flat_lo, flat_hi, core_lo, core_hi, w };
          // SAFETY: `y < slab_inline.len()` and `len < scatter_min <= INLINE_CELLS`.
          #[allow(unsafe_code, unused_unsafe)]
          unsafe {
            Self::$radial_sorted_fn(slab_inline.get_unchecked_mut(y).as_mut_ptr(), len, row_px_ptr, &rctx, $OPAQUE_LUT)
          }
        } else if w <= SCATTER_MAX_W {
          if !scatter_ready {
            if scatter_cells.len() < w {
              scatter_cells.resize(w, (0, 0));
            }
            if scatter_mask.len() < words {
              scatter_mask.resize(words, 0);
            }
            scatter_ready = true;
          }
          let sctx = ScatterRadialCtx {
            sc_ptr: scatter_cells.as_mut_ptr(),
            mk_ptr: scatter_mask.as_mut_ptr(),
            overflow_chunks,
            lut_ptr,
            ctx,
            row_sx0,
            row_sy0,
            row_lo,
            row_hi,
            flat_lo,
            flat_hi,
            core_lo,
            core_hi,
            w,
          };
          // SAFETY: `y < slab_inline.len()`, `y < slab_overflow.len()`, and `inline_len <= INLINE_CELLS`.
          #[allow(unsafe_code, unused_unsafe)]
          unsafe {
            let inline_len = len.min(INLINE_CELLS);
            let overflow_head = if len > INLINE_CELLS { *slab_overflow.get_unchecked(y) } else { OVERFLOW_NONE };
            Self::$radial_scatter_fn(slab_inline.get_unchecked(y).as_ptr(), inline_len, overflow_head, row_px_ptr, &sctx, $OPAQUE_LUT)
          }
        } else {
          // SAFETY: `y < slab_inline.len()` and `y < slab_overflow.len()`.
          #[allow(unsafe_code, unused_unsafe)]
          let (inline_row, overflow_head) = unsafe { (slab_inline.get_unchecked(y), *slab_overflow.get_unchecked(y)) };
          collect_slab_row_to_vec(inline_row, overflow_head, overflow_chunks, len, sort_scratch);
          let rctx = RadialRowCtx { lut_ptr, ctx, row_sx0, row_sy0, row_lo, row_hi, flat_lo, flat_hi, core_lo, core_hi, w };
          // SAFETY: `sort_scratch` is a valid mutable slice.
          #[allow(unsafe_code, unused_unsafe)]
          unsafe {
            Self::$radial_sorted_fn(sort_scratch.as_mut_ptr(), sort_scratch.len(), row_px_ptr, &rctx, $OPAQUE_LUT)
          }
        }
      };

      if row_x0 != usize::MAX {
        min_x = min_x.min(row_x0);
        max_x = max_x.max(row_x1);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        if $TRACK_ROWS {
          $on_row(y, row_x0, row_x1);
        }
      }
    }
    (min_x, max_x, min_y, max_y)
  }};
}

/// Generates the hoisted `y0..=y1` fused focal-gradient sweep loop inside an
/// architecture-specialized function (`avx512`, `avx2`, `neon`): zero `Vec<RowSpan>`
/// writes/reads, zero per-row closure/CPUID overhead, early skip when `row_splits`
/// returns `None` BEFORE touching cells, uniform outer-band reuse, and inline 2-cell fast path.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! sweep_focal_nz_aa_slab_loop {
  (
    $self:expr,
    $pixels:expr,
    $w:expr,
    $y0:expr,
    $y1:expr,
    $lut:expr,
    $ctx:expr,
    $on_row:expr,
    $OPAQUE_LUT:ident,
    $TRACK_ROWS:ident,
    $fill_uniform_full:ident,
    $fill_uniform_partial:ident,
    $blend_partial_px:ident,
    $over_full_px:ident,
    $fill_focal_full:ident,
    $fill_focal_partial:ident,
    $uniform_sorted_fn:ident,
    $uniform_scatter_fn:ident,
    $focal_sorted_fn:ident,
    $focal_scatter_fn:ident
  ) => {{
    let w = $w;
    let y0 = $y0;
    let lut = $lut;
    let lut_ptr = lut.as_ptr();
    let ctx = $ctx;
    let px_len = $pixels.len();
    let px_base_ptr = $pixels.as_mut_ptr();
    let slab_lens = $self.slab_lens.as_slice();
    let slab_inline = $self.slab_inline.as_mut_slice();
    let slab_overflow = $self.slab_overflow.as_slice();
    let overflow_chunks = $self.overflow_chunks.as_slice();
    let scatter_cells = &mut $self.scatter_cells;
    let scatter_mask = &mut $self.scatter_mask;
    let sort_scratch = &mut $self.sort_scratch;
    let y1 = $y1
      .min(slab_lens.len().saturating_sub(1))
      .min(slab_inline.len().saturating_sub(1))
      .min(slab_overflow.len().saturating_sub(1))
      .min((px_len / w).saturating_sub(1));
    if y0 > y1 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let words = (w + 63) >> 6;
    let scatter_min = scatter_min_for_width(w);
    let mut scatter_ready = scatter_cells.len() >= w && scatter_mask.len() >= words;
    let w_u32 = w.min(i32::MAX as usize) as u32;
    let outer_px = ctx.outer_px;
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;

    for y in y0..(y1 + 1) {
      // SAFETY: `y <= y1 < slab_lens.len(), slab_inline.len(), slab_overflow.len()`,
      // and `(y + 1) * w <= px_len`.
      #[allow(unsafe_code, unused_unsafe)]
      let len = unsafe { *slab_lens.get_unchecked(y) as usize };
      if len == 0 {
        continue;
      }
      let yf = (y as i32) as f32 + 0.5;
      let Some((row_lo, row_hi, flat_lo, flat_hi)) = ctx.row_splits(w, yf) else {
        continue;
      };
      // SAFETY: `y * w + w <= (y1 + 1) * w <= px_len`.
      #[allow(unsafe_code, unused_unsafe)]
      let row_px_ptr = unsafe { px_base_ptr.add(y * w) };

      let (row_x0, row_x1): (usize, usize) = if row_lo >= row_hi {
        if !$OPAQUE_LUT && outer_px == 0 {
          continue;
        }
        if len == 2 {
          // SAFETY: `y < slab_inline.len()` and `INLINE_CELLS >= 2`.
          #[allow(unsafe_code, unused_unsafe)]
          let (mut s0, mut s1) = unsafe {
            let ir = slab_inline.get_unchecked(y);
            (*ir.get_unchecked(0), *ir.get_unchecked(1))
          };
          if (s0.0 as i64) > (s1.0 as i64) {
            core::mem::swap(&mut s0, &mut s1);
          }
          let x0_i = s0.x_i32();
          let x1_i = s1.x_i32();
          if x0_i < x1_i && (x0_i as u32) < w_u32 && (x1_i as u32) < w_u32 {
            let x0 = x0_i as usize;
            let x1 = x1_i as usize;
            let cover0 = s0.cover_i32();
            let area0 = cover0.wrapping_mul(ONE * 2).wrapping_sub(s0.area());
            let cov0 = if area0 != 0 { Self::coverage_const::<true, true>(area0) } else { 0 };
            let cov_gap = if x0 + 1 < x1 && cover0 != 0 {
              if cover0.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
                255u8
              } else {
                Self::coverage_const::<true, true>(cover0.wrapping_mul(ONE * 2))
              }
            } else {
              0
            };
            let cover1 = cover0.wrapping_add(s1.cover_i32());
            let area1 = cover1.wrapping_mul(ONE * 2).wrapping_sub(s1.area());
            let cov1 = if area1 != 0 { Self::coverage_const::<true, true>(area1) } else { 0 };
            if cov_gap == 255 {
              let mut fill_a = x0 + 1;
              let mut fill_b = x1;
              if cov0 == 255 {
                fill_a = x0;
              } else if cov0 != 0 {
                // SAFETY: `x0 < w`.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe {
                  $blend_partial_px!(row_px_ptr.add(x0), outer_px, cov0);
                }
              }
              if cov1 == 255 {
                fill_b = x1 + 1;
              }
              // SAFETY: `x0 <= fill_a < fill_b <= x1 + 1 <= w`.
              #[allow(unsafe_code, unused_unsafe)]
              unsafe {
                $fill_uniform_full!(row_px_ptr.add(fill_a), fill_b - fill_a, outer_px);
              }
              if cov1 != 0 && cov1 != 255 {
                // SAFETY: `x1 < w`.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe {
                  $blend_partial_px!(row_px_ptr.add(x1), outer_px, cov1);
                }
              }
              (if cov0 != 0 { x0 } else { fill_a }, if cov1 != 0 { x1 + 1 } else { fill_b })
            } else {
              let mut rx0 = usize::MAX;
              let mut rx1 = 0usize;
              // SAFETY: `x0 < x1 < w`.
              #[allow(unsafe_code, unused_unsafe)]
              unsafe {
                if cov0 != 0 {
                  rx0 = x0;
                  rx1 = x0 + 1;
                  if cov0 == 255 {
                    $over_full_px!(row_px_ptr.add(x0), outer_px);
                  } else {
                    $blend_partial_px!(row_px_ptr.add(x0), outer_px, cov0);
                  }
                }
                if cov_gap != 0 {
                  if rx0 == usize::MAX {
                    rx0 = x0 + 1;
                  }
                  rx1 = x1;
                  $fill_uniform_partial!(row_px_ptr.add(x0 + 1), x1 - (x0 + 1), outer_px, cov_gap);
                }
                if cov1 != 0 {
                  if rx0 == usize::MAX {
                    rx0 = x1;
                  }
                  rx1 = x1 + 1;
                  if cov1 == 255 {
                    $over_full_px!(row_px_ptr.add(x1), outer_px);
                  } else {
                    $blend_partial_px!(row_px_ptr.add(x1), outer_px, cov1);
                  }
                }
              }
              (rx0, rx1)
            }
          } else {
            // SAFETY: `y < slab_inline.len()` and `2 <= INLINE_CELLS`.
            #[allow(unsafe_code, unused_unsafe)]
            unsafe {
              Self::$uniform_sorted_fn(slab_inline.get_unchecked_mut(y).as_mut_ptr(), 2, row_px_ptr, w, outer_px, $OPAQUE_LUT)
            }
          }
        } else if len < scatter_min {
          // SAFETY: `y < slab_inline.len()` and `len < scatter_min <= INLINE_CELLS`.
          #[allow(unsafe_code, unused_unsafe)]
          unsafe {
            Self::$uniform_sorted_fn(slab_inline.get_unchecked_mut(y).as_mut_ptr(), len, row_px_ptr, w, outer_px, $OPAQUE_LUT)
          }
        } else if w <= SCATTER_MAX_W {
          if !scatter_ready {
            if scatter_cells.len() < w {
              scatter_cells.resize(w, (0, 0));
            }
            if scatter_mask.len() < words {
              scatter_mask.resize(words, 0);
            }
            scatter_ready = true;
          }
          let sctx = ScatterUniformLinearCtx {
            sc_ptr: scatter_cells.as_mut_ptr(),
            mk_ptr: scatter_mask.as_mut_ptr(),
            overflow_chunks,
            w,
            px: outer_px,
          };
          // SAFETY: `y < slab_inline.len()`, `y < slab_overflow.len()`, and `inline_len <= INLINE_CELLS`.
          #[allow(unsafe_code, unused_unsafe)]
          unsafe {
            let inline_len = len.min(INLINE_CELLS);
            let overflow_head = if len > INLINE_CELLS { *slab_overflow.get_unchecked(y) } else { OVERFLOW_NONE };
            Self::$uniform_scatter_fn(slab_inline.get_unchecked(y).as_ptr(), inline_len, overflow_head, row_px_ptr, &sctx, $OPAQUE_LUT)
          }
        } else {
          // SAFETY: `y < slab_inline.len()` and `y < slab_overflow.len()`.
          #[allow(unsafe_code, unused_unsafe)]
          let (inline_row, overflow_head) = unsafe { (slab_inline.get_unchecked(y), *slab_overflow.get_unchecked(y)) };
          collect_slab_row_to_vec(inline_row, overflow_head, overflow_chunks, len, sort_scratch);
          // SAFETY: `sort_scratch` is a valid mutable slice.
          #[allow(unsafe_code, unused_unsafe)]
          unsafe {
            Self::$uniform_sorted_fn(sort_scratch.as_mut_ptr(), sort_scratch.len(), row_px_ptr, w, outer_px, $OPAQUE_LUT)
          }
        }
      } else {
        let row_b0 = ctx.base_b0 + ctx.b_dc * yf;
        let row_gx0 = ctx.base_gx0 + ctx.bar_sc * yf;
        let row_gy0 = ctx.base_gy0 + ctx.bar_sd * yf;
        if len == 2 {
          // SAFETY: `y < slab_inline.len()` and `INLINE_CELLS >= 2`.
          #[allow(unsafe_code, unused_unsafe)]
          let (mut s0, mut s1) = unsafe {
            let ir = slab_inline.get_unchecked(y);
            (*ir.get_unchecked(0), *ir.get_unchecked(1))
          };
          if (s0.0 as i64) > (s1.0 as i64) {
            core::mem::swap(&mut s0, &mut s1);
          }
          let x0_i = s0.x_i32();
          let x1_i = s1.x_i32();
          if x0_i < x1_i && (x0_i as u32) < w_u32 && (x1_i as u32) < w_u32 {
            let x0 = x0_i as usize;
            let x1 = x1_i as usize;
            let cover0 = s0.cover_i32();
            let area0 = cover0.wrapping_mul(ONE * 2).wrapping_sub(s0.area());
            let cov0 = if area0 != 0 { Self::coverage_const::<true, true>(area0) } else { 0 };
            let cov_gap = if x0 + 1 < x1 && cover0 != 0 {
              if cover0.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
                255u8
              } else {
                Self::coverage_const::<true, true>(cover0.wrapping_mul(ONE * 2))
              }
            } else {
              0
            };
            let cover1 = cover0.wrapping_add(s1.cover_i32());
            let area1 = cover1.wrapping_mul(ONE * 2).wrapping_sub(s1.area());
            let cov1 = if area1 != 0 { Self::coverage_const::<true, true>(area1) } else { 0 };

            if cov_gap == 255 {
              let mut fill_a = x0 + 1;
              let mut fill_b = x1;
              // SAFETY: `x0 <= fill_a < fill_b <= x1 + 1 <= w` and `lut_ptr` has 1024 entries.
              #[allow(unsafe_code, unused_unsafe)]
              unsafe {
                if cov0 == 255 {
                  fill_a = x0;
                } else if cov0 != 0 {
                  let src0 = Self::sample_focal_px(x0, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
                  $blend_partial_px!(row_px_ptr.add(x0), src0, cov0);
                }
                if cov1 == 255 {
                  fill_b = x1 + 1;
                }
                $fill_focal_full!(row_px_ptr.add(fill_a), fill_b - fill_a, fill_a, row_b0, row_gx0, row_gy0, row_lo, row_hi, flat_lo, flat_hi);
                if cov1 != 0 && cov1 != 255 {
                  let src1 = Self::sample_focal_px(x1, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
                  $blend_partial_px!(row_px_ptr.add(x1), src1, cov1);
                }
              }
              (if cov0 != 0 { x0 } else { fill_a }, if cov1 != 0 { x1 + 1 } else { fill_b })
            } else {
              let mut rx0 = usize::MAX;
              let mut rx1 = 0usize;
              // SAFETY: `x0 < x1 < w` and `lut_ptr` has 1024 entries.
              #[allow(unsafe_code, unused_unsafe)]
              unsafe {
                if cov0 != 0 {
                  rx0 = x0;
                  rx1 = x0 + 1;
                  let src0 = Self::sample_focal_px(x0, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
                  if cov0 == 255 {
                    $over_full_px!(row_px_ptr.add(x0), src0);
                  } else {
                    $blend_partial_px!(row_px_ptr.add(x0), src0, cov0);
                  }
                }
                if cov_gap != 0 {
                  if rx0 == usize::MAX {
                    rx0 = x0 + 1;
                  }
                  rx1 = x1;
                  $fill_focal_partial!(row_px_ptr.add(x0 + 1), x1 - (x0 + 1), cov_gap, x0 + 1, row_b0, row_gx0, row_gy0, row_lo, row_hi);
                }
                if cov1 != 0 {
                  if rx0 == usize::MAX {
                    rx0 = x1;
                  }
                  rx1 = x1 + 1;
                  let src1 = Self::sample_focal_px(x1, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
                  if cov1 == 255 {
                    $over_full_px!(row_px_ptr.add(x1), src1);
                  } else {
                    $blend_partial_px!(row_px_ptr.add(x1), src1, cov1);
                  }
                }
              }
              (rx0, rx1)
            }
          } else {
            let fctx = FocalRowCtx { lut_ptr, ctx, row_b0, row_gx0, row_gy0, row_lo, row_hi, flat_lo, flat_hi, w };
            // SAFETY: `y < slab_inline.len()` and `2 <= INLINE_CELLS`.
            #[allow(unsafe_code, unused_unsafe)]
            unsafe {
              Self::$focal_sorted_fn(slab_inline.get_unchecked_mut(y).as_mut_ptr(), 2, row_px_ptr, &fctx, $OPAQUE_LUT)
            }
          }
        } else if len < scatter_min {
          let fctx = FocalRowCtx { lut_ptr, ctx, row_b0, row_gx0, row_gy0, row_lo, row_hi, flat_lo, flat_hi, w };
          // SAFETY: `y < slab_inline.len()` and `len < scatter_min <= INLINE_CELLS`.
          #[allow(unsafe_code, unused_unsafe)]
          unsafe {
            Self::$focal_sorted_fn(slab_inline.get_unchecked_mut(y).as_mut_ptr(), len, row_px_ptr, &fctx, $OPAQUE_LUT)
          }
        } else if w <= SCATTER_MAX_W {
          if !scatter_ready {
            if scatter_cells.len() < w {
              scatter_cells.resize(w, (0, 0));
            }
            if scatter_mask.len() < words {
              scatter_mask.resize(words, 0);
            }
            scatter_ready = true;
          }
          let sctx = ScatterFocalCtx {
            sc_ptr: scatter_cells.as_mut_ptr(),
            mk_ptr: scatter_mask.as_mut_ptr(),
            overflow_chunks,
            lut_ptr,
            ctx,
            row_b0,
            row_gx0,
            row_gy0,
            row_lo,
            row_hi,
            flat_lo,
            flat_hi,
            w,
          };
          // SAFETY: `y < slab_inline.len()`, `y < slab_overflow.len()`, and `inline_len <= INLINE_CELLS`.
          #[allow(unsafe_code, unused_unsafe)]
          unsafe {
            let inline_len = len.min(INLINE_CELLS);
            let overflow_head = if len > INLINE_CELLS { *slab_overflow.get_unchecked(y) } else { OVERFLOW_NONE };
            Self::$focal_scatter_fn(slab_inline.get_unchecked(y).as_ptr(), inline_len, overflow_head, row_px_ptr, &sctx, $OPAQUE_LUT)
          }
        } else {
          // SAFETY: `y < slab_inline.len()` and `y < slab_overflow.len()`.
          #[allow(unsafe_code, unused_unsafe)]
          let (inline_row, overflow_head) = unsafe { (slab_inline.get_unchecked(y), *slab_overflow.get_unchecked(y)) };
          collect_slab_row_to_vec(inline_row, overflow_head, overflow_chunks, len, sort_scratch);
          let fctx = FocalRowCtx { lut_ptr, ctx, row_b0, row_gx0, row_gy0, row_lo, row_hi, flat_lo, flat_hi, w };
          // SAFETY: `sort_scratch` is a valid mutable slice.
          #[allow(unsafe_code, unused_unsafe)]
          unsafe {
            Self::$focal_sorted_fn(sort_scratch.as_mut_ptr(), sort_scratch.len(), row_px_ptr, &fctx, $OPAQUE_LUT)
          }
        }
      };

      if row_x0 != usize::MAX {
        min_x = min_x.min(row_x0);
        max_x = max_x.max(row_x1);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        if $TRACK_ROWS {
          $on_row(y, row_x0, row_x1);
        }
      }
    }
    (min_x, max_x, min_y, max_y)
  }};
}

/// Generates the body of a compact, zero-spill sorted-row solid sweep
/// (`1..=8` inline cells, expression yielding `(row_x0, row_x1)` with zero `return`).
/// Fast-paths strictly in-bounds rows (99%+ of rows) with zero `max(0)/min(w)`
/// clamping and delegates rare clipped rows to a cold helper so L1i stays tiny.
macro_rules! sweep_row_solid_sorted_slab_body {
  (
    $row_ptr:expr,
    $row_len:expr,
    $row_px_ptr:expr,
    $w:expr,
    $full_px_sa:expr,
    $rb_ga:expr,
    $OPAQUE:ident,
    $fill_full:ident,
    $fill_partial:ident,
    $blend_edge_px:ident
  ) => {{
    let w = $w;
    let row_px_ptr: *mut u32 = $row_px_ptr;
    let sa = ($full_px_sa >> 32) as u32;
    let w_u32 = w.min(i32::MAX as usize) as u32;
    let row_len = $row_len;
    if row_len == 0 || w == 0 {
      (usize::MAX, 0)
    } else {
      // SAFETY: caller guarantees `$row_ptr..$row_ptr.add(row_len)` is a valid
      // already-sorted slice (`row_len >= 1`), and all pixel writes satisfy `< w`.
      #[allow(unsafe_code, unused_unsafe)]
      unsafe {
        let first_x = (*$row_ptr).x_i32();
        let last_x = (*$row_ptr.add(row_len - 1)).x_i32();
        if !((first_x as u32) < w_u32 && (last_x as u32) < w_u32) {
          Self::sweep_row_solid_sorted_clipped_slab::<$OPAQUE>($row_ptr, row_len, row_px_ptr, w, $full_px_sa, $rb_ga)
        } else {
          #[cfg(target_arch = "x86_64")]
          core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(row_px_ptr.add(first_x as usize).cast::<i8>());
          let mut pend_x0 = 0usize;
          let mut pend_x1 = 0usize;
          let mut row_x0 = usize::MAX;
          let mut row_x1 = 0usize;

          macro_rules! flush_full {
            () => {{
              if pend_x0 < pend_x1 {
                let dp = row_px_ptr.add(pend_x0);
                $fill_full!(dp, pend_x1 - pend_x0);
              }
            }};
          }

          let mut cp: *const SlabCell = $row_ptr;
          let cend = cp.add(row_len);
          let mut cover: i32 = 0;
          let mut prev_end: i32 = i32::MAX;
          let mut cur = *cp;
          let mut x = cur.x_i32();
          loop {
            let mut cell_cover = cur.cover_i32();
            let mut cell_area = cur.area();
            if cover != 0 && x > prev_end {
              let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
                255u8
              } else {
                Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
              };
              if cov != 0 {
                let gx0 = prev_end as usize;
                let gx1 = x as usize;
                if row_x0 == usize::MAX {
                  row_x0 = gx0;
                }
                row_x1 = gx1;
                if cov == 255 {
                  if pend_x1 == gx0 && pend_x0 < pend_x1 {
                    pend_x1 = gx1;
                  } else {
                    flush_full!();
                    pend_x0 = gx0;
                    pend_x1 = gx1;
                  }
                } else {
                  flush_full!();
                  pend_x0 = 0;
                  pend_x1 = 0;
                  let ca = if $OPAQUE {
                    u32::from(cov)
                  } else {
                    crate::simd::div255_round_u8(u32::from(cov), sa)
                  };
                  if ca != 0 {
                    $fill_partial!(row_px_ptr.add(gx0), gx1 - gx0, ca);
                  }
                }
              }
            }
            let mut has_next = false;
            let mut next_cell = ZERO_SLAB_CELL;
            let mut next_x = 0i32;
            cp = cp.add(1);
            while cp < cend {
              let c = *cp;
              let cx = c.x_i32();
              if cx != x {
                has_next = true;
                next_cell = c;
                next_x = cx;
                #[cfg(target_arch = "x86_64")]
                core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(row_px_ptr.add(cx as usize).cast::<i8>());
                break;
              }
              cell_cover = cell_cover.wrapping_add(c.cover_i32());
              cell_area = cell_area.wrapping_add(c.area());
              cp = cp.add(1);
            }
            cover = cover.wrapping_add(cell_cover);
            let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
            if area != 0 {
              let cov = Self::coverage_const::<true, true>(area);
              if cov != 0 {
                let px = x as usize;
                if row_x0 == usize::MAX {
                  row_x0 = px;
                }
                row_x1 = px + 1;
                if cov < 255 {
                  let ca = if $OPAQUE {
                    u32::from(cov)
                  } else {
                    crate::simd::div255_round_u8(u32::from(cov), sa)
                  };
                  if ca != 0 {
                    let dst_px = row_px_ptr.add(px);
                    $blend_edge_px!(dst_px, ca);
                  }
                } else if pend_x1 == px && pend_x0 < pend_x1 {
                  pend_x1 = px + 1;
                } else {
                  flush_full!();
                  pend_x0 = px;
                  pend_x1 = px + 1;
                }
              }
            }
            if !has_next {
              break;
            }
            prev_end = x + 1;
            cur = next_cell;
            x = next_x;
          }
          flush_full!();
          (row_x0, row_x1)
        }
      }
    }
  }};
}

/// Single-loop O(N) scatter of a row's inline slab + overflow chunk chain into
/// `(sc_ptr, mk_ptr)`. Keeping one unified loop and tracking `min_x/max_x` on
/// `xu` breaks the `shr -> cmp -> cmov` dependency chain and avoids spilling
/// `mk_ptr` on x86_64.
///
/// # Safety
/// Caller guarantees `inline_ptr..inline_ptr.add(inline_len)` is valid,
/// `sc_ptr` has `>= w_u32` zeroed slots, and `mk_ptr` has `>= (w_u32 + 63) >> 6`
/// zeroed words.
#[inline(always)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn scatter_slab_row(
  inline_ptr: *const SlabCell,
  inline_len: usize,
  overflow_head: u32,
  overflow_chunks: &[OverflowChunk],
  sc_ptr: *mut (i32, i32),
  mk_ptr: *mut u64,
  w_u32: u32,
) -> (usize, usize, i32, i32, bool) {
  let mut cover: i32 = 0;
  let mut prev_end: i32 = i32::MAX;
  let mut has_right_clip = false;
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut ptr = inline_ptr;
  let mut n = inline_len;
  let mut ci = overflow_head;
  // SAFETY: caller guarantees `inline_ptr..inline_ptr.add(inline_len)` is valid,
  // `sc_ptr` has `>= w_u32` zeroed slots, and `mk_ptr` has `>= (w_u32 + 63) >> 6` words.
  unsafe {
    loop {
      let mut sp = ptr;
      let send = sp.add(n);
      while sp < send {
        let cell = *sp;
        sp = sp.add(1);
        let x = cell.x_i32();
        let cc = cell.cover_i32();
        if (x as u32) < w_u32 {
          let xu = x as usize;
          let slot = sc_ptr.add(xu);
          (*slot).0 = (*slot).0.wrapping_add(cc);
          (*slot).1 = (*slot).1.wrapping_add(cell.area());
          *mk_ptr.add(xu >> 6) |= 1u64 << (xu & 63);
          min_x = min_x.min(xu);
          max_x = max_x.max(xu);
        } else if x < 0 {
          cover = cover.wrapping_add(cc);
          prev_end = 0;
        } else {
          has_right_clip = true;
        }
      }
      if ci == OVERFLOW_NONE {
        break;
      }
      let Some(chunk) = overflow_chunks.get(ci as usize) else {
        break;
      };
      let next_ci = chunk.next;
      #[cfg(target_arch = "x86_64")]
      if next_ci != OVERFLOW_NONE {
        if let Some(next_chunk) = overflow_chunks.get(next_ci as usize) {
          let np = (next_chunk as *const OverflowChunk).cast::<i8>();
          core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(np);
          core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(np.add(64));
        }
      }
      let slice = chunk.as_slice();
      ptr = slice.as_ptr();
      n = slice.len();
      ci = next_ci;
    }
  }
  if min_x <= max_x {
    (min_x >> 6, max_x >> 6, cover, prev_end, has_right_clip)
  } else {
    (usize::MAX, 0, cover, prev_end, has_right_clip)
  }
}

/// Generates the body of a compact, zero-spill O(N) bitmask scatter-collect
/// solid sweep helper walking `inline_row` + `overflow_chunks` directly (4 reg args).
macro_rules! sweep_row_solid_scatter_slab_body {
  (
    $inline_ptr:expr,
    $inline_len:expr,
    $overflow_head:expr,
    $row_px_ptr:expr,
    $ctx:expr,
    $OPAQUE:ident,
    $fill_full:ident,
    $fill_partial:ident,
    $blend_edge_px:ident
  ) => {{
    let row_px_ptr: *mut u32 = $row_px_ptr;
    let w = $ctx.w;
    let sa = $ctx.sa;
    let sc_ptr = $ctx.sc_ptr;
    let mk_ptr = $ctx.mk_ptr;
    let overflow_chunks = $ctx.overflow_chunks;
    let w_u32 = w.min(i32::MAX as usize) as u32;
    let mut pend_x0 = 0usize;
    let mut pend_x1 = 0usize;
    let mut row_x0 = usize::MAX;
    let mut row_x1 = 0usize;

    macro_rules! flush_full {
      () => {{
        if pend_x0 < pend_x1 {
          // SAFETY: `pend_x0 < pend_x1 <= w`.
          #[allow(unsafe_code, unused_unsafe)]
          let dp = unsafe { row_px_ptr.add(pend_x0) };
          $fill_full!(dp, pend_x1 - pend_x0);
        }
      }};
    }

    // SAFETY: caller guarantees `sc_ptr` has `>= w` zeroed slots, `mk_ptr` has
    // `>= (w + 63) >> 6` zeroed words, and `$inline_ptr` has `INLINE_CELLS` cells.
    // Every touched entry is cleared back to 0 before returning.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      let (min_word, max_word, mut cover, mut prev_end, has_right_clip) =
        scatter_slab_row($inline_ptr, $inline_len, $overflow_head, overflow_chunks, sc_ptr, mk_ptr, w_u32);

      if min_word <= max_word {
        let mut mk_cur = mk_ptr.add(min_word);
        let mk_end = mk_ptr.add(max_word + 1);
        let mut base_x = min_word << 6;
        while mk_cur < mk_end {
          let mut bits = *mk_cur;
          if bits != 0 {
            *mk_cur = 0;
            while bits != 0 {
              let tz = bits.trailing_zeros() as usize;
              bits &= bits - 1;
              let xu = base_x + tz;
              let x = xu as i32;
              let slot = sc_ptr.add(xu);
              let (cell_cover, cell_area) = *slot;
              *slot = (0, 0);
              if cover != 0 && x > prev_end {
                let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
                  255u8
                } else {
                  Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
                };
                if cov != 0 {
                  let gx0 = prev_end as usize;
                  if row_x0 == usize::MAX {
                    row_x0 = gx0;
                  }
                  row_x1 = xu;
                  if cov == 255 {
                    if pend_x1 == gx0 && pend_x0 < pend_x1 {
                      pend_x1 = xu;
                    } else {
                      flush_full!();
                      pend_x0 = gx0;
                      pend_x1 = xu;
                    }
                  } else {
                    flush_full!();
                    pend_x0 = 0;
                    pend_x1 = 0;
                    let ca = if $OPAQUE {
                      u32::from(cov)
                    } else {
                      crate::simd::div255_round_u8(u32::from(cov), sa)
                    };
                    if ca != 0 {
                      $fill_partial!(row_px_ptr.add(gx0), xu - gx0, ca);
                    }
                  }
                }
              }
              cover = cover.wrapping_add(cell_cover);
              let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
              if area != 0 {
                let cov = Self::coverage_const::<true, true>(area);
                if cov != 0 {
                  if row_x0 == usize::MAX {
                    row_x0 = xu;
                  }
                  row_x1 = xu + 1;
                  if cov == 255 {
                    if pend_x1 == xu && pend_x0 < pend_x1 {
                      pend_x1 = xu + 1;
                    } else {
                      flush_full!();
                      pend_x0 = xu;
                      pend_x1 = xu + 1;
                    }
                  } else {
                    let ca = if $OPAQUE {
                      u32::from(cov)
                    } else {
                      crate::simd::div255_round_u8(u32::from(cov), sa)
                    };
                    if ca != 0 {
                      let dst_px = row_px_ptr.add(xu);
                      $blend_edge_px!(dst_px, ca);
                    }
                  }
                }
              }
              prev_end = x + 1;
            }
          }
          mk_cur = mk_cur.add(1);
          base_x += 64;
        }
      }
      if has_right_clip && cover != 0 && (w as i32) > prev_end {
        let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
          255u8
        } else {
          Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
        };
        if cov != 0 {
          let gx0 = prev_end as usize;
          if row_x0 == usize::MAX {
            row_x0 = gx0;
          }
          row_x1 = w;
          if cov == 255 {
            if pend_x1 == gx0 && pend_x0 < pend_x1 {
              pend_x1 = w;
            } else {
              flush_full!();
              pend_x0 = gx0;
              pend_x1 = w;
            }
          } else {
            flush_full!();
            pend_x0 = 0;
            pend_x1 = 0;
            let ca = if $OPAQUE {
              u32::from(cov)
            } else {
              crate::simd::div255_round_u8(u32::from(cov), sa)
            };
            if ca != 0 {
              $fill_partial!(row_px_ptr.add(gx0), w - gx0, ca);
            }
          }
        }
      }
      flush_full!();
    }
    (row_x0, row_x1)
  }};
}

/// Generates the compact hoisted `y0..=y1` outer solid sweep loop inside an
/// architecture-specialized function (`avx512`, `avx2`, `neon`, `scalar`).
/// Keeps the 2-cell fast path inline (zero call overhead + hoisted SIMD stores),
/// and dispatches multi-cell rows (`3..=8` sorted, `>= 9` scatter) to compact
/// matching-`#[target_feature]` helpers with zero stack arguments and zero CPUID!
macro_rules! sweep_solid_nz_aa_slab_loop {
  (
    $self:expr,
    $pixels:expr,
    $w:expr,
    $y0:expr,
    $y1:expr,
    $full_px:expr,
    $sa:expr,
    $rb_src:expr,
    $ga_src:expr,
    $on_row:expr,
    $OPAQUE:ident,
    $TRACK_ROWS:ident,
    $fill_full:ident,
    $fill_partial:ident,
    $blend_edge_px:ident,
    $sorted_fn:ident,
    $scatter_fn:ident
  ) => {{
    let w = $w;
    let y0 = $y0;
    let full_px = $full_px;
    let sa = $sa;
    let rb_src = $rb_src;
    let ga_src = $ga_src;
    let px_len = $pixels.len();
    let px_base_ptr = $pixels.as_mut_ptr();
    let slab_lens = $self.slab_lens.as_slice();
    let slab_inline = $self.slab_inline.as_mut_slice();
    let slab_overflow = $self.slab_overflow.as_slice();
    let overflow_chunks = $self.overflow_chunks.as_slice();
    let scatter_cells = &mut $self.scatter_cells;
    let scatter_mask = &mut $self.scatter_mask;
    let sort_scratch = &mut $self.sort_scratch;
    let y1 = $y1
      .min(slab_lens.len().saturating_sub(1))
      .min(slab_inline.len().saturating_sub(1))
      .min(slab_overflow.len().saturating_sub(1))
      .min((px_len / w).saturating_sub(1));
    if y0 > y1 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let words = (w + 63) >> 6;
    let scatter_min = scatter_min_for_width(w);
    let mut scatter_ready = scatter_cells.len() >= w && scatter_mask.len() >= words;
    let full_px_sa = (full_px as u64) | ((sa as u64) << 32);
    let rb_ga = (rb_src as u64) | ((ga_src as u64) << 32);
    let w_u32 = w.min(i32::MAX as usize) as u32;
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;

    for y in y0..(y1 + 1) {
      // SAFETY: `y <= y1 < slab_lens.len(), slab_inline.len(), slab_overflow.len()`,
      // and `(y + 1) * w <= px_len`.
      #[allow(unsafe_code, unused_unsafe)]
      let len = unsafe { *slab_lens.get_unchecked(y) as usize };
      if len == 0 {
        continue;
      }
      // SAFETY: `y * w + w <= (y1 + 1) * w <= px_len`.
      #[allow(unsafe_code, unused_unsafe)]
      let row_px_ptr = unsafe { px_base_ptr.add(y * w) };

      macro_rules! sweep_two_inbounds_solid {
        ($s0:expr, $x0:expr, $s1:expr, $x1:expr) => {{
          let x0 = $x0 as usize;
          let x1 = $x1 as usize;
          #[cfg(target_arch = "x86_64")]
          // SAFETY: `x0 < x1 < w` and `row_px_ptr` points to a valid `w`-pixel row.
          #[allow(unsafe_code, unused_unsafe)]
          unsafe {
            core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(row_px_ptr.add(x0).cast::<i8>());
            core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(row_px_ptr.add(x1).cast::<i8>());
          }
          let cover0 = $s0.cover_i32();
          let area0 = cover0.wrapping_mul(ONE * 2).wrapping_sub($s0.area());
          let cov0 = if area0 != 0 { Self::coverage_const::<true, true>(area0) } else { 0 };
          let cov_gap = if x0 + 1 < x1 && cover0 != 0 {
            if cover0.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
              255u8
            } else {
              Self::coverage_const::<true, true>(cover0.wrapping_mul(ONE * 2))
            }
          } else {
            0
          };
          let cover1 = cover0.wrapping_add($s1.cover_i32());
          let area1 = cover1.wrapping_mul(ONE * 2).wrapping_sub($s1.area());
          let cov1 = if area1 != 0 { Self::coverage_const::<true, true>(area1) } else { 0 };

          macro_rules! blend_edge_px_2 {
            ($px:expr, $cov:expr) => {{
              let ca = if $OPAQUE {
                u32::from($cov)
              } else {
                crate::simd::div255_round_u8(u32::from($cov), sa)
              };
              if ca != 0 {
                // SAFETY: `x0 < x1 < w`.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe {
                  let dst_px = row_px_ptr.add($px);
                  $blend_edge_px!(dst_px, ca);
                }
              }
            }};
          }

          if cov_gap == 255 {
            let mut fill_a = x0 + 1;
            let mut fill_b = x1;
            if cov0 == 255 {
              fill_a = x0;
            } else if cov0 != 0 {
              blend_edge_px_2!(x0, cov0);
            }
            if cov1 == 255 {
              fill_b = x1 + 1;
            }
            // SAFETY: `x0 <= fill_a < fill_b <= x1 + 1 <= w` (`x0 < x1 < w_u32 <= w` checked by the
            // caller arm), `row_px_ptr..row_px_ptr.add(w)` is row `y` of `pixels` (`(y + 1) * w <= px_len`),
            // and this function's `#[target_feature]` set equals the fill kernel's.
            #[allow(unsafe_code, unused_unsafe)]
            unsafe {
              let dst_p = row_px_ptr.add(fill_a);
              $fill_full!(dst_p, fill_b - fill_a);
            }
            if cov1 != 0 && cov1 != 255 {
              blend_edge_px_2!(x1, cov1);
            }
            (if cov0 != 0 { x0 } else { fill_a }, if cov1 != 0 { x1 + 1 } else { fill_b })
          } else {
            let mut rx0 = usize::MAX;
            let mut rx1 = 0usize;
            if cov0 != 0 {
              rx0 = x0;
              rx1 = x0 + 1;
              if cov0 == 255 {
                // SAFETY: `x0 < w`.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe {
                  let dst_px = row_px_ptr.add(x0);
                  if $OPAQUE {
                    *dst_px = full_px;
                  } else {
                    *dst_px = crate::simd::blend_over_premult_swar(*dst_px, full_px & 0x00ff_00ff, full_px & 0xff00_ff00, 256 - sa);
                  }
                }
              } else {
                blend_edge_px_2!(x0, cov0);
              }
            }
            if cov_gap != 0 {
              if rx0 == usize::MAX {
                rx0 = x0 + 1;
              }
              rx1 = x1;
              let ca = if $OPAQUE {
                u32::from(cov_gap)
              } else {
                crate::simd::div255_round_u8(u32::from(cov_gap), sa)
              };
              if ca != 0 {
                // SAFETY: `x0 + 1 < x1 < w`, so `[x0 + 1, x1)` lies in row `y` of `pixels`, and this
                // function's `#[target_feature]` set equals the fill kernel's.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe {
                  let dst_p = row_px_ptr.add(x0 + 1);
                  $fill_partial!(dst_p, x1 - (x0 + 1), ca);
                }
              }
            }
            if cov1 != 0 {
              if rx0 == usize::MAX {
                rx0 = x1;
              }
              rx1 = x1 + 1;
              if cov1 == 255 {
                // SAFETY: `x1 < w`.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe {
                  let dst_px = row_px_ptr.add(x1);
                  if $OPAQUE {
                    *dst_px = full_px;
                  } else {
                    *dst_px = crate::simd::blend_over_premult_swar(*dst_px, full_px & 0x00ff_00ff, full_px & 0xff00_ff00, 256 - sa);
                  }
                }
              } else {
                blend_edge_px_2!(x1, cov1);
              }
            }
            (rx0, rx1)
          }
        }};
      }

      let (row_x0, row_x1): (usize, usize) = if len == 2 {
        // SAFETY: `y < slab_inline.len()` and `INLINE_CELLS >= 2`.
        #[allow(unsafe_code, unused_unsafe)]
        let (mut s0, mut s1) = unsafe {
          let ir = slab_inline.get_unchecked(y);
          (*ir.get_unchecked(0), *ir.get_unchecked(1))
        };
        if (s0.0 as i64) > (s1.0 as i64) {
          core::mem::swap(&mut s0, &mut s1);
        }
        let x0_i = s0.x_i32();
        let x1_i = s1.x_i32();
        if x0_i < x1_i && (x0_i as u32) < w_u32 && (x1_i as u32) < w_u32 {
          sweep_two_inbounds_solid!(s0, x0_i, s1, x1_i)
        } else {
          // SAFETY: `y < slab_inline.len()` and `2 <= INLINE_CELLS`.
          #[allow(unsafe_code, unused_unsafe)]
          unsafe {
            Self::$sorted_fn::<$OPAQUE>(slab_inline.get_unchecked_mut(y).as_mut_ptr(), 2, row_px_ptr, w, full_px_sa, rb_ga)
          }
        }
      } else if len < scatter_min {
        // Outlined sorted sweep keeps all 15 x86_64 GPRs dedicated to the cell
        // walk (zero stack spills of `row_x0`/`row_x1`/`pend_x0`/`pend_x1`).
        // SAFETY: `y < slab_inline.len()` and `len < scatter_min <= INLINE_CELLS`.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe {
          Self::$sorted_fn::<$OPAQUE>(slab_inline.get_unchecked_mut(y).as_mut_ptr(), len, row_px_ptr, w, full_px_sa, rb_ga)
        }
      } else if w <= SCATTER_MAX_W {
        if !scatter_ready {
          if scatter_cells.len() < w {
            scatter_cells.resize(w, (0, 0));
          }
          if scatter_mask.len() < words {
            scatter_mask.resize(words, 0);
          }
          scatter_ready = true;
        }
        let ctx = ScatterSolidCtx {
          sc_ptr: scatter_cells.as_mut_ptr(),
          mk_ptr: scatter_mask.as_mut_ptr(),
          overflow_chunks,
          w,
          full_px,
          sa,
          rb_src,
          ga_src,
        };
        // SAFETY: `y < slab_inline.len()`, `y < slab_overflow.len()`, and `inline_len <= INLINE_CELLS`.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe {
          let inline_len = len.min(INLINE_CELLS);
          let overflow_head = if len > INLINE_CELLS { *slab_overflow.get_unchecked(y) } else { OVERFLOW_NONE };
          Self::$scatter_fn::<$OPAQUE>(slab_inline.get_unchecked(y).as_ptr(), inline_len, overflow_head, row_px_ptr, &ctx)
        }
      } else {
        // SAFETY: `y < slab_inline.len()` and `y < slab_overflow.len()`.
        #[allow(unsafe_code, unused_unsafe)]
        let (inline_row, overflow_head) = unsafe { (slab_inline.get_unchecked(y), *slab_overflow.get_unchecked(y)) };
        collect_slab_row_to_vec(inline_row, overflow_head, overflow_chunks, len, sort_scratch);
        // SAFETY: `sort_scratch` is a valid mutable slice.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe {
          Self::$sorted_fn::<$OPAQUE>(sort_scratch.as_mut_ptr(), sort_scratch.len(), row_px_ptr, w, full_px_sa, rb_ga)
        }
      };

      if row_x0 != usize::MAX {
        min_x = min_x.min(row_x0);
        max_x = max_x.max(row_x1);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        if $TRACK_ROWS {
          $on_row(y, row_x0, row_x1);
        }
      }
    }
    (min_x, max_x, min_y, max_y)
  }};
}

impl CellRaster {
  pub fn new(w: usize, h: usize) -> Self {
    CellRaster {
      w,
      h,
      rows: (0..h).map(|_| Vec::new()).collect(),
      slab_inline: Vec::new(),
      slab_lens: Vec::new(),
      slab_overflow: Vec::new(),
      overflow_chunks: Vec::new(),
      sort_scratch: Vec::new(),
      use_small: false,
      row_spans: Vec::new(),
      scatter_cells: Vec::new(),
      scatter_mask: Vec::new(),
      cap_upper_bound: 0,
      min_y: usize::MAX,
      max_y: 0,
    }
  }

  /// Re-targets a pooled instance; keeps row-bucket allocations.
  pub fn reshape(&mut self, w: usize, h: usize) {
    if self.rows.len() < h {
      self.rows.resize_with(h, Vec::new);
    }
    self.w = w;
    self.h = h;
    self.min_y = usize::MAX;
    self.max_y = 0;
  }

  /// Ensures the flat slab arrays cover `h` scanlines without panicking on OOM.
  fn ensure_slab(&mut self, h: usize) -> bool {
    if self.slab_lens.len() < h {
      if self.slab_lens.try_reserve(h - self.slab_lens.len()).is_err() {
        return false;
      }
      self.slab_lens.resize(h, 0);
    }
    if self.slab_inline.len() < h {
      if self.slab_inline.try_reserve(h - self.slab_inline.len()).is_err() {
        return false;
      }
      self.slab_inline.resize(h, [ZERO_SLAB_CELL; INLINE_CELLS]);
    }
    if self.slab_overflow.len() < h {
      if self.slab_overflow.try_reserve(h - self.slab_overflow.len()).is_err() {
        return false;
      }
      self.slab_overflow.resize(h, OVERFLOW_NONE);
    }
    true
  }

  pub fn reset(&mut self) {
    if self.min_y <= self.max_y {
      let y1 = self.max_y.min(self.h.saturating_sub(1));
      if self.use_small {
        if let Some(lens) = self.slab_lens.get_mut(self.min_y..=y1) {
          lens.fill(0);
        }
        self.overflow_chunks.clear();
      } else {
        let mut touched_cap = 0usize;
        for row in self.rows.get_mut(self.min_y..=y1).unwrap_or_default() {
          if !row.is_empty() {
            touched_cap = touched_cap.saturating_add(row.capacity());
            row.clear();
          }
        }
        self.cap_upper_bound = self.cap_upper_bound.saturating_add(touched_cap);
      }
    } else if !self.overflow_chunks.is_empty() {
      self.overflow_chunks.clear();
    }
    if self.overflow_chunks.capacity().saturating_mul(core::mem::size_of::<OverflowChunk>()) > MAX_RETAINED_CELL_BYTES {
      self.overflow_chunks = Vec::new();
    }
    if self.sort_scratch.capacity().saturating_mul(core::mem::size_of::<SlabCell>()) > MAX_RETAINED_CELL_BYTES {
      self.sort_scratch = Vec::new();
    }
    if self.cap_upper_bound.saturating_mul(core::mem::size_of::<Cell>()) > MAX_RETAINED_CELL_BYTES {
      let exact_bytes = self
        .rows
        .iter()
        .map(Vec::capacity)
        .sum::<usize>()
        .saturating_mul(core::mem::size_of::<Cell>());
      if exact_bytes > MAX_RETAINED_CELL_BYTES {
        for row in &mut self.rows {
          *row = Vec::new();
        }
        self.row_spans = Vec::new();
        self.scatter_cells = Vec::new();
        self.scatter_mask = Vec::new();
        self.cap_upper_bound = 0;
      } else {
        self.cap_upper_bound = exact_bytes / core::mem::size_of::<Cell>();
      }
    }
    self.min_y = usize::MAX;
    self.max_y = 0;
  }

  /// Moves active flat-slab rows into `self.rows` for cold/test sweep APIs
  /// (`sweep_spans`, `sweep_span_rows`, `sweep_rows_dyn`).
  #[cold]
  #[inline(never)]
  fn flush_small_to_rows(&mut self) {
    if !self.use_small {
      return;
    }
    if self.min_y <= self.max_y {
      let y0 = self.min_y;
      let y1 = self
        .max_y
        .min(self.h.saturating_sub(1))
        .min(self.slab_lens.len().saturating_sub(1))
        .min(self.slab_inline.len().saturating_sub(1));
      for y in y0..=y1 {
        let len = self.slab_lens.get(y).copied().unwrap_or(0) as usize;
        if len == 0 {
          continue;
        }
        if let Some(row) = self.rows.get_mut(y) {
          let _ = row.try_reserve(len);
          let inline_take = len.min(INLINE_CELLS);
          if let Some(inline_row) = self.slab_inline.get(y) {
            for &sc in inline_row.get(..inline_take).unwrap_or_default() {
              row.push(sc.to_cell());
            }
          }
          if len > INLINE_CELLS {
            let mut ci = self.slab_overflow.get(y).copied().unwrap_or(OVERFLOW_NONE);
            while ci != OVERFLOW_NONE {
              let Some(chunk) = self.overflow_chunks.get(ci as usize) else {
                break;
              };
              for &sc in chunk.as_slice() {
                row.push(sc.to_cell());
              }
              ci = chunk.next;
            }
          }
        }
        if let Some(slot) = self.slab_lens.get_mut(y) {
          *slot = 0;
        }
      }
    }
    self.overflow_chunks.clear();
    self.use_small = false;
  }

  /// Appends `cell` to row `y`'s overflow chunk chain (`len >= INLINE_CELLS`),
  /// writing directly into `spare_capacity_mut()` with zero 128-byte zero-fill.
  #[inline(never)]
  fn push_slab_overflow_parts(
    slab_overflow: &mut [u32],
    overflow_chunks: &mut Vec<OverflowChunk>,
    y: usize,
    len: usize,
    cell: SlabCell,
  ) -> bool {
    let Some(head_slot) = slab_overflow.get_mut(y) else {
      return false;
    };
    if len > INLINE_CELLS {
      let ci = *head_slot;
      if let Some(chunk) = overflow_chunks.get_mut(ci as usize) {
        let clen = chunk.len as usize;
        if clen < OVERFLOW_CHUNK_CAP {
          // SAFETY: `clen < OVERFLOW_CHUNK_CAP == chunk.cells.len()`.
          #[allow(unsafe_code)]
          unsafe {
            chunk.cells.get_unchecked_mut(clen).write(cell);
          }
          chunk.len = (clen + 1) as u32;
          return true;
        }
      }
    }
    let prev = if len > INLINE_CELLS { *head_slot } else { OVERFLOW_NONE };
    let new_idx = overflow_chunks.len();
    if new_idx >= (OVERFLOW_NONE as usize) || overflow_chunks.try_reserve(1).is_err() {
      return false;
    }
    // SAFETY: `try_reserve(1)` succeeded so `new_idx < capacity`; we write
    // `next`, `len = 1`, and `cells[0] = cell`, and readers only read `cells[..len]`.
    #[allow(unsafe_code)]
    unsafe {
      let slot = overflow_chunks.as_mut_ptr().add(new_idx);
      core::ptr::addr_of_mut!((*slot).next).write(prev);
      core::ptr::addr_of_mut!((*slot).len).write(1);
      (*slot).cells.get_unchecked_mut(0).write(cell);
      overflow_chunks.set_len(new_idx + 1);
    }
    *head_slot = new_idx as u32;
    true
  }

  /// Pushes a `SlabCell` into row `y` without merging with the previous cell.
  #[inline(always)]
  fn push_slab_cell(&mut self, y: usize, cell: SlabCell) {
    if y >= self.slab_lens.len() || y >= self.slab_inline.len() {
      return;
    }
    // SAFETY: `y < self.slab_lens.len()` and `y < self.slab_inline.len()`.
    #[allow(unsafe_code)]
    unsafe {
      let len_slot = self.slab_lens.get_unchecked_mut(y);
      let len = *len_slot as usize;
      if len < INLINE_CELLS {
        *self.slab_inline.get_unchecked_mut(y).get_unchecked_mut(len) = cell;
        *len_slot = (len + 1) as u32;
        return;
      }
      if Self::push_slab_overflow_parts(&mut self.slab_overflow, &mut self.overflow_chunks, y, len, cell) {
        *len_slot = (len + 1) as u32;
      }
    }
  }

  /// Deposits a non-zero `SlabCell` into row `y`, merging into the most recent
  /// cell if it shares `x` and won't saturate `i16` cover.
  #[inline(always)]
  fn bump_slab_nonzero(&mut self, y: usize, ex: i32, cover: i32, area: i32) {
    if y >= self.slab_lens.len() || y >= self.slab_inline.len() {
      return;
    }
    // SAFETY: `y < self.slab_lens.len()` and `y < self.slab_inline.len()`.
    #[allow(unsafe_code)]
    unsafe {
      let len_slot = self.slab_lens.get_unchecked_mut(y);
      let len = *len_slot as usize;
      if len == 0 {
        *self.slab_inline.get_unchecked_mut(y).get_unchecked_mut(0) = SlabCell::new(ex as i16, cover as i16, area);
        *len_slot = 1;
        return;
      }
      if len <= INLINE_CELLS {
        let row = self.slab_inline.get_unchecked_mut(y);
        let last_slot = row.get_unchecked_mut(len - 1);
        let last = *last_slot;
        if last.x_i32() == ex && (last.cover().wrapping_add(16000) as u16) < 32000 {
          *last_slot = SlabCell::new(last.x(), last.cover().wrapping_add(cover as i16), last.area().wrapping_add(area));
          return;
        }
        let cell = SlabCell::new(ex as i16, cover as i16, area);
        if len < INLINE_CELLS {
          *row.get_unchecked_mut(len) = cell;
          *len_slot = (len + 1) as u32;
          return;
        }
        if Self::push_slab_overflow_parts(&mut self.slab_overflow, &mut self.overflow_chunks, y, len, cell) {
          *len_slot = (len + 1) as u32;
        }
        return;
      }
      self.bump_slab_overflow_slow(y, len, ex, cover, area);
    }
  }

  #[inline(never)]
  fn bump_slab_overflow_slow(&mut self, y: usize, len: usize, ex: i32, cover: i32, area: i32) {
    if let Some(&ci) = self.slab_overflow.get(y) {
      if let Some(chunk) = self.overflow_chunks.get_mut(ci as usize) {
        let clen = chunk.len as usize;
        if clen > 0 && clen <= OVERFLOW_CHUNK_CAP {
          // SAFETY: `clen - 1 < chunk.len <= OVERFLOW_CHUNK_CAP`, initialized.
          #[allow(unsafe_code)]
          unsafe {
            let last_slot = chunk.cells.get_unchecked_mut(clen - 1).assume_init_mut();
            let last = *last_slot;
            if last.x_i32() == ex && (last.cover().wrapping_add(16000) as u16) < 32000 {
              *last_slot = SlabCell::new(last.x(), last.cover().wrapping_add(cover as i16), last.area().wrapping_add(area));
              return;
            }
          }
        }
        if clen < OVERFLOW_CHUNK_CAP {
          // SAFETY: `clen < OVERFLOW_CHUNK_CAP` and `y < self.slab_lens.len()`.
          #[allow(unsafe_code)]
          unsafe {
            chunk.cells.get_unchecked_mut(clen).write(SlabCell::new(ex as i16, cover as i16, area));
            chunk.len = (clen + 1) as u32;
            *self.slab_lens.get_unchecked_mut(y) = (len + 1) as u32;
          }
          return;
        }
      }
    }
    let cell = SlabCell::new(ex as i16, cover as i16, area);
    if Self::push_slab_overflow_parts(&mut self.slab_overflow, &mut self.overflow_chunks, y, len, cell) {
      if let Some(len_slot) = self.slab_lens.get_mut(y) {
        *len_slot = (len + 1) as u32;
      }
    }
  }

  #[inline(always)]
  fn bump_slab(&mut self, y: usize, ex: i32, cover: i32, area: i32) {
    if cover == 0 && area == 0 {
      return;
    }
    self.bump_slab_nonzero(y, ex, cover, area);
  }

  /// Deposits one non-zero cell into row `y`.
  #[inline(always)]
  fn deposit_cell(&mut self, y: usize, ex: i32, cover: i32, area: i32) {
    if self.use_small {
      self.bump_slab_nonzero(y, ex, cover, area);
      return;
    }
    if let Some(row) = self.rows.get_mut(y) {
      Self::bump_row_nonzero(row, ex, cover, area);
    }
  }

  /// Outlined 2-column crossing directly into the flat 8-byte `SlabCell` slab (`|ex2 - ex1| == 1`).
  #[inline(never)]
  fn scanline_two_col_small(&mut self, y: usize, x1: i32, fy1: i32, x2: i32, fy2: i32, dir: i32) {
    let (lx, ly, rx, ry, dirw) = if x1 <= x2 { (x1, fy1, x2, fy2, dir) } else { (x2, fy2, x1, fy1, -dir) };
    let exl = lx >> PIX_B;
    let exr = rx >> PIX_B;
    let dx = rx - lx;
    if dx <= 0 || dx > ONE * 2 {
      return;
    }
    let dy_t = ry - ly;
    let first_dx = ((exl + 1) << PIX_B) - lx;
    let tq = if dx == 1 {
      dy_t
    } else {
      // SAFETY: `2 <= dx <= 512 <= RECIP_Q32_MAX`; `first_dx * |dy_t| <= 65536`,
      // so `RECIP_Q32_CEIL[dx]` yields bit-exact unsigned floor division.
      #[allow(unsafe_code)]
      let recip = unsafe { *RECIP_Q32_CEIL.get_unchecked(dx as usize) };
      let q = ((u64::from((first_dx as u32) * dy_t.unsigned_abs()) * u64::from(recip)) >> 32) as i32;
      if dy_t < 0 { -q } else { q }
    };
    let ycur = ly + tq;
    let fx_a = lx & (ONE - 1);
    let c0 = dirw * (ycur - ly);
    self.bump_slab(y, exl, c0, c0 * (fx_a + ONE));
    let cl = dirw * (ry - ycur);
    self.bump_slab(y, exr, cl, cl * (rx & (ONE - 1)));
  }

  /// Shared cold overflow-chunk continuation for `scanline_multi_full_small`
  /// and `scanline_multi_small`. Keeping it out-of-line lets the hot inline
  /// column loops stay 100% register-resident with zero stack spills.
  #[cold]
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn scanline_multi_overflow_small(
    &mut self,
    y: usize,
    mut ex: i32,
    exr: i32,
    mut y_fp: i64,
    y_step_fp: i64,
    mut ycur: i32,
    dir_mask: i32,
  ) -> i32 {
    // Hardening: the unchecked `slab_lens[y]` write below must not depend on callers
    // (both current callers already check `y < slab_lens.len()`). Cold path: free.
    if y >= self.slab_lens.len() {
      return ycur;
    }
    while ex < exr {
      let cur_len = self.slab_lens.get(y).copied().unwrap_or(0) as usize;
      let head_ci = if cur_len > INLINE_CELLS {
        self.slab_overflow.get(y).copied().unwrap_or(OVERFLOW_NONE)
      } else {
        OVERFLOW_NONE
      };
      let has_room = head_ci != OVERFLOW_NONE
        && self
          .overflow_chunks
          .get(head_ci as usize)
          .map_or(false, |c| (c.len as usize) < OVERFLOW_CHUNK_CAP);
      let ci = if has_room {
        head_ci as usize
      } else {
        let new_idx = self.overflow_chunks.len();
        if new_idx >= (OVERFLOW_NONE as usize) || self.overflow_chunks.try_reserve(1).is_err() {
          return ycur;
        }
        // SAFETY: `try_reserve(1)` succeeded; header initialized and `len = 0`.
        #[allow(unsafe_code)]
        unsafe {
          let slot = self.overflow_chunks.as_mut_ptr().add(new_idx);
          core::ptr::addr_of_mut!((*slot).next).write(head_ci);
          core::ptr::addr_of_mut!((*slot).len).write(0);
          self.overflow_chunks.set_len(new_idx + 1);
        }
        if let Some(slot) = self.slab_overflow.get_mut(y) {
          *slot = new_idx as u32;
        }
        new_idx
      };
      // SAFETY: `ci < self.overflow_chunks.len()`, `start_clen <= OVERFLOW_CHUNK_CAP`,
      // and `y < self.slab_lens.len()`.
      #[allow(unsafe_code)]
      unsafe {
        let chunk = self.overflow_chunks.get_unchecked_mut(ci);
        let start_clen = (chunk.len as usize).min(OVERFLOW_CHUNK_CAP);
        let base = chunk.cells.as_mut_ptr().cast::<SlabCell>();
        let mut wp = base.add(start_clen);
        let wend = base.add(OVERFLOW_CHUNK_CAP);
        while ex < exr && wp < wend {
          y_fp = y_fp.wrapping_add(y_step_fp);
          let ynext = (y_fp >> 32) as i32;
          let d = ynext - ycur;
          ycur = ynext;
          if d != 0 {
            let c = (d ^ dir_mask).wrapping_sub(dir_mask);
            wp.write(SlabCell::new(ex as i16, c as i16, c << PIX_B));
            wp = wp.add(1);
          }
          ex += 1;
        }
        let new_clen = wp.offset_from(base) as usize;
        let added = new_clen - start_clen;
        chunk.len = new_clen as u32;
        *self.slab_lens.get_unchecked_mut(y) = (cur_len + added) as u32;
      }
    }
    ycur
  }

  /// Outlined multi-column full-height (`fy1 = 0, fy2 = ONE`) interior chord
  /// with caller-precomputed `y_step_abs = trunc(2^48 / dx_u)` (zero `divsd`,
  /// zero FP conversions per row across shallow multi-row edges!).
  #[inline(never)]
  fn scanline_multi_full_small(&mut self, y: usize, x1: i32, x2: i32, dir: i32, y_step_abs: i64) {
    if y >= self.slab_lens.len() || y >= self.slab_inline.len() {
      return;
    }
    let (lx, ly, rx, ry, dirw, y_step_fp) = if x1 <= x2 {
      (x1, 0, x2, ONE, dir, y_step_abs)
    } else {
      (x2, ONE, x1, 0, -dir, -y_step_abs)
    };
    let exl = lx >> PIX_B;
    let exr = rx >> PIX_B;
    let first_dx = (((exl + 1) << PIX_B) - lx) as u32;
    let first_y_fp = (y_step_fp.wrapping_mul(first_dx as i64)) >> PIX_B;
    let mut y_fp = ((ly as i64) << 32).wrapping_add(0x8000_0000).wrapping_add(first_y_fp);
    let mut ycur = (y_fp >> 32) as i32;
    let fx_a = lx & (ONE - 1);
    let dir_mask = dirw >> 31;
    let d0 = ycur - ly;
    let c0 = (d0 ^ dir_mask).wrapping_sub(dir_mask);
    if c0 != 0 {
      self.bump_slab_nonzero(y, exl, c0, c0 * (fx_a + ONE));
    }
    let mut ex = exl + 1;
    let fx_b = rx & (ONE - 1);
    if ex < exr {
      // SAFETY: `y < self.slab_lens.len()` and `y < self.slab_inline.len()`.
      #[allow(unsafe_code)]
      unsafe {
        let len_slot = self.slab_lens.get_unchecked_mut(y);
        let mut len = *len_slot as usize;
        if len < INLINE_CELLS {
          let base = self.slab_inline.get_unchecked_mut(y).as_mut_ptr();
          let mut wp = base.add(len);
          let wend = base.add(INLINE_CELLS);
          while ex < exr && wp < wend {
            y_fp = y_fp.wrapping_add(y_step_fp);
            let ynext = (y_fp >> 32) as i32;
            let d = ynext - ycur;
            ycur = ynext;
            if d != 0 {
              let c = (d ^ dir_mask).wrapping_sub(dir_mask);
              wp.write(SlabCell::new(ex as i16, c as i16, c << PIX_B));
              wp = wp.add(1);
            }
            ex += 1;
          }
          len = wp.offset_from(base) as usize;
          if ex >= exr {
            let dl = ry - ycur;
            let cl = (dl ^ dir_mask).wrapping_sub(dir_mask);
            if cl != 0 {
              let final_cell = SlabCell::new(exr as i16, cl as i16, cl * fx_b);
              if len < INLINE_CELLS {
                wp.write(final_cell);
                *len_slot = (len + 1) as u32;
                return;
              }
              *len_slot = len as u32;
              self.push_slab_cell(y, final_cell);
              return;
            }
            *len_slot = len as u32;
            return;
          }
          *len_slot = len as u32;
        }
      }
      if ex < exr {
        ycur = self.scanline_multi_overflow_small(y, ex, exr, y_fp, y_step_fp, ycur, dir_mask);
      }
    }
    let dl = ry - ycur;
    let cl = (dl ^ dir_mask).wrapping_sub(dir_mask);
    if cl != 0 {
      self.push_slab_cell(y, SlabCell::new(exr as i16, cl as i16, cl * fx_b));
    }
  }

  /// Outlined multi-column shallow chord directly into the flat `SlabCell` slab
  /// with L1 reciprocal lookup (`<= 4 px`) and out-of-line overflow continuation
  /// so the hot inline loop stays 100% register-resident.
  #[inline(never)]
  fn scanline_multi_small(&mut self, y: usize, x1: i32, fy1: i32, x2: i32, fy2: i32, dir: i32) {
    if y >= self.slab_lens.len() || y >= self.slab_inline.len() {
      return;
    }
    let (lx, ly, rx, ry, dirw) = if x1 <= x2 { (x1, fy1, x2, fy2, dir) } else { (x2, fy2, x1, fy1, -dir) };
    let dx_u = (rx - lx) as u32;
    if dx_u == 0 {
      return;
    }
    let exl = lx >> PIX_B;
    let exr = rx >> PIX_B;
    let dy_t = ry - ly;
    let bx0 = (exl + 1) << PIX_B;
    let first_dx = (bx0 - lx) as u32;
    if dy_t.unsigned_abs() > ONE as u32 || first_dx > ONE as u32 {
      return;
    }
    let inv_dx = inv_q32_f64(dx_u);
    // 32-bit ARM: `|dy_t * first_dx| <= 2^16` fits `i32`, so the `i32 -> f64` conversion is the
    // same exact value without the soft-float `__aeabi_l2d`.
    #[cfg(target_arch = "arm")]
    let dy_first_f = f64::from(dy_t * first_dx as i32);
    #[cfg(not(target_arch = "arm"))]
    let dy_first_f = ((dy_t as i64) * (first_dx as i64)) as f64;
    // `dx_u >= 1`, `|dy_t| <= 256`, `first_dx <= 256`, so
    // `|dy_t * first_dx * 2^32 / dx_u| <= 2^48 << i64::MAX` and finite.
    #[cfg(target_arch = "arm")]
    let first_y_fp = arm_trunc_f64_i64(dy_first_f * inv_dx);
    // SAFETY: bound above.
    #[cfg(not(target_arch = "arm"))]
    #[allow(unsafe_code)]
    let first_y_fp = unsafe { (dy_first_f * inv_dx).to_int_unchecked::<i64>() };
    let mut y_fp = ((ly as i64) << 32).wrapping_add(0x8000_0000).wrapping_add(first_y_fp);
    let mut ycur = (y_fp >> 32) as i32;
    let fx_a = lx & (ONE - 1);
    let dir_mask = dirw >> 31;
    let d0 = ycur - ly;
    let c0 = (d0 ^ dir_mask).wrapping_sub(dir_mask);
    if c0 != 0 {
      self.bump_slab_nonzero(y, exl, c0, c0 * (fx_a + ONE));
    }
    let mut ex = exl + 1;
    let fx_b = rx & (ONE - 1);
    if ex < exr {
      #[cfg(target_arch = "arm")]
      let dy_one_f = f64::from(dy_t << PIX_B);
      #[cfg(not(target_arch = "arm"))]
      let dy_one_f = ((dy_t as i64) << PIX_B) as f64;
      // `|dy_t * 256 * 2^32 / dx_u| <= 2^48 << i64::MAX` and finite.
      #[cfg(target_arch = "arm")]
      let y_step_fp = arm_trunc_f64_i64(dy_one_f * inv_dx);
      // SAFETY: bound above.
      #[cfg(not(target_arch = "arm"))]
      #[allow(unsafe_code)]
      let y_step_fp = unsafe { (dy_one_f * inv_dx).to_int_unchecked::<i64>() };
      // Fast inline fill before spilling to overflow chunks.
      // SAFETY: `y < self.slab_lens.len()` and `y < self.slab_inline.len()`.
      #[allow(unsafe_code)]
      unsafe {
        let len_slot = self.slab_lens.get_unchecked_mut(y);
        let mut len = *len_slot as usize;
        if len < INLINE_CELLS {
          let base = self.slab_inline.get_unchecked_mut(y).as_mut_ptr();
          let mut wp = base.add(len);
          let wend = base.add(INLINE_CELLS);
          while ex < exr && wp < wend {
            y_fp = y_fp.wrapping_add(y_step_fp);
            let ynext = (y_fp >> 32) as i32;
            let d = ynext - ycur;
            ycur = ynext;
            if d != 0 {
              let c = (d ^ dir_mask).wrapping_sub(dir_mask);
              wp.write(SlabCell::new(ex as i16, c as i16, c << PIX_B));
              wp = wp.add(1);
            }
            ex += 1;
          }
          len = wp.offset_from(base) as usize;
          if ex >= exr {
            let dl = ry - ycur;
            let cl = (dl ^ dir_mask).wrapping_sub(dir_mask);
            if cl != 0 {
              let final_cell = SlabCell::new(exr as i16, cl as i16, cl * fx_b);
              if len < INLINE_CELLS {
                wp.write(final_cell);
                *len_slot = (len + 1) as u32;
                return;
              }
              *len_slot = len as u32;
              self.push_slab_cell(y, final_cell);
              return;
            }
            *len_slot = len as u32;
            return;
          }
          *len_slot = len as u32;
        }
      }
      if ex < exr {
        ycur = self.scanline_multi_overflow_small(y, ex, exr, y_fp, y_step_fp, ycur, dir_mask);
      }
    }
    let dl = ry - ycur;
    let cl = (dl ^ dir_mask).wrapping_sub(dir_mask);
    if cl != 0 {
      self.push_slab_cell(y, SlabCell::new(exr as i16, cl as i16, cl * fx_b));
    }
  }

  /// Deposits a single-row segment into row `y` (specialized for flat-slab mode).
  #[inline(always)]
  fn deposit_scanline_row_small(&mut self, y: usize, x1: i32, fy1: i32, x2: i32, fy2: i32, dir: i32) {
    let dy = fy2 - fy1;
    if dy == 0 {
      return;
    }
    if (x2 - x1).unsigned_abs() <= ONE as u32 {
      let xm = (x1 + x2) >> 1;
      let ex = xm >> PIX_B;
      let fx2 = (xm & (ONE - 1)) << 1;
      let cover = dir * dy;
      self.bump_slab_nonzero(y, ex, cover, cover * fx2);
      return;
    }
    let ex1 = x1 >> PIX_B;
    let ex2 = x2 >> PIX_B;
    if (ex2 - ex1).unsigned_abs() == 1 {
      self.scanline_two_col_small(y, x1, fy1, x2, fy2, dir);
    } else {
      self.scanline_multi_small(y, x1, fy1, x2, fy2, dir);
    }
  }

  /// Deposits a single-row segment into row `y`.
  #[inline(always)]
  fn deposit_scanline_row(&mut self, y: usize, x1: i32, fy1: i32, x2: i32, fy2: i32, dir: i32) {
    if self.use_small {
      self.deposit_scanline_row_small(y, x1, fy1, x2, fy2, dir);
      return;
    }
    let dy = fy2 - fy1;
    if dy == 0 {
      return;
    }
    if (x2 - x1).unsigned_abs() <= ONE as u32 {
      let xm = (x1 + x2) >> 1;
      let ex = xm >> PIX_B;
      let fx2 = (xm & (ONE - 1)) << 1;
      let cover = dir * dy;
      if let Some(row) = self.rows.get_mut(y) {
        Self::bump_row_nonzero(row, ex, cover, cover * fx2);
      }
      return;
    }
    let ex1 = x1 >> PIX_B;
    let ex2 = x2 >> PIX_B;
    if let Some(row) = self.rows.get_mut(y) {
      if (ex2 - ex1).unsigned_abs() == 1 {
        Self::scanline_two_col(row, x1, fy1, x2, fy2, dir);
      } else {
        Self::scanline_multi(row, x1, fy1, x2, fy2, dir);
      }
    }
  }

  #[inline(always)]
  fn bump_row_nonzero(row: &mut Vec<Cell>, ex: i32, cover: i32, area: i32) {
    if let Some(last) = row.last_mut() {
      if last.x == ex {
        last.cover = last.cover.wrapping_add(cover);
        last.area = last.area.wrapping_add(area);
        return;
      }
    }
    row.push(Cell { x: ex, cover, area });
  }

  /// Deposits into an already-resolved row. The row is fetched ONCE per
  /// `scanline` call (`ey` is constant across it) — the per-column
  /// `rows.get_mut(ey)` re-resolution was measured at ~1% of 720px
  /// frames (host, IceMan/DeathNote class).
  #[inline]
  fn bump_row(row: &mut Vec<Cell>, ex: i32, cover: i32, area: i32) {
    if cover == 0 && area == 0 {
      return;
    }
    Self::bump_row_nonzero(row, ex, cover, area);
  }

  /// Fast 2-column crossing (`|ex2 - ex1| == 1`): outlined so `draw_line_multi`
  /// stays compact in I-cache with zero stack spills, and uses a single
  /// branchless `sdiv` (exact cover conservation + seam-exact).
  #[inline(never)]
  fn scanline_two_col(row: &mut Vec<Cell>, x1: i32, fy1: i32, x2: i32, fy2: i32, dir: i32) {
    let (lx, ly, rx, ry, dirw) = if x1 <= x2 { (x1, fy1, x2, fy2, dir) } else { (x2, fy2, x1, fy1, -dir) };
    let exl = lx >> PIX_B;
    let exr = rx >> PIX_B;
    let dx = rx - lx;
    if dx <= 0 || dx > ONE * 2 {
      return;
    }
    let dy_t = ry - ly;
    let first_dx = ((exl + 1) << PIX_B) - lx;
    // `1 <= first_dx <= dx <= 512` and `|dy_t| <= 256`, so `first_dx * dy_t`
    // never overflows `i32` and `dx` is strictly positive (`sdiv` is branchless).
    let tq = (first_dx * dy_t) / dx;
    let ycur = ly + tq;
    let fx_a = lx & (ONE - 1);
    let c0 = dirw * (ycur - ly);
    Self::bump_row(row, exl, c0, c0 * (fx_a + ONE));
    let cl = dirw * (ry - ycur);
    Self::bump_row(row, exr, cl, cl * (rx & (ONE - 1)));
  }

  /// Deposits one row-segment into an already-resolved `row` bucket.
  /// Chords with horizontal span `<= 1 px` deposit a single midpoint cell
  /// (exact cover conservation + exact reversal symmetry, zero division, and
  /// keeps convex shapes at 2 cells/row for `sweep_row_solid_two_cells`).
  #[inline(always)]
  fn scanline_row(row: &mut Vec<Cell>, x1: i32, fy1: i32, x2: i32, fy2: i32, dir: i32) {
    let dy = fy2 - fy1;
    if dy == 0 {
      return;
    }
    if (x2 - x1).unsigned_abs() <= ONE as u32 {
      let xm = (x1 + x2) >> 1;
      let ex = xm >> PIX_B;
      let fx2 = (xm & (ONE - 1)) << 1;
      let cover = dir * dy;
      Self::bump_row_nonzero(row, ex, cover, cover * fx2);
      return;
    }
    let ex1 = x1 >> PIX_B;
    let ex2 = x2 >> PIX_B;
    if (ex2 - ex1).unsigned_abs() == 1 {
      Self::scanline_two_col(row, x1, fy1, x2, fy2, dir);
      return;
    }
    Self::scanline_multi(row, x1, fy1, x2, fy2, dir);
  }

  /// Specialized full-height (`fy1 == 0`, `fy2 == ONE`) row-segment deposit
  /// used for interior rows of multi-row edges.
  #[inline(always)]
  fn scanline_row_full(row: &mut Vec<Cell>, x1: i32, x2: i32, dir: i32, full_cover: i32) {
    if (x2 - x1).unsigned_abs() <= ONE as u32 {
      let xm = (x1 + x2) >> 1;
      let ex = xm >> PIX_B;
      let fx2 = (xm & (ONE - 1)) << 1;
      row.push(Cell {
        x: ex,
        cover: full_cover,
        area: full_cover * fx2,
      });
      return;
    }
    let ex1 = x1 >> PIX_B;
    let ex2 = x2 >> PIX_B;
    if (ex2 - ex1).unsigned_abs() == 1 {
      Self::scanline_two_col(row, x1, 0, x2, ONE, dir);
      return;
    }
    Self::scanline_multi(row, x1, 0, x2, ONE, dir);
  }

  #[inline(never)]
  fn scanline_multi(row: &mut Vec<Cell>, x1: i32, fy1: i32, x2: i32, fy2: i32, dir: i32) {
    // Normalize left→right; the swapped parameterization traverses y
    // backwards, so the deposit sign flips with it.
    let (lx, ly, rx, ry, dirw) = if x1 <= x2 { (x1, fy1, x2, fy2, dir) } else { (x2, fy2, x1, fy1, -dir) };
    let exl = lx >> PIX_B;
    let exr = rx >> PIX_B;
    let dx_u = (rx - lx) as u32; // > 0 (distinct columns)
    if dx_u == 0 {
      return;
    }
    let dy_t = ry - ly; // -ONE..=ONE
    let bx0 = (exl + 1) << PIX_B;
    let first_dx = (bx0 - lx) as u32; // 1..=ONE
    // Single f64 division computes exact 32.32 fixed-point vertical slope
    // (`|dy_t| <= 256`, `dx_u >= 257`, so `|y_step_fp| < 2^40`, never overflows).
    // Telescoping `c = dirw * (ynext - ycur)` preserves exact total cover and
    // reversal stability (seam-exactness).
    let y_slope = (dy_t as f64) / (dx_u as f64);
    let mut y_fp = ((ly as i64) << 32).wrapping_add(0x8000_0000).wrapping_add((first_dx as f64 * y_slope * 4294967296.0) as i64);
    let mut ycur = (y_fp >> 32) as i32;
    // First column: enters at lx, exits at the boundary (fx_b = ONE).
    let fx_a = lx & (ONE - 1);
    let c0 = dirw * (ycur - ly);
    Self::bump_row(row, exl, c0, c0 * (fx_a + ONE));
    let mut ex = exl + 1;
    let fx_b = rx & (ONE - 1);
    if ex < exr {
      let y_step_fp = (y_slope * (ONE as f64) * 4294967296.0) as i64;
      let strictly_after = row.last().map_or(true, |last| last.x <= exl);
      if strictly_after {
        let max_new = ((exr - exl) as usize).saturating_add(1);
        row.reserve(max_new);
        let base_len = row.len();
        let base_ptr = row.as_mut_ptr();
        // SAFETY: `row.reserve(max_new)` guarantees `base_len + max_new <= cap`,
        // and each column `ex ∈ exl+1..exr` writes at most 1 cell plus at most
        // 1 final cell `exr` (<= `exr - exl`).
        #[allow(unsafe_code)]
        unsafe {
          let mut wp = base_ptr.add(base_len);
          while ex < exr {
            y_fp = y_fp.wrapping_add(y_step_fp);
            let ynext = (y_fp >> 32) as i32;
            let d = ynext - ycur;
            ycur = ynext;
            if d != 0 {
              let c = dirw * d;
              wp.write(Cell { x: ex, cover: c, area: c << PIX_B });
              wp = wp.add(1);
            }
            ex += 1;
          }
          let dl = ry - ycur;
          let cl = dirw * dl;
          if cl != 0 {
            wp.write(Cell { x: exr, cover: cl, area: cl * fx_b });
            wp = wp.add(1);
          }
          row.set_len(wp.offset_from(base_ptr) as usize);
        }
        return;
      }
      while ex < exr {
        y_fp = y_fp.wrapping_add(y_step_fp);
        let ynext = (y_fp >> 32) as i32;
        let d = ynext - ycur;
        ycur = ynext;
        if d != 0 {
          let c = dirw * d;
          Self::bump_row_nonzero(row, ex, c, c << PIX_B);
        }
        ex += 1;
      }
    }
    // Last column: enters at fx 0, exits at rx.
    let dl = ry - ycur;
    let cl = dirw * dl;
    Self::bump_row(row, exr, cl, cl * fx_b);
  }

  /// Accumulates one edge segment into the flat slab given pre-snapped 24.8
  /// fixed-point endpoints already clamped into `[0, w*ONE] × [0, h*ONE]`,
  /// without per-edge `min_y`/`max_y` updates (caller updates once per contour).
  #[inline(always)]
  fn draw_line_fixed_small_no_minmax(&mut self, mut x0: i32, mut y0: i32, mut x1: i32, mut y1: i32) {
    if y0 == y1 {
      return;
    }
    let dir = if y0 < y1 {
      1i32
    } else {
      core::mem::swap(&mut x0, &mut x1);
      core::mem::swap(&mut y0, &mut y1);
      -1i32
    };
    let ey0 = y0 >> PIX_B;
    let ey1 = y1 >> PIX_B;
    if ey0 == ey1 {
      let base = ey0 << PIX_B;
      self.deposit_scanline_row_small(ey0 as usize, x0, y0 - base, x1, y1 - base, dir);
      return;
    }
    self.draw_line_multi_small(x0, y0, x1, y1, ey0, ey1, dir);
  }

  /// Accumulates one edge segment into the flat slab given pre-snapped 24.8
  /// fixed-point endpoints already clamped into `[0, w*ONE] × [0, h*ONE]`.
  #[inline(always)]
  fn draw_line_fixed_small(&mut self, mut x0: i32, mut y0: i32, mut x1: i32, mut y1: i32, min_y: &mut usize, max_y: &mut usize) {
    if y0 == y1 {
      return;
    }
    let dir = if y0 < y1 {
      1i32
    } else {
      core::mem::swap(&mut x0, &mut x1);
      core::mem::swap(&mut y0, &mut y1);
      -1i32
    };
    let ey0 = y0 >> PIX_B;
    let ey1 = y1 >> PIX_B;
    let ey0_u = ey0 as usize;
    let hi = ((y1 - 1) >> PIX_B) as usize;
    *min_y = (*min_y).min(ey0_u);
    *max_y = (*max_y).max(hi);

    if ey0 == ey1 {
      let base = ey0 << PIX_B;
      self.deposit_scanline_row_small(ey0_u, x0, y0 - base, x1, y1 - base, dir);
      return;
    }
    self.draw_line_multi_small(x0, y0, x1, y1, ey0, ey1, dir);
  }

  /// Accumulates one edge segment into fallback `rows` given pre-snapped 24.8
  /// fixed-point endpoints already clamped into `[0, w*ONE] × [0, h*ONE]`.
  #[inline(always)]
  fn draw_line_fixed(&mut self, mut x0: i32, mut y0: i32, mut x1: i32, mut y1: i32, min_y: &mut usize, max_y: &mut usize) {
    if y0 == y1 {
      return;
    }
    let dir = if y0 < y1 {
      1i32
    } else {
      core::mem::swap(&mut x0, &mut x1);
      core::mem::swap(&mut y0, &mut y1);
      -1i32
    };
    let ey0 = y0 >> PIX_B;
    let ey1 = y1 >> PIX_B;
    let ey0_u = ey0 as usize;
    let hi = ((y1 - 1) >> PIX_B) as usize;
    *min_y = (*min_y).min(ey0_u);
    *max_y = (*max_y).max(hi);

    if ey0 == ey1 {
      let base = ey0 << PIX_B;
      self.deposit_scanline_row(ey0_u, x0, y0 - base, x1, y1 - base, dir);
      return;
    }
    self.draw_line_multi(x0, y0, x1, y1, ey0, ey1, dir);
  }

  /// Outlined shallow (`|dx/dy| > 1`) interior-row DDA for `draw_line_multi_small`.
  /// Keeping this separate shrinks `draw_line_multi_small`'s stack frame and
  /// I-cache footprint so steep and 2-row edges stay register-resident.
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn draw_line_shallow_mid_small(&mut self, mut x_fp: i64, step_fp: i64, mut xa: i32, mid_lo: usize, mid_hi: usize, dir: i32) -> i32 {
    let full_cover = dir * ONE;
    let full_cover2 = full_cover << 1;
    let full_cover_i16 = full_cover as i16;
    x_fp = x_fp.wrapping_add(step_fp);
    let mut xb_at = (x_fp >> 32) as i32;
    let step_abs_i = (step_fp.unsigned_abs() >> 32) as u32;
    let fast_two_col = step_abs_i >= 2 && step_abs_i <= (ONE as u32) * 2;
    #[allow(unsafe_code)]
    let (recip_lo, recip_hi) = if fast_two_col {
      // SAFETY: `fast_two_col` holds, so `2 <= step_abs_i <= 512` and both `step_abs_i`
      // and `step_abs_i + 1 <= 513 == RECIP_Q32_MAX < RECIP_Q32_CEIL.len()` are in bounds.
      unsafe {
        (
          u64::from(*RECIP_Q32_CEIL.get_unchecked(step_abs_i as usize)),
          u64::from(*RECIP_Q32_CEIL.get_unchecked((step_abs_i + 1) as usize)),
        )
      }
    } else {
      (0, 0)
    };
    let pre_multi = !fast_two_col && step_abs_i > (ONE as u32) * 2 && mid_lo + 2 < mid_hi;
    #[allow(unsafe_code)]
    let (y_step_lo, y_step_hi) = if pre_multi {
      // SAFETY: `pre_multi` implies `step_abs_i >= 513` (and `step_abs_i <= 2^31`, so `+ 1`
      // cannot wrap), hence both quotients are finite and in `(0, 2^39]`, far inside `i64`.
      unsafe {
        (
          (281_474_976_710_656.0f64 / (step_abs_i as f64)).to_int_unchecked::<i64>(),
          (281_474_976_710_656.0f64 / ((step_abs_i + 1) as f64)).to_int_unchecked::<i64>(),
        )
      }
    } else {
      (0, 0)
    };
    let max_h = self.slab_lens.len().min(self.slab_inline.len());
    let mid_hi = mid_hi.min(max_h);
    for y in mid_lo..mid_hi {
      let dx_u = (xb_at - xa).unsigned_abs();
      if dx_u <= ONE as u32 {
        let xm = (xa + xb_at) >> 1;
        self.push_slab_cell(y, SlabCell::new((xm >> PIX_B) as i16, full_cover_i16, full_cover2 * (xm & (ONE - 1))));
      } else {
        let ex1 = xa >> PIX_B;
        let ex2 = xb_at >> PIX_B;
        if (ex2 - ex1).unsigned_abs() == 1 {
          if fast_two_col {
            let (lx, rx, exl, exr) = if xa <= xb_at { (xa, xb_at, ex1, ex2) } else { (xb_at, xa, ex2, ex1) };
            let first_dx = (((exl + 1) << PIX_B) - lx) as u32;
            let tq = if dx_u == step_abs_i {
              ((u64::from(first_dx) * recip_lo) >> 24) as i32
            } else if dx_u == step_abs_i + 1 {
              ((u64::from(first_dx) * recip_hi) >> 24) as i32
            } else {
              ((first_dx << PIX_B) / dx_u) as i32
            };
            let c0 = dir * tq;
            let cl = dir * (ONE - tq);
            // SAFETY: `y < mid_hi <= max_h <= slab_lens.len()` and `<= slab_inline.len()`.
            #[allow(unsafe_code)]
            unsafe {
              let len_slot = self.slab_lens.get_unchecked_mut(y);
              let mut len = *len_slot as usize;
              if len + 2 <= INLINE_CELLS {
                let row = self.slab_inline.get_unchecked_mut(y);
                if c0 != 0 {
                  *row.get_unchecked_mut(len) = SlabCell::new(exl as i16, c0 as i16, c0 * ((lx & (ONE - 1)) + ONE));
                  len += 1;
                }
                if cl != 0 {
                  *row.get_unchecked_mut(len) = SlabCell::new(exr as i16, cl as i16, cl * (rx & (ONE - 1)));
                  len += 1;
                }
                *len_slot = len as u32;
              } else {
                if c0 != 0 {
                  self.push_slab_cell(y, SlabCell::new(exl as i16, c0 as i16, c0 * ((lx & (ONE - 1)) + ONE)));
                }
                if cl != 0 {
                  self.push_slab_cell(y, SlabCell::new(exr as i16, cl as i16, cl * (rx & (ONE - 1))));
                }
              }
            }
          } else {
            self.scanline_two_col_small(y, xa, 0, xb_at, ONE, dir);
          }
        } else if pre_multi {
          let ys = if dx_u == step_abs_i { y_step_lo } else { y_step_hi };
          self.scanline_multi_full_small(y, xa, xb_at, dir, ys);
        } else {
          self.scanline_multi_small(y, xa, 0, xb_at, ONE, dir);
        }
      }
      xa = xb_at;
      x_fp = x_fp.wrapping_add(step_fp);
      xb_at = (x_fp >> 32) as i32;
    }
    xa
  }

  /// Multi-row edge DDA specialized for the flat contiguous 8-byte `SlabCell`
  /// slab: L1 reciprocal lookup for short edges (`<= 4 px`), compact steep loop,
  /// and outlined shallow interior loop so registers stay spill-free.
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn draw_line_multi_small(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, ey0: i32, ey1: i32, dir: i32) {
    let ey0_u = ey0 as usize;
    let ey1_u = ey1 as usize;
    let max_h = self.h.min(self.slab_lens.len()).min(self.slab_inline.len());
    // Vertical-edge fast path: skips division and per-row column checks.
    if x0 == x1 {
      let ex = x0 >> PIX_B;
      let fx2 = (x0 & (ONE - 1)) * 2;
      let by0 = (ey0 + 1) << PIX_B;
      let cover0 = dir * (by0 - y0);
      if cover0 != 0 {
        self.bump_slab_nonzero(ey0_u, ex, cover0, cover0 * fx2);
      }
      let mid_lo = ey0_u + 1;
      let mid_hi = ey1_u.min(max_h);
      if mid_lo < mid_hi {
        let full_cover = dir * ONE;
        let sc = SlabCell::new(ex as i16, full_cover as i16, full_cover * fx2);
        let len_ptr = self.slab_lens.as_mut_ptr();
        let inline_ptr = self.slab_inline.as_mut_ptr();
        let slab_overflow = &mut self.slab_overflow;
        let overflow_chunks = &mut self.overflow_chunks;
        // SAFETY: `mid_hi <= max_h <= slab_lens.len()` and `<= slab_inline.len()`.
        #[allow(unsafe_code)]
        unsafe {
          for y in mid_lo..mid_hi {
            let len_slot = len_ptr.add(y);
            let len = *len_slot as usize;
            if len < INLINE_CELLS {
              *(*inline_ptr.add(y)).get_unchecked_mut(len) = sc;
              *len_slot = (len + 1) as u32;
            } else if Self::push_slab_overflow_parts(slab_overflow, overflow_chunks, y, len, sc) {
              *len_slot = (len + 1) as u32;
            }
          }
        }
      }
      let base_last = ey1 << PIX_B;
      if base_last < y1 {
        let cover = dir * (y1 - base_last);
        if cover != 0 {
          self.bump_slab_nonzero(ey1_u, ex, cover, cover * fx2);
        }
      }
      return;
    }

    let dx_total = x1 - x0;
    let dy_total = y1 - y0;
    let adx = dx_total.unsigned_abs();
    let by0 = (ey0 + 1) << PIX_B;
    let first_dy = (by0 - y0) as u32;

    if adx <= (1 << 22) && dy_total > 0 && first_dy <= ONE as u32 {
      let base0 = ey0 << PIX_B;
      if ey0 + 1 == ey1 && by0 >= y1 {
        self.deposit_scanline_row_small(ey0_u, x0, y0 - base0, x1, ONE, dir);
        return;
      }
      // L1 table lookup for short edges (`<= 4 px`) eliminates the ~18-cycle `divsd` stall;
      // bit-exact with `4294967296.0 / (dy_total as f64)`.
      let inv_dy = inv_q32_f64(dy_total as u32);
      // 32-bit ARM: `|dx_total * first_dy| <= 2^30` fits `i32` (exact `i32 -> f64`, no `__aeabi_l2d`).
      #[cfg(target_arch = "arm")]
      let dx_first_f = f64::from(dx_total * first_dy as i32);
      #[cfg(not(target_arch = "arm"))]
      let dx_first_f = ((dx_total as i64) * (first_dy as i64)) as f64;
      // `|dx_total| <= 2^22`, `dy_total >= 1`, `first_dy <= 2^8`, so
      // `|dx_total * first_dy * 2^32 / dy_total| <= 2^62 < i64::MAX` and finite.
      #[cfg(target_arch = "arm")]
      let first_dx_fp = arm_trunc_f64_i64(dx_first_f * inv_dy);
      // SAFETY: bound above.
      #[cfg(not(target_arch = "arm"))]
      #[allow(unsafe_code)]
      let first_dx_fp = unsafe { (dx_first_f * inv_dy).to_int_unchecked::<i64>() };
      let x_fp = ((x0 as i64) << 32).wrapping_add(0x8000_0000).wrapping_add(first_dx_fp);
      let xb_at = (x_fp >> 32) as i32;

      // First partial row (ey0), shared by 2-row and multi-row edges.
      self.deposit_scanline_row_small(ey0_u, x0, y0 - base0, xb_at, ONE, dir);
      let mut xa = xb_at;
      let mid_lo = ey0_u + 1;
      let mid_hi = ey1_u.min(max_h);
      if mid_lo < mid_hi {
        let dy_u = dy_total as u32;
        // 32-bit ARM: `|dx_total << 8| <= 2^30` fits `i32`.
        #[cfg(target_arch = "arm")]
        let dx_one_f = f64::from(dx_total << PIX_B);
        #[cfg(not(target_arch = "arm"))]
        let dx_one_f = ((dx_total as i64) << PIX_B) as f64;
        // `|dx_total * 256 * 2^32 / dy_total| <= 2^62 < i64::MAX` and finite.
        #[cfg(target_arch = "arm")]
        let step_fp = arm_trunc_f64_i64(dx_one_f * inv_dy);
        // SAFETY: bound above.
        #[cfg(not(target_arch = "arm"))]
        #[allow(unsafe_code)]
        let step_fp = unsafe { (dx_one_f * inv_dy).to_int_unchecked::<i64>() };
        if adx <= dy_u {
          // Steep/diagonal edge (`|dx/dy| <= 1 px`): single 64-bit store per row, zero heap chases!
          let half_step = step_fp >> 1;
          let mut xm_fp = x_fp.wrapping_add(half_step);
          let len_base = self.slab_lens.as_mut_ptr();
          let inline_base = self.slab_inline.as_mut_ptr();
          let slab_overflow = &mut self.slab_overflow;
          let overflow_chunks = &mut self.overflow_chunks;
          // SAFETY: `mid_hi <= max_h <= slab_lens.len()` and `<= slab_inline.len()`.
          #[allow(unsafe_code)]
          unsafe {
            let mut lp = len_base.add(mid_lo);
            let lp_end = len_base.add(mid_hi);
            let mut ip = inline_base.add(mid_lo);
            if dir > 0 {
              while lp < lp_end {
                let xm = (xm_fp >> 32) as i32;
                let cell = SlabCell::new((xm >> PIX_B) as i16, ONE as i16, (xm & (ONE - 1)) << (PIX_B + 1));
                let len = *lp as usize;
                if len < INLINE_CELLS {
                  *(*ip).get_unchecked_mut(len) = cell;
                  *lp = (len + 1) as u32;
                } else {
                  let y = lp.offset_from(len_base) as usize;
                  if Self::push_slab_overflow_parts(slab_overflow, overflow_chunks, y, len, cell) {
                    *lp = (len + 1) as u32;
                  }
                }
                xm_fp = xm_fp.wrapping_add(step_fp);
                lp = lp.add(1);
                ip = ip.add(1);
              }
            } else {
              while lp < lp_end {
                let xm = (xm_fp >> 32) as i32;
                let cell = SlabCell::new((xm >> PIX_B) as i16, -(ONE as i16), -((xm & (ONE - 1)) << (PIX_B + 1)));
                let len = *lp as usize;
                if len < INLINE_CELLS {
                  *(*ip).get_unchecked_mut(len) = cell;
                  *lp = (len + 1) as u32;
                } else {
                  let y = lp.offset_from(len_base) as usize;
                  if Self::push_slab_overflow_parts(slab_overflow, overflow_chunks, y, len, cell) {
                    *lp = (len + 1) as u32;
                  }
                }
                xm_fp = xm_fp.wrapping_add(step_fp);
                lp = lp.add(1);
                ip = ip.add(1);
              }
            }
          }
          xa = (xm_fp.wrapping_sub(half_step) >> 32) as i32;
        } else {
          xa = self.draw_line_shallow_mid_small(x_fp, step_fp, xa, mid_lo, mid_hi, dir);
        }
      }

      // Final partial row (ey1).
      let base_last = ey1 << PIX_B;
      if base_last < y1 {
        self.deposit_scanline_row_small(ey1_u, xa, 0, x1, y1 - base_last, dir);
      }
      return;
    }

    self.flush_small_to_rows();
    let s = if dx_total < 0 { -1i32 } else { 1i32 };
    let d = dy_total as u32;
    self.draw_line_fixed_i64(x0, y0, x1, y1, ey0, ey1, dir, adx, s, d, first_dy);
  }

  /// Multi-row edge DDA for fallback `rows` (`> 16384×8192` canvases or direct
  /// row injection).
  #[cold]
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn draw_line_multi(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, ey0: i32, ey1: i32, dir: i32) {
    let ey0_u = ey0 as usize;
    let ey1_u = ey1 as usize;
    if x0 == x1 {
      let ex = x0 >> PIX_B;
      let fx2 = (x0 & (ONE - 1)) * 2;
      let by0 = (ey0 + 1) << PIX_B;
      let cover0 = dir * (by0 - y0);
      if cover0 != 0 {
        self.deposit_cell(ey0_u, ex, cover0, cover0 * fx2);
      }
      let mid_lo = ey0_u + 1;
      let mid_hi = ey1_u.min(self.h);
      if mid_lo < mid_hi {
        let full_cover = dir * ONE;
        let full_area = full_cover * fx2;
        if let Some(mid_rows) = self.rows.get_mut(mid_lo..mid_hi) {
          for row in mid_rows {
            Self::bump_row_nonzero(row, ex, full_cover, full_area);
          }
        }
      }
      let base_last = ey1 << PIX_B;
      if base_last < y1 {
        let cover = dir * (y1 - base_last);
        if cover != 0 {
          self.deposit_cell(ey1_u, ex, cover, cover * fx2);
        }
      }
      return;
    }
    let dx_total = x1 - x0;
    let dy_total = y1 - y0;
    let adx = dx_total.unsigned_abs();
    let by0 = (ey0 + 1) << PIX_B;
    let first_dy = (by0 - y0) as u32;

    if adx <= (1 << 22) && dy_total > 0 && first_dy <= ONE as u32 {
      let base0 = ey0 << PIX_B;
      let slope = (dx_total as f64) / (dy_total as f64);
      let slope_fp = slope * 4294967296.0;
      // SAFETY: `|dx_total| <= 2^22`, `dy_total >= 1`, `first_dy <= 2^8`, so `|val| <= 2^62 < i64::MAX`.
      #[allow(unsafe_code)]
      let first_dx_fp = unsafe { (first_dy as f64 * slope_fp).to_int_unchecked::<i64>() };
      let mut x_fp = ((x0 as i64) << 32).wrapping_add(0x8000_0000).wrapping_add(first_dx_fp);
      let mut xb_at = (x_fp >> 32) as i32;
      if ey0 + 1 == ey1 {
        self.deposit_scanline_row(ey0_u, x0, y0 - base0, xb_at, ONE, dir);
        if by0 < y1 {
          self.deposit_scanline_row(ey1_u, xb_at, 0, x1, y1 - by0, dir);
        }
        return;
      }
      // SAFETY: `|slope * 256.0 * 2^32| <= 2^62 < i64::MAX`.
      #[allow(unsafe_code)]
      let step_fp = unsafe { (slope_fp * (ONE as f64)).to_int_unchecked::<i64>() };
      let full_cover = dir * ONE;

      self.deposit_scanline_row(ey0_u, x0, y0 - base0, xb_at, ONE, dir);
      let mut xa = xb_at;
      let mid_lo = ey0_u + 1;
      let mid_hi = ey1_u.min(self.h);
      if adx <= dy_total as u32 {
        let half_step = step_fp >> 1;
        let mut xm_fp = x_fp.wrapping_add(half_step);
        if mid_lo < mid_hi {
          if let Some(mid_rows) = self.rows.get_mut(mid_lo..mid_hi) {
            for row in mid_rows {
              let xm = (xm_fp >> 32) as i32;
              let ex = xm >> PIX_B;
              let fx2 = (xm & (ONE - 1)) << 1;
              row.push(Cell {
                x: ex,
                cover: full_cover,
                area: full_cover * fx2,
              });
              xm_fp = xm_fp.wrapping_add(step_fp);
            }
            xa = (xm_fp.wrapping_sub(half_step) >> 32) as i32;
          }
        }
      } else {
        x_fp = x_fp.wrapping_add(step_fp);
        xb_at = (x_fp >> 32) as i32;
        if mid_lo < mid_hi {
          if let Some(mid_rows) = self.rows.get_mut(mid_lo..mid_hi) {
            for row in mid_rows {
              Self::scanline_row_full(row, xa, xb_at, dir, full_cover);
              xa = xb_at;
              x_fp = x_fp.wrapping_add(step_fp);
              xb_at = (x_fp >> 32) as i32;
            }
          }
        }
      }
      let base_last = ey1 << PIX_B;
      if base_last < y1 {
        self.deposit_scanline_row(ey1_u, xa, 0, x1, y1 - base_last, dir);
      }
      return;
    }

    self.flush_small_to_rows();
    let s = if dx_total < 0 { -1i32 } else { 1i32 };
    let d = dy_total as u32;
    self.draw_line_fixed_i64(x0, y0, x1, y1, ey0, ey1, dir, adx, s, d, first_dy);
  }

  /// Cold fallback for gigantic (>65535px) canvases: i64 exact DDA, outlined
  /// so `fill_contours_translated` stays compact in I-cache.
  #[cold]
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn draw_line_fixed_i64(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, ey0: i32, ey1: i32, dir: i32, adx: u32, s: i32, d: u32, first_dy: u32) {
    let adx64 = i64::from(adx);
    let s64 = i64::from(s);
    let d64 = i64::from(d);
    let a0 = i64::from(first_dy) * adx64;
    let b = i64::from(ONE) * adx64;
    let q = b / d64;
    let r = b % d64;
    let mut qmag = a0 / d64;
    let mut rem = a0 % d64;
    let mut xa = x0;
    let mut ya = y0;
    let mut ey = ey0;
    while ey < ey1 {
      let by = (ey + 1) << PIX_B;
      let xb_at = x0 + (s64 * qmag) as i32;
      if let Some(row) = self.rows.get_mut(ey as usize) {
        let base = ey << PIX_B;
        Self::scanline_row(row, xa, ya - base, xb_at, ONE, dir);
      }
      xa = xb_at;
      ya = by;
      rem += r;
      if rem >= d64 {
        rem -= d64;
        qmag += q + 1;
      } else {
        qmag += q;
      }
      ey += 1;
    }
    if ya < y1 {
      if let Some(row) = self.rows.get_mut(ey as usize) {
        let base = ey << PIX_B;
        Self::scanline_row(row, xa, ya - base, x1, y1 - base, dir);
      }
    }
  }

  pub fn fill_contours(&mut self, contours: &[Contour]) {
    self.fill_contours_translated(contours, 0.0, 0.0);
  }

  #[cold]
  #[inline(never)]
  fn fill_contours_translated_large(&mut self, contours: &[Contour], tx: f32, ty: f32) {
    let wf = (self.w as f32) * ONE as f32;
    let hf = (self.h as f32) * ONE as f32;
    let scale = ONE as f32;
    let snap = |p: crate::math::Vec2| -> Option<(i32, i32)> {
      let xf = p.x + tx;
      let yf = p.y + ty;
      if xf.is_finite() && yf.is_finite() {
        Some((clamp_and_trunc_i32(xf * scale, wf), clamp_and_trunc_i32(yf * scale, hf)))
      } else {
        None
      }
    };
    let mut min_y = self.min_y;
    let mut max_y = self.max_y;
    for contour in contours {
      let pts = contour.points.as_slice();
      let Some(&first_pt) = pts.first() else {
        continue;
      };
      if pts.len() < 3 {
        continue;
      }
      let first = snap(first_pt);
      let mut prev = first;
      let len = pts.len();
      for idx in 1..=len {
        let cur = if let Some(&pt) = pts.get(idx) { snap(pt) } else { first };
        if let (Some((x0, y0)), Some((x1, y1))) = (prev, cur) {
          self.draw_line_fixed(x0, y0, x1, y1, &mut min_y, &mut max_y);
        }
        prev = cur;
      }
    }
    self.min_y = min_y;
    self.max_y = max_y;
  }

  #[cold]
  #[inline(never)]
  fn fill_contour_small_nonfinite_fallback(
    &mut self,
    pts: &[crate::math::Vec2],
    tx: f32,
    ty: f32,
    wf: f32,
    hf: f32,
    min_y: &mut usize,
    max_y: &mut usize,
  ) {
    let scale = ONE as f32;
    let snap = |p: crate::math::Vec2| -> Option<(i32, i32)> {
      let xf = p.x + tx;
      let yf = p.y + ty;
      if (xf * 0.0 + yf * 0.0) == 0.0 {
        Some((clamp_and_trunc_i32(xf * scale, wf), clamp_and_trunc_i32(yf * scale, hf)))
      } else {
        None
      }
    };
    let Some((&first_pt, rest)) = pts.split_first() else {
      return;
    };
    let first = snap(first_pt);
    let mut prev = first;
    for &pt in rest {
      let cur = snap(pt);
      if let (Some((x0, y0)), Some((x1, y1))) = (prev, cur) {
        self.draw_line_fixed_small(x0, y0, x1, y1, min_y, max_y);
      }
      prev = cur;
    }
    if let (Some((x0, y0)), Some((x1, y1))) = (prev, first) {
      self.draw_line_fixed_small(x0, y0, x1, y1, min_y, max_y);
    }
  }

  pub fn fill_contours_translated(&mut self, contours: &[Contour], tx: f32, ty: f32) {
    if self.w >= (1 << 22) || self.h >= (1 << 22) || self.h == 0 || !tx.is_finite() || !ty.is_finite() {
      return;
    }
    if self.w <= SMALL_MAX_W && self.h <= SMALL_MAX_H && self.min_y > self.max_y {
      if self.ensure_slab(self.h) {
        self.use_small = true;
      } else {
        self.use_small = false;
      }
    } else if self.w > SMALL_MAX_W || self.h > SMALL_MAX_H {
      self.flush_small_to_rows();
    }
    if !self.use_small {
      self.fill_contours_translated_large(contours, tx, ty);
      return;
    }
    let wf = (self.w as f32) * ONE as f32;
    let hf = (self.h as f32) * ONE as f32;
    let mut min_y = self.min_y;
    let mut max_y = self.max_y;
    // Uninitialized 2 KB stack buffer for branchless SIMD vertex snapping:
    // eliminates per-vertex `Option` checks and `xmm` spills across edge calls.
    let mut snap_buf = [core::mem::MaybeUninit::<[i32; 2]>::uninit(); SNAP_CHUNK];
    for contour in contours {
      let pts = contour.points.as_slice();
      let n = pts.len();
      if n < 3 {
        continue;
      }
      if n <= SNAP_CHUNK {
        if let Some((y_min, y_max)) = snap_points_chunk(pts, tx, ty, wf, hf, &mut snap_buf[..n]) {
          if y_min < y_max {
            min_y = min_y.min((y_min >> PIX_B) as usize);
            max_y = max_y.max(((y_max - 1) >> PIX_B) as usize);
            // SAFETY: `snap_points_chunk` returned `Some`, initializing `snap_buf[..n]`,
            // and `[i32; 2]` has identical layout to `MaybeUninit<[i32; 2]>`.
            #[allow(unsafe_code)]
            let snapped = unsafe { core::slice::from_raw_parts(snap_buf.as_ptr().cast::<[i32; 2]>(), n) };
            let first = snapped[0];
            let mut prev = first;
            for &cur in &snapped[1..] {
              self.draw_line_fixed_small_no_minmax(prev[0], prev[1], cur[0], cur[1]);
              prev = cur;
            }
            self.draw_line_fixed_small_no_minmax(prev[0], prev[1], first[0], first[1]);
          }
          continue;
        }
        self.fill_contour_small_nonfinite_fallback(pts, tx, ty, wf, hf, &mut min_y, &mut max_y);
        continue;
      }
      // Large contour (> 256 vertices): chunked SIMD snapping.
      let mut first_pt = [0i32; 2];
      let mut prev_pt = [0i32; 2];
      let mut have_first = false;
      let mut fallback = false;
      let mut off = 0usize;
      while off < n {
        let take = (n - off).min(SNAP_CHUNK);
        if let Some((y_min, y_max)) = snap_points_chunk(&pts[off..off + take], tx, ty, wf, hf, &mut snap_buf[..take]) {
          // SAFETY: `snap_points_chunk` initialized `snap_buf[..take]`.
          #[allow(unsafe_code)]
          let snapped = unsafe { core::slice::from_raw_parts(snap_buf.as_ptr().cast::<[i32; 2]>(), take) };
          if !have_first {
            first_pt = snapped[0];
            prev_pt = first_pt;
            have_first = true;
            if y_min < y_max {
              min_y = min_y.min((y_min >> PIX_B) as usize);
              max_y = max_y.max(((y_max - 1) >> PIX_B) as usize);
            }
            for &cur in &snapped[1..] {
              self.draw_line_fixed_small_no_minmax(prev_pt[0], prev_pt[1], cur[0], cur[1]);
              prev_pt = cur;
            }
          } else {
            let chunk_ymin = y_min.min(prev_pt[1]);
            let chunk_ymax = y_max.max(prev_pt[1]);
            if chunk_ymin < chunk_ymax {
              min_y = min_y.min((chunk_ymin >> PIX_B) as usize);
              max_y = max_y.max(((chunk_ymax - 1) >> PIX_B) as usize);
            }
            for &cur in snapped {
              self.draw_line_fixed_small_no_minmax(prev_pt[0], prev_pt[1], cur[0], cur[1]);
              prev_pt = cur;
            }
          }
          off += take;
        } else {
          // Rare non-finite vertex in a >256-vertex contour: process remaining edges
          // (and the closing edge) with the exact Option-based scalar snap.
          let scale = ONE as f32;
          let snap = |p: crate::math::Vec2| -> Option<(i32, i32)> {
            let xf = p.x + tx;
            let yf = p.y + ty;
            if (xf * 0.0 + yf * 0.0) == 0.0 {
              Some((clamp_and_trunc_i32(xf * scale, wf), clamp_and_trunc_i32(yf * scale, hf)))
            } else {
              None
            }
          };
          let mut prev_opt = if have_first { Some((prev_pt[0], prev_pt[1])) } else { None };
          let first_opt = if have_first { Some((first_pt[0], first_pt[1])) } else { snap(pts[0]) };
          let start_idx = if have_first { off } else { 1 };
          if !have_first {
            prev_opt = first_opt;
          }
          for &pt in &pts[start_idx..] {
            let cur = snap(pt);
            if let (Some((x0, y0)), Some((x1, y1))) = (prev_opt, cur) {
              self.draw_line_fixed_small(x0, y0, x1, y1, &mut min_y, &mut max_y);
            }
            prev_opt = cur;
          }
          if let (Some((x0, y0)), Some((x1, y1))) = (prev_opt, first_opt) {
            self.draw_line_fixed_small(x0, y0, x1, y1, &mut min_y, &mut max_y);
          }
          fallback = true;
          break;
        }
      }
      if !fallback && have_first && prev_pt[1] != first_pt[1] {
        let lo = prev_pt[1].min(first_pt[1]);
        let hi = prev_pt[1].max(first_pt[1]);
        min_y = min_y.min((lo >> PIX_B) as usize);
        max_y = max_y.max(((hi - 1) >> PIX_B) as usize);
        self.draw_line_fixed_small_no_minmax(prev_pt[0], prev_pt[1], first_pt[0], first_pt[1]);
      }
    }
    self.min_y = min_y;
    self.max_y = max_y;
  }

  /// Converts an accumulated area value to a coverage byte under `NON_ZERO` / `AA`,
  /// with the SAME quantization as mode D's sweep (`c*255 + 0.5`).
  #[inline(always)]
  fn coverage_const<const NON_ZERO: bool, const AA: bool>(area: i32) -> u8 {
    /// area units of one fully covered pixel (cover ONE × width 2·ONE = 1 << 17).
    const FULL_U32: u32 = (ONE as u32) * (ONE as u32) * 2;
    const FULL_I64: i64 = FULL_U32 as i64;
    let v: u32 = if NON_ZERO {
      area.unsigned_abs().min(FULL_U32)
    } else {
      let a = i64::from(area);
      let m = a.rem_euclid(2 * FULL_I64);
      let folded = if m > FULL_I64 { 2 * FULL_I64 - m } else { m };
      folded as u32
    };
    if AA {
      ((v * 255 + (FULL_U32 / 2)) >> 17) as u8
    } else if v * 2 >= FULL_U32 {
      255
    } else {
      0
    }
  }

  /// Sorts each touched row's cells and emits horizontal spans of uniform
  /// coverage: `f(y, x0, len, cov)`. Adjacent emissions with equal
  /// coverage are MERGED into one span before the callback: piece-union
  /// interiors are criss-crossed by seam edges whose cells keep coverage
  /// at 255 on both sides (winding 1→2→1), and without merging every
  /// such cell split the interior into avg-7px fragments (measured on
  /// DeathNote@720: 14M spans/120 frames), defeating the ≥16px NEON
  /// blit gate and tripling cache entry sizes. Zero-coverage gaps are
  /// not emitted and naturally break merge runs.
  pub fn sweep_spans(&mut self, rule: FillRule, antialias: bool, mut f: impl FnMut(usize, usize, usize, u8)) {
    self.flush_small_to_rows();
    if matches!(rule, FillRule::NonZero) && antialias {
      self.sweep_spans_nz_aa_direct(&mut f);
    } else {
      self.sweep_spans_dyn::<false>(rule, antialias, &mut |y, span| {
        if let Some((x0, len, cov)) = span {
          f(y, x0, len, cov);
        }
      });
    }
  }

  /// Like [`Self::sweep_spans`], but also calls `row_end` for every canvas
  /// row. This lets sparse consumers process zero-coverage gaps without
  /// materializing a full width×height coverage plane.
  pub fn sweep_span_rows(&mut self, rule: FillRule, antialias: bool, mut f: impl FnMut(usize, Option<(usize, usize, u8)>)) {
    self.flush_small_to_rows();
    if matches!(rule, FillRule::NonZero) && antialias {
      self.sweep_spans_typed::<true, true, true>(&mut f);
    } else {
      self.sweep_spans_dyn::<true>(rule, antialias, &mut f);
    }
  }

  /// Cold fallback for rare `(EvenOdd | !antialias)` combinations. Using
  /// dynamic dispatch keeps hot callers monomorphized to a single copy of the
  /// `(NonZero, antialias)` loop so LLVM can inline the span callback without
  /// blowing its code-size budget.
  #[cold]
  #[inline(never)]
  fn sweep_spans_dyn<const ALL_ROWS: bool>(&mut self, rule: FillRule, antialias: bool, f: &mut dyn FnMut(usize, Option<(usize, usize, u8)>)) {
    match (rule, antialias) {
      (FillRule::NonZero, true) => self.sweep_spans_typed::<ALL_ROWS, true, true>(&mut |y, s| f(y, s)),
      (FillRule::EvenOdd, true) => self.sweep_spans_typed::<ALL_ROWS, false, true>(&mut |y, s| f(y, s)),
      (FillRule::NonZero, false) => self.sweep_spans_typed::<ALL_ROWS, true, false>(&mut |y, s| f(y, s)),
      (FillRule::EvenOdd, false) => self.sweep_spans_typed::<ALL_ROWS, false, false>(&mut |y, s| f(y, s)),
    }
  }

  /// Sweeps every non-empty touched row, decoding its merged uniform-coverage
  /// spans into a reusable L1-hot scratch slice and invoking `f(y, spans)` ONCE
  /// per row (avoiding per-span closure calls, register spills, and repeated
  /// row setup in solid/gradient rasterization).
  /// Single shared (non-monomorphized) NonZero+AA instance of [`Self::sweep_rows`]
  /// for cold per-paint fallbacks, so each caller closure does not stamp out
  /// its own copy of the sweep loop.
  #[inline(never)]
  fn sweep_rows_nz_aa_dyn(&mut self, f: &mut dyn FnMut(usize, &[RowSpan])) {
    self.sweep_rows(FillRule::NonZero, true, f);
  }

  pub fn sweep_rows(&mut self, rule: FillRule, antialias: bool, mut f: impl FnMut(usize, &[RowSpan])) {
    if self.min_y > self.max_y {
      return;
    }
    if !matches!(rule, FillRule::NonZero) || !antialias {
      self.sweep_rows_dyn(rule, antialias, &mut f);
      return;
    }
    let w = self.w;
    let y0 = self.min_y;
    let y1 = self.max_y.min(self.h.saturating_sub(1));
    if y0 > y1 {
      return;
    }
    let row_spans = &mut self.row_spans;
    let scatter_cells = &mut self.scatter_cells;
    let scatter_mask = &mut self.scatter_mask;
    if self.use_small {
      let y1 = y1
        .min(self.slab_lens.len().saturating_sub(1))
        .min(self.slab_inline.len().saturating_sub(1))
        .min(self.slab_overflow.len().saturating_sub(1));
      if y0 > y1 {
        return;
      }
      let slab_lens = self.slab_lens.as_slice();
      let slab_inline = self.slab_inline.as_mut_slice();
      let slab_overflow = self.slab_overflow.as_slice();
      let overflow_chunks = self.overflow_chunks.as_slice();
      let sort_scratch = &mut self.sort_scratch;
      let words = (w + 63) >> 6;
      let scatter_min = scatter_min_for_width(w);
      let mut scatter_ready = scatter_cells.len() >= w && scatter_mask.len() >= words;
      let w_u32 = w.min(i32::MAX as usize) as u32;
      #[cfg(all(target_arch = "x86_64", feature = "std"))]
      let has_bmi2 = use_bmi2();
      for y in y0..(y1 + 1) {
        // SAFETY: `y <= y1 < slab_lens.len(), slab_inline.len(), slab_overflow.len()`.
        #[allow(unsafe_code)]
        let len = unsafe { *slab_lens.get_unchecked(y) as usize };
        if len == 0 {
          continue;
        }
        if len == 2 {
          // Fast branchless 2-cell decode (zero sort dispatch, zero loops, zero push_span state machine).
          // SAFETY: `y < slab_inline.len()` and `INLINE_CELLS >= 2`.
          #[allow(unsafe_code)]
          let (mut s0, mut s1) = unsafe {
            let ir = slab_inline.get_unchecked(y);
            (*ir.get_unchecked(0), *ir.get_unchecked(1))
          };
          if (s0.0 as i64) > (s1.0 as i64) {
            core::mem::swap(&mut s0, &mut s1);
          }
          let x0_i = s0.x_i32();
          let x1_i = s1.x_i32();
          if x0_i < x1_i && (x0_i as u32) < w_u32 && (x1_i as u32) < w_u32 {
            let x0 = x0_i as u32;
            let x1 = x1_i as u32;
            let cover0 = s0.cover_i32();
            let area0 = cover0.wrapping_mul(ONE * 2).wrapping_sub(s0.area());
            let cov0 = if area0 != 0 { Self::coverage_const::<true, true>(area0) } else { 0 };
            let cov_gap = if x0 + 1 < x1 && cover0 != 0 {
              if cover0.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
                255u8
              } else {
                Self::coverage_const::<true, true>(cover0.wrapping_mul(ONE * 2))
              }
            } else {
              0
            };
            let cover1 = cover0.wrapping_add(s1.cover_i32());
            let area1 = cover1.wrapping_mul(ONE * 2).wrapping_sub(s1.area());
            let cov1 = if area1 != 0 { Self::coverage_const::<true, true>(area1) } else { 0 };
            let mut buf = [RowSpan(0); 3];
            let mut n = 0usize;
            if cov_gap != 0 {
              let mut gx0 = x0 + 1;
              let mut gx1 = x1;
              if cov0 == cov_gap {
                gx0 = x0;
              } else if cov0 != 0 {
                buf[n] = RowSpan::new(x0, 1, cov0);
                n += 1;
              }
              if cov1 == cov_gap {
                gx1 = x1 + 1;
              }
              buf[n] = RowSpan::new(gx0, gx1 - gx0, cov_gap);
              n += 1;
              if cov1 != 0 && cov1 != cov_gap {
                buf[n] = RowSpan::new(x1, 1, cov1);
                n += 1;
              }
            } else {
              if cov0 != 0 {
                buf[n] = RowSpan::new(x0, 1, cov0);
                n += 1;
              }
              if cov1 != 0 {
                if n > 0 && x0 + 1 == x1 && cov0 == cov1 {
                  buf[0] = RowSpan::new(x0, 2, cov0);
                } else {
                  buf[n] = RowSpan::new(x1, 1, cov1);
                  n += 1;
                }
              }
            }
            if n > 0 {
              // SAFETY: `n <= 3 == buf.len()`.
              #[allow(unsafe_code)]
              f(y, unsafe { buf.get_unchecked(..n) });
            }
            continue;
          }
          // SAFETY: `y < slab_inline.len()` and `2 <= INLINE_CELLS`.
          #[allow(unsafe_code)]
          let row = unsafe { slab_inline.get_unchecked_mut(y).get_unchecked_mut(..2) };
          let mut stack_buf = [core::mem::MaybeUninit::<RowSpan>::uninit(); 4];
          // SAFETY: `stack_buf` has capacity `4 >= row.len() * 2`.
          #[allow(unsafe_code)]
          let n = unsafe { Self::decode_row_spans_slab_ptr(row, w, stack_buf.as_mut_ptr().cast::<RowSpan>()) };
          if n > 0 {
            // SAFETY: `decode_row_spans_slab_ptr` initialized `stack_buf[..n]` with `n <= 4`.
            #[allow(unsafe_code)]
            f(y, unsafe { core::slice::from_raw_parts(stack_buf.as_ptr().cast::<RowSpan>(), n) });
          }
          continue;
        } else if len < scatter_min {
          // SAFETY: `y < slab_inline.len()` and `len < scatter_min <= INLINE_CELLS`.
          #[allow(unsafe_code)]
          let row = unsafe { slab_inline.get_unchecked_mut(y).get_unchecked_mut(..len) };
          let mut stack_buf = [core::mem::MaybeUninit::<RowSpan>::uninit(); INLINE_CELLS * 2];
          // SAFETY: `stack_buf` has capacity `INLINE_CELLS * 2 >= len * 2`.
          #[allow(unsafe_code)]
          let n = unsafe { Self::decode_row_spans_slab_ptr(row, w, stack_buf.as_mut_ptr().cast::<RowSpan>()) };
          if n > 0 {
            // SAFETY: `decode_row_spans_slab_ptr` initialized `stack_buf[..n]` with `n <= INLINE_CELLS * 2`.
            #[allow(unsafe_code)]
            f(y, unsafe { core::slice::from_raw_parts(stack_buf.as_ptr().cast::<RowSpan>(), n) });
          }
          continue;
        } else if w <= SCATTER_MAX_W {
          if !scatter_ready {
            if scatter_cells.len() < w {
              scatter_cells.resize(w, (0, 0));
            }
            if scatter_mask.len() < words {
              scatter_mask.resize(words, 0);
            }
            scatter_ready = true;
          }
          // SAFETY: `y < slab_inline.len()`, `y < slab_overflow.len()`.
          #[allow(unsafe_code)]
          let (inline_row, overflow_head) = unsafe {
            (
              slab_inline.get_unchecked(y),
              if len > INLINE_CELLS { *slab_overflow.get_unchecked(y) } else { OVERFLOW_NONE },
            )
          };
          #[cfg(all(target_arch = "x86_64", feature = "std"))]
          if has_bmi2 {
            // SAFETY: `use_bmi2()` verified BMI1 + BMI2 support; `scatter_ready` ensures bounds.
            #[allow(unsafe_code)]
            unsafe {
              Self::decode_row_spans_scatter_slab_bmi2::<true, true>(
                inline_row,
                overflow_head,
                overflow_chunks,
                len,
                w,
                row_spans,
                scatter_cells.as_mut_ptr(),
                scatter_mask.as_mut_ptr(),
              );
            }
          } else {
            // SAFETY: `scatter_ready` ensures `scatter_cells.len() >= w` and `scatter_mask.len() >= words`.
            #[allow(unsafe_code)]
            unsafe {
              Self::decode_row_spans_scatter_slab_impl::<true, true>(
                inline_row,
                overflow_head,
                overflow_chunks,
                len,
                w,
                row_spans,
                scatter_cells.as_mut_ptr(),
                scatter_mask.as_mut_ptr(),
              );
            }
          }
          #[cfg(not(all(target_arch = "x86_64", feature = "std")))]
          {
            // SAFETY: `scatter_ready` ensures `scatter_cells.len() >= w` and `scatter_mask.len() >= words`.
            #[allow(unsafe_code)]
            unsafe {
              Self::decode_row_spans_scatter_slab_impl::<true, true>(
                inline_row,
                overflow_head,
                overflow_chunks,
                len,
                w,
                row_spans,
                scatter_cells.as_mut_ptr(),
                scatter_mask.as_mut_ptr(),
              );
            }
          }
        } else if len <= INLINE_CELLS {
          // SAFETY: `y < slab_inline.len()` and `len <= INLINE_CELLS`.
          #[allow(unsafe_code)]
          let row = unsafe { slab_inline.get_unchecked_mut(y).get_unchecked_mut(..len) };
          Self::decode_row_spans_slab(row, w, row_spans);
        } else {
          // SAFETY: `y < slab_inline.len()` and `y < slab_overflow.len()`.
          #[allow(unsafe_code)]
          let (inline_row, overflow_head) = unsafe { (slab_inline.get_unchecked(y), *slab_overflow.get_unchecked(y)) };
          collect_slab_row_to_vec(inline_row, overflow_head, overflow_chunks, len, sort_scratch);
          Self::decode_row_spans_slab(sort_scratch.as_mut_slice(), w, row_spans);
        }
        if !row_spans.is_empty() {
          f(y, row_spans.as_slice());
        }
      }
      return;
    }
    let Some(rows_slice) = self.rows.get_mut(y0..=y1) else {
      return;
    };
    for (dy, row) in rows_slice.iter_mut().enumerate() {
      if row.is_empty() {
        continue;
      }
      Self::decode_row_spans::<true, true>(row.as_mut_slice(), w, row_spans, scatter_cells, scatter_mask);
      if !row_spans.is_empty() {
        f(y0 + dy, row_spans.as_slice());
      }
    }
  }

  /// Fast 2-cell solid row sweep for fallback `rows`.
  #[inline(always)]
  #[allow(clippy::too_many_arguments)]
  fn sweep_row_solid_two_cells<const OPAQUE: bool>(
    c0: Cell,
    c1: Cell,
    row_px: &mut [u32],
    full_px: u32,
    sa: u32,
    rb_src: u32,
    ga_src: u32,
  ) -> (usize, usize) {
    let x0 = c0.x as usize;
    let x1 = c1.x as usize;
    let cover0 = c0.cover;
    let area0 = cover0.wrapping_mul(ONE * 2).wrapping_sub(c0.area);
    let cov0 = if area0 != 0 { Self::coverage_const::<true, true>(area0) } else { 0 };
    let cov_gap = if x0 + 1 < x1 && cover0 != 0 {
      if cover0.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
        255u8
      } else {
        Self::coverage_const::<true, true>(cover0.wrapping_mul(ONE * 2))
      }
    } else {
      0
    };
    let cover1 = cover0.wrapping_add(c1.cover);
    let area1 = cover1.wrapping_mul(ONE * 2).wrapping_sub(c1.area);
    let cov1 = if area1 != 0 { Self::coverage_const::<true, true>(area1) } else { 0 };

    macro_rules! blend_edge_px {
      ($px:expr, $cov:expr) => {{
        let ca = if OPAQUE {
          u32::from($cov)
        } else {
          crate::simd::div255_round_u8(u32::from($cov), sa)
        };
        if ca != 0 {
          let s_rb = crate::simd::div255_round_pair(rb_src, ca);
          let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
          // SAFETY: caller guarantees `x0 < x1 < row_px.len()`.
          #[allow(unsafe_code, unused_unsafe)]
          let dst_px = unsafe { row_px.get_unchecked_mut($px) };
          *dst_px = crate::simd::blend_over_premult_swar(*dst_px, s_rb, s_ga_hi, 256 - ca);
        }
      }};
    }

    if cov_gap == 255 {
      let mut fill_a = x0 + 1;
      let mut fill_b = x1;
      if cov0 == 255 {
        fill_a = x0;
      } else if cov0 != 0 {
        blend_edge_px!(x0, cov0);
      }
      if cov1 == 255 {
        fill_b = x1 + 1;
      } else if cov1 != 0 {
        blend_edge_px!(x1, cov1);
      }
      // SAFETY: `x0 <= fill_a < fill_b <= x1 + 1 <= row_px.len()`.
      #[allow(unsafe_code)]
      let dst_slice = unsafe { row_px.get_unchecked_mut(fill_a..fill_b) };
      if OPAQUE {
        crate::simd::fill_u32_fast(dst_slice, full_px);
      } else {
        crate::simd::over_uniform_premultiplied(dst_slice, full_px);
      }
      let rx0 = if cov0 != 0 { x0 } else { fill_a };
      let rx1 = if cov1 != 0 { x1 + 1 } else { fill_b };
      return (rx0, rx1);
    }

    let mut rx0 = usize::MAX;
    let mut rx1 = 0usize;
    if cov0 != 0 {
      rx0 = x0;
      rx1 = x0 + 1;
      if cov0 == 255 {
        // SAFETY: `x0 < row_px.len()`.
        #[allow(unsafe_code)]
        let dst_px = unsafe { row_px.get_unchecked_mut(x0) };
        if OPAQUE {
          *dst_px = full_px;
        } else {
          *dst_px = crate::simd::blend_over_premult_swar(*dst_px, full_px & 0x00ff_00ff, full_px & 0xff00_ff00, 256 - sa);
        }
      } else {
        blend_edge_px!(x0, cov0);
      }
    }
    if cov_gap != 0 {
      if rx0 == usize::MAX {
        rx0 = x0 + 1;
      }
      rx1 = x1;
      let ca = if OPAQUE {
        u32::from(cov_gap)
      } else {
        crate::simd::div255_round_u8(u32::from(cov_gap), sa)
      };
      if ca != 0 {
        // SAFETY: `x0 + 1 < x1 < row_px.len()`.
        #[allow(unsafe_code)]
        let dst_slice = unsafe { row_px.get_unchecked_mut(x0 + 1..x1) };
        crate::simd::fill_span_uniform_opaque_packed(dst_slice, ca as u8, full_px, rb_src, ga_src);
      }
    }
    if cov1 != 0 {
      if rx0 == usize::MAX {
        rx0 = x1;
      }
      rx1 = x1 + 1;
      if cov1 == 255 {
        // SAFETY: `x1 < row_px.len()`.
        #[allow(unsafe_code)]
        let dst_px = unsafe { row_px.get_unchecked_mut(x1) };
        if OPAQUE {
          *dst_px = full_px;
        } else {
          *dst_px = crate::simd::blend_over_premult_swar(*dst_px, full_px & 0x00ff_00ff, full_px & 0xff00_ff00, 256 - sa);
        }
      } else {
        blend_edge_px!(x1, cov1);
      }
    }
    (rx0, rx1)
  }

  /// Outlined sort-based solid row sweep for fallback `rows`.
  #[cold]
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn sweep_row_solid_sorted<const OPAQUE: bool>(
    row: &mut [Cell],
    row_px: &mut [u32],
    w: usize,
    full_px: u32,
    sa: u32,
    rb_src: u32,
    ga_src: u32,
  ) -> (usize, usize) {
    sort_cells_by_x(row);
    // Hardening: every unchecked index below is `< w`; clamping `w` to the row makes that
    // `< row_px.len()` for ALL arguments (the only caller passes `row_px.len() == w`). Cold.
    let w = w.min(row_px.len());
    let w_u32 = w.min(i32::MAX as usize) as u32;
    let mut pend_x0 = 0usize;
    let mut pend_x1 = 0usize;
    let mut row_x0 = usize::MAX;
    let mut row_x1 = 0usize;

    macro_rules! flush_full {
      () => {{
        if pend_x0 < pend_x1 {
          // SAFETY: `pend_x0 < pend_x1 <= w <= row_px.len()` (`w` clamped above; every
          // `pend_x1` is a clamped gap end `gx1 <= w` or `px + 1` with `px < w_u32 <= w`).
          #[allow(unsafe_code, unused_unsafe)]
          let dst_slice = unsafe { row_px.get_unchecked_mut(pend_x0..pend_x1) };
          if OPAQUE {
            crate::simd::fill_u32_fast(dst_slice, full_px);
          } else {
            crate::simd::over_uniform_premultiplied(dst_slice, full_px);
          }
        }
      }};
    }

    // SAFETY: `cp` walks strictly within `[row.as_ptr(), row.as_ptr().add(row.len()))`
    // (every deref is guarded by `cp < cend`); `row_px` indices are `gx0 < gx1 <= w` (clamped
    // with `max(0)` / `min(w)`) or `px < w_u32 <= w`, and `w <= row_px.len()` (clamped above).
    #[allow(unsafe_code)]
    unsafe {
      let mut cp = row.as_ptr();
      let cend = cp.add(row.len());
      let mut cover: i32 = 0;
      let mut prev_end: i32 = i32::MAX;
      while cp < cend {
        let first = *cp;
        cp = cp.add(1);
        let x = first.x;
        let mut cell_cover = first.cover;
        let mut cell_area = first.area;
        if cover != 0 && x > prev_end {
          let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
            255u8
          } else {
            Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
          };
          if cov != 0 {
            let gx0 = prev_end.max(0) as usize;
            let gx1 = (x.max(0) as usize).min(w);
            if gx1 > gx0 {
              if row_x0 == usize::MAX {
                row_x0 = gx0;
              }
              row_x1 = gx1;
              if cov == 255 {
                if pend_x1 == gx0 && pend_x0 < pend_x1 {
                  pend_x1 = gx1;
                } else {
                  flush_full!();
                  pend_x0 = gx0;
                  pend_x1 = gx1;
                }
              } else {
                flush_full!();
                pend_x0 = 0;
                pend_x1 = 0;
                let ca = if OPAQUE {
                  u32::from(cov)
                } else {
                  crate::simd::div255_round_u8(u32::from(cov), sa)
                };
                if ca != 0 {
                  let dst_slice = row_px.get_unchecked_mut(gx0..gx1);
                  crate::simd::fill_span_uniform_opaque_packed(dst_slice, ca as u8, full_px, rb_src, ga_src);
                }
              }
            }
          }
        }
        while cp < cend {
          let c = *cp;
          if c.x != x {
            break;
          }
          cell_cover = cell_cover.wrapping_add(c.cover);
          cell_area = cell_area.wrapping_add(c.area);
          cp = cp.add(1);
        }
        cover = cover.wrapping_add(cell_cover);
        let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
        if area != 0 && (x as u32) < w_u32 {
          let cov = Self::coverage_const::<true, true>(area);
          if cov != 0 {
            let px = x as usize;
            if row_x0 == usize::MAX {
              row_x0 = px;
            }
            row_x1 = px + 1;
            if cov == 255 {
              if pend_x1 == px && pend_x0 < pend_x1 {
                pend_x1 = px + 1;
              } else {
                flush_full!();
                pend_x0 = px;
                pend_x1 = px + 1;
              }
            } else {
              let ca = if OPAQUE {
                u32::from(cov)
              } else {
                crate::simd::div255_round_u8(u32::from(cov), sa)
              };
              if ca != 0 {
                let s_rb = crate::simd::div255_round_pair(rb_src, ca);
                let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
                let dst_px = row_px.get_unchecked_mut(px);
                *dst_px = crate::simd::blend_over_premult_swar(*dst_px, s_rb, s_ga_hi, 256 - ca);
              }
            }
          }
        }
        prev_end = x.saturating_add(1);
      }
    }
    flush_full!();
    (row_x0, row_x1)
  }

  /// Cold fallback for clipped sorted slab rows (where `first.x < 0` or `last.x >= w`).
  #[cold]
  #[inline(never)]
  #[allow(unsafe_code)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be readable `SlabCell`s and `row_px_ptr..row_px_ptr.add(w)` one
  /// valid writable pixel row not otherwise accessed during the call. Cell contents may be arbitrary
  /// (unsorted / out of range): every pixel index is clamped into `[0, w)`.
  unsafe fn sweep_row_solid_sorted_clipped_slab<const OPAQUE: bool>(
    row_ptr: *const SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    w: usize,
    full_px_sa: u64,
    rb_ga: u64,
  ) -> (usize, usize) {
    let full_px = full_px_sa as u32;
    let sa = (full_px_sa >> 32) as u32;
    let rb_src = rb_ga as u32;
    let ga_src = (rb_ga >> 32) as u32;
    let w_u32 = w.min(i32::MAX as usize) as u32;
    let mut pend_x0 = 0usize;
    let mut pend_x1 = 0usize;
    let mut row_x0 = usize::MAX;
    let mut row_x1 = 0usize;

    macro_rules! flush_full {
      () => {{
        if pend_x0 < pend_x1 {
          let dst_slice = core::slice::from_raw_parts_mut(row_px_ptr.add(pend_x0), pend_x1 - pend_x0);
          if OPAQUE {
            crate::simd::fill_u32_fast(dst_slice, full_px);
          } else {
            crate::simd::over_uniform_premultiplied(dst_slice, full_px);
          }
        }
      }};
    }

    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` and `row_px_ptr..row_px_ptr.add(w)` are valid.
    unsafe {
      let mut cp = row_ptr;
      let cend = cp.add(row_len);
      let mut cover: i32 = 0;
      let mut prev_end: i32 = i32::MAX;
      while cp < cend {
        let first = *cp;
        cp = cp.add(1);
        let x = first.x_i32();
        let mut cell_cover = first.cover_i32();
        let mut cell_area = first.area();
        if cover != 0 && x > prev_end {
          let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
            255u8
          } else {
            Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
          };
          if cov != 0 {
            let gx0 = prev_end.max(0) as usize;
            let gx1 = (x.max(0) as usize).min(w);
            if gx1 > gx0 {
              if row_x0 == usize::MAX {
                row_x0 = gx0;
              }
              row_x1 = gx1;
              if cov == 255 {
                if pend_x1 == gx0 && pend_x0 < pend_x1 {
                  pend_x1 = gx1;
                } else {
                  flush_full!();
                  pend_x0 = gx0;
                  pend_x1 = gx1;
                }
              } else {
                flush_full!();
                pend_x0 = 0;
                pend_x1 = 0;
                let ca = if OPAQUE {
                  u32::from(cov)
                } else {
                  crate::simd::div255_round_u8(u32::from(cov), sa)
                };
                if ca != 0 {
                  let dst_slice = core::slice::from_raw_parts_mut(row_px_ptr.add(gx0), gx1 - gx0);
                  crate::simd::fill_span_uniform_opaque_packed(dst_slice, ca as u8, full_px, rb_src, ga_src);
                }
              }
            }
          }
        }
        while cp < cend {
          let c = *cp;
          if c.x_i32() != x {
            break;
          }
          cell_cover = cell_cover.wrapping_add(c.cover_i32());
          cell_area = cell_area.wrapping_add(c.area());
          cp = cp.add(1);
        }
        cover = cover.wrapping_add(cell_cover);
        let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
        if area != 0 && (x as u32) < w_u32 {
          let cov = Self::coverage_const::<true, true>(area);
          if cov != 0 {
            let px = x as usize;
            if row_x0 == usize::MAX {
              row_x0 = px;
            }
            row_x1 = px + 1;
            if cov == 255 {
              if pend_x1 == px && pend_x0 < pend_x1 {
                pend_x1 = px + 1;
              } else {
                flush_full!();
                pend_x0 = px;
                pend_x1 = px + 1;
              }
            } else {
              let ca = if OPAQUE {
                u32::from(cov)
              } else {
                crate::simd::div255_round_u8(u32::from(cov), sa)
              };
              if ca != 0 {
                let s_rb = crate::simd::div255_round_pair(rb_src, ca);
                let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
                let dst_px = row_px_ptr.add(px);
                *dst_px = crate::simd::blend_over_premult_swar(*dst_px, s_rb, s_ga_hi, 256 - ca);
              }
            }
          }
        }
        prev_end = x.saturating_add(1);
      }
      flush_full!();
    }
    (row_x0, row_x1)
  }

  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and must not be
  /// accessed through any other live reference during the call. The running CPU must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  #[allow(unsafe_code)]
  unsafe fn fill_opaque_avx512_vec(dp: *mut u32, len: usize, v512: core::arch::x86_64::__m512i) {
    use core::arch::x86_64::{_mm512_mask_storeu_epi32, _mm512_storeu_si512};
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      if len >= 32 {
        let mut p = dp;
        let end = dp.add(len);
        let end32 = dp.add(len - 32);
        while p <= end32 {
          _mm512_storeu_si512(p.cast(), v512);
          _mm512_storeu_si512(p.add(16).cast(), v512);
          p = p.add(32);
        }
        if p.add(16) <= end {
          _mm512_storeu_si512(p.cast(), v512);
          p = p.add(16);
        }
        if p < end {
          _mm512_storeu_si512(end.sub(16).cast(), v512);
        }
      } else if len >= 16 {
        _mm512_storeu_si512(dp.cast(), v512);
        if len > 16 {
          _mm512_storeu_si512(dp.add(len - 16).cast(), v512);
        }
      } else if len > 0 {
        let k = ((1u32 << len) - 1) as u16;
        _mm512_mask_storeu_epi32(dp.cast(), k, v512);
      }
    }
  }

  /// Compact, branchless-tail AVX-512VL translucent solid span blend using
  /// pre-broadcast `(s512, inv512)`: zero `vinserti64x4`, zero scalar SWAR
  /// tail, and small enough to inline into solid sweeps with zero register spills!
  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and must not be
  /// accessed through any other live reference during the call. The running CPU must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  #[allow(unsafe_code)]
  unsafe fn fill_trans_avx512_vec(
    dp: *mut u32,
    len: usize,
    s512: core::arch::x86_64::__m512i,
    inv512: core::arch::x86_64::__m512i,
  ) {
    use core::arch::x86_64::{
      _mm256_loadu_si256, _mm256_mask_storeu_epi32, _mm256_maskz_loadu_epi32, _mm256_storeu_si256, _mm512_add_epi16, _mm512_cvtepu8_epi16,
      _mm512_cvtusepi16_epi8, _mm512_mullo_epi16, _mm512_srli_epi16,
    };
    let mut p = dp;
    let mut rem = len;
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      while rem >= 16 {
        let dl = _mm512_cvtepu8_epi16(_mm256_loadu_si256(p.cast()));
        let dh = _mm512_cvtepu8_epi16(_mm256_loadu_si256(p.add(8).cast()));
        let ol = _mm512_add_epi16(s512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(dl, inv512)));
        let oh = _mm512_add_epi16(s512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(dh, inv512)));
        _mm256_storeu_si256(p.cast(), _mm512_cvtusepi16_epi8(ol));
        _mm256_storeu_si256(p.add(8).cast(), _mm512_cvtusepi16_epi8(oh));
        p = p.add(16);
        rem -= 16;
      }
      if rem >= 8 {
        let dl = _mm512_cvtepu8_epi16(_mm256_loadu_si256(p.cast()));
        let ol = _mm512_add_epi16(s512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(dl, inv512)));
        _mm256_storeu_si256(p.cast(), _mm512_cvtusepi16_epi8(ol));
        p = p.add(8);
        rem -= 8;
      }
      if rem > 0 {
        let k = ((1u32 << rem) - 1) as u8;
        let dl = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi32(k, p.cast()));
        let ol = _mm512_add_epi16(s512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(dl, inv512)));
        _mm256_mask_storeu_epi32(p.cast(), k, _mm512_cvtusepi16_epi8(ol));
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[cold]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and must not be
  /// accessed through any other live reference during the call. The running CPU must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  #[allow(unsafe_code)]
  unsafe fn fill_partial_avx512(dp: *mut u32, len: usize, ca: u32, rb_src: u32, ga_src: u32) {
    use core::arch::x86_64::{_mm256_set1_epi32, _mm512_cvtepu8_epi16, _mm512_set1_epi16};
    let s_rb = crate::simd::div255_round_pair(rb_src, ca);
    let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
    let full_px = s_rb | s_ga_hi;
    if full_px == 0 {
      return;
    }
    let s512 = _mm512_cvtepu8_epi16(_mm256_set1_epi32(full_px as i32));
    let inv512 = _mm512_set1_epi16(256 - ((full_px >> 24) & 0xff) as i16);
    // SAFETY: same `dp..dp.add(len)` contract as this function; identical target features.
    unsafe {
      Self::fill_trans_avx512_vec(dp, len, s512, inv512);
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place) and `row_px_ptr..row_px_ptr.add(w)` must be one valid writable
  /// pixel row not accessed through any other live reference during the call. The running CPU must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_solid_sorted_slab_avx512<const OPAQUE: bool>(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    w: usize,
    full_px_sa: u64,
    rb_ga: u64,
  ) -> (usize, usize) {
    use core::arch::x86_64::{
      _mm256_set1_epi32, _mm512_cvtepu8_epi16, _mm512_set1_epi16, _mm512_set1_epi32, _mm_add_epi16, _mm_cvtepu8_epi16, _mm_cvtsi128_si32,
      _mm_cvtsi32_si128, _mm_cvtusepi16_epi8, _mm_mulhi_epu16, _mm_mullo_epi16, _mm_set1_epi16, _mm_srli_epi16, _mm_sub_epi16,
    };
    // Sort BEFORE loading SIMD constants so outlined `sort_slab_cells_9_16` never
    // spills XMM/ZMM registers across the call boundary!
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x_avx512(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let rb_src = rb_ga as u32;
    let ga_src = (rb_ga >> 32) as u32;
    let rgba_src = rb_src | (ga_src << 8);
    let full_px = full_px_sa as u32;
    let src_u16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(rgba_src as i32));
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    let v512 = _mm512_set1_epi32(full_px as i32);
    let s512 = _mm512_cvtepu8_epi16(_mm256_set1_epi32(full_px as i32));
    let inv512 = _mm512_set1_epi16(256 - ((full_px >> 24) & 0xff) as i16);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if OPAQUE {
          Self::fill_opaque_avx512_vec($dp, $len, v512);
        } else if full_px != 0 {
          Self::fill_trans_avx512_vec($dp, $len, s512, inv512);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        Self::fill_partial_avx512($dp, $len, $ca, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let d = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(*$dst_px as i32));
        let ca_v = _mm_set1_epi16($ca as i16);
        let s = _mm_srli_epi16::<7>(_mm_mulhi_epu16(_mm_add_epi16(_mm_mullo_epi16(src_u16, ca_v), c127), c8081));
        let d_att = _mm_srli_epi16::<8>(_mm_mullo_epi16(d, _mm_sub_epi16(c256, ca_v)));
        *$dst_px = _mm_cvtsi128_si32(_mm_cvtusepi16_epi8(_mm_add_epi16(s, d_att))) as u32;
      }};
    }
    sweep_row_solid_sorted_slab_body!(row_ptr, row_len, row_px_ptr, w, full_px_sa, rb_ga, OPAQUE, fill_full, fill_partial, blend_edge_px)
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row. The running CPU must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_solid_scatter_slab_avx512<const OPAQUE: bool>(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    ctx: &ScatterSolidCtx<'_>,
  ) -> (usize, usize) {
    use core::arch::x86_64::{
      _mm256_set1_epi32, _mm512_cvtepu8_epi16, _mm512_set1_epi16, _mm512_set1_epi32, _mm_add_epi16, _mm_cvtepu8_epi16, _mm_cvtsi128_si32,
      _mm_cvtsi32_si128, _mm_cvtusepi16_epi8, _mm_mulhi_epu16, _mm_mullo_epi16, _mm_set1_epi16, _mm_srli_epi16, _mm_sub_epi16,
    };
    let rb_src = ctx.rb_src;
    let ga_src = ctx.ga_src;
    let rgba_src = rb_src | (ga_src << 8);
    let full_px = ctx.full_px;
    let src_u16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(rgba_src as i32));
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    let v512 = _mm512_set1_epi32(full_px as i32);
    let s512 = _mm512_cvtepu8_epi16(_mm256_set1_epi32(full_px as i32));
    let inv512 = _mm512_set1_epi16(256 - ((full_px >> 24) & 0xff) as i16);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if OPAQUE {
          Self::fill_opaque_avx512_vec($dp, $len, v512);
        } else if full_px != 0 {
          Self::fill_trans_avx512_vec($dp, $len, s512, inv512);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        Self::fill_partial_avx512($dp, $len, $ca, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let ca_v = _mm_set1_epi16($ca as i16);
        let s = _mm_srli_epi16::<7>(_mm_mulhi_epu16(_mm_add_epi16(_mm_mullo_epi16(src_u16, ca_v), c127), c8081));
        let d = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(*$dst_px as i32));
        let d_att = _mm_srli_epi16::<8>(_mm_mullo_epi16(d, _mm_sub_epi16(c256, ca_v)));
        *$dst_px = _mm_cvtsi128_si32(_mm_cvtusepi16_epi8(_mm_add_epi16(s, d_att))) as u32;
      }};
    }
    sweep_row_solid_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, ctx, OPAQUE, fill_full, fill_partial, blend_edge_px)
  }

  /// Hoisted AVX-512 solid `(NonZero, antialias)` sweep across `y0..=y1` on
  /// the flat `SlabCell` slab: compact L1i-hot outer loop + zero-spill
  /// same-`#[target_feature]` sorted/scatter helpers, zero per-span CPUID!
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  #[allow(clippy::too_many_arguments)]
  fn sweep_solid_nz_aa_slab_avx512<const OPAQUE: bool>(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    full_px: u32,
    sa: u32,
    rb_src: u32,
    ga_src: u32,
    track_rows: bool,

    on_row: &mut dyn FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    use core::arch::x86_64::{
      _mm256_set1_epi32, _mm512_cvtepu8_epi16, _mm512_set1_epi16, _mm512_set1_epi32, _mm_add_epi16, _mm_cvtepu8_epi16, _mm_cvtsi128_si32,
      _mm_cvtsi32_si128, _mm_cvtusepi16_epi8, _mm_mulhi_epu16, _mm_mullo_epi16, _mm_set1_epi16, _mm_srli_epi16, _mm_sub_epi16,
    };
    let rgba_src = rb_src | (ga_src << 8);
    let src_u16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(rgba_src as i32));
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    let v512 = _mm512_set1_epi32(full_px as i32);
    let s512 = _mm512_cvtepu8_epi16(_mm256_set1_epi32(full_px as i32));
    let inv512 = _mm512_set1_epi16(256 - ((full_px >> 24) & 0xff) as i16);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if OPAQUE {
          Self::fill_opaque_avx512_vec($dp, $len, v512);
        } else if full_px != 0 {
          Self::fill_trans_avx512_vec($dp, $len, s512, inv512);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        Self::fill_partial_avx512($dp, $len, $ca, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let d = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(*$dst_px as i32));
        let ca_v = _mm_set1_epi16($ca as i16);
        let s = _mm_srli_epi16::<7>(_mm_mulhi_epu16(_mm_add_epi16(_mm_mullo_epi16(src_u16, ca_v), c127), c8081));
        let d_att = _mm_srli_epi16::<8>(_mm_mullo_epi16(d, _mm_sub_epi16(c256, ca_v)));
        *$dst_px = _mm_cvtsi128_si32(_mm_cvtusepi16_epi8(_mm_add_epi16(s, d_att))) as u32;
      }};
    }
    sweep_solid_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      full_px,
      sa,
      rb_src,
      ga_src,
      on_row,
      OPAQUE,
      track_rows,
      fill_full,
      fill_partial,
      blend_edge_px,
      sweep_row_solid_sorted_slab_avx512,
      sweep_row_solid_scatter_slab_avx512
    )
  }

  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[target_feature(enable = "avx2")]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and must not be
  /// accessed through any other live reference during the call. The running CPU must support AVX2 (checked by `use_avx2()`).
  #[allow(unsafe_code)]
  unsafe fn fill_opaque_avx2(dp: *mut u32, len: usize, full_px: u32) {
    use core::arch::x86_64::{_mm256_castsi256_si128, _mm256_set1_epi32, _mm256_storeu_si256, _mm_storeu_si128};
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      if len >= 8 {
        let v256 = _mm256_set1_epi32(full_px as i32);
        let mut i = 0usize;
        while i + 8 <= len {
          _mm256_storeu_si256(dp.add(i).cast(), v256);
          i += 8;
        }
        if i < len {
          _mm256_storeu_si256(dp.add(len - 8).cast(), v256);
        }
      } else if len >= 4 {
        let v128 = _mm256_castsi256_si128(_mm256_set1_epi32(full_px as i32));
        _mm_storeu_si128(dp.cast(), v128);
        _mm_storeu_si128(dp.add(len - 4).cast(), v128);
      } else {
        let mut i = 0usize;
        while i < len {
          *dp.add(i) = full_px;
          i += 1;
        }
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and must not be
  /// accessed through any other live reference during the call. The running CPU must support AVX2 (checked by `use_avx2()`).
  #[allow(unsafe_code)]
  unsafe fn fill_trans_avx2(dp: *mut u32, len: usize, full_px: u32) {
    use core::arch::x86_64::{
      _mm256_add_epi16, _mm256_castsi256_si128, _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_mullo_epi16,
      _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_setr_epi16, _mm256_srli_epi16, _mm256_storeu_si256,
    };
    if full_px == 0 {
      return;
    }
    let mut p = dp;
    let mut rem = len;
    let s_rb = full_px & 0x00ff_00ff;
    let s_ga_hi = full_px & 0xff00_ff00;
    let inv1_u = 256u32.wrapping_sub(full_px >> 24);
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      if rem >= 8 {
        let sr = (full_px & 0xff) as i16;
        let sg = ((full_px >> 8) & 0xff) as i16;
        let sb = ((full_px >> 16) & 0xff) as i16;
        let sa_i = ((full_px >> 24) & 0xff) as i16;
        let s256 = _mm256_setr_epi16(sr, sg, sb, sa_i, sr, sg, sb, sa_i, sr, sg, sb, sa_i, sr, sg, sb, sa_i);
        let inv256 = _mm256_set1_epi16(256 - sa_i);
        while rem >= 8 {
          let d = _mm256_loadu_si256(p.cast());
          let dl = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(d));
          let dh = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(d, 1));
          let ol = _mm256_add_epi16(s256, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(dl, inv256)));
          let oh = _mm256_add_epi16(s256, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(dh, inv256)));
          let out = _mm256_permute4x64_epi64(_mm256_packus_epi16(ol, oh), 0xD8);
          _mm256_storeu_si256(p.cast(), out);
          p = p.add(8);
          rem -= 8;
        }
      }
      while rem > 0 {
        *p = crate::simd::blend_over_premult_swar(*p, s_rb, s_ga_hi, inv1_u);
        p = p.add(1);
        rem -= 1;
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[cold]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and must not be
  /// accessed through any other live reference during the call. The running CPU must support AVX2 (checked by `use_avx2()`).
  #[allow(unsafe_code)]
  unsafe fn fill_partial_avx2(dp: *mut u32, len: usize, ca: u32, rb_src: u32, ga_src: u32) {
    let s_rb = crate::simd::div255_round_pair(rb_src, ca);
    let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
    // SAFETY: same `dp..dp.add(len)` contract as this function (and same target features).
    unsafe {
      Self::fill_trans_avx2(dp, len, s_rb | s_ga_hi);
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place) and `row_px_ptr..row_px_ptr.add(w)` must be one valid writable
  /// pixel row not accessed through any other live reference during the call. The running CPU must support AVX2 (checked by `use_avx2()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_solid_sorted_slab_avx2<const OPAQUE: bool>(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    w: usize,
    full_px_sa: u64,
    rb_ga: u64,
  ) -> (usize, usize) {
    use core::arch::x86_64::{
      _mm_add_epi16, _mm_cvtepu8_epi16, _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_mulhi_epu16, _mm_mullo_epi16, _mm_packus_epi16,
      _mm_set1_epi16, _mm_srli_epi16, _mm_sub_epi16,
    };
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let rb_src = rb_ga as u32;
    let ga_src = (rb_ga >> 32) as u32;
    let rgba_src = rb_src | (ga_src << 8);
    let src_u16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(rgba_src as i32));
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if OPAQUE {
          Self::fill_opaque_avx2($dp, $len, full_px_sa as u32);
        } else {
          Self::fill_trans_avx2($dp, $len, full_px_sa as u32);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        Self::fill_partial_avx2($dp, $len, $ca, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let ca_v = _mm_set1_epi16($ca as i16);
        let s = _mm_srli_epi16::<7>(_mm_mulhi_epu16(_mm_add_epi16(_mm_mullo_epi16(src_u16, ca_v), c127), c8081));
        let d = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(*$dst_px as i32));
        let d_att = _mm_srli_epi16::<8>(_mm_mullo_epi16(d, _mm_sub_epi16(c256, ca_v)));
        let sum = _mm_add_epi16(s, d_att);
        *$dst_px = _mm_cvtsi128_si32(_mm_packus_epi16(sum, sum)) as u32;
      }};
    }
    sweep_row_solid_sorted_slab_body!(row_ptr, row_len, row_px_ptr, w, full_px_sa, rb_ga, OPAQUE, fill_full, fill_partial, blend_edge_px)
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row. The running CPU must support AVX2 (checked by `use_avx2()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_solid_scatter_slab_avx2<const OPAQUE: bool>(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    ctx: &ScatterSolidCtx<'_>,
  ) -> (usize, usize) {
    use core::arch::x86_64::{
      _mm_add_epi16, _mm_cvtepu8_epi16, _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_mulhi_epu16, _mm_mullo_epi16, _mm_packus_epi16,
      _mm_set1_epi16, _mm_srli_epi16, _mm_sub_epi16,
    };
    let rb_src = ctx.rb_src;
    let ga_src = ctx.ga_src;
    let rgba_src = rb_src | (ga_src << 8);
    let src_u16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(rgba_src as i32));
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if OPAQUE {
          Self::fill_opaque_avx2($dp, $len, ctx.full_px);
        } else {
          Self::fill_trans_avx2($dp, $len, ctx.full_px);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        Self::fill_partial_avx2($dp, $len, $ca, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let ca_v = _mm_set1_epi16($ca as i16);
        let s = _mm_srli_epi16::<7>(_mm_mulhi_epu16(_mm_add_epi16(_mm_mullo_epi16(src_u16, ca_v), c127), c8081));
        let d = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(*$dst_px as i32));
        let d_att = _mm_srli_epi16::<8>(_mm_mullo_epi16(d, _mm_sub_epi16(c256, ca_v)));
        let sum = _mm_add_epi16(s, d_att);
        *$dst_px = _mm_cvtsi128_si32(_mm_packus_epi16(sum, sum)) as u32;
      }};
    }
    sweep_row_solid_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, ctx, OPAQUE, fill_full, fill_partial, blend_edge_px)
  }

  /// Hoisted AVX2 solid `(NonZero, antialias)` sweep across `y0..=y1` on the
  /// flat `SlabCell` slab.
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  #[allow(clippy::too_many_arguments)]
  fn sweep_solid_nz_aa_slab_avx2<const OPAQUE: bool>(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    full_px: u32,
    sa: u32,
    rb_src: u32,
    ga_src: u32,
    track_rows: bool,

    on_row: &mut dyn FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    use core::arch::x86_64::{
      _mm_add_epi16, _mm_cvtepu8_epi16, _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_mulhi_epu16, _mm_mullo_epi16, _mm_packus_epi16,
      _mm_set1_epi16, _mm_srli_epi16, _mm_sub_epi16,
    };
    let rgba_src = rb_src | (ga_src << 8);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if OPAQUE {
          Self::fill_opaque_avx2($dp, $len, full_px);
        } else {
          Self::fill_trans_avx2($dp, $len, full_px);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        Self::fill_partial_avx2($dp, $len, $ca, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let src_u16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(rgba_src as i32));
        let ca_v = _mm_set1_epi16($ca as i16);
        let s = _mm_srli_epi16::<7>(_mm_mulhi_epu16(
          _mm_add_epi16(_mm_mullo_epi16(src_u16, ca_v), _mm_set1_epi16(127)),
          _mm_set1_epi16(0x8081u16 as i16),
        ));
        let d = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(*$dst_px as i32));
        let d_att = _mm_srli_epi16::<8>(_mm_mullo_epi16(d, _mm_sub_epi16(_mm_set1_epi16(256), ca_v)));
        let sum = _mm_add_epi16(s, d_att);
        *$dst_px = _mm_cvtsi128_si32(_mm_packus_epi16(sum, sum)) as u32;
      }};
    }
    sweep_solid_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      full_px,
      sa,
      rb_src,
      ga_src,
      on_row,
      OPAQUE,
      track_rows,
      fill_full,
      fill_partial,
      blend_edge_px,
      sweep_row_solid_sorted_slab_avx2,
      sweep_row_solid_scatter_slab_avx2
    )
  }

  #[cfg(target_arch = "aarch64")]
  #[inline]
  #[target_feature(enable = "neon")]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and must not be
  /// accessed through any other live reference during the call. NEON must be available (architecturally mandatory on aarch64).
  #[allow(unsafe_code)]
  unsafe fn fill_opaque_neon(dp: *mut u32, len: usize, full_px: u32) {
    use core::arch::aarch64::{vdupq_n_u32, vst1q_u32};
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      if len >= 16 {
        let color4 = vdupq_n_u32(full_px);
        let mut i = 0usize;
        while i + 16 <= len {
          vst1q_u32(dp.add(i), color4);
          vst1q_u32(dp.add(i + 4), color4);
          vst1q_u32(dp.add(i + 8), color4);
          vst1q_u32(dp.add(i + 12), color4);
          i += 16;
        }
        if i + 8 <= len {
          vst1q_u32(dp.add(i), color4);
          vst1q_u32(dp.add(i + 4), color4);
          i += 8;
        }
        if i < len {
          vst1q_u32(dp.add(len - 8), color4);
          vst1q_u32(dp.add(len - 4), color4);
        }
      } else if len >= 8 {
        let color4 = vdupq_n_u32(full_px);
        vst1q_u32(dp, color4);
        vst1q_u32(dp.add(4), color4);
        vst1q_u32(dp.add(len - 8), color4);
        vst1q_u32(dp.add(len - 4), color4);
      } else if len >= 4 {
        let color4 = vdupq_n_u32(full_px);
        vst1q_u32(dp, color4);
        vst1q_u32(dp.add(len - 4), color4);
      } else {
        let mut i = 0usize;
        while i < len {
          *dp.add(i) = full_px;
          i += 1;
        }
      }
    }
  }

  #[cfg(target_arch = "aarch64")]
  #[inline]
  #[target_feature(enable = "neon")]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and must not be
  /// accessed through any other live reference during the call. NEON must be available (architecturally mandatory on aarch64).
  #[allow(unsafe_code)]
  unsafe fn fill_trans_neon(dp: *mut u32, len: usize, full_px: u32) {
    use core::arch::aarch64::{
      vdupq_n_u32, vdupq_n_u8, vget_low_u8, vld1q_u8, vmull_high_u8, vmull_u8, vqaddq_u8, vreinterpretq_u8_u32, vshrn_high_n_u16,
      vshrn_n_u16, vst1q_u8,
    };
    if full_px == 0 {
      return;
    }
    let mut p = dp;
    let mut rem = len;
    let sa_full = full_px >> 24;
    let s_rb = full_px & 0x00ff_00ff;
    let s_ga_hi = full_px & 0xff00_ff00;
    let inv1_u = 256u32.wrapping_sub(sa_full);
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      if rem >= 4 {
        let src16 = vreinterpretq_u8_u32(vdupq_n_u32(full_px));
        let inv1 = vdupq_n_u8(inv1_u as u8);
        let inv1_lo = vget_low_u8(inv1);
        while rem >= 8 {
          let d0 = vld1q_u8(p.cast());
          let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), inv1_lo)), vmull_high_u8(d0, inv1));
          vst1q_u8(p.cast(), vqaddq_u8(src16, a0));
          let d1 = vld1q_u8(p.add(4).cast());
          let a1 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d1), inv1_lo)), vmull_high_u8(d1, inv1));
          vst1q_u8(p.add(4).cast(), vqaddq_u8(src16, a1));
          p = p.add(8);
          rem -= 8;
        }
        if rem >= 4 {
          let d0 = vld1q_u8(p.cast());
          let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), inv1_lo)), vmull_high_u8(d0, inv1));
          vst1q_u8(p.cast(), vqaddq_u8(src16, a0));
          p = p.add(4);
          rem -= 4;
        }
      }
      while rem > 0 {
        *p = crate::simd::blend_over_premult_swar(*p, s_rb, s_ga_hi, inv1_u);
        p = p.add(1);
        rem -= 1;
      }
    }
  }

  #[cfg(target_arch = "aarch64")]
  #[cold]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and must not be
  /// accessed through any other live reference during the call. NEON must be available (architecturally mandatory on aarch64).
  #[allow(unsafe_code)]
  unsafe fn fill_partial_neon(dp: *mut u32, len: usize, ca: u32, rb_src: u32, ga_src: u32) {
    let s_rb = crate::simd::div255_round_pair(rb_src, ca);
    let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
    // SAFETY: same `dp..dp.add(len)` contract as this function (and same target features).
    unsafe {
      Self::fill_trans_neon(dp, len, s_rb | s_ga_hi);
    }
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place) and `row_px_ptr..row_px_ptr.add(w)` must be one valid writable
  /// pixel row not accessed through any other live reference during the call. NEON must be available (architecturally mandatory on aarch64).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_solid_sorted_slab_neon<const OPAQUE: bool>(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    w: usize,
    full_px_sa: u64,
    rb_ga: u64,
  ) -> (usize, usize) {
    use core::arch::aarch64::{
      vadd_u16, vcombine_u16, vdup_n_u16, vdup_n_u32, vget_lane_u32, vget_low_u16, vmovl_u8, vmul_u16, vqmovn_u16, vreinterpret_u32_u8,
      vreinterpret_u8_u32, vrshr_n_u16, vrsra_n_u16, vshr_n_u16, vsub_u16,
    };
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let rb_src = rb_ga as u32;
    let ga_src = (rb_ga >> 32) as u32;
    let rgba_src = rb_src | (ga_src << 8);
    let src_u16 = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(rgba_src))));
    let c256 = vdup_n_u16(256);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if OPAQUE {
          Self::fill_opaque_neon($dp, $len, full_px_sa as u32);
        } else {
          Self::fill_trans_neon($dp, $len, full_px_sa as u32);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        Self::fill_partial_neon($dp, $len, $ca, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let ca_v = vdup_n_u16($ca as u16);
        let prod = vmul_u16(src_u16, ca_v);
        let s = vrshr_n_u16::<8>(vrsra_n_u16::<8>(prod, prod));
        let d = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(*$dst_px))));
        let d_att = vshr_n_u16::<8>(vmul_u16(d, vsub_u16(c256, ca_v)));
        let sum = vadd_u16(s, d_att);
        let out = vqmovn_u16(vcombine_u16(sum, sum));
        *$dst_px = vget_lane_u32::<0>(vreinterpret_u32_u8(out));
      }};
    }
    sweep_row_solid_sorted_slab_body!(row_ptr, row_len, row_px_ptr, w, full_px_sa, rb_ga, OPAQUE, fill_full, fill_partial, blend_edge_px)
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row. NEON must be available (architecturally mandatory on aarch64).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_solid_scatter_slab_neon<const OPAQUE: bool>(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    ctx: &ScatterSolidCtx<'_>,
  ) -> (usize, usize) {
    use core::arch::aarch64::{
      vadd_u16, vcombine_u16, vdup_n_u16, vdup_n_u32, vget_lane_u32, vget_low_u16, vmovl_u8, vmul_u16, vqmovn_u16, vreinterpret_u32_u8,
      vreinterpret_u8_u32, vrshr_n_u16, vrsra_n_u16, vshr_n_u16, vsub_u16,
    };
    let rb_src = ctx.rb_src;
    let ga_src = ctx.ga_src;
    let rgba_src = rb_src | (ga_src << 8);
    let src_u16 = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(rgba_src))));
    let c256 = vdup_n_u16(256);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if OPAQUE {
          Self::fill_opaque_neon($dp, $len, ctx.full_px);
        } else {
          Self::fill_trans_neon($dp, $len, ctx.full_px);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        Self::fill_partial_neon($dp, $len, $ca, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let ca_v = vdup_n_u16($ca as u16);
        let prod = vmul_u16(src_u16, ca_v);
        let s = vrshr_n_u16::<8>(vrsra_n_u16::<8>(prod, prod));
        let d = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(*$dst_px))));
        let d_att = vshr_n_u16::<8>(vmul_u16(d, vsub_u16(c256, ca_v)));
        let sum = vadd_u16(s, d_att);
        let out = vqmovn_u16(vcombine_u16(sum, sum));
        *$dst_px = vget_lane_u32::<0>(vreinterpret_u32_u8(out));
      }};
    }
    sweep_row_solid_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, ctx, OPAQUE, fill_full, fill_partial, blend_edge_px)
  }

  /// Hoisted ARM64 NEON solid `(NonZero, antialias)` sweep across `y0..=y1` on
  /// the flat `SlabCell` slab.
  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  #[allow(clippy::too_many_arguments)]
  fn sweep_solid_nz_aa_slab_neon<const OPAQUE: bool>(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    full_px: u32,
    sa: u32,
    rb_src: u32,
    ga_src: u32,
    track_rows: bool,

    on_row: &mut dyn FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    use core::arch::aarch64::{
      vadd_u16, vcombine_u16, vdup_n_u16, vdup_n_u32, vget_lane_u32, vget_low_u16, vmovl_u8, vmul_u16, vqmovn_u16, vreinterpret_u32_u8,
      vreinterpret_u8_u32, vrshr_n_u16, vrsra_n_u16, vshr_n_u16, vsub_u16,
    };
    let rgba_src = rb_src | (ga_src << 8);
    let src_u16 = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(rgba_src))));
    let c256 = vdup_n_u16(256);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if OPAQUE {
          Self::fill_opaque_neon($dp, $len, full_px);
        } else {
          Self::fill_trans_neon($dp, $len, full_px);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        Self::fill_partial_neon($dp, $len, $ca, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let d = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(*$dst_px))));
        let ca_v = vdup_n_u16($ca as u16);
        let prod = vmul_u16(src_u16, ca_v);
        let s = vrshr_n_u16::<8>(vrsra_n_u16::<8>(prod, prod));
        let d_att = vshr_n_u16::<8>(vmul_u16(d, vsub_u16(c256, ca_v)));
        let sum = vadd_u16(s, d_att);
        let out = vqmovn_u16(vcombine_u16(sum, sum));
        *$dst_px = vget_lane_u32::<0>(vreinterpret_u32_u8(out));
      }};
    }
    sweep_solid_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      full_px,
      sa,
      rb_src,
      ga_src,
      on_row,
      OPAQUE,
      track_rows,
      fill_full,
      fill_partial,
      blend_edge_px,
      sweep_row_solid_sorted_slab_neon,
      sweep_row_solid_scatter_slab_neon
    )
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and must not be
  /// accessed through any other live reference during the call.
  #[allow(unsafe_code)]
  unsafe fn fill_opaque_wasm(dp: *mut u32, len: usize, full_px: u32) {
    use core::arch::wasm32::{u32x4_splat, v128, v128_store};
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      if len >= 16 {
        let color4 = u32x4_splat(full_px);
        let mut i = 0usize;
        while i + 16 <= len {
          let p = dp.add(i);
          v128_store(p.cast::<v128>(), color4);
          v128_store(p.add(4).cast::<v128>(), color4);
          v128_store(p.add(8).cast::<v128>(), color4);
          v128_store(p.add(12).cast::<v128>(), color4);
          i += 16;
        }
        if i + 8 <= len {
          let p = dp.add(i);
          v128_store(p.cast::<v128>(), color4);
          v128_store(p.add(4).cast::<v128>(), color4);
          i += 8;
        }
        if i < len {
          v128_store(dp.add(len - 8).cast::<v128>(), color4);
          v128_store(dp.add(len - 4).cast::<v128>(), color4);
        }
      } else if len >= 8 {
        let color4 = u32x4_splat(full_px);
        v128_store(dp.cast::<v128>(), color4);
        v128_store(dp.add(4).cast::<v128>(), color4);
        v128_store(dp.add(len - 8).cast::<v128>(), color4);
        v128_store(dp.add(len - 4).cast::<v128>(), color4);
      } else if len >= 4 {
        let color4 = u32x4_splat(full_px);
        v128_store(dp.cast::<v128>(), color4);
        v128_store(dp.add(len - 4).cast::<v128>(), color4);
      } else {
        let mut i = 0usize;
        while i < len {
          *dp.add(i) = full_px;
          i += 1;
        }
      }
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and must not be
  /// accessed through any other live reference during the call.
  #[allow(unsafe_code)]
  unsafe fn fill_trans_wasm(dp: *mut u32, len: usize, full_px: u32) {
    use core::arch::wasm32::{
      u16x8_extmul_high_u8x16, u16x8_extmul_low_u8x16, u16x8_shr, u32x4_splat, u8x16_add_sat, u8x16_narrow_i16x8, u8x16_splat, v128, v128_load,
      v128_store,
    };
    if full_px == 0 {
      return;
    }
    let mut p = dp;
    let mut rem = len;
    let sa_full = full_px >> 24;
    let s_rb = full_px & 0x00ff_00ff;
    let s_ga_hi = full_px & 0xff00_ff00;
    let inv1_u = 256u32.wrapping_sub(sa_full);
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      if rem >= 4 && sa_full != 0 {
        let src16 = u32x4_splat(full_px);
        let inv1 = u8x16_splat(inv1_u as u8);
        while rem >= 8 {
          let d0 = v128_load(p.cast::<v128>());
          let d1 = v128_load(p.add(4).cast::<v128>());
          let a0 = u8x16_narrow_i16x8(u16x8_shr(u16x8_extmul_low_u8x16(d0, inv1), 8), u16x8_shr(u16x8_extmul_high_u8x16(d0, inv1), 8));
          let a1 = u8x16_narrow_i16x8(u16x8_shr(u16x8_extmul_low_u8x16(d1, inv1), 8), u16x8_shr(u16x8_extmul_high_u8x16(d1, inv1), 8));
          v128_store(p.cast::<v128>(), u8x16_add_sat(src16, a0));
          v128_store(p.add(4).cast::<v128>(), u8x16_add_sat(src16, a1));
          p = p.add(8);
          rem -= 8;
        }
        if rem >= 4 {
          let d0 = v128_load(p.cast::<v128>());
          let a0 = u8x16_narrow_i16x8(u16x8_shr(u16x8_extmul_low_u8x16(d0, inv1), 8), u16x8_shr(u16x8_extmul_high_u8x16(d0, inv1), 8));
          v128_store(p.cast::<v128>(), u8x16_add_sat(src16, a0));
          p = p.add(4);
          rem -= 4;
        }
      }
      while rem > 0 {
        *p = crate::simd::blend_over_premult_swar(*p, s_rb, s_ga_hi, inv1_u);
        p = p.add(1);
        rem -= 1;
      }
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[cold]
  #[inline(never)]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and must not be
  /// accessed through any other live reference during the call.
  #[allow(unsafe_code)]
  unsafe fn fill_partial_wasm(dp: *mut u32, len: usize, ca: u32, rb_src: u32, ga_src: u32) {
    let s_rb = crate::simd::div255_round_pair(rb_src, ca);
    let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
    // SAFETY: same `dp..dp.add(len)` contract as this function (and same target features).
    unsafe {
      Self::fill_trans_wasm(dp, len, s_rb | s_ga_hi);
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place) and `row_px_ptr..row_px_ptr.add(w)` must be one valid writable
  /// pixel row not accessed through any other live reference during the call.
  #[allow(unsafe_code)]
  unsafe fn sweep_row_solid_sorted_slab_wasm<const OPAQUE: bool>(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    w: usize,
    full_px_sa: u64,
    rb_ga: u64,
  ) -> (usize, usize) {
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let rb_src = rb_ga as u32;
    let ga_src = (rb_ga >> 32) as u32;
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if OPAQUE {
          Self::fill_opaque_wasm($dp, $len, full_px_sa as u32);
        } else {
          Self::fill_trans_wasm($dp, $len, full_px_sa as u32);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        Self::fill_partial_wasm($dp, $len, $ca, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let s_rb = crate::simd::div255_round_pair(rb_src, $ca);
        let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, $ca);
        *$dst_px = crate::simd::blend_over_premult_swar(*$dst_px, s_rb, s_ga_hi, 256 - $ca);
      }};
    }
    sweep_row_solid_sorted_slab_body!(row_ptr, row_len, row_px_ptr, w, full_px_sa, rb_ga, OPAQUE, fill_full, fill_partial, blend_edge_px)
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row.
  #[allow(unsafe_code)]
  unsafe fn sweep_row_solid_scatter_slab_wasm<const OPAQUE: bool>(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    ctx: &ScatterSolidCtx<'_>,
  ) -> (usize, usize) {
    let rb_src = ctx.rb_src;
    let ga_src = ctx.ga_src;
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if OPAQUE {
          Self::fill_opaque_wasm($dp, $len, ctx.full_px);
        } else {
          Self::fill_trans_wasm($dp, $len, ctx.full_px);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        Self::fill_partial_wasm($dp, $len, $ca, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let s_rb = crate::simd::div255_round_pair(rb_src, $ca);
        let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, $ca);
        *$dst_px = crate::simd::blend_over_premult_swar(*$dst_px, s_rb, s_ga_hi, 256 - $ca);
      }};
    }
    sweep_row_solid_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, ctx, OPAQUE, fill_full, fill_partial, blend_edge_px)
  }

  /// Hoisted WASM `simd128` solid `(NonZero, antialias)` sweep across `y0..=y1`
  /// on the flat `SlabCell` slab.
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn sweep_solid_nz_aa_slab_wasm<const OPAQUE: bool>(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    full_px: u32,
    sa: u32,
    rb_src: u32,
    ga_src: u32,
    track_rows: bool,

    on_row: &mut dyn FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if OPAQUE {
          Self::fill_opaque_wasm($dp, $len, full_px);
        } else {
          Self::fill_trans_wasm($dp, $len, full_px);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        Self::fill_partial_wasm($dp, $len, $ca, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let s_rb = crate::simd::div255_round_pair(rb_src, $ca);
        let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, $ca);
        *$dst_px = crate::simd::blend_over_premult_swar(*$dst_px, s_rb, s_ga_hi, 256 - $ca);
      }};
    }
    sweep_solid_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      full_px,
      sa,
      rb_src,
      ga_src,
      on_row,
      OPAQUE,
      track_rows,
      fill_full,
      fill_partial,
      blend_edge_px,
      sweep_row_solid_sorted_slab_wasm,
      sweep_row_solid_scatter_slab_wasm
    )
  }

  /// Stores `full_px` across `dp..dp.add(len)` using runtime-detected ARMv7 NEON `vst1.32`
  /// (16 pixels = 64 bytes/iter, 4-pixel tail, then scalar tail).
  ///
  /// # Safety
  /// Caller must have verified runtime ARMv7 NEON support (`arm32_has_neon()`)
  /// and that `dp..dp.add(len)` is valid writable memory.
  #[cfg(target_arch = "arm")]
  #[inline(never)]
  #[allow(unsafe_code)]
  unsafe fn fill_opaque_16_arm32_neon(mut dp: *mut u32, mut len: usize, full_px: u32) {
    // SAFETY: caller verified NEON support and `dp..dp.add(len)` is valid writable memory.
    // Touches only caller-saved AAPCS scratch registers `d0..d3` (`q0..q1`), never callee-saved `d8..d15`.
    unsafe {
      if len >= 4 {
        // Miri model of the asm below: while `len >= 16`, two 32-byte `vst1` (post-increment);
        // then while `len >= 4`, one 16-byte `vst1`. Leaves `len = len0 % 4` and
        // `dp = dp0 + (len0 - len0 % 4)`. Extent: `dp0..dp0 + 4*(len0 - len0 % 4)` bytes.
        #[cfg(miri)]
        {
          use crate::renderer::cpu::neon32_model as m;
          m::hit(0, "fill_opaque_16_arm32_neon");
          let q = m::vdup32_q(full_px);
          while len >= 16 {
            for _ in 0..4 {
              m::vst1_q(dp.cast::<u8>(), q);
              dp = dp.wrapping_add(4);
            }
            len -= 16;
          }
          while len >= 4 {
            m::vst1_q(dp.cast::<u8>(), q);
            dp = dp.wrapping_add(4);
            len -= 4;
          }
        }
        #[cfg(not(miri))]
        core::arch::asm!(
          ".fpu neon",
          "vdup.32 q0, {px}",
          "vmov q1, q0",
          "cmp {rem}, #16",
          "blo 3f",
          "2:",
          "vst1.32 {{d0, d1, d2, d3}}, [{p}]!",
          "vst1.32 {{d0, d1, d2, d3}}, [{p}]!",
          "subs {rem}, {rem}, #16",
          "cmp {rem}, #16",
          "bhs 2b",
          "3:",
          "cmp {rem}, #4",
          "blo 5f",
          "4:",
          "vst1.32 {{d0, d1}}, [{p}]!",
          "subs {rem}, {rem}, #4",
          "cmp {rem}, #4",
          "bhs 4b",
          "5:",
          ".fpu vfpv3-d16",
          p = inout(reg) dp,
          rem = inout(reg) len,
          px = in(reg) full_px,
          out("d0") _,
          out("d1") _,
          out("d2") _,
          out("d3") _,
          options(nostack),
        );
      }
      while len > 0 {
        *dp = full_px;
        dp = dp.add(1);
        len -= 1;
      }
    }
  }

  /// Blends uniform premultiplied `full_px` over `dp..dp.add(len)` using runtime-detected
  /// ARMv7 NEON (`vmull.u8` + `vshrn.i16 #8` + `vqadd.u8`, 8 pixels/iter + 4-pixel tail + scalar tail).
  ///
  /// # Safety
  /// Caller must have verified runtime ARMv7 NEON support (`arm32_has_neon()`)
  /// and that `dp..dp.add(len)` is valid readable/writable memory.
  #[cfg(target_arch = "arm")]
  #[inline(never)]
  #[allow(unsafe_code)]
  unsafe fn blend_uniform_8_arm32_neon(mut dp: *mut u32, mut len: usize, full_px: u32) {
    if full_px == 0 {
      return;
    }
    let sa_full = full_px >> 24;
    let s_rb = full_px & 0x00ff_00ff;
    let s_ga_hi = full_px & 0xff00_ff00;
    let inv1_u = 256u32.wrapping_sub(sa_full);
    // SAFETY: caller verified NEON support and `dp..dp.add(len)` is valid readable/writable memory.
    // When `sa_full != 0`, `inv1_u ∈ 1..=255` fits in `u8`. Touches only caller-saved AAPCS scratch
    // registers `d0, d1, d2, d4, d5, d6, d7` (`q0..q3`), never callee-saved `d8..d15`.
    unsafe {
      if len >= 4 && sa_full != 0 {
        // Miri model of the asm below: while `len >= 8`, two (16-byte `vld1` at `dp`,
        // `vmull.u8`/`vshrn #8`/`vqadd.u8`, 16-byte `vst1` at `dp`, `dp += 4`) steps;
        // then one more such step if `len >= 4`. Leaves `len = len0 % 4`,
        // `dp = dp0 + (len0 - len0 % 4)`. Extent: `dp0..dp0 + 4*(len0 - len0 % 4)` bytes.
        #[cfg(miri)]
        {
          use crate::renderer::cpu::neon32_model as m;
          m::hit(1, "blend_uniform_8_arm32_neon");
          let q0 = m::vdup32_q(full_px);
          let d2 = m::vdup8(inv1_u);
          let step = |p: *mut u32| {
            let v = m::vld1_q(p.cast::<u8>());
            let mut o = [0u8; 16];
            for k in 0..16 {
              o[k] = m::srcover_lane(v[k], d2, q0[k]);
            }
            m::vst1_q(p.cast::<u8>(), o);
          };
          while len >= 8 {
            step(dp);
            dp = dp.wrapping_add(4);
            step(dp);
            dp = dp.wrapping_add(4);
            len -= 8;
          }
          if len >= 4 {
            step(dp);
            dp = dp.wrapping_add(4);
            len -= 4;
          }
        }
        #[cfg(not(miri))]
        core::arch::asm!(
          ".fpu neon",
          "vdup.32 q0, {px}",
          "vdup.8 d2, {inv1}",
          "cmp {rem}, #8",
          "blo 3f",
          "2:",
          "vld1.8 {{d4, d5}}, [{p}]",
          "vmull.u8 q3, d4, d2",
          "vshrn.i16 d4, q3, #8",
          "vmull.u8 q3, d5, d2",
          "vshrn.i16 d5, q3, #8",
          "vqadd.u8 q2, q0, q2",
          "vst1.8 {{d4, d5}}, [{p}]!",
          "vld1.8 {{d4, d5}}, [{p}]",
          "vmull.u8 q3, d4, d2",
          "vshrn.i16 d4, q3, #8",
          "vmull.u8 q3, d5, d2",
          "vshrn.i16 d5, q3, #8",
          "vqadd.u8 q2, q0, q2",
          "vst1.8 {{d4, d5}}, [{p}]!",
          "subs {rem}, {rem}, #8",
          "cmp {rem}, #8",
          "bhs 2b",
          "3:",
          "cmp {rem}, #4",
          "blo 4f",
          "vld1.8 {{d4, d5}}, [{p}]",
          "vmull.u8 q3, d4, d2",
          "vshrn.i16 d4, q3, #8",
          "vmull.u8 q3, d5, d2",
          "vshrn.i16 d5, q3, #8",
          "vqadd.u8 q2, q0, q2",
          "vst1.8 {{d4, d5}}, [{p}]!",
          "sub {rem}, {rem}, #4",
          "4:",
          ".fpu vfpv3-d16",
          p = inout(reg) dp,
          rem = inout(reg) len,
          px = in(reg) full_px,
          inv1 = in(reg) inv1_u,
          out("d0") _,
          out("d1") _,
          out("d2") _,
          out("d4") _,
          out("d5") _,
          out("d6") _,
          out("d7") _,
          options(nostack),
        );
      }
      while len > 0 {
        *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, inv1_u);
        dp = dp.add(1);
        len -= 1;
      }
    }
  }

  #[cfg(target_arch = "arm")]
  #[cold]
  #[inline(never)]
  #[allow(unsafe_code)]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. The running CPU must support ARMv7 NEON (checked by
  /// `arm32_has_neon()`).
  unsafe fn fill_partial_arm32_neon(dp: *mut u32, len: usize, ca: u32, rb_src: u32, ga_src: u32) {
    let s_rb = crate::simd::div255_round_pair(rb_src, ca);
    let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
    // SAFETY: caller verified NEON support and `dp..dp.add(len)` is valid readable/writable memory.
    unsafe {
      Self::blend_uniform_8_arm32_neon(dp, len, s_rb | s_ga_hi);
    }
  }

  #[cfg(target_arch = "arm")]
  #[inline(never)]
  #[allow(unsafe_code)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run (it is sorted
  /// in place) and `row_px_ptr..row_px_ptr.add(w)` one valid writable pixel row not otherwise accessed
  /// during the call. The running CPU must support ARMv7 NEON (checked by `arm32_has_neon()`).
  unsafe fn sweep_row_solid_sorted_slab_arm32_neon<const OPAQUE: bool>(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    w: usize,
    full_px_sa: u64,
    rb_ga: u64,
  ) -> (usize, usize) {
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let rb_src = rb_ga as u32;
    let ga_src = (rb_ga >> 32) as u32;
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        // SAFETY: caller verified NEON support and `$dp..$dp.add($len)` is valid writable memory.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe {
          if OPAQUE {
            Self::fill_opaque_16_arm32_neon($dp, $len, full_px_sa as u32);
          } else {
            Self::blend_uniform_8_arm32_neon($dp, $len, full_px_sa as u32);
          }
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        // SAFETY: caller verified NEON support and `$dp..$dp.add($len)` is valid writable memory.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe {
          Self::fill_partial_arm32_neon($dp, $len, $ca, rb_src, ga_src);
        }
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let s_rb = crate::simd::div255_round_pair(rb_src, $ca);
        let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, $ca);
        *$dst_px = crate::simd::blend_over_premult_swar(*$dst_px, s_rb, s_ga_hi, 256 - $ca);
      }};
    }
    sweep_row_solid_sorted_slab_body!(row_ptr, row_len, row_px_ptr, w, full_px_sa, rb_ga, OPAQUE, fill_full, fill_partial, blend_edge_px)
  }

  #[cfg(target_arch = "arm")]
  #[inline(never)]
  #[allow(unsafe_code)]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be valid
  /// for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero on entry
  /// (re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row. The running CPU must
  /// support ARMv7 NEON (checked by `arm32_has_neon()`).
  unsafe fn sweep_row_solid_scatter_slab_arm32_neon<const OPAQUE: bool>(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    ctx: &ScatterSolidCtx<'_>,
  ) -> (usize, usize) {
    let rb_src = ctx.rb_src;
    let ga_src = ctx.ga_src;
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        // SAFETY: caller verified NEON support and `$dp..$dp.add($len)` is valid writable memory.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe {
          if OPAQUE {
            Self::fill_opaque_16_arm32_neon($dp, $len, ctx.full_px);
          } else {
            Self::blend_uniform_8_arm32_neon($dp, $len, ctx.full_px);
          }
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        // SAFETY: caller verified NEON support and `$dp..$dp.add($len)` is valid writable memory.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe {
          Self::fill_partial_arm32_neon($dp, $len, $ca, rb_src, ga_src);
        }
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let s_rb = crate::simd::div255_round_pair(rb_src, $ca);
        let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, $ca);
        *$dst_px = crate::simd::blend_over_premult_swar(*$dst_px, s_rb, s_ga_hi, 256 - $ca);
      }};
    }
    sweep_row_solid_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, ctx, OPAQUE, fill_full, fill_partial, blend_edge_px)
  }

  /// Runtime-detected ARM32 NEON solid `(NonZero, antialias)` sweep across `y0..=y1`
  /// on the flat `SlabCell` slab.
  ///
  /// # Safety
  /// Caller must have verified runtime ARMv7 NEON support (`arm32_has_neon()`).
  #[cfg(target_arch = "arm")]
  #[inline(never)]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  unsafe fn sweep_solid_nz_aa_slab_arm32_neon<const OPAQUE: bool>(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    full_px: u32,
    sa: u32,
    rb_src: u32,
    ga_src: u32,
    track_rows: bool,

    on_row: &mut dyn FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        // SAFETY: caller verified NEON support and `$dp..$dp.add($len)` is valid writable memory.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe {
          if OPAQUE {
            Self::fill_opaque_16_arm32_neon($dp, $len, full_px);
          } else {
            Self::blend_uniform_8_arm32_neon($dp, $len, full_px);
          }
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        // SAFETY: caller verified NEON support and `$dp..$dp.add($len)` is valid writable memory.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe {
          Self::fill_partial_arm32_neon($dp, $len, $ca, rb_src, ga_src);
        }
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let s_rb = crate::simd::div255_round_pair(rb_src, $ca);
        let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, $ca);
        *$dst_px = crate::simd::blend_over_premult_swar(*$dst_px, s_rb, s_ga_hi, 256 - $ca);
      }};
    }
    sweep_solid_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      full_px,
      sa,
      rb_src,
      ga_src,
      on_row,
      OPAQUE,
      track_rows,
      fill_full,
      fill_partial,
      blend_edge_px,
      sweep_row_solid_sorted_slab_arm32_neon,
      sweep_row_solid_scatter_slab_arm32_neon
    )
  }

  #[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
  #[cold]
  #[inline(never)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place) and `row_px_ptr..row_px_ptr.add(w)` must be one valid writable
  /// pixel row not accessed through any other live reference during the call.
  #[allow(unsafe_code)]
  unsafe fn sweep_row_solid_sorted_slab_scalar<const OPAQUE: bool>(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    w: usize,
    full_px_sa: u64,
    rb_ga: u64,
  ) -> (usize, usize) {
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let rb_src = rb_ga as u32;
    let ga_src = (rb_ga >> 32) as u32;
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        // SAFETY: caller guarantees `$dp..$dp.add($len)` is valid writable memory.
        #[allow(unsafe_code, unused_unsafe)]
        let dst_slice = unsafe { core::slice::from_raw_parts_mut($dp, $len) };
        if OPAQUE {
          crate::simd::fill_u32_fast(dst_slice, full_px_sa as u32);
        } else {
          crate::simd::over_uniform_premultiplied(dst_slice, full_px_sa as u32);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        // SAFETY: caller guarantees `$dp..$dp.add($len)` is valid writable memory.
        #[allow(unsafe_code, unused_unsafe)]
        let dst_slice = unsafe { core::slice::from_raw_parts_mut($dp, $len) };
        crate::simd::fill_span_uniform_opaque_packed(dst_slice, $ca as u8, full_px_sa as u32, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let s_rb = crate::simd::div255_round_pair(rb_src, $ca);
        let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, $ca);
        *$dst_px = crate::simd::blend_over_premult_swar(*$dst_px, s_rb, s_ga_hi, 256 - $ca);
      }};
    }
    sweep_row_solid_sorted_slab_body!(row_ptr, row_len, row_px_ptr, w, full_px_sa, rb_ga, OPAQUE, fill_full, fill_partial, blend_edge_px)
  }

  #[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
  #[cold]
  #[inline(never)]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row.
  #[allow(unsafe_code)]
  unsafe fn sweep_row_solid_scatter_slab_scalar<const OPAQUE: bool>(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    ctx: &ScatterSolidCtx<'_>,
  ) -> (usize, usize) {
    let rb_src = ctx.rb_src;
    let ga_src = ctx.ga_src;
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        // SAFETY: caller guarantees `$dp..$dp.add($len)` is valid writable memory.
        #[allow(unsafe_code, unused_unsafe)]
        let dst_slice = unsafe { core::slice::from_raw_parts_mut($dp, $len) };
        if OPAQUE {
          crate::simd::fill_u32_fast(dst_slice, ctx.full_px);
        } else {
          crate::simd::over_uniform_premultiplied(dst_slice, ctx.full_px);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        // SAFETY: caller guarantees `$dp..$dp.add($len)` is valid writable memory.
        #[allow(unsafe_code, unused_unsafe)]
        let dst_slice = unsafe { core::slice::from_raw_parts_mut($dp, $len) };
        crate::simd::fill_span_uniform_opaque_packed(dst_slice, $ca as u8, ctx.full_px, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let s_rb = crate::simd::div255_round_pair(rb_src, $ca);
        let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, $ca);
        *$dst_px = crate::simd::blend_over_premult_swar(*$dst_px, s_rb, s_ga_hi, 256 - $ca);
      }};
    }
    sweep_row_solid_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, ctx, OPAQUE, fill_full, fill_partial, blend_edge_px)
  }

  /// Generic / SSE2 fallback solid `(NonZero, antialias)` sweep across `y0..=y1`
  /// on the flat `SlabCell` slab.
  #[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
  #[cold]
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn sweep_solid_nz_aa_slab_scalar<const OPAQUE: bool>(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    full_px: u32,
    sa: u32,
    rb_src: u32,
    ga_src: u32,
    track_rows: bool,

    on_row: &mut dyn FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        // SAFETY: caller guarantees `$dp..$dp.add($len)` is valid writable memory.
        #[allow(unsafe_code, unused_unsafe)]
        let dst_slice = unsafe { core::slice::from_raw_parts_mut($dp, $len) };
        if OPAQUE {
          crate::simd::fill_u32_fast(dst_slice, full_px);
        } else {
          crate::simd::over_uniform_premultiplied(dst_slice, full_px);
        }
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $ca:expr) => {{
        // SAFETY: caller guarantees `$dp..$dp.add($len)` is valid writable memory.
        #[allow(unsafe_code, unused_unsafe)]
        let dst_slice = unsafe { core::slice::from_raw_parts_mut($dp, $len) };
        crate::simd::fill_span_uniform_opaque_packed(dst_slice, $ca as u8, full_px, rb_src, ga_src);
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $ca:expr) => {{
        let s_rb = crate::simd::div255_round_pair(rb_src, $ca);
        let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, $ca);
        *$dst_px = crate::simd::blend_over_premult_swar(*$dst_px, s_rb, s_ga_hi, 256 - $ca);
      }};
    }
    sweep_solid_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      full_px,
      sa,
      rb_src,
      ga_src,
      on_row,
      OPAQUE,
      track_rows,
      fill_full,
      fill_partial,
      blend_edge_px,
      sweep_row_solid_sorted_slab_scalar,
      sweep_row_solid_scatter_slab_scalar
    )
  }

  /// Fused `(NonZero, antialias, !capture)` sweep + solid fill (both opaque
  /// `OPAQUE = true` and translucent `OPAQUE = false`): eliminates the
  /// intermediate `row_spans` Vec store/load, `RowSpan` bit-packing/unpacking,
  /// per-row call overhead, and per-span CPUID dispatch. Returns
  /// `(min_x, max_x, min_y, max_y)` dirty bounds.
  #[allow(clippy::too_many_arguments)]
  pub fn sweep_solid_nz_aa<const OPAQUE: bool, const TRACK_ROWS: bool>(
    &mut self,
    pixels: &mut [u32],
    h: usize,
    full_px: u32,
    sa: u32,
    rb_src: u32,
    ga_src: u32,
    mut on_row: impl FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    if self.min_y > self.max_y || self.w == 0 || h == 0 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let w = self.w;
    let h_lim = h.min(pixels.len() / w);
    if h_lim == 0 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let y0 = self.min_y;
    let y1 = self.max_y.min(self.h.saturating_sub(1)).min(h_lim.saturating_sub(1));
    if y0 > y1 {
      return (usize::MAX, 0, usize::MAX, 0);
    }

    if self.use_small {
      let y1 = y1
        .min(self.slab_lens.len().saturating_sub(1))
        .min(self.slab_inline.len().saturating_sub(1))
        .min(self.slab_overflow.len().saturating_sub(1));
      if y0 > y1 {
        return (usize::MAX, 0, usize::MAX, 0);
      }
      #[cfg(target_arch = "x86_64")]
      {
        #[cfg(feature = "std")]
        if use_avx512_bmi2() {
          // SAFETY: `use_avx512_bmi2()` verified AVX2 + AVX-512F/BW/DQ/VL + BMI1/BMI2 support.
          #[allow(unsafe_code)]
          return unsafe { self.sweep_solid_nz_aa_slab_avx512::<OPAQUE>(pixels, w, y0, y1, full_px, sa, rb_src, ga_src, TRACK_ROWS, &mut on_row) };
        }
        #[cfg(not(feature = "std"))]
        if crate::simd::use_avx512() {
          // SAFETY: `use_avx512()` verified AVX2 + AVX-512F/BW/DQ/VL support.
          #[allow(unsafe_code)]
          return unsafe { self.sweep_solid_nz_aa_slab_avx512::<OPAQUE>(pixels, w, y0, y1, full_px, sa, rb_src, ga_src, TRACK_ROWS, &mut on_row) };
        }
        if crate::simd::use_avx2() {
          // SAFETY: `use_avx2()` verified AVX2 support.
          #[allow(unsafe_code)]
          return unsafe { self.sweep_solid_nz_aa_slab_avx2::<OPAQUE>(pixels, w, y0, y1, full_px, sa, rb_src, ga_src, TRACK_ROWS, &mut on_row) };
        }
        return self.sweep_solid_nz_aa_slab_scalar::<false>(pixels, w, y0, y1, full_px, sa, rb_src, ga_src, TRACK_ROWS, &mut on_row);
      }
      #[cfg(target_arch = "aarch64")]
      {
        // SAFETY: NEON is architecturally mandatory on aarch64.
        #[allow(unsafe_code)]
        return unsafe { self.sweep_solid_nz_aa_slab_neon::<OPAQUE>(pixels, w, y0, y1, full_px, sa, rb_src, ga_src, TRACK_ROWS, &mut on_row) };
      }
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      {
        return self.sweep_solid_nz_aa_slab_wasm::<OPAQUE>(pixels, w, y0, y1, full_px, sa, rb_src, ga_src, TRACK_ROWS, &mut on_row);
      }
      #[cfg(target_arch = "arm")]
      {
        if arm32_has_neon() {
          // SAFETY: `arm32_has_neon()` verified runtime ARMv7 NEON support via `getauxval(AT_HWCAP)`.
          #[allow(unsafe_code)]
          return unsafe { self.sweep_solid_nz_aa_slab_arm32_neon::<OPAQUE>(pixels, w, y0, y1, full_px, sa, rb_src, ga_src, TRACK_ROWS, &mut on_row) };
        }
        return self.sweep_solid_nz_aa_slab_scalar::<false>(pixels, w, y0, y1, full_px, sa, rb_src, ga_src, TRACK_ROWS, &mut on_row);
      }
      #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm", all(target_arch = "wasm32", target_feature = "simd128"))))]
      return self.sweep_solid_nz_aa_slab_scalar::<false>(pixels, w, y0, y1, full_px, sa, rb_src, ga_src, TRACK_ROWS, &mut on_row);
    }

    let w_u32 = w.min(i32::MAX as usize) as u32;
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;
    let Some(rows_slice) = self.rows.get_mut(y0..=y1) else {
      return (usize::MAX, 0, usize::MAX, 0);
    };
    for (dy, row_vec) in rows_slice.iter_mut().enumerate() {
      if row_vec.is_empty() {
        continue;
      }
      let y = y0 + dy;
      let row_base = y * w;
      let Some(row_px) = pixels.get_mut(row_base..row_base + w) else {
        break;
      };
      let row = row_vec.as_mut_slice();
      let (row_x0, row_x1) = if let [mut c0, mut c1] = *row {
        if c0.x > c1.x {
          core::mem::swap(&mut c0, &mut c1);
        }
        if c0.x < c1.x && (c0.x as u32) < w_u32 && (c1.x as u32) < w_u32 {
          Self::sweep_row_solid_two_cells::<OPAQUE>(c0, c1, row_px, full_px, sa, rb_src, ga_src)
        } else {
          Self::sweep_row_solid_sorted::<OPAQUE>(row, row_px, w, full_px, sa, rb_src, ga_src)
        }
      } else {
        Self::sweep_row_solid_sorted::<OPAQUE>(row, row_px, w, full_px, sa, rb_src, ga_src)
      };

      if row_x0 != usize::MAX {
        min_x = min_x.min(row_x0);
        max_x = max_x.max(row_x1);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        if TRACK_ROWS {
          on_row(y, row_x0, row_x1);
        }
      }
    }
    (min_x, max_x, min_y, max_y)
  }

  /// Cold fallback for clipped sorted slab rows under `LinearRowPlan::Uniform(px)`.
  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
  #[cold]
  #[inline(never)]
  #[allow(unsafe_code)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be readable `SlabCell`s and `row_px_ptr..row_px_ptr.add(w)` one
  /// valid writable pixel row not otherwise accessed during the call. Cell contents may be arbitrary
  /// (unsorted / out of range): every pixel index is clamped into `[0, w)`.
  unsafe fn sweep_row_linear_uniform_sorted_clipped_slab(
    row_ptr: *const SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    w: usize,
    px_col: u32,
      opaque_lut: bool,
  ) -> (usize, usize) {
    let w_u32 = w.min(i32::MAX as usize) as u32;
    let mut pend_x0 = 0usize;
    let mut pend_x1 = 0usize;
    let mut row_x0 = usize::MAX;
    let mut row_x1 = 0usize;
    macro_rules! flush_full {
      () => {{
        if pend_x0 < pend_x1 {
          let dst_slice = core::slice::from_raw_parts_mut(row_px_ptr.add(pend_x0), pend_x1 - pend_x0);
          if opaque_lut {
            crate::simd::fill_u32_fast(dst_slice, px_col);
          } else {
            crate::simd::over_uniform_premultiplied(dst_slice, px_col);
          }
        }
      }};
    }
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` and `row_px_ptr..row_px_ptr.add(w)` are valid.
    unsafe {
      let mut cp = row_ptr;
      let cend = cp.add(row_len);
      let mut cover: i32 = 0;
      let mut prev_end: i32 = i32::MAX;
      while cp < cend {
        let first = *cp;
        cp = cp.add(1);
        let x = first.x_i32();
        let mut cell_cover = first.cover_i32();
        let mut cell_area = first.area();
        if cover != 0 && x > prev_end {
          let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
            255u8
          } else {
            Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
          };
          if cov != 0 {
            let gx0 = prev_end.max(0) as usize;
            let gx1 = (x.max(0) as usize).min(w);
            if gx1 > gx0 {
              if row_x0 == usize::MAX {
                row_x0 = gx0;
              }
              row_x1 = gx1;
              if cov == 255 {
                if pend_x1 == gx0 && pend_x0 < pend_x1 {
                  pend_x1 = gx1;
                } else {
                  flush_full!();
                  pend_x0 = gx0;
                  pend_x1 = gx1;
                }
              } else {
                flush_full!();
                pend_x0 = 0;
                pend_x1 = 0;
                let scaled = src_px_premult(cov, px_col);
                if scaled != 0 {
                  let dst_slice = core::slice::from_raw_parts_mut(row_px_ptr.add(gx0), gx1 - gx0);
                  crate::simd::over_uniform_premultiplied(dst_slice, scaled);
                }
              }
            }
          }
        }
        while cp < cend {
          let c = *cp;
          if c.x_i32() != x {
            break;
          }
          cell_cover = cell_cover.wrapping_add(c.cover_i32());
          cell_area = cell_area.wrapping_add(c.area());
          cp = cp.add(1);
        }
        cover = cover.wrapping_add(cell_cover);
        let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
        if area != 0 && (x as u32) < w_u32 {
          let cov = Self::coverage_const::<true, true>(area);
          if cov != 0 {
            let px = x as usize;
            if row_x0 == usize::MAX {
              row_x0 = px;
            }
            row_x1 = px + 1;
            if cov == 255 {
              if pend_x1 == px && pend_x0 < pend_x1 {
                pend_x1 = px + 1;
              } else {
                flush_full!();
                pend_x0 = px;
                pend_x1 = px + 1;
              }
            } else {
              let scaled = src_px_premult(cov, px_col);
              if scaled != 0 {
                crate::simd::over_px_k255(&mut *row_px_ptr.add(px), scaled);
              }
            }
          }
        }
        prev_end = x.saturating_add(1);
      }
      flush_full!();
    }
    (row_x0, row_x1)
  }

  /// Cold fallback for clipped sorted slab rows under `LinearRowPlan::Vary`.
  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
  #[cold]
  #[inline(never)]
  #[allow(unsafe_code)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be readable `SlabCell`s, `row_px_ptr..row_px_ptr.add(lctx.w)`
  /// one valid writable pixel row not otherwise accessed during the call, `lctx.lut_ptr` valid for 1024
  /// `u32` reads, and `lctx.vary_lo <= lctx.vary_hi`. Cell contents may be arbitrary: every pixel index
  /// is clamped into `[0, w)`. SIMD kernels are only used after runtime detection inside the function.
  unsafe fn sweep_row_linear_vary_sorted_clipped_slab(
    row_ptr: *const SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    lctx: &LinearRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    let w = lctx.w;
    let w_u32 = w.min(i32::MAX as usize) as u32;
    let lut_ptr = lctx.lut_ptr;
    let ctx = lctx.ctx;
    let row_s0 = lctx.row_s0;
    let s_dx = ctx.s_dx;
    let vary_lo = lctx.vary_lo;
    let vary_hi = lctx.vary_hi;
    let pre_px = ctx.pre_px;
    let post_px = ctx.post_px;
    let mut pend_x0 = 0usize;
    let mut pend_x1 = 0usize;
    let mut row_x0 = usize::MAX;
    let mut row_x1 = 0usize;
    let mut spans_buf = [RowSpan(0); INLINE_CELLS * 2 + 2];
    let mut n_spans = 0usize;

    // SAFETY: `row_ptr..row_ptr.add(row_len)` and `row_px_ptr..row_px_ptr.add(w)` are valid;
    // `lut_ptr` points to 1024 valid `u32` entries.
    unsafe {
      let sample_px = |col: usize| -> u32 {
        if col < vary_lo {
          pre_px
        } else if col >= vary_hi {
          post_px
        } else {
          let s = row_s0 + (col as i32) as f32 * s_dx;
          let c = if s > 0.0 {
            if s < 1023.0 { s } else { 1023.0 }
          } else {
            0.0
          };
          *lut_ptr.add(((c + 0.5).to_int_unchecked::<i32>() as usize) & 1023)
        }
      };
      let flush_full_scalar = |px0: usize, px1: usize| {
        if px0 < px1 {
          let mut col = px0;
          while col < px1 {
            let src = sample_px(col);
            let dst = row_px_ptr.add(col);
            if opaque_lut {
              *dst = src;
            } else {
              crate::simd::over_px_k255(&mut *dst, src);
            }
            col += 1;
          }
        }
      };
      let mut cp = row_ptr;
      let cend = cp.add(row_len);
      let mut cover: i32 = 0;
      let mut prev_end: i32 = i32::MAX;
      while cp < cend {
        let first = *cp;
        cp = cp.add(1);
        let x = first.x_i32();
        let mut cell_cover = first.cover_i32();
        let mut cell_area = first.area();
        if cover != 0 && x > prev_end {
          let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
            255u8
          } else {
            Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
          };
          if cov != 0 {
            let gx0 = prev_end.max(0) as usize;
            let gx1 = (x.max(0) as usize).min(w);
            if gx1 > gx0 {
              if row_x0 == usize::MAX {
                row_x0 = gx0;
              }
              row_x1 = gx1;
              if cov == 255 {
                if pend_x1 == gx0 && pend_x0 < pend_x1 {
                  pend_x1 = gx1;
                } else {
                  if pend_x0 < pend_x1 && n_spans < spans_buf.len() {
                    spans_buf[n_spans] = RowSpan::new(pend_x0 as u32, (pend_x1 - pend_x0) as u32, 255);
                    n_spans += 1;
                  } else {
                    flush_full_scalar(pend_x0, pend_x1);
                  }
                  pend_x0 = gx0;
                  pend_x1 = gx1;
                }
              } else {
                if pend_x0 < pend_x1 && n_spans < spans_buf.len() {
                  spans_buf[n_spans] = RowSpan::new(pend_x0 as u32, (pend_x1 - pend_x0) as u32, 255);
                  n_spans += 1;
                } else {
                  flush_full_scalar(pend_x0, pend_x1);
                }
                pend_x0 = 0;
                pend_x1 = 0;
                let mut col = gx0;
                while col < gx1 {
                  let scaled = src_px_premult(cov, sample_px(col));
                  if scaled != 0 {
                    crate::simd::over_px_k255(&mut *row_px_ptr.add(col), scaled);
                  }
                  col += 1;
                }
              }
            }
          }
        }
        while cp < cend {
          let c = *cp;
          if c.x_i32() != x {
            break;
          }
          cell_cover = cell_cover.wrapping_add(c.cover_i32());
          cell_area = cell_area.wrapping_add(c.area());
          cp = cp.add(1);
        }
        cover = cover.wrapping_add(cell_cover);
        let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
        if area != 0 && (x as u32) < w_u32 {
          let cov = Self::coverage_const::<true, true>(area);
          if cov != 0 {
            let px = x as usize;
            if row_x0 == usize::MAX {
              row_x0 = px;
            }
            row_x1 = px + 1;
            if cov == 255 {
              if pend_x1 == px && pend_x0 < pend_x1 {
                pend_x1 = px + 1;
              } else {
                if pend_x0 < pend_x1 && n_spans < spans_buf.len() {
                  spans_buf[n_spans] = RowSpan::new(pend_x0 as u32, (pend_x1 - pend_x0) as u32, 255);
                  n_spans += 1;
                } else {
                  flush_full_scalar(pend_x0, pend_x1);
                }
                pend_x0 = px;
                pend_x1 = px + 1;
              }
            } else {
              let scaled = src_px_premult(cov, sample_px(px));
              if scaled != 0 {
                crate::simd::over_px_k255(&mut *row_px_ptr.add(px), scaled);
              }
            }
          }
        }
        prev_end = x.saturating_add(1);
      }
      if pend_x0 < pend_x1 {
        if n_spans < spans_buf.len() {
          spans_buf[n_spans] = RowSpan::new(pend_x0 as u32, (pend_x1 - pend_x0) as u32, 255);
          n_spans += 1;
        } else {
          flush_full_scalar(pend_x0, pend_x1);
        }
      }
      // Every span below is written through `row_px_ptr` directly (never through a
      // `&mut [u32]` reborrow), so the scalar fallback `flush_full_scalar` (which also
      // writes via `row_px_ptr`) cannot invalidate a live unique reference (Stacked Borrows).
      for &sp in &spans_buf[..n_spans] {
        let sx0 = sp.x0();
        let slen = sp.len();
        #[cfg(target_arch = "x86_64")]
        {
          #[cfg(feature = "std")]
          if use_avx512_bmi2() {
            if opaque_lut { Self::linear_span_full_vary_slab_avx512::<true>(row_px_ptr.add(sx0), slen, lut_ptr, ctx, row_s0, sx0, vary_lo, vary_hi) } else { Self::linear_span_full_vary_slab_avx512::<false>(row_px_ptr.add(sx0), slen, lut_ptr, ctx, row_s0, sx0, vary_lo, vary_hi) };
            continue;
          }
          #[cfg(not(feature = "std"))]
          if crate::simd::use_avx512() {
            if opaque_lut { Self::linear_span_full_vary_slab_avx512::<true>(row_px_ptr.add(sx0), slen, lut_ptr, ctx, row_s0, sx0, vary_lo, vary_hi) } else { Self::linear_span_full_vary_slab_avx512::<false>(row_px_ptr.add(sx0), slen, lut_ptr, ctx, row_s0, sx0, vary_lo, vary_hi) };
            continue;
          }
          if crate::simd::use_avx2() {
            if opaque_lut { Self::linear_span_full_vary_slab_avx2::<true>(row_px_ptr.add(sx0), slen, lut_ptr, ctx, row_s0, sx0, vary_lo, vary_hi) } else { Self::linear_span_full_vary_slab_avx2::<false>(row_px_ptr.add(sx0), slen, lut_ptr, ctx, row_s0, sx0, vary_lo, vary_hi) };
            continue;
          }
          flush_full_scalar(sx0, sx0 + slen);
        }
        #[cfg(target_arch = "aarch64")]
        {
          if opaque_lut { Self::linear_span_full_vary_slab_neon::<true>(row_px_ptr.add(sx0), slen, lut_ptr, ctx, row_s0, sx0, vary_lo, vary_hi) } else { Self::linear_span_full_vary_slab_neon::<false>(row_px_ptr.add(sx0), slen, lut_ptr, ctx, row_s0, sx0, vary_lo, vary_hi) };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
          if opaque_lut { Self::linear_span_full_vary_slab_wasm::<true>(row_px_ptr.add(sx0), slen, lut_ptr, ctx, row_s0, sx0, vary_lo, vary_hi) } else { Self::linear_span_full_vary_slab_wasm::<false>(row_px_ptr.add(sx0), slen, lut_ptr, ctx, row_s0, sx0, vary_lo, vary_hi) };
        }
      }
    }
    (row_x0, row_x1)
  }

  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  fn linear_idx_clamped_slab_512(s: f32) -> usize {
    use core::arch::x86_64::{_mm_add_ss, _mm_cvttss_si32, _mm_max_ss, _mm_min_ss, _mm_set_ss, _mm_setzero_ps};
    let sv = _mm_min_ss(_mm_max_ss(_mm_set_ss(s), _mm_setzero_ps()), _mm_set_ss(1023.0));
    (_mm_cvttss_si32(_mm_add_ss(sv, _mm_set_ss(0.5))) as usize) & 1023
  }

  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  #[allow(unsafe_code)]
  /// # Safety
  /// `dst_px` must be valid for one `u32` write (and `d_raw` should be its current value). The running
  /// CPU must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()`
  /// / `use_avx512()`).
  unsafe fn blend_linear_partial_px_raw_slab_512(
    dst_px: *mut u32,
    d_raw: u32,
    src: u32,
    cov: u8,
    c127: core::arch::x86_64::__m128i,
    c8081: core::arch::x86_64::__m128i,
    c256: core::arch::x86_64::__m128i,
  ) {
    use core::arch::x86_64::{
      _mm_add_epi16, _mm_cvtepu8_epi16, _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_cvtusepi16_epi8, _mm_mulhi_epu16, _mm_mullo_epi16,
      _mm_set1_epi16, _mm_shufflelo_epi16, _mm_srli_epi16, _mm_sub_epi16,
    };
    if (src >> 24) == 0 {
      return;
    }
    // SAFETY: caller guarantees `dst_px` is a valid writable pixel and `d_raw == *dst_px`.
    unsafe {
      let dv = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(d_raw as i32));
      let s = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(src as i32));
      let c = _mm_set1_epi16(i16::from(cov));
      let t = _mm_add_epi16(_mm_mullo_epi16(s, c), c127);
      let sc = _mm_srli_epi16::<7>(_mm_mulhi_epu16(t, c8081));
      let inv = _mm_sub_epi16(c256, _mm_shufflelo_epi16::<0xff>(sc));
      let out = _mm_add_epi16(sc, _mm_srli_epi16::<8>(_mm_mullo_epi16(dv, inv)));
      *dst_px = _mm_cvtsi128_si32(_mm_cvtusepi16_epi8(out)) as u32;
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  #[allow(unsafe_code)]
  /// # Safety
  /// `dst_px` must be valid for one `u32` read and write. The running CPU must support every feature in
  /// the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  unsafe fn blend_linear_partial_px_slab_512(
    dst_px: *mut u32,
    src: u32,
    cov: u8,
    c127: core::arch::x86_64::__m128i,
    c8081: core::arch::x86_64::__m128i,
    c256: core::arch::x86_64::__m128i,
  ) {
    if (src >> 24) == 0 {
      return;
    }
    // SAFETY: caller guarantees `dst_px` is a valid readable/writable pixel.
    unsafe {
      Self::blend_linear_partial_px_raw_slab_512(dst_px, *dst_px, src, cov, c127, c8081, c256);
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  #[allow(unsafe_code)]
  /// # Safety
  /// `dst_px` must be valid for one `u32` read and write. The running CPU must support every feature in
  /// the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  unsafe fn over_px_k255_slab_512(dst_px: *mut u32, src: u32, c256: core::arch::x86_64::__m128i) {
    use core::arch::x86_64::{
      _mm_add_epi16, _mm_cvtepu8_epi16, _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_cvtusepi16_epi8, _mm_mullo_epi16, _mm_set1_epi16,
      _mm_srli_epi16, _mm_sub_epi16,
    };
    if src == 0 {
      return;
    }
    let sa = src >> 24;
    // SAFETY: caller guarantees `dst_px` is a valid readable/writable pixel.
    unsafe {
      if sa == 255 {
        *dst_px = src;
        return;
      }
      let dv = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(*dst_px as i32));
      let sv = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(src as i32));
      let inv = _mm_sub_epi16(c256, _mm_set1_epi16(sa as i16));
      let out = _mm_add_epi16(sv, _mm_srli_epi16::<8>(_mm_mullo_epi16(dv, inv)));
      *dst_px = _mm_cvtsi128_si32(_mm_cvtusepi16_epi8(out)) as u32;
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  #[allow(unsafe_code)]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. The running CPU must support every feature in the
  /// `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  unsafe fn fill_uniform_linear_avx512<const OPAQUE_LUT: bool>(dp: *mut u32, len: usize, px: u32) {
    use core::arch::x86_64::{_mm256_set1_epi32, _mm512_cvtepu8_epi16, _mm512_set1_epi16, _mm512_set1_epi32};
    // SAFETY: forwards this function's own `dp..dp.add(len)` contract; identical target features.
    unsafe {
      if OPAQUE_LUT {
        Self::fill_opaque_avx512_vec(dp, len, _mm512_set1_epi32(px as i32));
      } else {
        let sa = px >> 24;
        if sa == 0 {
          return;
        }
        if sa == 255 {
          Self::fill_opaque_avx512_vec(dp, len, _mm512_set1_epi32(px as i32));
        } else {
          let s512 = _mm512_cvtepu8_epi16(_mm256_set1_epi32(px as i32));
          let inv512 = _mm512_set1_epi16((256 - sa) as i16);
          Self::fill_trans_avx512_vec(dp, len, s512, inv512);
        }
      }
    }
  }






  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
  #[allow(unsafe_code, clippy::too_many_arguments)]
  /// # Safety
  /// `dst_ptr..dst_ptr.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed
  /// through any other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads.
  /// `vary_lo <= vary_hi` (guaranteed by every `row_plan` result). The running CPU must support every
  /// feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  unsafe fn linear_span_full_vary_slab_avx512<const OPAQUE_LUT: bool>(
    dst_ptr: *mut u32,
    len: usize,
    lut_ptr: *const u32,
    ctx: &crate::simd::LinearHoisted,
    row_s0: f32,
    x0: usize,
    vary_lo: usize,
    vary_hi: usize,
  ) {
    // SAFETY: caller guarantees `dst_ptr..dst_ptr.add(len)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      let dst_span = core::slice::from_raw_parts_mut(dst_ptr, len);
      crate::simd::avx512::linear_span_full_vary_avx512::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi);
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[cold]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  #[allow(unsafe_code, clippy::too_many_arguments)]
  /// # Safety
  /// `dst_ptr..dst_ptr.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed
  /// through any other live reference during the call. `vary_lo <= vary_hi` (guaranteed by every
  /// `row_plan` result). The running CPU must support every feature in the `#[target_feature]` set above
  /// (checked by `use_avx512_bmi2()` / `use_avx512()`).
  unsafe fn blend_linear_partial_vary_slab_avx512(
    dst_ptr: *mut u32,
    len: usize,
    cov: u8,
    x0: usize,
    row_s0: f32,
    vary_lo: usize,
    vary_hi: usize,
    ctx: &crate::simd::LinearHoisted,
    lut: &[u32; 1024],
  ) {
    use core::arch::x86_64::_mm_set1_epi16;
    let x1 = x0 + len;
    // SAFETY: caller guarantees `dst_ptr..dst_ptr.add(len)` is valid writable memory.
    unsafe {
      if x1 <= vary_lo {
        let scaled = crate::simd::src_px_premult(cov, ctx.pre_px);
        if scaled != 0 {
          Self::fill_uniform_linear_avx512::<false>(dst_ptr, len, scaled);
        }
        return;
      }
      if x0 >= vary_hi {
        let scaled = crate::simd::src_px_premult(cov, ctx.post_px);
        if scaled != 0 {
          Self::fill_uniform_linear_avx512::<false>(dst_ptr, len, scaled);
        }
        return;
      }
      if len >= 4 && ((len as i32) as f32) * ctx.s_dx.abs() < 1.5 {
        let idx0 = Self::linear_idx_clamped_slab_512(row_s0 + (x0 as i32) as f32 * ctx.s_dx);
        let idx1 = Self::linear_idx_clamped_slab_512(row_s0 + ((x0 + len - 1) as i32) as f32 * ctx.s_dx);
        if idx0 == idx1 {
          let scaled = crate::simd::src_px_premult(cov, lut[idx0]);
          if scaled != 0 {
            Self::fill_uniform_linear_avx512::<false>(dst_ptr, len, scaled);
          }
          return;
        }
      }
      if len >= 16 {
        let mut tmp = [0u32; 256];
        let mut off = 0usize;
        while off < len {
          let chunk = (len - off).min(tmp.len());
          Self::linear_span_full_vary_slab_avx512::<true>(tmp.as_mut_ptr(), chunk, lut.as_ptr(), ctx, row_s0, x0 + off, vary_lo, vary_hi);
          crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_ptr.add(off), chunk), &tmp[..chunk], u32::from(cov));
          off += chunk;
        }
      } else {
        let c127 = _mm_set1_epi16(127);
        let c8081 = _mm_set1_epi16(0x8081u16 as i16);
        let c256 = _mm_set1_epi16(256);
        let mut s = row_s0 + (x0 as i32) as f32 * ctx.s_dx;
        let s_dx = ctx.s_dx;
        let mut p = dst_ptr;
        let end = p.add(len);
        while p < end {
          let src = *lut.as_ptr().add(Self::linear_idx_clamped_slab_512(s));
          Self::blend_linear_partial_px_slab_512(p, src, cov, c127, c8081, c256);
          p = p.add(1);
          s += s_dx;
        }
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place) and `row_px_ptr..row_px_ptr.add(w)` must be one valid writable
  /// pixel row not accessed through any other live reference during the call. The running CPU must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_uniform_sorted_slab_avx512(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    w: usize,
    px: u32,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x_avx512(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_avx512::<true>($dp, $len, px) } else { Self::fill_uniform_linear_avx512::<false>($dp, $len, px) };
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $cov:expr) => {{
        let scaled = crate::simd::src_px_premult($cov, px);
        if scaled != 0 {
          Self::fill_uniform_linear_avx512::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_512($dst_px, px, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_linear_uniform_sorted_slab_body!(row_ptr, row_len, row_px_ptr, w, px, opaque_lut, fill_full, fill_partial, blend_edge_px)
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row. The running CPU must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_uniform_scatter_slab_avx512(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    ctx: &ScatterUniformLinearCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let px = ctx.px;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_avx512::<true>($dp, $len, px) } else { Self::fill_uniform_linear_avx512::<false>($dp, $len, px) };
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $cov:expr) => {{
        let scaled = crate::simd::src_px_premult($cov, px);
        if scaled != 0 {
          Self::fill_uniform_linear_avx512::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_512($dst_px, px, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_linear_uniform_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, ctx, fill_full, fill_partial, blend_edge_px)
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place), `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable
  /// pixel row not otherwise accessed during the call, `ctx.lut_ptr` must be valid for 1024
  /// `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. The running CPU must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_vary_sorted_slab_avx512(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    lctx: &LinearRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x_avx512(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let lut_ptr = lctx.lut_ptr;
    let ctx = lctx.ctx;
    let row_s0 = lctx.row_s0;
    let s_dx = ctx.s_dx;
    let vary_lo = lctx.vary_lo;
    let vary_hi = lctx.vary_hi;
    let pre_px = ctx.pre_px;
    let post_px = ctx.post_px;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        let x0 = $x0;
        let len = $len;
        if len == 1 {
          let src = if x0 < vary_lo {
            pre_px
          } else if x0 >= vary_hi {
            post_px
          } else {
            *lut_ptr.add(Self::linear_idx_clamped_slab_512(row_s0 + (x0 as i32) as f32 * s_dx))
          };
          if opaque_lut {
            *$rp.add(x0) = src;
          } else {
            Self::over_px_k255_slab_512($rp.add(x0), src, c256);
          }
        } else if len <= 4 {
          let mut s = row_s0 + (x0 as i32) as f32 * s_dx;
          let mut p = $rp.add(x0);
          let end = p.add(len);
          while p < end {
            let src = *lut_ptr.add(Self::linear_idx_clamped_slab_512(s));
            if opaque_lut {
              *p = src;
            } else {
              Self::over_px_k255_slab_512(p, src, c256);
            }
            p = p.add(1);
            s += s_dx;
          }
        } else {
          if opaque_lut { Self::linear_span_full_vary_slab_avx512::<true>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) } else { Self::linear_span_full_vary_slab_avx512::<false>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) };
        }
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        let lut_arr: &[u32; 1024] = &*(lut_ptr.cast::<[u32; 1024]>());
        Self::blend_linear_partial_vary_slab_avx512($rp.add($x0), $len, $cov, $x0, row_s0, vary_lo, vary_hi, ctx, lut_arr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let dst_px = $rp.add(col);
        let d_raw = *dst_px;
        let src = if col < vary_lo {
          pre_px
        } else if col >= vary_hi {
          post_px
        } else {
          *lut_ptr.add(Self::linear_idx_clamped_slab_512(row_s0 + (col as i32) as f32 * s_dx))
        };
        Self::blend_linear_partial_px_raw_slab_512(dst_px, d_raw, src, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_linear_vary_sorted_slab_body!(row_ptr, row_len, row_px_ptr, lctx, opaque_lut, sweep_row_linear_vary_sorted_clipped_slab, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row; `ctx.lut_ptr` must
  /// be valid for 1024 `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. The running CPU must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_vary_scatter_slab_avx512(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    sctx: &ScatterLinearCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let lut_ptr = sctx.lut_ptr;
    let ctx = sctx.ctx;
    let row_s0 = sctx.row_s0;
    let s_dx = ctx.s_dx;
    let vary_lo = sctx.vary_lo;
    let vary_hi = sctx.vary_hi;
    let pre_px = ctx.pre_px;
    let post_px = ctx.post_px;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        let x0 = $x0;
        let len = $len;
        if len == 1 {
          let src = if x0 < vary_lo {
            pre_px
          } else if x0 >= vary_hi {
            post_px
          } else {
            *lut_ptr.add(Self::linear_idx_clamped_slab_512(row_s0 + (x0 as i32) as f32 * s_dx))
          };
          if opaque_lut {
            *$rp.add(x0) = src;
          } else {
            Self::over_px_k255_slab_512($rp.add(x0), src, c256);
          }
        } else if len <= 4 {
          let mut s = row_s0 + (x0 as i32) as f32 * s_dx;
          let mut p = $rp.add(x0);
          let end = p.add(len);
          while p < end {
            let src = *lut_ptr.add(Self::linear_idx_clamped_slab_512(s));
            if opaque_lut {
              *p = src;
            } else {
              Self::over_px_k255_slab_512(p, src, c256);
            }
            p = p.add(1);
            s += s_dx;
          }
        } else {
          if opaque_lut { Self::linear_span_full_vary_slab_avx512::<true>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) } else { Self::linear_span_full_vary_slab_avx512::<false>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) };
        }
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        let lut_arr: &[u32; 1024] = &*(lut_ptr.cast::<[u32; 1024]>());
        Self::blend_linear_partial_vary_slab_avx512($rp.add($x0), $len, $cov, $x0, row_s0, vary_lo, vary_hi, ctx, lut_arr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let dst_px = $rp.add(col);
        let d_raw = *dst_px;
        let src = if col < vary_lo {
          pre_px
        } else if col >= vary_hi {
          post_px
        } else {
          *lut_ptr.add(Self::linear_idx_clamped_slab_512(row_s0 + (col as i32) as f32 * s_dx))
        };
        Self::blend_linear_partial_px_raw_slab_512(dst_px, d_raw, src, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_linear_vary_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, sctx, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  /// Hoisted AVX-512 fused `(NonZero, antialias)` linear-gradient sweep across `y0..=y1`.
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  #[allow(clippy::too_many_arguments)]
  fn sweep_linear_nz_aa_slab_avx512(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    lut: &[u32; 1024],
    ctx: &crate::simd::LinearHoisted,
    opaque_lut: bool,
    track_rows: bool,
    on_row: &mut dyn FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_uniform_full {
      ($dp:expr, $len:expr, $px:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_avx512::<true>($dp, $len, $px) } else { Self::fill_uniform_linear_avx512::<false>($dp, $len, $px) };
      }};
    }
    macro_rules! fill_uniform_partial {
      ($dp:expr, $len:expr, $px:expr, $cov:expr) => {{
        let scaled = crate::simd::src_px_premult($cov, $px);
        if scaled != 0 {
          Self::fill_uniform_linear_avx512::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_partial_px {
      ($dst_px:expr, $src:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_512($dst_px, $src, $cov, c127, c8081, c256);
      }};
    }
    macro_rules! over_full_px {
      ($dst_px:expr, $src:expr) => {{
        if opaque_lut {
          *$dst_px = $src;
        } else {
          Self::over_px_k255_slab_512($dst_px, $src, c256);
        }
      }};
    }
    macro_rules! linear_idx {
      ($s:expr) => {{
        Self::linear_idx_clamped_slab_512($s)
      }};
    }
    sweep_linear_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      lut,
      ctx,
      on_row,
      opaque_lut,
      track_rows,
      fill_uniform_full,
      fill_uniform_partial,
      blend_partial_px,
      over_full_px,
      linear_idx,
      linear_span_full_vary_slab_avx512,
      blend_linear_partial_vary_slab_avx512,
      sweep_row_linear_uniform_sorted_slab_avx512,
      sweep_row_linear_uniform_scatter_slab_avx512,
      sweep_row_linear_vary_sorted_slab_avx512,
      sweep_row_linear_vary_scatter_slab_avx512
    )
  }

  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[target_feature(enable = "avx2")]
  fn linear_idx_clamped_slab_avx2(s: f32) -> usize {
    use core::arch::x86_64::{_mm_add_ss, _mm_cvttss_si32, _mm_max_ss, _mm_min_ss, _mm_set_ss, _mm_setzero_ps};
    let sv = _mm_min_ss(_mm_max_ss(_mm_set_ss(s), _mm_setzero_ps()), _mm_set_ss(1023.0));
    (_mm_cvttss_si32(_mm_add_ss(sv, _mm_set_ss(0.5))) as usize) & 1023
  }

  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[target_feature(enable = "avx2")]
  #[allow(unsafe_code)]
  /// # Safety
  /// `dst_px` must be valid for one `u32` read and write. The running CPU must support AVX2 (checked by
  /// `use_avx2()`).
  unsafe fn blend_linear_partial_px_slab_avx2(
    dst_px: *mut u32,
    src: u32,
    cov: u8,
    c127: core::arch::x86_64::__m128i,
    c8081: core::arch::x86_64::__m128i,
    c256: core::arch::x86_64::__m128i,
  ) {
    use core::arch::x86_64::{
      _mm_add_epi16, _mm_cvtepu8_epi16, _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_mulhi_epu16, _mm_mullo_epi16, _mm_packus_epi16,
      _mm_set1_epi16, _mm_shufflelo_epi16, _mm_srli_epi16, _mm_sub_epi16,
    };
    if (src >> 24) == 0 {
      return;
    }
    // SAFETY: caller guarantees `dst_px` is a valid readable/writable pixel.
    unsafe {
      let dv = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(*dst_px as i32));
      let s = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(src as i32));
      let c = _mm_set1_epi16(i16::from(cov));
      let t = _mm_add_epi16(_mm_mullo_epi16(s, c), c127);
      let sc = _mm_srli_epi16::<7>(_mm_mulhi_epu16(t, c8081));
      let inv = _mm_sub_epi16(c256, _mm_shufflelo_epi16::<0xff>(sc));
      let out = _mm_add_epi16(sc, _mm_srli_epi16::<8>(_mm_mullo_epi16(dv, inv)));
      *dst_px = _mm_cvtsi128_si32(_mm_packus_epi16(out, out)) as u32;
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[target_feature(enable = "avx2")]
  #[allow(unsafe_code)]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. The running CPU must support AVX2 (checked by `use_avx2()`).
  unsafe fn fill_uniform_linear_avx2<const OPAQUE_LUT: bool>(dp: *mut u32, len: usize, px: u32) {
    // SAFETY: forwards this function's own `dp..dp.add(len)` contract (and target features).
    unsafe {
      if OPAQUE_LUT || (px >> 24) == 255 {
        Self::fill_opaque_avx2(dp, len, px);
      } else if (px >> 24) != 0 {
        Self::fill_trans_avx2(dp, len, px);
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[target_feature(enable = "avx2")]
  #[allow(unsafe_code, clippy::too_many_arguments)]
  /// # Safety
  /// `dst_ptr..dst_ptr.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed
  /// through any other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads.
  /// `vary_lo <= vary_hi` (guaranteed by every `row_plan` result). The running CPU must support AVX2
  /// (checked by `use_avx2()`).
  unsafe fn linear_span_full_vary_slab_avx2<const OPAQUE_LUT: bool>(
    dst_ptr: *mut u32,
    len: usize,
    lut_ptr: *const u32,
    ctx: &crate::simd::LinearHoisted,
    row_s0: f32,
    x0: usize,
    vary_lo: usize,
    vary_hi: usize,
  ) {
    // SAFETY: caller guarantees `dst_ptr..dst_ptr.add(len)` is valid and `lut_ptr` has 1024 entries.
    unsafe {
      let dst_span = core::slice::from_raw_parts_mut(dst_ptr, len);
      crate::simd::avx2::linear_span_full_vary_avx2::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi);
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[cold]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  #[allow(unsafe_code, clippy::too_many_arguments)]
  /// # Safety
  /// `dst_ptr..dst_ptr.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed
  /// through any other live reference during the call. `vary_lo <= vary_hi` (guaranteed by every
  /// `row_plan` result). The running CPU must support AVX2 (checked by `use_avx2()`).
  unsafe fn blend_linear_partial_vary_slab_avx2(
    dst_ptr: *mut u32,
    len: usize,
    cov: u8,
    x0: usize,
    row_s0: f32,
    vary_lo: usize,
    vary_hi: usize,
    ctx: &crate::simd::LinearHoisted,
    lut: &[u32; 1024],
  ) {
    use core::arch::x86_64::_mm_set1_epi16;
    let x1 = x0 + len;
    // SAFETY: caller guarantees `dst_ptr..dst_ptr.add(len)` is valid writable memory.
    unsafe {
      if x1 <= vary_lo {
        let scaled = crate::simd::src_px_premult(cov, ctx.pre_px);
        if scaled != 0 {
          Self::fill_uniform_linear_avx2::<false>(dst_ptr, len, scaled);
        }
        return;
      }
      if x0 >= vary_hi {
        let scaled = crate::simd::src_px_premult(cov, ctx.post_px);
        if scaled != 0 {
          Self::fill_uniform_linear_avx2::<false>(dst_ptr, len, scaled);
        }
        return;
      }
      if len >= 4 && ((len as i32) as f32) * ctx.s_dx.abs() < 1.5 {
        let idx0 = Self::linear_idx_clamped_slab_avx2(row_s0 + (x0 as i32) as f32 * ctx.s_dx);
        let idx1 = Self::linear_idx_clamped_slab_avx2(row_s0 + ((x0 + len - 1) as i32) as f32 * ctx.s_dx);
        if idx0 == idx1 {
          let scaled = crate::simd::src_px_premult(cov, lut[idx0]);
          if scaled != 0 {
            Self::fill_uniform_linear_avx2::<false>(dst_ptr, len, scaled);
          }
          return;
        }
      }
      if len >= 16 {
        let mut tmp = [0u32; 256];
        let mut off = 0usize;
        while off < len {
          let chunk = (len - off).min(tmp.len());
          Self::linear_span_full_vary_slab_avx2::<true>(tmp.as_mut_ptr(), chunk, lut.as_ptr(), ctx, row_s0, x0 + off, vary_lo, vary_hi);
          crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_ptr.add(off), chunk), &tmp[..chunk], u32::from(cov));
          off += chunk;
        }
      } else {
        let c127 = _mm_set1_epi16(127);
        let c8081 = _mm_set1_epi16(0x8081u16 as i16);
        let c256 = _mm_set1_epi16(256);
        let mut s = row_s0 + (x0 as i32) as f32 * ctx.s_dx;
        let s_dx = ctx.s_dx;
        let mut p = dst_ptr;
        let end = p.add(len);
        while p < end {
          let src = *lut.as_ptr().add(Self::linear_idx_clamped_slab_avx2(s));
          Self::blend_linear_partial_px_slab_avx2(p, src, cov, c127, c8081, c256);
          p = p.add(1);
          s += s_dx;
        }
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place) and `row_px_ptr..row_px_ptr.add(w)` must be one valid writable
  /// pixel row not accessed through any other live reference during the call. The running CPU must support AVX2 (checked by `use_avx2()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_uniform_sorted_slab_avx2(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    w: usize,
    px: u32,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_avx2::<true>($dp, $len, px) } else { Self::fill_uniform_linear_avx2::<false>($dp, $len, px) };
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $cov:expr) => {{
        let scaled = crate::simd::src_px_premult($cov, px);
        if scaled != 0 {
          Self::fill_uniform_linear_avx2::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_avx2($dst_px, px, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_linear_uniform_sorted_slab_body!(row_ptr, row_len, row_px_ptr, w, px, opaque_lut, fill_full, fill_partial, blend_edge_px)
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row. The running CPU must support AVX2 (checked by `use_avx2()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_uniform_scatter_slab_avx2(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    ctx: &ScatterUniformLinearCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let px = ctx.px;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_avx2::<true>($dp, $len, px) } else { Self::fill_uniform_linear_avx2::<false>($dp, $len, px) };
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $cov:expr) => {{
        let scaled = crate::simd::src_px_premult($cov, px);
        if scaled != 0 {
          Self::fill_uniform_linear_avx2::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_avx2($dst_px, px, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_linear_uniform_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, ctx, fill_full, fill_partial, blend_edge_px)
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place), `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable
  /// pixel row not otherwise accessed during the call, `ctx.lut_ptr` must be valid for 1024
  /// `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. The running CPU must support AVX2 (checked by `use_avx2()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_vary_sorted_slab_avx2(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    lctx: &LinearRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let lut_ptr = lctx.lut_ptr;
    let ctx = lctx.ctx;
    let row_s0 = lctx.row_s0;
    let s_dx = ctx.s_dx;
    let vary_lo = lctx.vary_lo;
    let vary_hi = lctx.vary_hi;
    let pre_px = ctx.pre_px;
    let post_px = ctx.post_px;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        let x0 = $x0;
        let len = $len;
        if len == 1 {
          let src = if x0 < vary_lo {
            pre_px
          } else if x0 >= vary_hi {
            post_px
          } else {
            *lut_ptr.add(Self::linear_idx_clamped_slab_avx2(row_s0 + (x0 as i32) as f32 * s_dx))
          };
          if opaque_lut {
            *$rp.add(x0) = src;
          } else {
            crate::simd::over_px_k255(&mut *$rp.add(x0), src);
          }
        } else if len <= 4 {
          let mut s = row_s0 + (x0 as i32) as f32 * s_dx;
          let mut p = $rp.add(x0);
          let end = p.add(len);
          while p < end {
            let src = *lut_ptr.add(Self::linear_idx_clamped_slab_avx2(s));
            if opaque_lut {
              *p = src;
            } else {
              crate::simd::over_px_k255(&mut *p, src);
            }
            p = p.add(1);
            s += s_dx;
          }
        } else {
          if opaque_lut { Self::linear_span_full_vary_slab_avx2::<true>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) } else { Self::linear_span_full_vary_slab_avx2::<false>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) };
        }
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        let lut_arr: &[u32; 1024] = &*(lut_ptr.cast::<[u32; 1024]>());
        Self::blend_linear_partial_vary_slab_avx2($rp.add($x0), $len, $cov, $x0, row_s0, vary_lo, vary_hi, ctx, lut_arr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = if col < vary_lo {
          pre_px
        } else if col >= vary_hi {
          post_px
        } else {
          *lut_ptr.add(Self::linear_idx_clamped_slab_avx2(row_s0 + (col as i32) as f32 * s_dx))
        };
        Self::blend_linear_partial_px_slab_avx2($rp.add(col), src, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_linear_vary_sorted_slab_body!(row_ptr, row_len, row_px_ptr, lctx, opaque_lut, sweep_row_linear_vary_sorted_clipped_slab, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row; `ctx.lut_ptr` must
  /// be valid for 1024 `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. The running CPU must support AVX2 (checked by `use_avx2()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_vary_scatter_slab_avx2(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    sctx: &ScatterLinearCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let lut_ptr = sctx.lut_ptr;
    let ctx = sctx.ctx;
    let row_s0 = sctx.row_s0;
    let s_dx = ctx.s_dx;
    let vary_lo = sctx.vary_lo;
    let vary_hi = sctx.vary_hi;
    let pre_px = ctx.pre_px;
    let post_px = ctx.post_px;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        let x0 = $x0;
        let len = $len;
        if len == 1 {
          let src = if x0 < vary_lo {
            pre_px
          } else if x0 >= vary_hi {
            post_px
          } else {
            *lut_ptr.add(Self::linear_idx_clamped_slab_avx2(row_s0 + (x0 as i32) as f32 * s_dx))
          };
          if opaque_lut {
            *$rp.add(x0) = src;
          } else {
            crate::simd::over_px_k255(&mut *$rp.add(x0), src);
          }
        } else if len <= 4 {
          let mut s = row_s0 + (x0 as i32) as f32 * s_dx;
          let mut p = $rp.add(x0);
          let end = p.add(len);
          while p < end {
            let src = *lut_ptr.add(Self::linear_idx_clamped_slab_avx2(s));
            if opaque_lut {
              *p = src;
            } else {
              crate::simd::over_px_k255(&mut *p, src);
            }
            p = p.add(1);
            s += s_dx;
          }
        } else {
          if opaque_lut { Self::linear_span_full_vary_slab_avx2::<true>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) } else { Self::linear_span_full_vary_slab_avx2::<false>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) };
        }
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        let lut_arr: &[u32; 1024] = &*(lut_ptr.cast::<[u32; 1024]>());
        Self::blend_linear_partial_vary_slab_avx2($rp.add($x0), $len, $cov, $x0, row_s0, vary_lo, vary_hi, ctx, lut_arr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = if col < vary_lo {
          pre_px
        } else if col >= vary_hi {
          post_px
        } else {
          *lut_ptr.add(Self::linear_idx_clamped_slab_avx2(row_s0 + (col as i32) as f32 * s_dx))
        };
        Self::blend_linear_partial_px_slab_avx2($rp.add(col), src, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_linear_vary_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, sctx, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  /// Hoisted AVX2 fused `(NonZero, antialias)` linear-gradient sweep across `y0..=y1`.
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  #[allow(clippy::too_many_arguments)]
  fn sweep_linear_nz_aa_slab_avx2(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    lut: &[u32; 1024],
    ctx: &crate::simd::LinearHoisted,
    opaque_lut: bool,
    track_rows: bool,
    on_row: &mut dyn FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_uniform_full {
      ($dp:expr, $len:expr, $px:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_avx2::<true>($dp, $len, $px) } else { Self::fill_uniform_linear_avx2::<false>($dp, $len, $px) };
      }};
    }
    macro_rules! fill_uniform_partial {
      ($dp:expr, $len:expr, $px:expr, $cov:expr) => {{
        let scaled = crate::simd::src_px_premult($cov, $px);
        if scaled != 0 {
          Self::fill_uniform_linear_avx2::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_partial_px {
      ($dst_px:expr, $src:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_avx2($dst_px, $src, $cov, c127, c8081, c256);
      }};
    }
    macro_rules! over_full_px {
      ($dst_px:expr, $src:expr) => {{
        if opaque_lut {
          *$dst_px = $src;
        } else {
          crate::simd::over_px_k255(&mut *$dst_px, $src);
        }
      }};
    }
    macro_rules! linear_idx {
      ($s:expr) => {{
        Self::linear_idx_clamped_slab_avx2($s)
      }};
    }
    sweep_linear_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      lut,
      ctx,
      on_row,
      opaque_lut,
      track_rows,
      fill_uniform_full,
      fill_uniform_partial,
      blend_partial_px,
      over_full_px,
      linear_idx,
      linear_span_full_vary_slab_avx2,
      blend_linear_partial_vary_slab_avx2,
      sweep_row_linear_uniform_sorted_slab_avx2,
      sweep_row_linear_uniform_scatter_slab_avx2,
      sweep_row_linear_vary_sorted_slab_avx2,
      sweep_row_linear_vary_scatter_slab_avx2
    )
  }

  #[cfg(target_arch = "aarch64")]
  #[inline]
  #[target_feature(enable = "neon")]
  fn linear_idx_clamped_slab_neon(s: f32) -> usize {
    let c = s.max(0.0).min(1023.0);
    // SAFETY: `c` is finite in `[0.0, 1023.0]`, so `c + 0.5 ∈ [0.5, 1023.5]`.
    #[allow(unsafe_code)]
    let idx = unsafe { (c + 0.5).to_int_unchecked::<i32>() as usize };
    idx & 1023
  }

  #[cfg(target_arch = "aarch64")]
  #[inline]
  #[target_feature(enable = "neon")]
  #[allow(unsafe_code)]
  /// # Safety
  /// `dst_px` must be valid for one `u32` read and write. NEON must be available (architecturally
  /// mandatory on aarch64).
  unsafe fn blend_linear_partial_px_slab_neon(dst_px: *mut u32, src: u32, cov: u8, c256: core::arch::aarch64::uint16x4_t) {
    use core::arch::aarch64::{
      vadd_u16, vcombine_u16, vdup_lane_u16, vdup_n_u16, vdup_n_u32, vget_lane_u32, vget_low_u16, vmovl_u8, vmul_u16, vqmovn_u16,
      vreinterpret_u32_u8, vreinterpret_u8_u32, vrshr_n_u16, vrsra_n_u16, vshr_n_u16, vsub_u16,
    };
    if (src >> 24) == 0 {
      return;
    }
    // SAFETY: caller guarantees `dst_px` is a valid readable/writable pixel.
    unsafe {
      let d = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(*dst_px))));
      let s = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(src))));
      let c = vdup_n_u16(u16::from(cov));
      let prod = vmul_u16(s, c);
      let sc = vrshr_n_u16::<8>(vrsra_n_u16::<8>(prod, prod));
      let sc_a = vdup_lane_u16::<3>(sc);
      let d_att = vshr_n_u16::<8>(vmul_u16(d, vsub_u16(c256, sc_a)));
      let sum = vadd_u16(sc, d_att);
      let out = vqmovn_u16(vcombine_u16(sum, sum));
      *dst_px = vget_lane_u32::<0>(vreinterpret_u32_u8(out));
    }
  }

  #[cfg(target_arch = "aarch64")]
  #[inline]
  #[target_feature(enable = "neon")]
  #[allow(unsafe_code)]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. NEON must be available (architecturally mandatory on aarch64).
  unsafe fn fill_uniform_linear_neon<const OPAQUE_LUT: bool>(dp: *mut u32, len: usize, px: u32) {
    // SAFETY: forwards this function's own `dp..dp.add(len)` contract (and target features).
    unsafe {
      if OPAQUE_LUT || (px >> 24) == 255 {
        Self::fill_opaque_neon(dp, len, px);
      } else if (px >> 24) != 0 {
        Self::fill_trans_neon(dp, len, px);
      }
    }
  }

  #[cfg(target_arch = "aarch64")]
  #[inline]
  #[target_feature(enable = "neon")]
  #[allow(unsafe_code, clippy::too_many_arguments)]
  /// # Safety
  /// `dst_ptr..dst_ptr.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed
  /// through any other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads.
  /// `vary_lo <= vary_hi` (guaranteed by every `row_plan` result). NEON must be available
  /// (architecturally mandatory on aarch64).
  unsafe fn linear_span_full_vary_slab_neon<const OPAQUE_LUT: bool>(
    dst_ptr: *mut u32,
    len: usize,
    lut_ptr: *const u32,
    ctx: &crate::simd::LinearHoisted,
    row_s0: f32,
    x0: usize,
    vary_lo: usize,
    vary_hi: usize,
  ) {
    // SAFETY: caller guarantees `dst_ptr..dst_ptr.add(len)` is valid and `lut_ptr` has 1024 entries.
    unsafe {
      let dst_span = core::slice::from_raw_parts_mut(dst_ptr, len);
      crate::simd::neon::linear_span_full_vary_neon::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi);
    }
  }

  #[cfg(target_arch = "aarch64")]
  #[cold]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  #[allow(unsafe_code, clippy::too_many_arguments)]
  /// # Safety
  /// `dst_ptr..dst_ptr.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed
  /// through any other live reference during the call. `vary_lo <= vary_hi` (guaranteed by every
  /// `row_plan` result). NEON must be available (architecturally mandatory on aarch64).
  unsafe fn blend_linear_partial_vary_slab_neon(
    dst_ptr: *mut u32,
    len: usize,
    cov: u8,
    x0: usize,
    row_s0: f32,
    vary_lo: usize,
    vary_hi: usize,
    ctx: &crate::simd::LinearHoisted,
    lut: &[u32; 1024],
  ) {
    use core::arch::aarch64::vdup_n_u16;
    let x1 = x0 + len;
    // SAFETY: caller guarantees `dst_ptr..dst_ptr.add(len)` is valid writable memory.
    unsafe {
      if x1 <= vary_lo {
        let scaled = crate::simd::src_px_premult(cov, ctx.pre_px);
        if scaled != 0 {
          Self::fill_uniform_linear_neon::<false>(dst_ptr, len, scaled);
        }
        return;
      }
      if x0 >= vary_hi {
        let scaled = crate::simd::src_px_premult(cov, ctx.post_px);
        if scaled != 0 {
          Self::fill_uniform_linear_neon::<false>(dst_ptr, len, scaled);
        }
        return;
      }
      if len >= 4 && ((len as i32) as f32) * ctx.s_dx.abs() < 1.5 {
        let idx0 = Self::linear_idx_clamped_slab_neon(row_s0 + (x0 as i32) as f32 * ctx.s_dx);
        let idx1 = Self::linear_idx_clamped_slab_neon(row_s0 + ((x0 + len - 1) as i32) as f32 * ctx.s_dx);
        if idx0 == idx1 {
          let scaled = crate::simd::src_px_premult(cov, lut[idx0]);
          if scaled != 0 {
            Self::fill_uniform_linear_neon::<false>(dst_ptr, len, scaled);
          }
          return;
        }
      }
      if len >= 16 {
        let mut tmp = [0u32; 256];
        let mut off = 0usize;
        while off < len {
          let chunk = (len - off).min(tmp.len());
          Self::linear_span_full_vary_slab_neon::<true>(tmp.as_mut_ptr(), chunk, lut.as_ptr(), ctx, row_s0, x0 + off, vary_lo, vary_hi);
          crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_ptr.add(off), chunk), &tmp[..chunk], u32::from(cov));
          off += chunk;
        }
      } else {
        let c256 = vdup_n_u16(256);
        let mut s = row_s0 + (x0 as i32) as f32 * ctx.s_dx;
        let s_dx = ctx.s_dx;
        let mut p = dst_ptr;
        let end = p.add(len);
        while p < end {
          let src = *lut.as_ptr().add(Self::linear_idx_clamped_slab_neon(s));
          Self::blend_linear_partial_px_slab_neon(p, src, cov, c256);
          p = p.add(1);
          s += s_dx;
        }
      }
    }
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place) and `row_px_ptr..row_px_ptr.add(w)` must be one valid writable
  /// pixel row not accessed through any other live reference during the call. NEON must be available (architecturally mandatory on aarch64).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_uniform_sorted_slab_neon(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    w: usize,
    px: u32,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::aarch64::vdup_n_u16;
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let c256 = vdup_n_u16(256);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_neon::<true>($dp, $len, px) } else { Self::fill_uniform_linear_neon::<false>($dp, $len, px) };
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $cov:expr) => {{
        let scaled = crate::simd::src_px_premult($cov, px);
        if scaled != 0 {
          Self::fill_uniform_linear_neon::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_neon($dst_px, px, $cov, c256);
      }};
    }
    sweep_row_linear_uniform_sorted_slab_body!(row_ptr, row_len, row_px_ptr, w, px, opaque_lut, fill_full, fill_partial, blend_edge_px)
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row. NEON must be available (architecturally mandatory on aarch64).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_uniform_scatter_slab_neon(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    ctx: &ScatterUniformLinearCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::aarch64::vdup_n_u16;
    let px = ctx.px;
    let c256 = vdup_n_u16(256);
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_neon::<true>($dp, $len, px) } else { Self::fill_uniform_linear_neon::<false>($dp, $len, px) };
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $cov:expr) => {{
        let scaled = crate::simd::src_px_premult($cov, px);
        if scaled != 0 {
          Self::fill_uniform_linear_neon::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_neon($dst_px, px, $cov, c256);
      }};
    }
    sweep_row_linear_uniform_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, ctx, fill_full, fill_partial, blend_edge_px)
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place), `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable
  /// pixel row not otherwise accessed during the call, `ctx.lut_ptr` must be valid for 1024
  /// `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. NEON must be available (architecturally mandatory on aarch64).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_vary_sorted_slab_neon(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    lctx: &LinearRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::aarch64::vdup_n_u16;
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let lut_ptr = lctx.lut_ptr;
    let ctx = lctx.ctx;
    let row_s0 = lctx.row_s0;
    let s_dx = ctx.s_dx;
    let vary_lo = lctx.vary_lo;
    let vary_hi = lctx.vary_hi;
    let pre_px = ctx.pre_px;
    let post_px = ctx.post_px;
    let c256 = vdup_n_u16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        let x0 = $x0;
        let len = $len;
        if len == 1 {
          let src = if x0 < vary_lo {
            pre_px
          } else if x0 >= vary_hi {
            post_px
          } else {
            *lut_ptr.add(Self::linear_idx_clamped_slab_neon(row_s0 + (x0 as i32) as f32 * s_dx))
          };
          if opaque_lut {
            *$rp.add(x0) = src;
          } else {
            crate::simd::over_px_k255(&mut *$rp.add(x0), src);
          }
        } else if len <= 3 {
          let mut s = row_s0 + (x0 as i32) as f32 * s_dx;
          let mut p = $rp.add(x0);
          let end = p.add(len);
          while p < end {
            let src = *lut_ptr.add(Self::linear_idx_clamped_slab_neon(s));
            if opaque_lut {
              *p = src;
            } else {
              crate::simd::over_px_k255(&mut *p, src);
            }
            p = p.add(1);
            s += s_dx;
          }
        } else {
          if opaque_lut { Self::linear_span_full_vary_slab_neon::<true>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) } else { Self::linear_span_full_vary_slab_neon::<false>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) };
        }
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        let lut_arr: &[u32; 1024] = &*(lut_ptr.cast::<[u32; 1024]>());
        Self::blend_linear_partial_vary_slab_neon($rp.add($x0), $len, $cov, $x0, row_s0, vary_lo, vary_hi, ctx, lut_arr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = if col < vary_lo {
          pre_px
        } else if col >= vary_hi {
          post_px
        } else {
          *lut_ptr.add(Self::linear_idx_clamped_slab_neon(row_s0 + (col as i32) as f32 * s_dx))
        };
        Self::blend_linear_partial_px_slab_neon($rp.add(col), src, $cov, c256);
      }};
    }
    sweep_row_linear_vary_sorted_slab_body!(row_ptr, row_len, row_px_ptr, lctx, opaque_lut, sweep_row_linear_vary_sorted_clipped_slab, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row; `ctx.lut_ptr` must
  /// be valid for 1024 `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. NEON must be available (architecturally mandatory on aarch64).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_vary_scatter_slab_neon(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    sctx: &ScatterLinearCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::aarch64::vdup_n_u16;
    let lut_ptr = sctx.lut_ptr;
    let ctx = sctx.ctx;
    let row_s0 = sctx.row_s0;
    let s_dx = ctx.s_dx;
    let vary_lo = sctx.vary_lo;
    let vary_hi = sctx.vary_hi;
    let pre_px = ctx.pre_px;
    let post_px = ctx.post_px;
    let c256 = vdup_n_u16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        let x0 = $x0;
        let len = $len;
        if len == 1 {
          let src = if x0 < vary_lo {
            pre_px
          } else if x0 >= vary_hi {
            post_px
          } else {
            *lut_ptr.add(Self::linear_idx_clamped_slab_neon(row_s0 + (x0 as i32) as f32 * s_dx))
          };
          if opaque_lut {
            *$rp.add(x0) = src;
          } else {
            crate::simd::over_px_k255(&mut *$rp.add(x0), src);
          }
        } else if len <= 3 {
          let mut s = row_s0 + (x0 as i32) as f32 * s_dx;
          let mut p = $rp.add(x0);
          let end = p.add(len);
          while p < end {
            let src = *lut_ptr.add(Self::linear_idx_clamped_slab_neon(s));
            if opaque_lut {
              *p = src;
            } else {
              crate::simd::over_px_k255(&mut *p, src);
            }
            p = p.add(1);
            s += s_dx;
          }
        } else {
          if opaque_lut { Self::linear_span_full_vary_slab_neon::<true>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) } else { Self::linear_span_full_vary_slab_neon::<false>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) };
        }
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        let lut_arr: &[u32; 1024] = &*(lut_ptr.cast::<[u32; 1024]>());
        Self::blend_linear_partial_vary_slab_neon($rp.add($x0), $len, $cov, $x0, row_s0, vary_lo, vary_hi, ctx, lut_arr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = if col < vary_lo {
          pre_px
        } else if col >= vary_hi {
          post_px
        } else {
          *lut_ptr.add(Self::linear_idx_clamped_slab_neon(row_s0 + (col as i32) as f32 * s_dx))
        };
        Self::blend_linear_partial_px_slab_neon($rp.add(col), src, $cov, c256);
      }};
    }
    sweep_row_linear_vary_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, sctx, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  /// Hoisted ARM64 NEON fused `(NonZero, antialias)` linear-gradient sweep across `y0..=y1`.
  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  #[allow(clippy::too_many_arguments)]
  fn sweep_linear_nz_aa_slab_neon(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    lut: &[u32; 1024],
    ctx: &crate::simd::LinearHoisted,
    opaque_lut: bool,
    track_rows: bool,
    on_row: &mut dyn FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    use core::arch::aarch64::vdup_n_u16;
    let c256 = vdup_n_u16(256);
    macro_rules! fill_uniform_full {
      ($dp:expr, $len:expr, $px:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_neon::<true>($dp, $len, $px) } else { Self::fill_uniform_linear_neon::<false>($dp, $len, $px) };
      }};
    }
    macro_rules! fill_uniform_partial {
      ($dp:expr, $len:expr, $px:expr, $cov:expr) => {{
        let scaled = crate::simd::src_px_premult($cov, $px);
        if scaled != 0 {
          Self::fill_uniform_linear_neon::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_partial_px {
      ($dst_px:expr, $src:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_neon($dst_px, $src, $cov, c256);
      }};
    }
    macro_rules! over_full_px {
      ($dst_px:expr, $src:expr) => {{
        if opaque_lut {
          *$dst_px = $src;
        } else {
          crate::simd::over_px_k255(&mut *$dst_px, $src);
        }
      }};
    }
    macro_rules! linear_idx {
      ($s:expr) => {{
        Self::linear_idx_clamped_slab_neon($s)
      }};
    }
    sweep_linear_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      lut,
      ctx,
      on_row,
      opaque_lut,
      track_rows,
      fill_uniform_full,
      fill_uniform_partial,
      blend_partial_px,
      over_full_px,
      linear_idx,
      linear_span_full_vary_slab_neon,
      blend_linear_partial_vary_slab_neon,
      sweep_row_linear_uniform_sorted_slab_neon,
      sweep_row_linear_uniform_scatter_slab_neon,
      sweep_row_linear_vary_sorted_slab_neon,
      sweep_row_linear_vary_scatter_slab_neon
    )
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(always)]
  fn linear_idx_clamped_slab_wasm(s: f32) -> usize {
    let c = s.max(0.0).min(1023.0);
    // SAFETY: `c` is finite in `[0.0, 1023.0]`, so `c + 0.5 ∈ [0.5, 1023.5]`.
    #[allow(unsafe_code)]
    let idx = unsafe { (c + 0.5).to_int_unchecked::<i32>() as usize };
    idx & 1023
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(always)]
  #[allow(unsafe_code)]
  /// # Safety
  /// `dst_px` must be valid for one `u32` read and write.
  unsafe fn blend_linear_partial_px_slab_wasm(dst_px: *mut u32, src: u32, cov: u8) {
    if (src >> 24) == 0 {
      return;
    }
    let covu = u32::from(cov);
    let s_rb = crate::simd::div255_round_pair(src & 0x00ff_00ff, covu);
    let s_ga_hi = crate::simd::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
    let s_a = s_ga_hi >> 24;
    // SAFETY: caller guarantees `dst_px` is a valid readable/writable pixel.
    unsafe {
      *dst_px = crate::simd::blend_over_premult_swar(*dst_px, s_rb, s_ga_hi, 256 - s_a);
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(always)]
  #[allow(unsafe_code)]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call.
  unsafe fn fill_uniform_linear_wasm<const OPAQUE_LUT: bool>(dp: *mut u32, len: usize, px: u32) {
    // SAFETY: forwards this function's own `dp..dp.add(len)` contract (and target features).
    unsafe {
      if OPAQUE_LUT || (px >> 24) == 255 {
        Self::fill_opaque_wasm(dp, len, px);
      } else if (px >> 24) != 0 {
        Self::fill_trans_wasm(dp, len, px);
      }
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(always)]
  fn over_packed_4_slab_wasm(dv: core::arch::wasm32::v128, sv: core::arch::wasm32::v128, aidx: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::{
      u16x8_extend_high_u8x16, u16x8_extend_low_u8x16, u16x8_mul, u16x8_shr, u16x8_splat, u16x8_sub, u8x16_add_sat, u8x16_narrow_i16x8,
      u8x16_swizzle,
    };
    let sa_u8 = u8x16_swizzle(sv, aidx);
    let c256 = u16x8_splat(256);
    let inv_lo = u16x8_sub(c256, u16x8_extend_low_u8x16(sa_u8));
    let inv_hi = u16x8_sub(c256, u16x8_extend_high_u8x16(sa_u8));
    let att_lo = u16x8_shr(u16x8_mul(u16x8_extend_low_u8x16(dv), inv_lo), 8);
    let att_hi = u16x8_shr(u16x8_mul(u16x8_extend_high_u8x16(dv), inv_hi), 8);
    u8x16_add_sat(sv, u8x16_narrow_i16x8(att_lo, att_hi))
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(always)]
  #[allow(unsafe_code)]
  /// # Safety
  /// `dst..dst.add(4)` must be valid for reads and writes of `4` `u32`s and not accessed through any
  /// other live reference during the call.
  unsafe fn over_4_ptr_slab_wasm(dst: *mut u32, sv: core::arch::wasm32::v128, aidx: core::arch::wasm32::v128) {
    use core::arch::wasm32::{u8x16_bitmask, u8x16_eq, u8x16_splat, v128, v128_load, v128_store};
    // SAFETY: caller guarantees `dst..dst.add(4)` is valid readable/writable memory.
    unsafe {
      if (u8x16_bitmask(u8x16_eq(sv, u8x16_splat(0xff))) & 0x8888) == 0x8888 {
        v128_store(dst.cast::<v128>(), sv);
      } else {
        let dv = v128_load(dst.cast::<v128>());
        v128_store(dst.cast::<v128>(), Self::over_packed_4_slab_wasm(dv, sv, aidx));
      }
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(always)]
  #[allow(unsafe_code)]
  /// # Safety
  /// `dst..dst.add(32)` must be valid for reads and writes of 32 bytes (8 pixels) and not otherwise
  /// accessed during the call.
  unsafe fn blend_uniform_8_slab_wasm(dst: *mut u8, src16: core::arch::wasm32::v128, inv8: core::arch::wasm32::v128) {
    use core::arch::wasm32::{
      u16x8_extmul_high_u8x16, u16x8_extmul_low_u8x16, u16x8_shr, u8x16_add_sat, u8x16_narrow_i16x8, v128, v128_load, v128_store,
    };
    // SAFETY: caller guarantees `dst..dst.add(32)` is valid writable memory.
    unsafe {
      let d0 = v128_load(dst.cast::<v128>());
      let d1 = v128_load(dst.add(16).cast::<v128>());
      let a0 = u8x16_narrow_i16x8(u16x8_shr(u16x8_extmul_low_u8x16(d0, inv8), 8), u16x8_shr(u16x8_extmul_high_u8x16(d0, inv8), 8));
      let a1 = u8x16_narrow_i16x8(u16x8_shr(u16x8_extmul_low_u8x16(d1, inv8), 8), u16x8_shr(u16x8_extmul_high_u8x16(d1, inv8), 8));
      v128_store(dst.cast::<v128>(), u8x16_add_sat(src16, a0));
      v128_store(dst.add(16).cast::<v128>(), u8x16_add_sat(src16, a1));
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline]
  #[allow(unsafe_code)]
  /// # Safety
  /// `dp..dp.add(4 * BLOCK8 * 8)` must be valid for reads and writes of `4 * BLOCK8 * 8` `u32`s and not
  /// accessed through any other live reference during the call.
  unsafe fn emit_4blocks_slab_wasm<const OPAQUE_LUT: bool, const BLOCK8: usize>(dp: *mut u32, ps: [u32; 4]) {
    use core::arch::wasm32::{u32x4_splat, u8x16_splat, v128, v128_store};
    // SAFETY: caller guarantees `dp..dp.add(4 * BLOCK8 * 8)` is valid writable memory.
    unsafe {
      let store_block = |dst: *mut u32, sv: v128| {
        for k in 0..BLOCK8 {
          v128_store(dst.add(k * 8).cast::<v128>(), sv);
          v128_store(dst.add(k * 8 + 4).cast::<v128>(), sv);
        }
      };
      if OPAQUE_LUT {
        for (bi, &px) in ps.iter().enumerate() {
          store_block(dp.add(bi * BLOCK8 * 8), u32x4_splat(px));
        }
      } else if (ps[0] | ps[1] | ps[2] | ps[3]) != 0 {
        if (ps[0] & ps[1] & ps[2] & ps[3]) >= 0xff00_0000 {
          for (bi, &px) in ps.iter().enumerate() {
            store_block(dp.add(bi * BLOCK8 * 8), u32x4_splat(px));
          }
        } else {
          for (bi, &px) in ps.iter().enumerate() {
            let sa = px >> 24;
            if sa == 0 {
              continue;
            }
            let dst = dp.add(bi * BLOCK8 * 8);
            let sv = u32x4_splat(px);
            if sa == 255 {
              store_block(dst, sv);
            } else {
              let inv8 = u8x16_splat((256 - sa) as u8);
              for k in 0..BLOCK8 {
                Self::blend_uniform_8_slab_wasm(dst.add(k * 8).cast::<u8>(), sv, inv8);
              }
            }
          }
        }
      }
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  #[allow(unsafe_code, clippy::too_many_arguments)]
  /// # Safety
  /// `dst_ptr..dst_ptr.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed
  /// through any other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads.
  /// `vary_lo <= vary_hi` (guaranteed by every `row_plan` result).
  unsafe fn linear_span_full_vary_slab_wasm<const OPAQUE_LUT: bool>(
    dst_ptr: *mut u32,
    len: usize,
    lut_ptr: *const u32,
    ctx: &LinearHoisted,
    row_s0: f32,
    x0: usize,
    vary_lo: usize,
    vary_hi: usize,
  ) {
    use core::arch::wasm32::*;
    let x1 = x0 + len;
    let in_lo = vary_lo.max(x0).min(x1) - x0;
    let in_hi = vary_hi.max(x0).min(x1) - x0;
    // SAFETY: caller guarantees `dst_ptr..dst_ptr.add(len)` is valid and `lut_ptr` has 1024 entries.
    unsafe {
      if in_lo == len {
        Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(dst_ptr, len, ctx.pre_px);
        return;
      }
      if in_hi == 0 {
        Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(dst_ptr, len, ctx.post_px);
        return;
      }
      if in_lo > 0 {
        Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(dst_ptr, in_lo, ctx.pre_px);
      }
      if in_hi < len {
        Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(dst_ptr.add(in_hi), len - in_hi, ctx.post_px);
      }
      let n = in_hi - in_lo;
      if n == 0 {
        return;
      }
      let mut dp = dst_ptr.add(in_lo);
      let mid_x0 = x0 + in_lo;
      if n >= 4 && ((n as i32) as f32) * ctx.s_dx.abs() < 1.5 {
        let idx0 = Self::linear_idx_clamped_slab_wasm(row_s0 + (mid_x0 as i32) as f32 * ctx.s_dx);
        let idx1 = Self::linear_idx_clamped_slab_wasm(row_s0 + ((mid_x0 + n - 1) as i32) as f32 * ctx.s_dx);
        if idx0 == idx1 {
          Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(dp, n, *lut_ptr.add(idx0));
          return;
        }
      }
      let lanes = f32x4(0.0, 1.0, 2.0, 3.0);
      let aidx = u8x16(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
      let mut rem = n;
      let mut cur_x0 = mid_x0;
      if ctx.smooth_step == 16 && rem >= 16 {
        let mut s = row_s0 + ((cur_x0 as i32) as f32 + 7.5) * ctx.s_dx;
        let s_step16 = 16.0 * ctx.s_dx;
        while rem >= 16 {
          let px = *lut_ptr.add(Self::linear_idx_clamped_slab_wasm(s));
          Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(dp, 16, px);
          dp = dp.add(16);
          s += s_step16;
          rem -= 16;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = mid_x0 + (n - rem);
      }
      if ctx.smooth_step >= 8 && rem >= 8 {
        let mut s = row_s0 + ((cur_x0 as i32) as f32 + 3.5) * ctx.s_dx;
        let s_step8 = 8.0 * ctx.s_dx;
        while rem >= 8 {
          let px = *lut_ptr.add(Self::linear_idx_clamped_slab_wasm(s));
          Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(dp, 8, px);
          dp = dp.add(8);
          s += s_step8;
          rem -= 8;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = mid_x0 + (n - rem);
      }
      if ctx.smooth_step >= 4 && rem >= 4 {
        let mut s = row_s0 + ((cur_x0 as i32) as f32 + 1.5) * ctx.s_dx;
        let s_step4 = 4.0 * ctx.s_dx;
        while rem >= 4 {
          let px = *lut_ptr.add(Self::linear_idx_clamped_slab_wasm(s));
          Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(dp, 4, px);
          dp = dp.add(4);
          s += s_step4;
          rem -= 4;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = mid_x0 + (n - rem);
      }
      if ctx.smooth_step >= 2 && rem >= 4 {
        let mut s = row_s0 + ((cur_x0 as i32) as f32 + 0.5) * ctx.s_dx;
        let s_step2 = 2.0 * ctx.s_dx;
        let s_step4 = 4.0 * ctx.s_dx;
        while rem >= 4 {
          let p0 = *lut_ptr.add(Self::linear_idx_clamped_slab_wasm(s));
          let p1 = *lut_ptr.add(Self::linear_idx_clamped_slab_wasm(s + s_step2));
          let sv = u32x4(p0, p0, p1, p1);
          if OPAQUE_LUT {
            v128_store(dp.cast::<v128>(), sv);
          } else if (p0 | p1) != 0 {
            if (p0 & p1) >= 0xff00_0000 {
              v128_store(dp.cast::<v128>(), sv);
            } else {
              let dv = v128_load(dp.cast::<v128>());
              v128_store(dp.cast::<v128>(), Self::over_packed_4_slab_wasm(dv, sv, aidx));
            }
          }
          dp = dp.add(4);
          s += s_step4;
          rem -= 4;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = mid_x0 + (n - rem);
      }
      if rem >= 4 {
        let zero_v = f32x4_splat(0.0);
        let max_sv = f32x4_splat(1023.0);
        let half_v = f32x4_splat(0.5);
        let step4 = f32x4_splat(4.0 * ctx.s_dx);
        let s_start = row_s0 + (cur_x0 as i32) as f32 * ctx.s_dx;
        let mut st = f32x4_add(f32x4_splat(s_start), f32x4_mul(lanes, f32x4_splat(ctx.s_dx)));
        while rem >= 4 {
          let idx = u32x4_trunc_sat_f32x4(f32x4_add(f32x4_pmin(f32x4_pmax(st, zero_v), max_sv), half_v));
          let p0 = *lut_ptr.add((u32x4_extract_lane::<0>(idx) as usize) & 1023);
          let p1 = *lut_ptr.add((u32x4_extract_lane::<1>(idx) as usize) & 1023);
          let p2 = *lut_ptr.add((u32x4_extract_lane::<2>(idx) as usize) & 1023);
          let p3 = *lut_ptr.add((u32x4_extract_lane::<3>(idx) as usize) & 1023);
          let sv = u32x4(p0, p1, p2, p3);
          if OPAQUE_LUT {
            v128_store(dp.cast::<v128>(), sv);
          } else if (p0 | p1 | p2 | p3) != 0 {
            if (p0 & p1 & p2 & p3) >= 0xff00_0000 {
              v128_store(dp.cast::<v128>(), sv);
            } else {
              let dv = v128_load(dp.cast::<v128>());
              v128_store(dp.cast::<v128>(), Self::over_packed_4_slab_wasm(dv, sv, aidx));
            }
          }
          dp = dp.add(4);
          st = f32x4_add(st, step4);
          rem -= 4;
        }
        cur_x0 = mid_x0 + (n - rem);
      }
      let mut s = row_s0 + (cur_x0 as i32) as f32 * ctx.s_dx;
      let s_dx = ctx.s_dx;
      while rem > 0 {
        let src = *lut_ptr.add(Self::linear_idx_clamped_slab_wasm(s));
        if OPAQUE_LUT {
          *dp = src;
        } else {
          crate::simd::over_px_k255(&mut *dp, src);
        }
        dp = dp.add(1);
        s += s_dx;
        rem -= 1;
      }
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[cold]
  #[inline(never)]
  #[allow(unsafe_code, clippy::too_many_arguments)]
  /// # Safety
  /// `dst_ptr..dst_ptr.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed
  /// through any other live reference during the call. `vary_lo <= vary_hi` (guaranteed by every
  /// `row_plan` result).
  unsafe fn blend_linear_partial_vary_slab_wasm(
    dst_ptr: *mut u32,
    len: usize,
    cov: u8,
    x0: usize,
    row_s0: f32,
    vary_lo: usize,
    vary_hi: usize,
    ctx: &LinearHoisted,
    lut: &[u32; 1024],
  ) {
    let x1 = x0 + len;
    // SAFETY: caller guarantees `dst_ptr..dst_ptr.add(len)` is valid writable memory.
    unsafe {
      if x1 <= vary_lo {
        let scaled = src_px_premult(cov, ctx.pre_px);
        if scaled != 0 {
          Self::fill_uniform_linear_wasm::<false>(dst_ptr, len, scaled);
        }
        return;
      }
      if x0 >= vary_hi {
        let scaled = src_px_premult(cov, ctx.post_px);
        if scaled != 0 {
          Self::fill_uniform_linear_wasm::<false>(dst_ptr, len, scaled);
        }
        return;
      }
      if len >= 4 && ((len as i32) as f32) * ctx.s_dx.abs() < 1.5 {
        let idx0 = Self::linear_idx_clamped_slab_wasm(row_s0 + (x0 as i32) as f32 * ctx.s_dx);
        let idx1 = Self::linear_idx_clamped_slab_wasm(row_s0 + ((x0 + len - 1) as i32) as f32 * ctx.s_dx);
        if idx0 == idx1 {
          let scaled = src_px_premult(cov, lut[idx0]);
          if scaled != 0 {
            Self::fill_uniform_linear_wasm::<false>(dst_ptr, len, scaled);
          }
          return;
        }
      }
      if len >= 16 {
        let mut tmp = [0u32; 256];
        let mut off = 0usize;
        while off < len {
          let chunk = (len - off).min(tmp.len());
          Self::linear_span_full_vary_slab_wasm::<true>(tmp.as_mut_ptr(), chunk, lut.as_ptr(), ctx, row_s0, x0 + off, vary_lo, vary_hi);
          crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_ptr.add(off), chunk), &tmp[..chunk], u32::from(cov));
          off += chunk;
        }
      } else {
        let mut s = row_s0 + (x0 as i32) as f32 * ctx.s_dx;
        let s_dx = ctx.s_dx;
        let mut p = dst_ptr;
        let end = p.add(len);
        while p < end {
          let src = *lut.as_ptr().add(Self::linear_idx_clamped_slab_wasm(s));
          Self::blend_linear_partial_px_slab_wasm(p, src, cov);
          p = p.add(1);
          s += s_dx;
        }
      }
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place) and `row_px_ptr..row_px_ptr.add(w)` must be one valid writable
  /// pixel row not accessed through any other live reference during the call.
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_uniform_sorted_slab_wasm(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    w: usize,
    px: u32,
      opaque_lut: bool,
  ) -> (usize, usize) {
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_wasm::<true>($dp, $len, px) } else { Self::fill_uniform_linear_wasm::<false>($dp, $len, px) };
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $cov:expr) => {{
        let scaled = src_px_premult($cov, px);
        if scaled != 0 {
          Self::fill_uniform_linear_wasm::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_wasm($dst_px, px, $cov);
      }};
    }
    sweep_row_linear_uniform_sorted_slab_body!(row_ptr, row_len, row_px_ptr, w, px, opaque_lut, fill_full, fill_partial, blend_edge_px)
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row.
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_uniform_scatter_slab_wasm(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    ctx: &ScatterUniformLinearCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    let px = ctx.px;
    macro_rules! fill_full {
      ($dp:expr, $len:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_wasm::<true>($dp, $len, px) } else { Self::fill_uniform_linear_wasm::<false>($dp, $len, px) };
      }};
    }
    macro_rules! fill_partial {
      ($dp:expr, $len:expr, $cov:expr) => {{
        let scaled = src_px_premult($cov, px);
        if scaled != 0 {
          Self::fill_uniform_linear_wasm::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_edge_px {
      ($dst_px:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_wasm($dst_px, px, $cov);
      }};
    }
    sweep_row_linear_uniform_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, ctx, fill_full, fill_partial, blend_edge_px)
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place), `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable
  /// pixel row not otherwise accessed during the call, `ctx.lut_ptr` must be valid for 1024
  /// `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`.
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_vary_sorted_slab_wasm(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    lctx: &LinearRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let lut_ptr = lctx.lut_ptr;
    let ctx = lctx.ctx;
    let row_s0 = lctx.row_s0;
    let s_dx = ctx.s_dx;
    let vary_lo = lctx.vary_lo;
    let vary_hi = lctx.vary_hi;
    let pre_px = ctx.pre_px;
    let post_px = ctx.post_px;
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        let x0 = $x0;
        let len = $len;
        if len == 1 {
          let src = if x0 < vary_lo {
            pre_px
          } else if x0 >= vary_hi {
            post_px
          } else {
            *lut_ptr.add(Self::linear_idx_clamped_slab_wasm(row_s0 + (x0 as i32) as f32 * s_dx))
          };
          if opaque_lut {
            *$rp.add(x0) = src;
          } else {
            crate::simd::over_px_k255(&mut *$rp.add(x0), src);
          }
        } else if len <= 3 {
          let mut s = row_s0 + (x0 as i32) as f32 * s_dx;
          let mut p = $rp.add(x0);
          let end = p.add(len);
          while p < end {
            let src = *lut_ptr.add(Self::linear_idx_clamped_slab_wasm(s));
            if opaque_lut {
              *p = src;
            } else {
              crate::simd::over_px_k255(&mut *p, src);
            }
            p = p.add(1);
            s += s_dx;
          }
        } else {
          if opaque_lut { Self::linear_span_full_vary_slab_wasm::<true>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) } else { Self::linear_span_full_vary_slab_wasm::<false>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) };
        }
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        let lut_arr: &[u32; 1024] = &*(lut_ptr.cast::<[u32; 1024]>());
        Self::blend_linear_partial_vary_slab_wasm($rp.add($x0), $len, $cov, $x0, row_s0, vary_lo, vary_hi, ctx, lut_arr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = if col < vary_lo {
          pre_px
        } else if col >= vary_hi {
          post_px
        } else {
          *lut_ptr.add(Self::linear_idx_clamped_slab_wasm(row_s0 + (col as i32) as f32 * s_dx))
        };
        Self::blend_linear_partial_px_slab_wasm($rp.add(col), src, $cov);
      }};
    }
    sweep_row_linear_vary_sorted_slab_body!(row_ptr, row_len, row_px_ptr, lctx, opaque_lut, sweep_row_linear_vary_sorted_clipped_slab, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row; `ctx.lut_ptr` must
  /// be valid for 1024 `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`.
  #[allow(unsafe_code)]
  unsafe fn sweep_row_linear_vary_scatter_slab_wasm(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    sctx: &ScatterLinearCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    let lut_ptr = sctx.lut_ptr;
    let ctx = sctx.ctx;
    let row_s0 = sctx.row_s0;
    let s_dx = ctx.s_dx;
    let vary_lo = sctx.vary_lo;
    let vary_hi = sctx.vary_hi;
    let pre_px = ctx.pre_px;
    let post_px = ctx.post_px;
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        let x0 = $x0;
        let len = $len;
        if len == 1 {
          let src = if x0 < vary_lo {
            pre_px
          } else if x0 >= vary_hi {
            post_px
          } else {
            *lut_ptr.add(Self::linear_idx_clamped_slab_wasm(row_s0 + (x0 as i32) as f32 * s_dx))
          };
          if opaque_lut {
            *$rp.add(x0) = src;
          } else {
            crate::simd::over_px_k255(&mut *$rp.add(x0), src);
          }
        } else if len <= 3 {
          let mut s = row_s0 + (x0 as i32) as f32 * s_dx;
          let mut p = $rp.add(x0);
          let end = p.add(len);
          while p < end {
            let src = *lut_ptr.add(Self::linear_idx_clamped_slab_wasm(s));
            if opaque_lut {
              *p = src;
            } else {
              crate::simd::over_px_k255(&mut *p, src);
            }
            p = p.add(1);
            s += s_dx;
          }
        } else {
          if opaque_lut { Self::linear_span_full_vary_slab_wasm::<true>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) } else { Self::linear_span_full_vary_slab_wasm::<false>($rp.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi) };
        }
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        let lut_arr: &[u32; 1024] = &*(lut_ptr.cast::<[u32; 1024]>());
        Self::blend_linear_partial_vary_slab_wasm($rp.add($x0), $len, $cov, $x0, row_s0, vary_lo, vary_hi, ctx, lut_arr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = if col < vary_lo {
          pre_px
        } else if col >= vary_hi {
          post_px
        } else {
          *lut_ptr.add(Self::linear_idx_clamped_slab_wasm(row_s0 + (col as i32) as f32 * s_dx))
        };
        Self::blend_linear_partial_px_slab_wasm($rp.add(col), src, $cov);
      }};
    }
    sweep_row_linear_vary_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, sctx, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  /// Hoisted WASM `simd128` fused `(NonZero, antialias)` linear-gradient sweep across `y0..=y1`.
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn sweep_linear_nz_aa_slab_wasm(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    lut: &[u32; 1024],
    ctx: &LinearHoisted,
    opaque_lut: bool,
    track_rows: bool,
    on_row: &mut dyn FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    macro_rules! fill_uniform_full {
      ($dp:expr, $len:expr, $px:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_wasm::<true>($dp, $len, $px) } else { Self::fill_uniform_linear_wasm::<false>($dp, $len, $px) };
      }};
    }
    macro_rules! fill_uniform_partial {
      ($dp:expr, $len:expr, $px:expr, $cov:expr) => {{
        let scaled = src_px_premult($cov, $px);
        if scaled != 0 {
          Self::fill_uniform_linear_wasm::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_partial_px {
      ($dst_px:expr, $src:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_wasm($dst_px, $src, $cov);
      }};
    }
    macro_rules! over_full_px {
      ($dst_px:expr, $src:expr) => {{
        if opaque_lut {
          *$dst_px = $src;
        } else {
          crate::simd::over_px_k255(&mut *$dst_px, $src);
        }
      }};
    }
    macro_rules! linear_idx {
      ($s:expr) => {{
        Self::linear_idx_clamped_slab_wasm($s)
      }};
    }
    sweep_linear_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      lut,
      ctx,
      on_row,
      opaque_lut,
      track_rows,
      fill_uniform_full,
      fill_uniform_partial,
      blend_partial_px,
      over_full_px,
      linear_idx,
      linear_span_full_vary_slab_wasm,
      blend_linear_partial_vary_slab_wasm,
      sweep_row_linear_uniform_sorted_slab_wasm,
      sweep_row_linear_uniform_scatter_slab_wasm,
      sweep_row_linear_vary_sorted_slab_wasm,
      sweep_row_linear_vary_scatter_slab_wasm
    )
  }

  /// Fused `(NonZero, antialias, !capture)` sweep + linear-gradient fill: eliminates
  /// the intermediate `Vec<RowSpan>` store/load, `RowSpan` bit-packing/unpacking,
  /// per-row closure overhead, and per-row CPUID dispatch across `y0..=y1`.
  /// Returns `(min_x, max_x, min_y, max_y)` dirty bounds.
  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
  #[allow(clippy::too_many_arguments)]
  pub fn sweep_linear_nz_aa<const OPAQUE_LUT: bool, const TRACK_ROWS: bool>(
    &mut self,
    pixels: &mut [u32],
    h: usize,
    lut: &[u32; 1024],
    ctx: &LinearHoisted,
    mut on_row: impl FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    if self.min_y > self.max_y || self.w == 0 || h == 0 || (ctx.is_constant && ctx.pre_px == 0) {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let w = self.w;
    let h_lim = h.min(pixels.len() / w);
    if h_lim == 0 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let y0 = self.min_y;
    let y1 = self.max_y.min(self.h.saturating_sub(1)).min(h_lim.saturating_sub(1));
    if y0 > y1 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    if self.use_small {
      let y1 = y1
        .min(self.slab_lens.len().saturating_sub(1))
        .min(self.slab_inline.len().saturating_sub(1))
        .min(self.slab_overflow.len().saturating_sub(1));
      if y0 > y1 {
        return (usize::MAX, 0, usize::MAX, 0);
      }
      #[cfg(target_arch = "x86_64")]
      {
        #[cfg(feature = "std")]
        if use_avx512_bmi2() {
          // SAFETY: `use_avx512_bmi2()` verified AVX2 + AVX-512F/BW/DQ/VL + BMI1/BMI2 support.
          #[allow(unsafe_code)]
          return unsafe { self.sweep_linear_nz_aa_slab_avx512(pixels, w, y0, y1, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row) };
        }
        #[cfg(not(feature = "std"))]
        if crate::simd::use_avx512() {
          // SAFETY: `use_avx512()` verified AVX2 + AVX-512F/BW/DQ/VL support.
          #[allow(unsafe_code)]
          return unsafe { self.sweep_linear_nz_aa_slab_avx512(pixels, w, y0, y1, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row) };
        }
        if crate::simd::use_avx2() {
          // SAFETY: `use_avx2()` verified AVX2 support.
          #[allow(unsafe_code)]
          return unsafe { self.sweep_linear_nz_aa_slab_avx2(pixels, w, y0, y1, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row) };
        }
      }
      #[cfg(target_arch = "aarch64")]
      {
        // SAFETY: NEON is architecturally mandatory on aarch64.
        #[allow(unsafe_code)]
        return unsafe { self.sweep_linear_nz_aa_slab_neon(pixels, w, y0, y1, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row) };
      }
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      {
        return self.sweep_linear_nz_aa_slab_wasm(pixels, w, y0, y1, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row);
      }
    }
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;
    self.sweep_rows_nz_aa_dyn(&mut |y, row_spans| {
      let (Some(&first), Some(&last)) = (row_spans.first(), row_spans.last()) else {
        return;
      };
      let row_base = y.saturating_mul(w);
      let Some(row_px) = pixels.get_mut(row_base..row_base.saturating_add(w)) else {
        return;
      };
      let rx0 = first.x0();
      let rx1 = last.x0().saturating_add(last.len());
      min_x = min_x.min(rx0);
      max_x = max_x.max(rx1);
      min_y = min_y.min(y);
      max_y = max_y.max(y);
      if TRACK_ROWS {
        on_row(y, rx0, rx1);
      }
      linear_row_spans_hoisted::<OPAQUE_LUT>(row_px, row_spans, y, lut, ctx);
    });
    (min_x, max_x, min_y, max_y)
  }

  /// Scalar clamped radial LUT sample at device column `col`.
  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
  #[inline(always)]
  #[allow(unsafe_code, clippy::too_many_arguments)]
  /// # Safety
  /// `lut_ptr` must be valid for 1024 `u32` reads. Any float inputs are allowed (NaN/inf are clamped
  /// before the index conversion).
  unsafe fn sample_radial_px(
    col: usize,
    row_lo: usize,
    row_hi: usize,
    row_sx0: f32,
    row_sy0: f32,
    ctx: &RadialHoisted,
    lut_ptr: *const u32,
  ) -> u32 {
    if col < row_lo || col >= row_hi {
      ctx.outer_px
    } else {
      let xf = (col as i32) as f32;
      let sxx = row_sx0 + xf * ctx.sda;
      let syy = row_sy0 + xf * ctx.sdb;
      let sq = (sxx * sxx + syy * syy).sqrt().min(1023.0);
      // SAFETY: `sq` is finite in `[0.0, 1023.0]` and caller guarantees `lut_ptr` has 1024 entries.
      unsafe { *lut_ptr.add(((sq + 0.5).to_int_unchecked::<i32>() as usize) & 1023) }
    }
  }

  /// Scalar clamped focal LUT sample at device column `col`.
  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
  #[inline(always)]
  #[allow(unsafe_code, clippy::too_many_arguments)]
  /// # Safety
  /// `lut_ptr` must be valid for 1024 `u32` reads. Any float inputs are allowed (NaN/inf are clamped
  /// before the index conversion).
  unsafe fn sample_focal_px(
    col: usize,
    row_lo: usize,
    row_hi: usize,
    row_b0: f32,
    row_gx0: f32,
    row_gy0: f32,
    ctx: &FocalHoisted,
    lut_ptr: *const u32,
  ) -> u32 {
    if col < row_lo || col >= row_hi {
      ctx.outer_px
    } else {
      let xf = (col as i32) as f32;
      let b = row_b0 + xf * ctx.b_da;
      let gx = row_gx0 + xf * ctx.bar_sa;
      let gy = row_gy0 + xf * ctx.bar_sb;
      let s = ((b * b + (gx * gx + gy * gy)).sqrt() - b).max(0.0).min(1023.0);
      // SAFETY: `s` is finite in `[0.0, 1023.0]` and caller guarantees `lut_ptr` has 1024 entries.
      unsafe { *lut_ptr.add(((s + 0.5).to_int_unchecked::<i32>() as usize) & 1023) }
    }
  }

  /// Clipped sorted slab-row radial sweep on AVX-512 (full SIMD speed for full-bleed `[0, w]` backgrounds).
  #[cfg(target_arch = "x86_64")]
  #[cold]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  #[allow(unsafe_code)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be readable `SlabCell`s, `row_px_ptr..row_px_ptr.add(rctx.w)`
  /// one valid writable pixel row not otherwise accessed during the call, and `rctx.lut_ptr` valid for
  /// 1024 `u32` reads. Cell contents may be arbitrary: every pixel index is clamped into `[0, w)`; split
  /// bounds are only used clamped. The running CPU must support every feature in the `#[target_feature]`
  /// set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  unsafe fn sweep_row_radial_sorted_clipped_slab_avx512(
    row_ptr: *const SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    rctx: &RadialRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let lut_ptr = rctx.lut_ptr;
    let ctx = rctx.ctx;
    let row_sx0 = rctx.row_sx0;
    let row_sy0 = rctx.row_sy0;
    let row_lo = rctx.row_lo;
    let row_hi = rctx.row_hi;
    let flat_lo = rctx.flat_lo;
    let flat_hi = rctx.flat_hi;
    let core_lo = rctx.core_lo;
    let core_hi = rctx.core_hi;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::radial_span_full_with_splits_slab_avx512::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) } else { Self::radial_span_full_with_splits_slab_avx512::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_radial_partial_slab_avx512($rp.add($x0), $len, $cov, $x0, row_sx0, row_sy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let dst_px = $rp.add(col);
        let d_raw = *dst_px;
        let src = Self::sample_radial_px(col, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_raw_slab_512(dst_px, d_raw, src, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_vary_sorted_clipped_slab_body!(row_ptr, row_len, row_px_ptr, rctx.w, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  /// Clipped sorted slab-row focal sweep on AVX-512 (full SIMD speed for full-bleed `[0, w]` backgrounds).
  #[cfg(target_arch = "x86_64")]
  #[cold]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  #[allow(unsafe_code)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be readable `SlabCell`s, `row_px_ptr..row_px_ptr.add(fctx.w)`
  /// one valid writable pixel row not otherwise accessed during the call, and `fctx.lut_ptr` valid for
  /// 1024 `u32` reads. Cell contents may be arbitrary: every pixel index is clamped into `[0, w)`; split
  /// bounds are only used clamped. The running CPU must support every feature in the `#[target_feature]`
  /// set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  unsafe fn sweep_row_focal_sorted_clipped_slab_avx512(
    row_ptr: *const SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    fctx: &FocalRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let lut_ptr = fctx.lut_ptr;
    let ctx = fctx.ctx;
    let row_b0 = fctx.row_b0;
    let row_gx0 = fctx.row_gx0;
    let row_gy0 = fctx.row_gy0;
    let row_lo = fctx.row_lo;
    let row_hi = fctx.row_hi;
    let flat_lo = fctx.flat_lo;
    let flat_hi = fctx.flat_hi;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::focal_span_full_with_splits_slab_avx512::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) } else { Self::focal_span_full_with_splits_slab_avx512::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_focal_partial_slab_avx512($rp.add($x0), $len, $cov, $x0, row_b0, row_gx0, row_gy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let dst_px = $rp.add(col);
        let d_raw = *dst_px;
        let src = Self::sample_focal_px(col, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_raw_slab_512(dst_px, d_raw, src, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_vary_sorted_clipped_slab_body!(row_ptr, row_len, row_px_ptr, fctx.w, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  /// Clipped sorted slab-row radial sweep on AVX2.
  #[cfg(target_arch = "x86_64")]
  #[cold]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  #[allow(unsafe_code)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be readable `SlabCell`s, `row_px_ptr..row_px_ptr.add(rctx.w)`
  /// one valid writable pixel row not otherwise accessed during the call, and `rctx.lut_ptr` valid for
  /// 1024 `u32` reads. Cell contents may be arbitrary: every pixel index is clamped into `[0, w)`; split
  /// bounds are only used clamped. The running CPU must support AVX2 (checked by `use_avx2()`).
  unsafe fn sweep_row_radial_sorted_clipped_slab_avx2(
    row_ptr: *const SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    rctx: &RadialRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let lut_ptr = rctx.lut_ptr;
    let ctx = rctx.ctx;
    let row_sx0 = rctx.row_sx0;
    let row_sy0 = rctx.row_sy0;
    let row_lo = rctx.row_lo;
    let row_hi = rctx.row_hi;
    let flat_lo = rctx.flat_lo;
    let flat_hi = rctx.flat_hi;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { crate::simd::radial_span_full_with_splits_avx2::<true>(
          core::slice::from_raw_parts_mut($rp.add($x0), $len),
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) } else { crate::simd::radial_span_full_with_splits_avx2::<false>(
          core::slice::from_raw_parts_mut($rp.add($x0), $len),
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_radial_partial_slab_avx2($rp.add($x0), $len, $cov, $x0, row_sx0, row_sy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_radial_px(col, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_avx2($rp.add(col), src, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_vary_sorted_clipped_slab_body!(row_ptr, row_len, row_px_ptr, rctx.w, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  /// Clipped sorted slab-row radial sweep on ARM64 NEON.
  #[cfg(target_arch = "aarch64")]
  #[cold]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  #[allow(unsafe_code)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be readable `SlabCell`s, `row_px_ptr..row_px_ptr.add(rctx.w)`
  /// one valid writable pixel row not otherwise accessed during the call, and `rctx.lut_ptr` valid for
  /// 1024 `u32` reads. Cell contents may be arbitrary: every pixel index is clamped into `[0, w)`; split
  /// bounds are only used clamped. NEON must be available (architecturally mandatory on aarch64).
  unsafe fn sweep_row_radial_sorted_clipped_slab_neon(
    row_ptr: *const SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    rctx: &RadialRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::aarch64::vdup_n_u16;
    let lut_ptr = rctx.lut_ptr;
    let ctx = rctx.ctx;
    let row_sx0 = rctx.row_sx0;
    let row_sy0 = rctx.row_sy0;
    let row_lo = rctx.row_lo;
    let row_hi = rctx.row_hi;
    let flat_lo = rctx.flat_lo;
    let flat_hi = rctx.flat_hi;
    let core_lo = rctx.core_lo;
    let core_hi = rctx.core_hi;
    let c256 = vdup_n_u16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::radial_span_full_with_splits_slab_neon::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) } else { Self::radial_span_full_with_splits_slab_neon::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_radial_partial_slab_neon($rp.add($x0), $len, $cov, $x0, row_sx0, row_sy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_radial_px(col, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_neon($rp.add(col), src, $cov, c256);
      }};
    }
    sweep_row_vary_sorted_clipped_slab_body!(row_ptr, row_len, row_px_ptr, rctx.w, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  /// Clipped sorted slab-row focal sweep on ARM64 NEON.
  #[cfg(target_arch = "aarch64")]
  #[cold]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  #[allow(unsafe_code)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be readable `SlabCell`s, `row_px_ptr..row_px_ptr.add(fctx.w)`
  /// one valid writable pixel row not otherwise accessed during the call, and `fctx.lut_ptr` valid for
  /// 1024 `u32` reads. Cell contents may be arbitrary: every pixel index is clamped into `[0, w)`; split
  /// bounds are only used clamped. NEON must be available (architecturally mandatory on aarch64).
  unsafe fn sweep_row_focal_sorted_clipped_slab_neon(
    row_ptr: *const SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    fctx: &FocalRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::aarch64::vdup_n_u16;
    let lut_ptr = fctx.lut_ptr;
    let ctx = fctx.ctx;
    let row_b0 = fctx.row_b0;
    let row_gx0 = fctx.row_gx0;
    let row_gy0 = fctx.row_gy0;
    let row_lo = fctx.row_lo;
    let row_hi = fctx.row_hi;
    let flat_lo = fctx.flat_lo;
    let flat_hi = fctx.flat_hi;
    let c256 = vdup_n_u16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::focal_span_full_with_splits_slab_neon::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) } else { Self::focal_span_full_with_splits_slab_neon::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_focal_partial_slab_neon($rp.add($x0), $len, $cov, $x0, row_b0, row_gx0, row_gy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_focal_px(col, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_neon($rp.add(col), src, $cov, c256);
      }};
    }
    sweep_row_vary_sorted_clipped_slab_body!(row_ptr, row_len, row_px_ptr, fctx.w, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }











  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `dp..dp.add(n)` must be valid for reads and writes of `n` `u32`s and not accessed through any other
  /// live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads. The running CPU must
  /// support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` /
  /// `use_avx512()`).
  unsafe fn radial_span_full_precomputed_slab_avx512<const OPAQUE_LUT: bool>(
    dp: *mut u32,
    n: usize,
    lut_ptr: *const u32,
    ctx: &crate::simd::RadialHoisted,
    smooth_step: u8,
    row_sx0: f32,
    row_sy0: f32,
    x0: usize,
  ) {
    // SAFETY: caller guarantees `dp..dp.add(n)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      let dst = core::slice::from_raw_parts_mut(dp, n);
      crate::simd::avx512::radial_span_full_precomputed_avx512::<OPAQUE_LUT>(dst, lut_ptr, ctx, smooth_step, row_sx0, row_sy0, x0);
    }
  }

  /// Clips outer/inner/core radial zones and dispatches to `radial_span_full_precomputed_slab_avx512`.
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `x0 + len` must not overflow `usize` (every caller has `x0 + len <= w`).
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads. The split bounds
  /// may be arbitrary: they are clamped into `[x0, x0 + len)` before use. The running CPU must support
  /// every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` /
  /// `use_avx512()`).
  unsafe fn radial_span_full_with_splits_slab_avx512<const OPAQUE_LUT: bool>(
    dp: *mut u32,
    len: usize,
    lut_ptr: *const u32,
    ctx: &crate::simd::RadialHoisted,
    row_sx0: f32,
    row_sy0: f32,
    x0: usize,
    row_lo: usize,
    row_hi: usize,
    flat_lo: usize,
    flat_hi: usize,
    core_lo: usize,
    core_hi: usize,
  ) {
    if len == 0 {
      return;
    }
    let x1 = x0 + len;
    let in_lo = row_lo.max(x0).min(x1) - x0;
    let in_hi = row_hi.max(x0).min(x1) - x0;
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      if in_lo >= in_hi {
        Self::fill_uniform_linear_avx512::<OPAQUE_LUT>(dp, len, ctx.outer_px);
        return;
      }
      if in_lo > 0 {
        Self::fill_uniform_linear_avx512::<OPAQUE_LUT>(dp, in_lo, ctx.outer_px);
      }
      if in_hi < len {
        Self::fill_uniform_linear_avx512::<OPAQUE_LUT>(dp.add(in_hi), len - in_hi, ctx.outer_px);
      }
      let mid_dp = dp.add(in_lo);
      let mid_len = in_hi - in_lo;
      let mid_x0 = x0 + in_lo;
      let mid_x1 = x0 + in_hi;
      let eval_with_flat = |seg_dp: *mut u32, seg_len: usize, seg_x0: usize, step: u8| {
        let seg_x1 = seg_x0 + seg_len;
        let fl = flat_lo.max(seg_x0).min(seg_x1) - seg_x0;
        let fh = flat_hi.max(seg_x0).min(seg_x1) - seg_x0;
        if fh > fl {
          if fl > 0 {
            Self::radial_span_full_precomputed_slab_avx512::<OPAQUE_LUT>(seg_dp, fl, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0);
          }
          Self::fill_uniform_linear_avx512::<OPAQUE_LUT>(seg_dp.add(fl), fh - fl, ctx.inner_px);
          if fh < seg_len {
            Self::radial_span_full_precomputed_slab_avx512::<OPAQUE_LUT>(seg_dp.add(fh), seg_len - fh, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0 + fh);
          }
        } else if seg_len > 0 {
          Self::radial_span_full_precomputed_slab_avx512::<OPAQUE_LUT>(seg_dp, seg_len, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0);
        }
      };
      if ctx.tail_smooth_step <= ctx.smooth_step {
        eval_with_flat(mid_dp, mid_len, mid_x0, ctx.smooth_step);
        return;
      }
      let cl = core_lo.max(mid_x0).min(mid_x1) - mid_x0;
      let ch = core_hi.max(mid_x0).min(mid_x1) - mid_x0;
      if ch <= cl {
        eval_with_flat(mid_dp, mid_len, mid_x0, ctx.tail_smooth_step);
        return;
      }
      if cl > 0 {
        Self::radial_span_full_precomputed_slab_avx512::<OPAQUE_LUT>(mid_dp, cl, lut_ptr, ctx, ctx.tail_smooth_step, row_sx0, row_sy0, mid_x0);
      }
      eval_with_flat(mid_dp.add(cl), ch - cl, mid_x0 + cl, ctx.smooth_step);
      if ch < mid_len {
        Self::radial_span_full_precomputed_slab_avx512::<OPAQUE_LUT>(mid_dp.add(ch), mid_len - ch, lut_ptr, ctx, ctx.tail_smooth_step, row_sx0, row_sy0, mid_x0 + ch);
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads. The running CPU
  /// must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` /
  /// `use_avx512()`).
  unsafe fn blend_radial_partial_slab_avx512(
    dp: *mut u32,
    len: usize,
    cov: u8,
    x0: usize,
    row_sx0: f32,
    row_sy0: f32,
    row_lo: usize,
    row_hi: usize,
    ctx: &crate::simd::RadialHoisted,
    lut_ptr: *const u32,
  ) {
    use core::arch::x86_64::_mm_set1_epi16;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      for k in 0..len {
        let src = Self::sample_radial_px(x0 + k, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_512(dp.add(k), src, cov, c127, c8081, c256);
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place), `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable
  /// pixel row not otherwise accessed during the call, `ctx.lut_ptr` must be valid for 1024
  /// `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. The running CPU must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_radial_sorted_slab_avx512(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    rctx: &RadialRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x_avx512(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let lut_ptr = rctx.lut_ptr;
    let ctx = rctx.ctx;
    let row_sx0 = rctx.row_sx0;
    let row_sy0 = rctx.row_sy0;
    let row_lo = rctx.row_lo;
    let row_hi = rctx.row_hi;
    let flat_lo = rctx.flat_lo;
    let flat_hi = rctx.flat_hi;
    let core_lo = rctx.core_lo;
    let core_hi = rctx.core_hi;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::radial_span_full_with_splits_slab_avx512::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) } else { Self::radial_span_full_with_splits_slab_avx512::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_radial_partial_slab_avx512($rp.add($x0), $len, $cov, $x0, row_sx0, row_sy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let dst_px = $rp.add(col);
        let d_raw = *dst_px;
        let src = Self::sample_radial_px(col, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_raw_slab_512(dst_px, d_raw, src, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_linear_vary_sorted_slab_body!(
      row_ptr,
      row_len,
      row_px_ptr,
      rctx,
      opaque_lut,
      sweep_row_radial_sorted_clipped_slab_avx512,
      fill_vary_full,
      fill_vary_partial,
      blend_vary_edge_px
    )
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row; `ctx.lut_ptr` must
  /// be valid for 1024 `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. The running CPU must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_radial_scatter_slab_avx512(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    sctx: &ScatterRadialCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let lut_ptr = sctx.lut_ptr;
    let ctx = sctx.ctx;
    let row_sx0 = sctx.row_sx0;
    let row_sy0 = sctx.row_sy0;
    let row_lo = sctx.row_lo;
    let row_hi = sctx.row_hi;
    let flat_lo = sctx.flat_lo;
    let flat_hi = sctx.flat_hi;
    let core_lo = sctx.core_lo;
    let core_hi = sctx.core_hi;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::radial_span_full_with_splits_slab_avx512::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) } else { Self::radial_span_full_with_splits_slab_avx512::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_radial_partial_slab_avx512($rp.add($x0), $len, $cov, $x0, row_sx0, row_sy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let dst_px = $rp.add(col);
        let d_raw = *dst_px;
        let src = Self::sample_radial_px(col, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_raw_slab_512(dst_px, d_raw, src, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_linear_vary_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, sctx, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  #[allow(clippy::too_many_arguments)]
  fn sweep_radial_nz_aa_slab_avx512(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    lut: &[u32; 1024],
    ctx: &crate::simd::RadialHoisted,
    track_rows: bool,
    on_row: &mut dyn FnMut(usize, usize, usize),
      opaque_lut: bool,
  ) -> (usize, usize, usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    let lut_ptr_outer = lut.as_ptr();
    macro_rules! fill_uniform_full {
      ($dp:expr, $len:expr, $px:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_avx512::<true>($dp, $len, $px) } else { Self::fill_uniform_linear_avx512::<false>($dp, $len, $px) };
      }};
    }
    macro_rules! fill_uniform_partial {
      ($dp:expr, $len:expr, $px:expr, $cov:expr) => {{
        let scaled = crate::simd::src_px_premult($cov, $px);
        if scaled != 0 {
          Self::fill_uniform_linear_avx512::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_partial_px {
      ($dst_px:expr, $src:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_512($dst_px, $src, $cov, c127, c8081, c256);
      }};
    }
    macro_rules! over_full_px {
      ($dst_px:expr, $src:expr) => {{
        if opaque_lut {
          *$dst_px = $src;
        } else {
          Self::over_px_k255_slab_512($dst_px, $src, c256);
        }
      }};
    }
    macro_rules! fill_radial_full {
      ($dp:expr, $len:expr, $x0:expr, $sx0:expr, $sy0:expr, $rlo:expr, $rhi:expr, $flo:expr, $fhi:expr, $clo:expr, $chi:expr) => {{
        if opaque_lut { Self::radial_span_full_with_splits_slab_avx512::<true>($dp, $len, lut_ptr_outer, ctx, $sx0, $sy0, $x0, $rlo, $rhi, $flo, $fhi, $clo, $chi) } else { Self::radial_span_full_with_splits_slab_avx512::<false>($dp, $len, lut_ptr_outer, ctx, $sx0, $sy0, $x0, $rlo, $rhi, $flo, $fhi, $clo, $chi) };
      }};
    }
    macro_rules! fill_radial_partial {
      ($dp:expr, $len:expr, $cov:expr, $x0:expr, $sx0:expr, $sy0:expr, $rlo:expr, $rhi:expr) => {{
        Self::blend_radial_partial_slab_avx512($dp, $len, $cov, $x0, $sx0, $sy0, $rlo, $rhi, ctx, lut_ptr_outer);
      }};
    }
    sweep_radial_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      lut,
      ctx,
      on_row,
      opaque_lut,
      track_rows,
      fill_uniform_full,
      fill_uniform_partial,
      blend_partial_px,
      over_full_px,
      fill_radial_full,
      fill_radial_partial,
      sweep_row_linear_uniform_sorted_slab_avx512,
      sweep_row_linear_uniform_scatter_slab_avx512,
      sweep_row_radial_sorted_slab_avx512,
      sweep_row_radial_scatter_slab_avx512
    )
  }


  #[cfg(target_arch = "x86_64")]
  #[inline]
  #[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `x0 + len` must not overflow `usize` (every caller has `x0 + len <= w`).
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads. The split bounds
  /// may be arbitrary: they are clamped into `[x0, x0 + len)` before use. The running CPU must support
  /// every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` /
  /// `use_avx512()`).
  unsafe fn focal_span_full_with_splits_slab_avx512<const OPAQUE_LUT: bool>(
    dp: *mut u32,
    len: usize,
    lut_ptr: *const u32,
    ctx: &crate::simd::FocalHoisted,
    row_b0: f32,
    row_gx0: f32,
    row_gy0: f32,
    x0: usize,
    row_lo: usize,
    row_hi: usize,
    flat_lo: usize,
    flat_hi: usize,
  ) {
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      let dst_span = core::slice::from_raw_parts_mut(dp, len);
      crate::simd::avx512::focal_span_full_with_splits_avx512::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_b0, row_gx0, row_gy0, x0, row_lo, row_hi, flat_lo, flat_hi);
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads. The running CPU
  /// must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` /
  /// `use_avx512()`).
  unsafe fn blend_focal_partial_slab_avx512(
    dp: *mut u32,
    len: usize,
    cov: u8,
    x0: usize,
    row_b0: f32,
    row_gx0: f32,
    row_gy0: f32,
    row_lo: usize,
    row_hi: usize,
    ctx: &crate::simd::FocalHoisted,
    lut_ptr: *const u32,
  ) {
    use core::arch::x86_64::_mm_set1_epi16;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      for k in 0..len {
        let src = Self::sample_focal_px(x0 + k, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_512(dp.add(k), src, cov, c127, c8081, c256);
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place), `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable
  /// pixel row not otherwise accessed during the call, `ctx.lut_ptr` must be valid for 1024
  /// `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. The running CPU must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_focal_sorted_slab_avx512(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    fctx: &FocalRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x_avx512(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let lut_ptr = fctx.lut_ptr;
    let ctx = fctx.ctx;
    let row_b0 = fctx.row_b0;
    let row_gx0 = fctx.row_gx0;
    let row_gy0 = fctx.row_gy0;
    let row_lo = fctx.row_lo;
    let row_hi = fctx.row_hi;
    let flat_lo = fctx.flat_lo;
    let flat_hi = fctx.flat_hi;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::focal_span_full_with_splits_slab_avx512::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) } else { Self::focal_span_full_with_splits_slab_avx512::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_focal_partial_slab_avx512($rp.add($x0), $len, $cov, $x0, row_b0, row_gx0, row_gy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let dst_px = $rp.add(col);
        let d_raw = *dst_px;
        let src = Self::sample_focal_px(col, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_raw_slab_512(dst_px, d_raw, src, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_linear_vary_sorted_slab_body!(
      row_ptr,
      row_len,
      row_px_ptr,
      fctx,
      opaque_lut,
      sweep_row_focal_sorted_clipped_slab_avx512,
      fill_vary_full,
      fill_vary_partial,
      blend_vary_edge_px
    )
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row; `ctx.lut_ptr` must
  /// be valid for 1024 `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. The running CPU must support every feature in the `#[target_feature]` set above (checked by `use_avx512_bmi2()` / `use_avx512()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_focal_scatter_slab_avx512(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    sctx: &ScatterFocalCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let lut_ptr = sctx.lut_ptr;
    let ctx = sctx.ctx;
    let row_b0 = sctx.row_b0;
    let row_gx0 = sctx.row_gx0;
    let row_gy0 = sctx.row_gy0;
    let row_lo = sctx.row_lo;
    let row_hi = sctx.row_hi;
    let flat_lo = sctx.flat_lo;
    let flat_hi = sctx.flat_hi;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::focal_span_full_with_splits_slab_avx512::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) } else { Self::focal_span_full_with_splits_slab_avx512::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_focal_partial_slab_avx512($rp.add($x0), $len, $cov, $x0, row_b0, row_gx0, row_gy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let dst_px = $rp.add(col);
        let d_raw = *dst_px;
        let src = Self::sample_focal_px(col, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_raw_slab_512(dst_px, d_raw, src, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_linear_vary_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, sctx, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[cfg_attr(feature = "std", target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2"))]
  #[cfg_attr(not(feature = "std"), target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl"))]
  #[allow(clippy::too_many_arguments)]
  fn sweep_focal_nz_aa_slab_avx512(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    lut: &[u32; 1024],
    ctx: &crate::simd::FocalHoisted,
    track_rows: bool,
    on_row: &mut dyn FnMut(usize, usize, usize),
      opaque_lut: bool,
  ) -> (usize, usize, usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    let lut_ptr_outer = lut.as_ptr();
    macro_rules! fill_uniform_full {
      ($dp:expr, $len:expr, $px:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_avx512::<true>($dp, $len, $px) } else { Self::fill_uniform_linear_avx512::<false>($dp, $len, $px) };
      }};
    }
    macro_rules! fill_uniform_partial {
      ($dp:expr, $len:expr, $px:expr, $cov:expr) => {{
        let scaled = crate::simd::src_px_premult($cov, $px);
        if scaled != 0 {
          Self::fill_uniform_linear_avx512::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_partial_px {
      ($dst_px:expr, $src:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_512($dst_px, $src, $cov, c127, c8081, c256);
      }};
    }
    macro_rules! over_full_px {
      ($dst_px:expr, $src:expr) => {{
        if opaque_lut {
          *$dst_px = $src;
        } else {
          Self::over_px_k255_slab_512($dst_px, $src, c256);
        }
      }};
    }
    macro_rules! fill_focal_full {
      ($dp:expr, $len:expr, $x0:expr, $b0:expr, $gx0:expr, $gy0:expr, $rlo:expr, $rhi:expr, $flo:expr, $fhi:expr) => {{
        if opaque_lut { Self::focal_span_full_with_splits_slab_avx512::<true>($dp, $len, lut_ptr_outer, ctx, $b0, $gx0, $gy0, $x0, $rlo, $rhi, $flo, $fhi) } else { Self::focal_span_full_with_splits_slab_avx512::<false>($dp, $len, lut_ptr_outer, ctx, $b0, $gx0, $gy0, $x0, $rlo, $rhi, $flo, $fhi) };
      }};
    }
    macro_rules! fill_focal_partial {
      ($dp:expr, $len:expr, $cov:expr, $x0:expr, $b0:expr, $gx0:expr, $gy0:expr, $rlo:expr, $rhi:expr) => {{
        Self::blend_focal_partial_slab_avx512($dp, $len, $cov, $x0, $b0, $gx0, $gy0, $rlo, $rhi, ctx, lut_ptr_outer);
      }};
    }
    sweep_focal_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      lut,
      ctx,
      on_row,
      opaque_lut,
      track_rows,
      fill_uniform_full,
      fill_uniform_partial,
      blend_partial_px,
      over_full_px,
      fill_focal_full,
      fill_focal_partial,
      sweep_row_linear_uniform_sorted_slab_avx512,
      sweep_row_linear_uniform_scatter_slab_avx512,
      sweep_row_focal_sorted_slab_avx512,
      sweep_row_focal_scatter_slab_avx512
    )
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads. The running CPU
  /// must support AVX2 (checked by `use_avx2()`).
  unsafe fn blend_radial_partial_slab_avx2(
    dp: *mut u32,
    len: usize,
    cov: u8,
    x0: usize,
    row_sx0: f32,
    row_sy0: f32,
    row_lo: usize,
    row_hi: usize,
    ctx: &crate::simd::RadialHoisted,
    lut_ptr: *const u32,
  ) {
    use core::arch::x86_64::_mm_set1_epi16;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      for k in 0..len {
        let src = Self::sample_radial_px(x0 + k, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_avx2(dp.add(k), src, cov, c127, c8081, c256);
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place), `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable
  /// pixel row not otherwise accessed during the call, `ctx.lut_ptr` must be valid for 1024
  /// `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. The running CPU must support AVX2 (checked by `use_avx2()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_radial_sorted_slab_avx2(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    rctx: &RadialRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let lut_ptr = rctx.lut_ptr;
    let ctx = rctx.ctx;
    let row_sx0 = rctx.row_sx0;
    let row_sy0 = rctx.row_sy0;
    let row_lo = rctx.row_lo;
    let row_hi = rctx.row_hi;
    let flat_lo = rctx.flat_lo;
    let flat_hi = rctx.flat_hi;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { crate::simd::radial_span_full_with_splits_avx2::<true>(
          core::slice::from_raw_parts_mut($rp.add($x0), $len),
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) } else { crate::simd::radial_span_full_with_splits_avx2::<false>(
          core::slice::from_raw_parts_mut($rp.add($x0), $len),
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_radial_partial_slab_avx2($rp.add($x0), $len, $cov, $x0, row_sx0, row_sy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_radial_px(col, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_avx2($rp.add(col), src, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_linear_vary_sorted_slab_body!(
      row_ptr,
      row_len,
      row_px_ptr,
      rctx,
      opaque_lut,
      sweep_row_radial_sorted_clipped_slab_avx2,
      fill_vary_full,
      fill_vary_partial,
      blend_vary_edge_px
    )
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row; `ctx.lut_ptr` must
  /// be valid for 1024 `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. The running CPU must support AVX2 (checked by `use_avx2()`).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_radial_scatter_slab_avx2(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    sctx: &ScatterRadialCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let lut_ptr = sctx.lut_ptr;
    let ctx = sctx.ctx;
    let row_sx0 = sctx.row_sx0;
    let row_sy0 = sctx.row_sy0;
    let row_lo = sctx.row_lo;
    let row_hi = sctx.row_hi;
    let flat_lo = sctx.flat_lo;
    let flat_hi = sctx.flat_hi;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { crate::simd::radial_span_full_with_splits_avx2::<true>(
          core::slice::from_raw_parts_mut($rp.add($x0), $len),
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) } else { crate::simd::radial_span_full_with_splits_avx2::<false>(
          core::slice::from_raw_parts_mut($rp.add($x0), $len),
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_radial_partial_slab_avx2($rp.add($x0), $len, $cov, $x0, row_sx0, row_sy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_radial_px(col, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_avx2($rp.add(col), src, $cov, c127, c8081, c256);
      }};
    }
    sweep_row_linear_vary_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, sctx, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  #[allow(clippy::too_many_arguments)]
  fn sweep_radial_nz_aa_slab_avx2(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    lut: &[u32; 1024],
    ctx: &crate::simd::RadialHoisted,
    track_rows: bool,
    on_row: &mut dyn FnMut(usize, usize, usize),
      opaque_lut: bool,
  ) -> (usize, usize, usize, usize) {
    use core::arch::x86_64::_mm_set1_epi16;
    let c127 = _mm_set1_epi16(127);
    let c8081 = _mm_set1_epi16(0x8081u16 as i16);
    let c256 = _mm_set1_epi16(256);
    let lut_ptr_outer = lut.as_ptr();
    macro_rules! fill_uniform_full {
      ($dp:expr, $len:expr, $px:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_avx2::<true>($dp, $len, $px) } else { Self::fill_uniform_linear_avx2::<false>($dp, $len, $px) };
      }};
    }
    macro_rules! fill_uniform_partial {
      ($dp:expr, $len:expr, $px:expr, $cov:expr) => {{
        let scaled = crate::simd::src_px_premult($cov, $px);
        if scaled != 0 {
          Self::fill_uniform_linear_avx2::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_partial_px {
      ($dst_px:expr, $src:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_avx2($dst_px, $src, $cov, c127, c8081, c256);
      }};
    }
    macro_rules! over_full_px {
      ($dst_px:expr, $src:expr) => {{
        if opaque_lut {
          *$dst_px = $src;
        } else {
          crate::simd::over_px_k255(&mut *$dst_px, $src);
        }
      }};
    }
    macro_rules! fill_radial_full {
      ($dp:expr, $len:expr, $x0:expr, $sx0:expr, $sy0:expr, $rlo:expr, $rhi:expr, $flo:expr, $fhi:expr, _clo:expr, _chi:expr) => {{
        if opaque_lut { crate::simd::radial_span_full_with_splits_avx2::<true>(
          core::slice::from_raw_parts_mut($dp, $len),
          lut_ptr_outer,
          ctx,
          $sx0,
          $sy0,
          $x0,
          $rlo,
          $rhi,
          $flo,
          $fhi,
        ) } else { crate::simd::radial_span_full_with_splits_avx2::<false>(
          core::slice::from_raw_parts_mut($dp, $len),
          lut_ptr_outer,
          ctx,
          $sx0,
          $sy0,
          $x0,
          $rlo,
          $rhi,
          $flo,
          $fhi,
        ) };
      }};
      ($dp:expr, $len:expr, $x0:expr, $sx0:expr, $sy0:expr, $rlo:expr, $rhi:expr, $flo:expr, $fhi:expr, $clo:expr, $chi:expr) => {{
        let _ = ($clo, $chi);
        if opaque_lut { crate::simd::radial_span_full_with_splits_avx2::<true>(
          core::slice::from_raw_parts_mut($dp, $len),
          lut_ptr_outer,
          ctx,
          $sx0,
          $sy0,
          $x0,
          $rlo,
          $rhi,
          $flo,
          $fhi,
        ) } else { crate::simd::radial_span_full_with_splits_avx2::<false>(
          core::slice::from_raw_parts_mut($dp, $len),
          lut_ptr_outer,
          ctx,
          $sx0,
          $sy0,
          $x0,
          $rlo,
          $rhi,
          $flo,
          $fhi,
        ) };
      }};
    }
    macro_rules! fill_radial_partial {
      ($dp:expr, $len:expr, $cov:expr, $x0:expr, $sx0:expr, $sy0:expr, $rlo:expr, $rhi:expr) => {{
        Self::blend_radial_partial_slab_avx2($dp, $len, $cov, $x0, $sx0, $sy0, $rlo, $rhi, ctx, lut_ptr_outer);
      }};
    }
    sweep_radial_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      lut,
      ctx,
      on_row,
      opaque_lut,
      track_rows,
      fill_uniform_full,
      fill_uniform_partial,
      blend_partial_px,
      over_full_px,
      fill_radial_full,
      fill_radial_partial,
      sweep_row_linear_uniform_sorted_slab_avx2,
      sweep_row_linear_uniform_scatter_slab_avx2,
      sweep_row_radial_sorted_slab_avx2,
      sweep_row_radial_scatter_slab_avx2
    )
  }




  #[cfg(target_arch = "aarch64")]
  #[inline]
  #[target_feature(enable = "neon")]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `dp..dp.add(n)` must be valid for reads and writes of `n` `u32`s and not accessed through any other
  /// live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads. NEON must be available
  /// (architecturally mandatory on aarch64).
  unsafe fn radial_span_full_precomputed_slab_neon<const OPAQUE_LUT: bool>(
    dp: *mut u32,
    n: usize,
    lut_ptr: *const u32,
    ctx: &crate::simd::RadialHoisted,
    smooth_step: u8,
    row_sx0: f32,
    row_sy0: f32,
    x0: usize,
  ) {
    // SAFETY: caller guarantees `dp..dp.add(n)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      let dst = core::slice::from_raw_parts_mut(dp, n);
      crate::simd::neon::radial_span_full_precomputed::<OPAQUE_LUT>(dst, lut_ptr, ctx, smooth_step, row_sx0, row_sy0, x0);
    }
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `x0 + len` must not overflow `usize` (every caller has `x0 + len <= w`).
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads. The split bounds
  /// may be arbitrary: they are clamped into `[x0, x0 + len)` before use. NEON must be available
  /// (architecturally mandatory on aarch64).
  unsafe fn radial_span_full_with_splits_slab_neon<const OPAQUE_LUT: bool>(
    dp: *mut u32,
    len: usize,
    lut_ptr: *const u32,
    ctx: &crate::simd::RadialHoisted,
    row_sx0: f32,
    row_sy0: f32,
    x0: usize,
    row_lo: usize,
    row_hi: usize,
    flat_lo: usize,
    flat_hi: usize,
    core_lo: usize,
    core_hi: usize,
  ) {
    if len == 0 {
      return;
    }
    let x1 = x0 + len;
    let in_lo = row_lo.max(x0).min(x1) - x0;
    let in_hi = row_hi.max(x0).min(x1) - x0;
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      if in_lo >= in_hi {
        Self::fill_uniform_linear_neon::<OPAQUE_LUT>(dp, len, ctx.outer_px);
        return;
      }
      if in_lo > 0 {
        Self::fill_uniform_linear_neon::<OPAQUE_LUT>(dp, in_lo, ctx.outer_px);
      }
      if in_hi < len {
        Self::fill_uniform_linear_neon::<OPAQUE_LUT>(dp.add(in_hi), len - in_hi, ctx.outer_px);
      }
      let mid_dp = dp.add(in_lo);
      let mid_len = in_hi - in_lo;
      let mid_x0 = x0 + in_lo;
      let mid_x1 = x0 + in_hi;
      let eval_with_flat = |seg_dp: *mut u32, seg_len: usize, seg_x0: usize, step: u8| {
        let seg_x1 = seg_x0 + seg_len;
        let fl = flat_lo.max(seg_x0).min(seg_x1) - seg_x0;
        let fh = flat_hi.max(seg_x0).min(seg_x1) - seg_x0;
        if fh > fl {
          if fl > 0 {
            Self::radial_span_full_precomputed_slab_neon::<OPAQUE_LUT>(seg_dp, fl, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0);
          }
          Self::fill_uniform_linear_neon::<OPAQUE_LUT>(seg_dp.add(fl), fh - fl, ctx.inner_px);
          if fh < seg_len {
            Self::radial_span_full_precomputed_slab_neon::<OPAQUE_LUT>(seg_dp.add(fh), seg_len - fh, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0 + fh);
          }
        } else if seg_len > 0 {
          Self::radial_span_full_precomputed_slab_neon::<OPAQUE_LUT>(seg_dp, seg_len, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0);
        }
      };
      if ctx.tail_smooth_step <= ctx.smooth_step {
        eval_with_flat(mid_dp, mid_len, mid_x0, ctx.smooth_step);
        return;
      }
      let cl = core_lo.max(mid_x0).min(mid_x1) - mid_x0;
      let ch = core_hi.max(mid_x0).min(mid_x1) - mid_x0;
      if ch <= cl {
        eval_with_flat(mid_dp, mid_len, mid_x0, ctx.tail_smooth_step);
        return;
      }
      if cl > 0 {
        Self::radial_span_full_precomputed_slab_neon::<OPAQUE_LUT>(mid_dp, cl, lut_ptr, ctx, ctx.tail_smooth_step, row_sx0, row_sy0, mid_x0);
      }
      eval_with_flat(mid_dp.add(cl), ch - cl, mid_x0 + cl, ctx.smooth_step);
      if ch < mid_len {
        Self::radial_span_full_precomputed_slab_neon::<OPAQUE_LUT>(mid_dp.add(ch), mid_len - ch, lut_ptr, ctx, ctx.tail_smooth_step, row_sx0, row_sy0, mid_x0 + ch);
      }
    }
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads. NEON must be
  /// available (architecturally mandatory on aarch64).
  unsafe fn blend_radial_partial_slab_neon(
    dp: *mut u32,
    len: usize,
    cov: u8,
    x0: usize,
    row_sx0: f32,
    row_sy0: f32,
    row_lo: usize,
    row_hi: usize,
    ctx: &crate::simd::RadialHoisted,
    lut_ptr: *const u32,
  ) {
    use core::arch::aarch64::vdup_n_u16;
    let c256 = vdup_n_u16(256);
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      for k in 0..len {
        let src = Self::sample_radial_px(x0 + k, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_neon(dp.add(k), src, cov, c256);
      }
    }
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place), `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable
  /// pixel row not otherwise accessed during the call, `ctx.lut_ptr` must be valid for 1024
  /// `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. NEON must be available (architecturally mandatory on aarch64).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_radial_sorted_slab_neon(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    rctx: &RadialRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::aarch64::vdup_n_u16;
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let lut_ptr = rctx.lut_ptr;
    let ctx = rctx.ctx;
    let row_sx0 = rctx.row_sx0;
    let row_sy0 = rctx.row_sy0;
    let row_lo = rctx.row_lo;
    let row_hi = rctx.row_hi;
    let flat_lo = rctx.flat_lo;
    let flat_hi = rctx.flat_hi;
    let core_lo = rctx.core_lo;
    let core_hi = rctx.core_hi;
    let c256 = vdup_n_u16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::radial_span_full_with_splits_slab_neon::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) } else { Self::radial_span_full_with_splits_slab_neon::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_radial_partial_slab_neon($rp.add($x0), $len, $cov, $x0, row_sx0, row_sy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_radial_px(col, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_neon($rp.add(col), src, $cov, c256);
      }};
    }
    sweep_row_linear_vary_sorted_slab_body!(
      row_ptr,
      row_len,
      row_px_ptr,
      rctx,
      opaque_lut,
      sweep_row_radial_sorted_clipped_slab_neon,
      fill_vary_full,
      fill_vary_partial,
      blend_vary_edge_px
    )
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row; `ctx.lut_ptr` must
  /// be valid for 1024 `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. NEON must be available (architecturally mandatory on aarch64).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_radial_scatter_slab_neon(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    sctx: &ScatterRadialCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::aarch64::vdup_n_u16;
    let lut_ptr = sctx.lut_ptr;
    let ctx = sctx.ctx;
    let row_sx0 = sctx.row_sx0;
    let row_sy0 = sctx.row_sy0;
    let row_lo = sctx.row_lo;
    let row_hi = sctx.row_hi;
    let flat_lo = sctx.flat_lo;
    let flat_hi = sctx.flat_hi;
    let core_lo = sctx.core_lo;
    let core_hi = sctx.core_hi;
    let c256 = vdup_n_u16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::radial_span_full_with_splits_slab_neon::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) } else { Self::radial_span_full_with_splits_slab_neon::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_radial_partial_slab_neon($rp.add($x0), $len, $cov, $x0, row_sx0, row_sy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_radial_px(col, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_neon($rp.add(col), src, $cov, c256);
      }};
    }
    sweep_row_linear_vary_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, sctx, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  #[allow(clippy::too_many_arguments)]
  fn sweep_radial_nz_aa_slab_neon(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    lut: &[u32; 1024],
    ctx: &crate::simd::RadialHoisted,
    track_rows: bool,
    on_row: &mut dyn FnMut(usize, usize, usize),
      opaque_lut: bool,
  ) -> (usize, usize, usize, usize) {
    use core::arch::aarch64::vdup_n_u16;
    let c256 = vdup_n_u16(256);
    let lut_ptr_outer = lut.as_ptr();
    macro_rules! fill_uniform_full {
      ($dp:expr, $len:expr, $px:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_neon::<true>($dp, $len, $px) } else { Self::fill_uniform_linear_neon::<false>($dp, $len, $px) };
      }};
    }
    macro_rules! fill_uniform_partial {
      ($dp:expr, $len:expr, $px:expr, $cov:expr) => {{
        let scaled = crate::simd::src_px_premult($cov, $px);
        if scaled != 0 {
          Self::fill_uniform_linear_neon::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_partial_px {
      ($dst_px:expr, $src:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_neon($dst_px, $src, $cov, c256);
      }};
    }
    macro_rules! over_full_px {
      ($dst_px:expr, $src:expr) => {{
        if opaque_lut {
          *$dst_px = $src;
        } else {
          crate::simd::over_px_k255(&mut *$dst_px, $src);
        }
      }};
    }
    macro_rules! fill_radial_full {
      ($dp:expr, $len:expr, $x0:expr, $sx0:expr, $sy0:expr, $rlo:expr, $rhi:expr, $flo:expr, $fhi:expr, $clo:expr, $chi:expr) => {{
        if opaque_lut { Self::radial_span_full_with_splits_slab_neon::<true>($dp, $len, lut_ptr_outer, ctx, $sx0, $sy0, $x0, $rlo, $rhi, $flo, $fhi, $clo, $chi) } else { Self::radial_span_full_with_splits_slab_neon::<false>($dp, $len, lut_ptr_outer, ctx, $sx0, $sy0, $x0, $rlo, $rhi, $flo, $fhi, $clo, $chi) };
      }};
    }
    macro_rules! fill_radial_partial {
      ($dp:expr, $len:expr, $cov:expr, $x0:expr, $sx0:expr, $sy0:expr, $rlo:expr, $rhi:expr) => {{
        Self::blend_radial_partial_slab_neon($dp, $len, $cov, $x0, $sx0, $sy0, $rlo, $rhi, ctx, lut_ptr_outer);
      }};
    }
    sweep_radial_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      lut,
      ctx,
      on_row,
      opaque_lut,
      track_rows,
      fill_uniform_full,
      fill_uniform_partial,
      blend_partial_px,
      over_full_px,
      fill_radial_full,
      fill_radial_partial,
      sweep_row_linear_uniform_sorted_slab_neon,
      sweep_row_linear_uniform_scatter_slab_neon,
      sweep_row_radial_sorted_slab_neon,
      sweep_row_radial_scatter_slab_neon
    )
  }


  #[cfg(target_arch = "aarch64")]
  #[inline]
  #[target_feature(enable = "neon")]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `x0 + len` must not overflow `usize` (every caller has `x0 + len <= w`).
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads. The split bounds
  /// may be arbitrary: they are clamped into `[x0, x0 + len)` before use. NEON must be available
  /// (architecturally mandatory on aarch64).
  unsafe fn focal_span_full_with_splits_slab_neon<const OPAQUE_LUT: bool>(
    dp: *mut u32,
    len: usize,
    lut_ptr: *const u32,
    ctx: &crate::simd::FocalHoisted,
    row_b0: f32,
    row_gx0: f32,
    row_gy0: f32,
    x0: usize,
    row_lo: usize,
    row_hi: usize,
    flat_lo: usize,
    flat_hi: usize,
  ) {
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      let dst_span = core::slice::from_raw_parts_mut(dp, len);
      crate::simd::neon::focal_span_full_with_splits_neon::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_b0, row_gx0, row_gy0, x0, row_lo, row_hi, flat_lo, flat_hi);
    }
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads. NEON must be
  /// available (architecturally mandatory on aarch64).
  unsafe fn blend_focal_partial_slab_neon(
    dp: *mut u32,
    len: usize,
    cov: u8,
    x0: usize,
    row_b0: f32,
    row_gx0: f32,
    row_gy0: f32,
    row_lo: usize,
    row_hi: usize,
    ctx: &crate::simd::FocalHoisted,
    lut_ptr: *const u32,
  ) {
    use core::arch::aarch64::vdup_n_u16;
    let c256 = vdup_n_u16(256);
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      for k in 0..len {
        let src = Self::sample_focal_px(x0 + k, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_neon(dp.add(k), src, cov, c256);
      }
    }
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place), `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable
  /// pixel row not otherwise accessed during the call, `ctx.lut_ptr` must be valid for 1024
  /// `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. NEON must be available (architecturally mandatory on aarch64).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_focal_sorted_slab_neon(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    fctx: &FocalRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::aarch64::vdup_n_u16;
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let lut_ptr = fctx.lut_ptr;
    let ctx = fctx.ctx;
    let row_b0 = fctx.row_b0;
    let row_gx0 = fctx.row_gx0;
    let row_gy0 = fctx.row_gy0;
    let row_lo = fctx.row_lo;
    let row_hi = fctx.row_hi;
    let flat_lo = fctx.flat_lo;
    let flat_hi = fctx.flat_hi;
    let c256 = vdup_n_u16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::focal_span_full_with_splits_slab_neon::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) } else { Self::focal_span_full_with_splits_slab_neon::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_focal_partial_slab_neon($rp.add($x0), $len, $cov, $x0, row_b0, row_gx0, row_gy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_focal_px(col, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_neon($rp.add(col), src, $cov, c256);
      }};
    }
    sweep_row_linear_vary_sorted_slab_body!(
      row_ptr,
      row_len,
      row_px_ptr,
      fctx,
      opaque_lut,
      sweep_row_focal_sorted_clipped_slab_neon,
      fill_vary_full,
      fill_vary_partial,
      blend_vary_edge_px
    )
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row; `ctx.lut_ptr` must
  /// be valid for 1024 `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`. NEON must be available (architecturally mandatory on aarch64).
  #[allow(unsafe_code)]
  unsafe fn sweep_row_focal_scatter_slab_neon(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    sctx: &ScatterFocalCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    use core::arch::aarch64::vdup_n_u16;
    let lut_ptr = sctx.lut_ptr;
    let ctx = sctx.ctx;
    let row_b0 = sctx.row_b0;
    let row_gx0 = sctx.row_gx0;
    let row_gy0 = sctx.row_gy0;
    let row_lo = sctx.row_lo;
    let row_hi = sctx.row_hi;
    let flat_lo = sctx.flat_lo;
    let flat_hi = sctx.flat_hi;
    let c256 = vdup_n_u16(256);
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::focal_span_full_with_splits_slab_neon::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) } else { Self::focal_span_full_with_splits_slab_neon::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_focal_partial_slab_neon($rp.add($x0), $len, $cov, $x0, row_b0, row_gx0, row_gy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_focal_px(col, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_neon($rp.add(col), src, $cov, c256);
      }};
    }
    sweep_row_linear_vary_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, sctx, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  #[cfg(target_arch = "aarch64")]
  #[inline(never)]
  #[target_feature(enable = "neon")]
  #[allow(clippy::too_many_arguments)]
  fn sweep_focal_nz_aa_slab_neon(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    lut: &[u32; 1024],
    ctx: &crate::simd::FocalHoisted,
    track_rows: bool,
    on_row: &mut dyn FnMut(usize, usize, usize),
      opaque_lut: bool,
  ) -> (usize, usize, usize, usize) {
    use core::arch::aarch64::vdup_n_u16;
    let c256 = vdup_n_u16(256);
    let lut_ptr_outer = lut.as_ptr();
    macro_rules! fill_uniform_full {
      ($dp:expr, $len:expr, $px:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_neon::<true>($dp, $len, $px) } else { Self::fill_uniform_linear_neon::<false>($dp, $len, $px) };
      }};
    }
    macro_rules! fill_uniform_partial {
      ($dp:expr, $len:expr, $px:expr, $cov:expr) => {{
        let scaled = crate::simd::src_px_premult($cov, $px);
        if scaled != 0 {
          Self::fill_uniform_linear_neon::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_partial_px {
      ($dst_px:expr, $src:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_neon($dst_px, $src, $cov, c256);
      }};
    }
    macro_rules! over_full_px {
      ($dst_px:expr, $src:expr) => {{
        if opaque_lut {
          *$dst_px = $src;
        } else {
          crate::simd::over_px_k255(&mut *$dst_px, $src);
        }
      }};
    }
    macro_rules! fill_focal_full {
      ($dp:expr, $len:expr, $x0:expr, $b0:expr, $gx0:expr, $gy0:expr, $rlo:expr, $rhi:expr, $flo:expr, $fhi:expr) => {{
        if opaque_lut { Self::focal_span_full_with_splits_slab_neon::<true>($dp, $len, lut_ptr_outer, ctx, $b0, $gx0, $gy0, $x0, $rlo, $rhi, $flo, $fhi) } else { Self::focal_span_full_with_splits_slab_neon::<false>($dp, $len, lut_ptr_outer, ctx, $b0, $gx0, $gy0, $x0, $rlo, $rhi, $flo, $fhi) };
      }};
    }
    macro_rules! fill_focal_partial {
      ($dp:expr, $len:expr, $cov:expr, $x0:expr, $b0:expr, $gx0:expr, $gy0:expr, $rlo:expr, $rhi:expr) => {{
        Self::blend_focal_partial_slab_neon($dp, $len, $cov, $x0, $b0, $gx0, $gy0, $rlo, $rhi, ctx, lut_ptr_outer);
      }};
    }
    sweep_focal_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      lut,
      ctx,
      on_row,
      opaque_lut,
      track_rows,
      fill_uniform_full,
      fill_uniform_partial,
      blend_partial_px,
      over_full_px,
      fill_focal_full,
      fill_focal_partial,
      sweep_row_linear_uniform_sorted_slab_neon,
      sweep_row_linear_uniform_scatter_slab_neon,
      sweep_row_focal_sorted_slab_neon,
      sweep_row_focal_scatter_slab_neon
    )
  }

  /// Clipped sorted slab-row radial sweep on WASM `simd128`.
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[cold]
  #[inline(never)]
  #[allow(unsafe_code)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be readable `SlabCell`s, `row_px_ptr..row_px_ptr.add(rctx.w)`
  /// one valid writable pixel row not otherwise accessed during the call, and `rctx.lut_ptr` valid for
  /// 1024 `u32` reads. Cell contents may be arbitrary: every pixel index is clamped into `[0, w)`; split
  /// bounds are only used clamped.
  unsafe fn sweep_row_radial_sorted_clipped_slab_wasm(
    row_ptr: *const SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    rctx: &RadialRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    let lut_ptr = rctx.lut_ptr;
    let ctx = rctx.ctx;
    let row_sx0 = rctx.row_sx0;
    let row_sy0 = rctx.row_sy0;
    let row_lo = rctx.row_lo;
    let row_hi = rctx.row_hi;
    let flat_lo = rctx.flat_lo;
    let flat_hi = rctx.flat_hi;
    let core_lo = rctx.core_lo;
    let core_hi = rctx.core_hi;
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::radial_span_full_with_splits_slab_wasm::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) } else { Self::radial_span_full_with_splits_slab_wasm::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_radial_partial_slab_wasm($rp.add($x0), $len, $cov, $x0, row_sx0, row_sy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_radial_px(col, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_wasm($rp.add(col), src, $cov);
      }};
    }
    sweep_row_vary_sorted_clipped_slab_body!(row_ptr, row_len, row_px_ptr, rctx.w, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  /// Clipped sorted slab-row focal sweep on WASM `simd128`.
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[cold]
  #[inline(never)]
  #[allow(unsafe_code)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be readable `SlabCell`s, `row_px_ptr..row_px_ptr.add(fctx.w)`
  /// one valid writable pixel row not otherwise accessed during the call, and `fctx.lut_ptr` valid for
  /// 1024 `u32` reads. Cell contents may be arbitrary: every pixel index is clamped into `[0, w)`; split
  /// bounds are only used clamped.
  unsafe fn sweep_row_focal_sorted_clipped_slab_wasm(
    row_ptr: *const SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    fctx: &FocalRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    let lut_ptr = fctx.lut_ptr;
    let ctx = fctx.ctx;
    let row_b0 = fctx.row_b0;
    let row_gx0 = fctx.row_gx0;
    let row_gy0 = fctx.row_gy0;
    let row_lo = fctx.row_lo;
    let row_hi = fctx.row_hi;
    let flat_lo = fctx.flat_lo;
    let flat_hi = fctx.flat_hi;
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::focal_span_full_with_splits_slab_wasm::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) } else { Self::focal_span_full_with_splits_slab_wasm::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_focal_partial_slab_wasm($rp.add($x0), $len, $cov, $x0, row_b0, row_gx0, row_gy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_focal_px(col, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_wasm($rp.add(col), src, $cov);
      }};
    }
    sweep_row_vary_sorted_clipped_slab_body!(row_ptr, row_len, row_px_ptr, fctx.w, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  /// Evaluates a full-coverage radial sub-span `[x0, x0 + n)` on WASM `simd128`.
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `dp..dp.add(n)` must be valid for reads and writes of `n` `u32`s and not accessed through any other
  /// live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads.
  unsafe fn radial_span_full_precomputed_slab_wasm<const OPAQUE_LUT: bool>(
    mut dp: *mut u32,
    n: usize,
    lut_ptr: *const u32,
    ctx: &RadialHoisted,
    smooth_step: u8,
    row_sx0: f32,
    row_sy0: f32,
    x0: usize,
  ) {
    use core::arch::wasm32::*;
    if n == 0 {
      return;
    }
    let mut rem = n;
    let mut cur_x0 = x0;
    let lanes = f32x4(0.0, 1.0, 2.0, 3.0);
    let aidx = u8x16(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
    let sdav = f32x4_splat(ctx.sda);
    let sdbv = f32x4_splat(ctx.sdb);
    let max_sv = f32x4_splat(1023.0);
    let half_v = f32x4_splat(0.5);
    let sy_sq = f32x4_splat(row_sy0 * row_sy0);
    // SAFETY: caller guarantees `dp..dp.add(n)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      macro_rules! eval_sq_4 {
        ($sx_k:expr, $sy_k:expr) => {{
          let dist_sq = if ctx.db_zero {
            f32x4_add(sy_sq, f32x4_mul($sx_k, $sx_k))
          } else {
            f32x4_add(f32x4_mul($sy_k, $sy_k), f32x4_mul($sx_k, $sx_k))
          };
          let sq = f32x4_pmin(f32x4_sqrt(dist_sq), max_sv);
          let idx = u32x4_trunc_sat_f32x4(f32x4_add(sq, half_v));
          [
            *lut_ptr.add((u32x4_extract_lane::<0>(idx) as usize) & 1023),
            *lut_ptr.add((u32x4_extract_lane::<1>(idx) as usize) & 1023),
            *lut_ptr.add((u32x4_extract_lane::<2>(idx) as usize) & 1023),
            *lut_ptr.add((u32x4_extract_lane::<3>(idx) as usize) & 1023),
          ]
        }};
      }
      if smooth_step == 32 && rem >= 128 {
        let start_f = (cur_x0 as i32) as f32;
        let mid32 = f32x4(15.5, 47.5, 79.5, 111.5);
        let mut sx_k = f32x4_add(f32x4_splat(row_sx0 + start_f * ctx.sda), f32x4_mul(mid32, sdav));
        let mut sy_k = f32x4_add(f32x4_splat(row_sy0 + start_f * ctx.sdb), f32x4_mul(mid32, sdbv));
        let step_x = f32x4_splat(128.0 * ctx.sda);
        let step_y = f32x4_splat(128.0 * ctx.sdb);
        while rem >= 128 {
          let ps = eval_sq_4!(sx_k, sy_k);
          Self::emit_4blocks_slab_wasm::<OPAQUE_LUT, 4>(dp, ps);
          dp = dp.add(128);
          sx_k = f32x4_add(sx_k, step_x);
          if !ctx.db_zero {
            sy_k = f32x4_add(sy_k, step_y);
          }
          rem -= 128;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      if smooth_step >= 16 && rem >= 64 {
        let start_f = (cur_x0 as i32) as f32;
        let mid16 = f32x4(7.5, 23.5, 39.5, 55.5);
        let mut sx_k = f32x4_add(f32x4_splat(row_sx0 + start_f * ctx.sda), f32x4_mul(mid16, sdav));
        let mut sy_k = f32x4_add(f32x4_splat(row_sy0 + start_f * ctx.sdb), f32x4_mul(mid16, sdbv));
        let step_x = f32x4_splat(64.0 * ctx.sda);
        let step_y = f32x4_splat(64.0 * ctx.sdb);
        while rem >= 64 {
          let ps = eval_sq_4!(sx_k, sy_k);
          Self::emit_4blocks_slab_wasm::<OPAQUE_LUT, 2>(dp, ps);
          dp = dp.add(64);
          sx_k = f32x4_add(sx_k, step_x);
          if !ctx.db_zero {
            sy_k = f32x4_add(sy_k, step_y);
          }
          rem -= 64;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      if smooth_step >= 8 && rem >= 32 {
        let start_f = (cur_x0 as i32) as f32;
        let mid8 = f32x4(3.5, 11.5, 19.5, 27.5);
        let mut sx_k = f32x4_add(f32x4_splat(row_sx0 + start_f * ctx.sda), f32x4_mul(mid8, sdav));
        let mut sy_k = f32x4_add(f32x4_splat(row_sy0 + start_f * ctx.sdb), f32x4_mul(mid8, sdbv));
        let step_x = f32x4_splat(32.0 * ctx.sda);
        let step_y = f32x4_splat(32.0 * ctx.sdb);
        while rem >= 32 {
          let ps = eval_sq_4!(sx_k, sy_k);
          Self::emit_4blocks_slab_wasm::<OPAQUE_LUT, 1>(dp, ps);
          dp = dp.add(32);
          sx_k = f32x4_add(sx_k, step_x);
          if !ctx.db_zero {
            sy_k = f32x4_add(sy_k, step_y);
          }
          rem -= 32;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      if smooth_step >= 4 && rem >= 16 {
        let start_f = (cur_x0 as i32) as f32;
        let mid4 = f32x4(1.5, 5.5, 9.5, 13.5);
        let mut sx_k = f32x4_add(f32x4_splat(row_sx0 + start_f * ctx.sda), f32x4_mul(mid4, sdav));
        let mut sy_k = f32x4_add(f32x4_splat(row_sy0 + start_f * ctx.sdb), f32x4_mul(mid4, sdbv));
        let step_x = f32x4_splat(16.0 * ctx.sda);
        let step_y = f32x4_splat(16.0 * ctx.sdb);
        while rem >= 16 {
          let ps = eval_sq_4!(sx_k, sy_k);
          for (bi, &px) in ps.iter().enumerate() {
            let dst = dp.add(bi * 4);
            if OPAQUE_LUT || px >= 0xff00_0000 {
              v128_store(dst.cast::<v128>(), u32x4_splat(px));
            } else if px != 0 {
              Self::over_4_ptr_slab_wasm(dst, u32x4_splat(px), aidx);
            }
          }
          dp = dp.add(16);
          sx_k = f32x4_add(sx_k, step_x);
          if !ctx.db_zero {
            sy_k = f32x4_add(sy_k, step_y);
          }
          rem -= 16;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      if smooth_step >= 2 && rem >= 8 {
        let start_f = (cur_x0 as i32) as f32;
        let mid2 = f32x4(0.5, 2.5, 4.5, 6.5);
        let mut sx_k = f32x4_add(f32x4_splat(row_sx0 + start_f * ctx.sda), f32x4_mul(mid2, sdav));
        let mut sy_k = f32x4_add(f32x4_splat(row_sy0 + start_f * ctx.sdb), f32x4_mul(mid2, sdbv));
        let step_x = f32x4_splat(8.0 * ctx.sda);
        let step_y = f32x4_splat(8.0 * ctx.sdb);
        while rem >= 8 {
          let ps = eval_sq_4!(sx_k, sy_k);
          let v0 = u32x4(ps[0], ps[0], ps[1], ps[1]);
          let v1 = u32x4(ps[2], ps[2], ps[3], ps[3]);
          if OPAQUE_LUT {
            v128_store(dp.cast::<v128>(), v0);
            v128_store(dp.add(4).cast::<v128>(), v1);
          } else {
            if (ps[0] | ps[1]) != 0 {
              Self::over_4_ptr_slab_wasm(dp, v0, aidx);
            }
            if (ps[2] | ps[3]) != 0 {
              Self::over_4_ptr_slab_wasm(dp.add(4), v1, aidx);
            }
          }
          dp = dp.add(8);
          sx_k = f32x4_add(sx_k, step_x);
          if !ctx.db_zero {
            sy_k = f32x4_add(sy_k, step_y);
          }
          rem -= 8;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      if rem >= 4 {
        let start_f = (cur_x0 as i32) as f32;
        let mut sx_k = f32x4_add(f32x4_splat(row_sx0 + start_f * ctx.sda), f32x4_mul(lanes, sdav));
        let mut sy_k = f32x4_add(f32x4_splat(row_sy0 + start_f * ctx.sdb), f32x4_mul(lanes, sdbv));
        let step4_x = f32x4_splat(4.0 * ctx.sda);
        let step4_y = f32x4_splat(4.0 * ctx.sdb);
        let step8_x = f32x4_splat(8.0 * ctx.sda);
        let step8_y = f32x4_splat(8.0 * ctx.sdb);
        if rem >= 8 {
          let mut sx_k1 = f32x4_add(sx_k, step4_x);
          let mut sy_k1 = f32x4_add(sy_k, step4_y);
          while rem >= 8 {
            let d0 = if ctx.db_zero {
              f32x4_add(sy_sq, f32x4_mul(sx_k, sx_k))
            } else {
              f32x4_add(f32x4_mul(sy_k, sy_k), f32x4_mul(sx_k, sx_k))
            };
            let d1 = if ctx.db_zero {
              f32x4_add(sy_sq, f32x4_mul(sx_k1, sx_k1))
            } else {
              f32x4_add(f32x4_mul(sy_k1, sy_k1), f32x4_mul(sx_k1, sx_k1))
            };
            let sq0 = f32x4_pmin(f32x4_sqrt(d0), max_sv);
            let sq1 = f32x4_pmin(f32x4_sqrt(d1), max_sv);
            let idx0 = u32x4_trunc_sat_f32x4(f32x4_add(sq0, half_v));
            let idx1 = u32x4_trunc_sat_f32x4(f32x4_add(sq1, half_v));
            let p0 = *lut_ptr.add((u32x4_extract_lane::<0>(idx0) as usize) & 1023);
            let p1 = *lut_ptr.add((u32x4_extract_lane::<1>(idx0) as usize) & 1023);
            let p2 = *lut_ptr.add((u32x4_extract_lane::<2>(idx0) as usize) & 1023);
            let p3 = *lut_ptr.add((u32x4_extract_lane::<3>(idx0) as usize) & 1023);
            let q0 = *lut_ptr.add((u32x4_extract_lane::<0>(idx1) as usize) & 1023);
            let q1 = *lut_ptr.add((u32x4_extract_lane::<1>(idx1) as usize) & 1023);
            let q2 = *lut_ptr.add((u32x4_extract_lane::<2>(idx1) as usize) & 1023);
            let q3 = *lut_ptr.add((u32x4_extract_lane::<3>(idx1) as usize) & 1023);
            let sv0 = u32x4(p0, p1, p2, p3);
            let sv1 = u32x4(q0, q1, q2, q3);
            if OPAQUE_LUT {
              v128_store(dp.cast::<v128>(), sv0);
              v128_store(dp.add(4).cast::<v128>(), sv1);
            } else {
              if (p0 | p1 | p2 | p3) != 0 {
                if (p0 & p1 & p2 & p3) >= 0xff00_0000 {
                  v128_store(dp.cast::<v128>(), sv0);
                } else {
                  let dv0 = v128_load(dp.cast::<v128>());
                  v128_store(dp.cast::<v128>(), Self::over_packed_4_slab_wasm(dv0, sv0, aidx));
                }
              }
              if (q0 | q1 | q2 | q3) != 0 {
                if (q0 & q1 & q2 & q3) >= 0xff00_0000 {
                  v128_store(dp.add(4).cast::<v128>(), sv1);
                } else {
                  let dv1 = v128_load(dp.add(4).cast::<v128>());
                  v128_store(dp.add(4).cast::<v128>(), Self::over_packed_4_slab_wasm(dv1, sv1, aidx));
                }
              }
            }
            dp = dp.add(8);
            sx_k = f32x4_add(sx_k, step8_x);
            sx_k1 = f32x4_add(sx_k1, step8_x);
            if !ctx.db_zero {
              sy_k = f32x4_add(sy_k, step8_y);
              sy_k1 = f32x4_add(sy_k1, step8_y);
            }
            rem -= 8;
          }
        }
        while rem >= 4 {
          let ps = eval_sq_4!(sx_k, sy_k);
          let sv = u32x4(ps[0], ps[1], ps[2], ps[3]);
          if OPAQUE_LUT {
            v128_store(dp.cast::<v128>(), sv);
          } else if (ps[0] | ps[1] | ps[2] | ps[3]) != 0 {
            if (ps[0] & ps[1] & ps[2] & ps[3]) >= 0xff00_0000 {
              v128_store(dp.cast::<v128>(), sv);
            } else {
              let dv = v128_load(dp.cast::<v128>());
              v128_store(dp.cast::<v128>(), Self::over_packed_4_slab_wasm(dv, sv, aidx));
            }
          }
          dp = dp.add(4);
          sx_k = f32x4_add(sx_k, step4_x);
          if !ctx.db_zero {
            sy_k = f32x4_add(sy_k, step4_y);
          }
          rem -= 4;
        }
        cur_x0 = x0 + (n - rem);
      }
      while rem > 0 {
        let xf = (cur_x0 as i32) as f32;
        let sxx = row_sx0 + xf * ctx.sda;
        let syy = row_sy0 + xf * ctx.sdb;
        let sq = (sxx * sxx + syy * syy).sqrt().min(1023.0);
        let src = *lut_ptr.add(((sq + 0.5).to_int_unchecked::<i32>() as usize) & 1023);
        if OPAQUE_LUT {
          *dp = src;
        } else {
          crate::simd::over_px_k255(&mut *dp, src);
        }
        dp = dp.add(1);
        cur_x0 += 1;
        rem -= 1;
      }
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `x0 + len` must not overflow `usize` (every caller has `x0 + len <= w`).
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads. The split bounds
  /// may be arbitrary: they are clamped into `[x0, x0 + len)` before use.
  unsafe fn radial_span_full_with_splits_slab_wasm<const OPAQUE_LUT: bool>(
    dp: *mut u32,
    len: usize,
    lut_ptr: *const u32,
    ctx: &RadialHoisted,
    row_sx0: f32,
    row_sy0: f32,
    x0: usize,
    row_lo: usize,
    row_hi: usize,
    flat_lo: usize,
    flat_hi: usize,
    core_lo: usize,
    core_hi: usize,
  ) {
    if len == 0 {
      return;
    }
    let x1 = x0 + len;
    let in_lo = row_lo.max(x0).min(x1) - x0;
    let in_hi = row_hi.max(x0).min(x1) - x0;
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      if in_lo >= in_hi {
        Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(dp, len, ctx.outer_px);
        return;
      }
      if in_lo > 0 {
        Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(dp, in_lo, ctx.outer_px);
      }
      if in_hi < len {
        Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(dp.add(in_hi), len - in_hi, ctx.outer_px);
      }
      let mid_dp = dp.add(in_lo);
      let mid_len = in_hi - in_lo;
      let mid_x0 = x0 + in_lo;
      let mid_x1 = x0 + in_hi;
      let eval_with_flat = |seg_dp: *mut u32, seg_len: usize, seg_x0: usize, step: u8| {
        let seg_x1 = seg_x0 + seg_len;
        let fl = flat_lo.max(seg_x0).min(seg_x1) - seg_x0;
        let fh = flat_hi.max(seg_x0).min(seg_x1) - seg_x0;
        if fh > fl {
          if fl > 0 {
            Self::radial_span_full_precomputed_slab_wasm::<OPAQUE_LUT>(seg_dp, fl, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0);
          }
          Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(seg_dp.add(fl), fh - fl, ctx.inner_px);
          if fh < seg_len {
            Self::radial_span_full_precomputed_slab_wasm::<OPAQUE_LUT>(seg_dp.add(fh), seg_len - fh, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0 + fh);
          }
        } else if seg_len > 0 {
          Self::radial_span_full_precomputed_slab_wasm::<OPAQUE_LUT>(seg_dp, seg_len, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0);
        }
      };
      if ctx.tail_smooth_step <= ctx.smooth_step {
        eval_with_flat(mid_dp, mid_len, mid_x0, ctx.smooth_step);
        return;
      }
      let cl = core_lo.max(mid_x0).min(mid_x1) - mid_x0;
      let ch = core_hi.max(mid_x0).min(mid_x1) - mid_x0;
      if ch <= cl {
        eval_with_flat(mid_dp, mid_len, mid_x0, ctx.tail_smooth_step);
        return;
      }
      if cl > 0 {
        Self::radial_span_full_precomputed_slab_wasm::<OPAQUE_LUT>(mid_dp, cl, lut_ptr, ctx, ctx.tail_smooth_step, row_sx0, row_sy0, mid_x0);
      }
      eval_with_flat(mid_dp.add(cl), ch - cl, mid_x0 + cl, ctx.smooth_step);
      if ch < mid_len {
        Self::radial_span_full_precomputed_slab_wasm::<OPAQUE_LUT>(mid_dp.add(ch), mid_len - ch, lut_ptr, ctx, ctx.tail_smooth_step, row_sx0, row_sy0, mid_x0 + ch);
      }
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads.
  unsafe fn blend_radial_partial_slab_wasm(
    dp: *mut u32,
    len: usize,
    cov: u8,
    x0: usize,
    row_sx0: f32,
    row_sy0: f32,
    row_lo: usize,
    row_hi: usize,
    ctx: &RadialHoisted,
    lut_ptr: *const u32,
  ) {
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      for k in 0..len {
        let src = Self::sample_radial_px(x0 + k, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_wasm(dp.add(k), src, cov);
      }
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place), `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable
  /// pixel row not otherwise accessed during the call, `ctx.lut_ptr` must be valid for 1024
  /// `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`.
  #[allow(unsafe_code)]
  unsafe fn sweep_row_radial_sorted_slab_wasm(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    rctx: &RadialRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let lut_ptr = rctx.lut_ptr;
    let ctx = rctx.ctx;
    let row_sx0 = rctx.row_sx0;
    let row_sy0 = rctx.row_sy0;
    let row_lo = rctx.row_lo;
    let row_hi = rctx.row_hi;
    let flat_lo = rctx.flat_lo;
    let flat_hi = rctx.flat_hi;
    let core_lo = rctx.core_lo;
    let core_hi = rctx.core_hi;
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::radial_span_full_with_splits_slab_wasm::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) } else { Self::radial_span_full_with_splits_slab_wasm::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_radial_partial_slab_wasm($rp.add($x0), $len, $cov, $x0, row_sx0, row_sy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_radial_px(col, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_wasm($rp.add(col), src, $cov);
      }};
    }
    sweep_row_linear_vary_sorted_slab_body!(
      row_ptr,
      row_len,
      row_px_ptr,
      rctx,
      opaque_lut,
      sweep_row_radial_sorted_clipped_slab_wasm,
      fill_vary_full,
      fill_vary_partial,
      blend_vary_edge_px
    )
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row; `ctx.lut_ptr` must
  /// be valid for 1024 `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`.
  #[allow(unsafe_code)]
  unsafe fn sweep_row_radial_scatter_slab_wasm(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    sctx: &ScatterRadialCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    let lut_ptr = sctx.lut_ptr;
    let ctx = sctx.ctx;
    let row_sx0 = sctx.row_sx0;
    let row_sy0 = sctx.row_sy0;
    let row_lo = sctx.row_lo;
    let row_hi = sctx.row_hi;
    let flat_lo = sctx.flat_lo;
    let flat_hi = sctx.flat_hi;
    let core_lo = sctx.core_lo;
    let core_hi = sctx.core_hi;
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::radial_span_full_with_splits_slab_wasm::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) } else { Self::radial_span_full_with_splits_slab_wasm::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_radial_partial_slab_wasm($rp.add($x0), $len, $cov, $x0, row_sx0, row_sy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_radial_px(col, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_wasm($rp.add(col), src, $cov);
      }};
    }
    sweep_row_linear_vary_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, sctx, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn sweep_radial_nz_aa_slab_wasm(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    lut: &[u32; 1024],
    ctx: &RadialHoisted,
    track_rows: bool,
    on_row: &mut dyn FnMut(usize, usize, usize),
      opaque_lut: bool,
  ) -> (usize, usize, usize, usize) {
    let lut_ptr_outer = lut.as_ptr();
    macro_rules! fill_uniform_full {
      ($dp:expr, $len:expr, $px:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_wasm::<true>($dp, $len, $px) } else { Self::fill_uniform_linear_wasm::<false>($dp, $len, $px) };
      }};
    }
    macro_rules! fill_uniform_partial {
      ($dp:expr, $len:expr, $px:expr, $cov:expr) => {{
        let scaled = src_px_premult($cov, $px);
        if scaled != 0 {
          Self::fill_uniform_linear_wasm::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_partial_px {
      ($dst_px:expr, $src:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_wasm($dst_px, $src, $cov);
      }};
    }
    macro_rules! over_full_px {
      ($dst_px:expr, $src:expr) => {{
        if opaque_lut {
          *$dst_px = $src;
        } else {
          crate::simd::over_px_k255(&mut *$dst_px, $src);
        }
      }};
    }
    macro_rules! fill_radial_full {
      ($dp:expr, $len:expr, $x0:expr, $sx0:expr, $sy0:expr, $rlo:expr, $rhi:expr, $flo:expr, $fhi:expr, $clo:expr, $chi:expr) => {{
        if opaque_lut { Self::radial_span_full_with_splits_slab_wasm::<true>($dp, $len, lut_ptr_outer, ctx, $sx0, $sy0, $x0, $rlo, $rhi, $flo, $fhi, $clo, $chi) } else { Self::radial_span_full_with_splits_slab_wasm::<false>($dp, $len, lut_ptr_outer, ctx, $sx0, $sy0, $x0, $rlo, $rhi, $flo, $fhi, $clo, $chi) };
      }};
    }
    macro_rules! fill_radial_partial {
      ($dp:expr, $len:expr, $cov:expr, $x0:expr, $sx0:expr, $sy0:expr, $rlo:expr, $rhi:expr) => {{
        Self::blend_radial_partial_slab_wasm($dp, $len, $cov, $x0, $sx0, $sy0, $rlo, $rhi, ctx, lut_ptr_outer);
      }};
    }
    sweep_radial_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      lut,
      ctx,
      on_row,
      opaque_lut,
      track_rows,
      fill_uniform_full,
      fill_uniform_partial,
      blend_partial_px,
      over_full_px,
      fill_radial_full,
      fill_radial_partial,
      sweep_row_linear_uniform_sorted_slab_wasm,
      sweep_row_linear_uniform_scatter_slab_wasm,
      sweep_row_radial_sorted_slab_wasm,
      sweep_row_radial_scatter_slab_wasm
    )
  }

  /// Evaluates a full-coverage focal sub-span `[x0, x0 + n)` on WASM `simd128`.
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `dp..dp.add(n)` must be valid for reads and writes of `n` `u32`s and not accessed through any other
  /// live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads.
  unsafe fn focal_span_full_precomputed_slab_wasm(
    mut dp: *mut u32,
    n: usize,
    lut_ptr: *const u32,
    ctx: &FocalHoisted,
    row_b0: f32,
    row_gx0: f32,
    row_gy0: f32,
    x0: usize,
    opaque_lut: bool,
) {
    use core::arch::wasm32::*;
    if n == 0 {
      return;
    }
    let mut rem = n;
    let mut cur_x0 = x0;
    let lanes = f32x4(0.0, 1.0, 2.0, 3.0);
    let aidx = u8x16(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
    let bdav = f32x4_splat(ctx.b_da);
    let sav = f32x4_splat(ctx.bar_sa);
    let sbv = f32x4_splat(ctx.bar_sb);
    let zero = f32x4_splat(0.0);
    let max_sv = f32x4_splat(1023.0);
    let half_v = f32x4_splat(0.5);
    let gy_sq = f32x4_splat(row_gy0 * row_gy0);
    // SAFETY: caller guarantees `dp..dp.add(n)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      macro_rules! eval_focal_4 {
        ($b_k:expr, $gx_k:expr, $gy_k:expr) => {{
          let gg = if ctx.db_zero {
            f32x4_add(gy_sq, f32x4_mul($gx_k, $gx_k))
          } else {
            f32x4_add(f32x4_mul($gy_k, $gy_k), f32x4_mul($gx_k, $gx_k))
          };
          let s = f32x4_sub(f32x4_sqrt(f32x4_add(gg, f32x4_mul($b_k, $b_k))), $b_k);
          let sc = f32x4_pmin(f32x4_pmax(s, zero), max_sv);
          let idx = u32x4_trunc_sat_f32x4(f32x4_add(sc, half_v));
          [
            *lut_ptr.add((u32x4_extract_lane::<0>(idx) as usize) & 1023),
            *lut_ptr.add((u32x4_extract_lane::<1>(idx) as usize) & 1023),
            *lut_ptr.add((u32x4_extract_lane::<2>(idx) as usize) & 1023),
            *lut_ptr.add((u32x4_extract_lane::<3>(idx) as usize) & 1023),
          ]
        }};
      }
      if ctx.smooth_step == 16 && rem >= 64 {
        let start_f = (cur_x0 as i32) as f32;
        let mid16 = f32x4(7.5, 23.5, 39.5, 55.5);
        let mut b_k = f32x4_add(f32x4_splat(row_b0 + start_f * ctx.b_da), f32x4_mul(mid16, bdav));
        let mut gx_k = f32x4_add(f32x4_splat(row_gx0 + start_f * ctx.bar_sa), f32x4_mul(mid16, sav));
        let mut gy_k = f32x4_add(f32x4_splat(row_gy0 + start_f * ctx.bar_sb), f32x4_mul(mid16, sbv));
        let step_b = f32x4_splat(64.0 * ctx.b_da);
        let step_x = f32x4_splat(64.0 * ctx.bar_sa);
        let step_y = f32x4_splat(64.0 * ctx.bar_sb);
        while rem >= 64 {
          let ps = eval_focal_4!(b_k, gx_k, gy_k);
          if opaque_lut { Self::emit_4blocks_slab_wasm::<true, 2>(dp, ps); } else { Self::emit_4blocks_slab_wasm::<false, 2>(dp, ps); }
          dp = dp.add(64);
          b_k = f32x4_add(b_k, step_b);
          gx_k = f32x4_add(gx_k, step_x);
          if !ctx.db_zero {
            gy_k = f32x4_add(gy_k, step_y);
          }
          rem -= 64;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      if ctx.smooth_step >= 8 && rem >= 32 {
        let start_f = (cur_x0 as i32) as f32;
        let mid8 = f32x4(3.5, 11.5, 19.5, 27.5);
        let mut b_k = f32x4_add(f32x4_splat(row_b0 + start_f * ctx.b_da), f32x4_mul(mid8, bdav));
        let mut gx_k = f32x4_add(f32x4_splat(row_gx0 + start_f * ctx.bar_sa), f32x4_mul(mid8, sav));
        let mut gy_k = f32x4_add(f32x4_splat(row_gy0 + start_f * ctx.bar_sb), f32x4_mul(mid8, sbv));
        let step_b = f32x4_splat(32.0 * ctx.b_da);
        let step_x = f32x4_splat(32.0 * ctx.bar_sa);
        let step_y = f32x4_splat(32.0 * ctx.bar_sb);
        while rem >= 32 {
          let ps = eval_focal_4!(b_k, gx_k, gy_k);
          if opaque_lut { Self::emit_4blocks_slab_wasm::<true, 1>(dp, ps); } else { Self::emit_4blocks_slab_wasm::<false, 1>(dp, ps); }
          dp = dp.add(32);
          b_k = f32x4_add(b_k, step_b);
          gx_k = f32x4_add(gx_k, step_x);
          if !ctx.db_zero {
            gy_k = f32x4_add(gy_k, step_y);
          }
          rem -= 32;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      if ctx.smooth_step >= 4 && rem >= 16 {
        let start_f = (cur_x0 as i32) as f32;
        let mid4 = f32x4(1.5, 5.5, 9.5, 13.5);
        let mut b_k = f32x4_add(f32x4_splat(row_b0 + start_f * ctx.b_da), f32x4_mul(mid4, bdav));
        let mut gx_k = f32x4_add(f32x4_splat(row_gx0 + start_f * ctx.bar_sa), f32x4_mul(mid4, sav));
        let mut gy_k = f32x4_add(f32x4_splat(row_gy0 + start_f * ctx.bar_sb), f32x4_mul(mid4, sbv));
        let step_b = f32x4_splat(16.0 * ctx.b_da);
        let step_x = f32x4_splat(16.0 * ctx.bar_sa);
        let step_y = f32x4_splat(16.0 * ctx.bar_sb);
        while rem >= 16 {
          let ps = eval_focal_4!(b_k, gx_k, gy_k);
          for (bi, &px) in ps.iter().enumerate() {
            let dst = dp.add(bi * 4);
            if opaque_lut || px >= 0xff00_0000 {
              v128_store(dst.cast::<v128>(), u32x4_splat(px));
            } else if px != 0 {
              Self::over_4_ptr_slab_wasm(dst, u32x4_splat(px), aidx);
            }
          }
          dp = dp.add(16);
          b_k = f32x4_add(b_k, step_b);
          gx_k = f32x4_add(gx_k, step_x);
          if !ctx.db_zero {
            gy_k = f32x4_add(gy_k, step_y);
          }
          rem -= 16;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      if ctx.smooth_step >= 2 && rem >= 8 {
        let start_f = (cur_x0 as i32) as f32;
        let mid2 = f32x4(0.5, 2.5, 4.5, 6.5);
        let mut b_k = f32x4_add(f32x4_splat(row_b0 + start_f * ctx.b_da), f32x4_mul(mid2, bdav));
        let mut gx_k = f32x4_add(f32x4_splat(row_gx0 + start_f * ctx.bar_sa), f32x4_mul(mid2, sav));
        let mut gy_k = f32x4_add(f32x4_splat(row_gy0 + start_f * ctx.bar_sb), f32x4_mul(mid2, sbv));
        let step_b = f32x4_splat(8.0 * ctx.b_da);
        let step_x = f32x4_splat(8.0 * ctx.bar_sa);
        let step_y = f32x4_splat(8.0 * ctx.bar_sb);
        while rem >= 8 {
          let ps = eval_focal_4!(b_k, gx_k, gy_k);
          let v0 = u32x4(ps[0], ps[0], ps[1], ps[1]);
          let v1 = u32x4(ps[2], ps[2], ps[3], ps[3]);
          if opaque_lut {
            v128_store(dp.cast::<v128>(), v0);
            v128_store(dp.add(4).cast::<v128>(), v1);
          } else {
            if (ps[0] | ps[1]) != 0 {
              Self::over_4_ptr_slab_wasm(dp, v0, aidx);
            }
            if (ps[2] | ps[3]) != 0 {
              Self::over_4_ptr_slab_wasm(dp.add(4), v1, aidx);
            }
          }
          dp = dp.add(8);
          b_k = f32x4_add(b_k, step_b);
          gx_k = f32x4_add(gx_k, step_x);
          if !ctx.db_zero {
            gy_k = f32x4_add(gy_k, step_y);
          }
          rem -= 8;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      if rem >= 4 {
        let start_f = (cur_x0 as i32) as f32;
        let mut b_k = f32x4_add(f32x4_splat(row_b0 + start_f * ctx.b_da), f32x4_mul(lanes, bdav));
        let mut gx_k = f32x4_add(f32x4_splat(row_gx0 + start_f * ctx.bar_sa), f32x4_mul(lanes, sav));
        let mut gy_k = f32x4_add(f32x4_splat(row_gy0 + start_f * ctx.bar_sb), f32x4_mul(lanes, sbv));
        let step4_b = f32x4_splat(4.0 * ctx.b_da);
        let step4_x = f32x4_splat(4.0 * ctx.bar_sa);
        let step4_y = f32x4_splat(4.0 * ctx.bar_sb);
        let step8_b = f32x4_splat(8.0 * ctx.b_da);
        let step8_x = f32x4_splat(8.0 * ctx.bar_sa);
        let step8_y = f32x4_splat(8.0 * ctx.bar_sb);
        if rem >= 8 {
          let mut b_k1 = f32x4_add(b_k, step4_b);
          let mut gx_k1 = f32x4_add(gx_k, step4_x);
          let mut gy_k1 = f32x4_add(gy_k, step4_y);
          while rem >= 8 {
            let gg0 = if ctx.db_zero {
              f32x4_add(gy_sq, f32x4_mul(gx_k, gx_k))
            } else {
              f32x4_add(f32x4_mul(gy_k, gy_k), f32x4_mul(gx_k, gx_k))
            };
            let gg1 = if ctx.db_zero {
              f32x4_add(gy_sq, f32x4_mul(gx_k1, gx_k1))
            } else {
              f32x4_add(f32x4_mul(gy_k1, gy_k1), f32x4_mul(gx_k1, gx_k1))
            };
            let s0 = f32x4_sub(f32x4_sqrt(f32x4_add(gg0, f32x4_mul(b_k, b_k))), b_k);
            let s1 = f32x4_sub(f32x4_sqrt(f32x4_add(gg1, f32x4_mul(b_k1, b_k1))), b_k1);
            let idx0 = u32x4_trunc_sat_f32x4(f32x4_add(f32x4_pmin(f32x4_pmax(s0, zero), max_sv), half_v));
            let idx1 = u32x4_trunc_sat_f32x4(f32x4_add(f32x4_pmin(f32x4_pmax(s1, zero), max_sv), half_v));
            let p0 = *lut_ptr.add((u32x4_extract_lane::<0>(idx0) as usize) & 1023);
            let p1 = *lut_ptr.add((u32x4_extract_lane::<1>(idx0) as usize) & 1023);
            let p2 = *lut_ptr.add((u32x4_extract_lane::<2>(idx0) as usize) & 1023);
            let p3 = *lut_ptr.add((u32x4_extract_lane::<3>(idx0) as usize) & 1023);
            let q0 = *lut_ptr.add((u32x4_extract_lane::<0>(idx1) as usize) & 1023);
            let q1 = *lut_ptr.add((u32x4_extract_lane::<1>(idx1) as usize) & 1023);
            let q2 = *lut_ptr.add((u32x4_extract_lane::<2>(idx1) as usize) & 1023);
            let q3 = *lut_ptr.add((u32x4_extract_lane::<3>(idx1) as usize) & 1023);
            let sv0 = u32x4(p0, p1, p2, p3);
            let sv1 = u32x4(q0, q1, q2, q3);
            if opaque_lut {
              v128_store(dp.cast::<v128>(), sv0);
              v128_store(dp.add(4).cast::<v128>(), sv1);
            } else {
              if (p0 | p1 | p2 | p3) != 0 {
                if (p0 & p1 & p2 & p3) >= 0xff00_0000 {
                  v128_store(dp.cast::<v128>(), sv0);
                } else {
                  let dv0 = v128_load(dp.cast::<v128>());
                  v128_store(dp.cast::<v128>(), Self::over_packed_4_slab_wasm(dv0, sv0, aidx));
                }
              }
              if (q0 | q1 | q2 | q3) != 0 {
                if (q0 & q1 & q2 & q3) >= 0xff00_0000 {
                  v128_store(dp.add(4).cast::<v128>(), sv1);
                } else {
                  let dv1 = v128_load(dp.add(4).cast::<v128>());
                  v128_store(dp.add(4).cast::<v128>(), Self::over_packed_4_slab_wasm(dv1, sv1, aidx));
                }
              }
            }
            dp = dp.add(8);
            b_k = f32x4_add(b_k, step8_b);
            b_k1 = f32x4_add(b_k1, step8_b);
            gx_k = f32x4_add(gx_k, step8_x);
            gx_k1 = f32x4_add(gx_k1, step8_x);
            if !ctx.db_zero {
              gy_k = f32x4_add(gy_k, step8_y);
              gy_k1 = f32x4_add(gy_k1, step8_y);
            }
            rem -= 8;
          }
        }
        while rem >= 4 {
          let ps = eval_focal_4!(b_k, gx_k, gy_k);
          let sv = u32x4(ps[0], ps[1], ps[2], ps[3]);
          if opaque_lut {
            v128_store(dp.cast::<v128>(), sv);
          } else if (ps[0] | ps[1] | ps[2] | ps[3]) != 0 {
            if (ps[0] & ps[1] & ps[2] & ps[3]) >= 0xff00_0000 {
              v128_store(dp.cast::<v128>(), sv);
            } else {
              let dv = v128_load(dp.cast::<v128>());
              v128_store(dp.cast::<v128>(), Self::over_packed_4_slab_wasm(dv, sv, aidx));
            }
          }
          dp = dp.add(4);
          b_k = f32x4_add(b_k, step4_b);
          gx_k = f32x4_add(gx_k, step4_x);
          if !ctx.db_zero {
            gy_k = f32x4_add(gy_k, step4_y);
          }
          rem -= 4;
        }
        cur_x0 = x0 + (n - rem);
      }
      while rem > 0 {
        let xf = (cur_x0 as i32) as f32;
        let b = row_b0 + xf * ctx.b_da;
        let gx = row_gx0 + xf * ctx.bar_sa;
        let gy = row_gy0 + xf * ctx.bar_sb;
        let s = ((b * b + (gx * gx + gy * gy)).sqrt() - b).max(0.0).min(1023.0);
        let src = *lut_ptr.add(((s + 0.5).to_int_unchecked::<i32>() as usize) & 1023);
        if opaque_lut {
          *dp = src;
        } else {
          crate::simd::over_px_k255(&mut *dp, src);
        }
        dp = dp.add(1);
        cur_x0 += 1;
        rem -= 1;
      }
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `x0 + len` must not overflow `usize` (every caller has `x0 + len <= w`).
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads. The split bounds
  /// may be arbitrary: they are clamped into `[x0, x0 + len)` before use.
  unsafe fn focal_span_full_with_splits_slab_wasm<const OPAQUE_LUT: bool>(
    dp: *mut u32,
    len: usize,
    lut_ptr: *const u32,
    ctx: &FocalHoisted,
    row_b0: f32,
    row_gx0: f32,
    row_gy0: f32,
    x0: usize,
    row_lo: usize,
    row_hi: usize,
    flat_lo: usize,
    flat_hi: usize,
  ) {
    if len == 0 {
      return;
    }
    let x1 = x0 + len;
    let in_lo = row_lo.max(x0).min(x1) - x0;
    let in_hi = row_hi.max(x0).min(x1) - x0;
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      if in_lo >= in_hi {
        Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(dp, len, ctx.outer_px);
        return;
      }
      if in_lo > 0 {
        Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(dp, in_lo, ctx.outer_px);
      }
      if in_hi < len {
        Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(dp.add(in_hi), len - in_hi, ctx.outer_px);
      }
      let mid_dp = dp.add(in_lo);
      let mid_len = in_hi - in_lo;
      let mid_x0 = x0 + in_lo;
      let mid_x1 = x0 + in_hi;
      let fl = flat_lo.max(mid_x0).min(mid_x1) - mid_x0;
      let fh = flat_hi.max(mid_x0).min(mid_x1) - mid_x0;
      if fh > fl {
        if fl > 0 {
          Self::focal_span_full_precomputed_slab_wasm(mid_dp, fl, lut_ptr, ctx, row_b0, row_gx0, row_gy0, mid_x0, OPAQUE_LUT);
        }
        Self::fill_uniform_linear_wasm::<OPAQUE_LUT>(mid_dp.add(fl), fh - fl, ctx.inner_px);
        if fh < mid_len {
          Self::focal_span_full_precomputed_slab_wasm(mid_dp.add(fh), mid_len - fh, lut_ptr, ctx, row_b0, row_gx0, row_gy0, mid_x0 + fh, OPAQUE_LUT);
        }
      } else {
        Self::focal_span_full_precomputed_slab_wasm(mid_dp, mid_len, lut_ptr, ctx, row_b0, row_gx0, row_gy0, mid_x0, OPAQUE_LUT);
      }
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  /// # Safety
  /// `dp..dp.add(len)` must be valid for reads and writes of `len` `u32`s and not accessed through any
  /// other live reference during the call. `lut_ptr` must be valid for 1024 `u32` reads.
  unsafe fn blend_focal_partial_slab_wasm(
    dp: *mut u32,
    len: usize,
    cov: u8,
    x0: usize,
    row_b0: f32,
    row_gx0: f32,
    row_gy0: f32,
    row_lo: usize,
    row_hi: usize,
    ctx: &FocalHoisted,
    lut_ptr: *const u32,
  ) {
    // SAFETY: caller guarantees `dp..dp.add(len)` is valid writable memory and `lut_ptr` has 1024 entries.
    unsafe {
      for k in 0..len {
        let src = Self::sample_focal_px(x0 + k, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_wasm(dp.add(k), src, cov);
      }
    }
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  /// # Safety
  /// `row_ptr..row_ptr.add(row_len)` must be a valid, exclusively accessed `SlabCell` run
  /// (it is sorted in place), `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable
  /// pixel row not otherwise accessed during the call, `ctx.lut_ptr` must be valid for 1024
  /// `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`.
  #[allow(unsafe_code)]
  unsafe fn sweep_row_focal_sorted_slab_wasm(
    row_ptr: *mut SlabCell,
    row_len: usize,
    row_px_ptr: *mut u32,
    fctx: &FocalRowCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    // SAFETY: caller guarantees `row_ptr..row_ptr.add(row_len)` is a valid mutable slice.
    #[allow(unsafe_code, unused_unsafe)]
    unsafe {
      sort_slab_cells_by_x(core::slice::from_raw_parts_mut(row_ptr, row_len));
    }
    let lut_ptr = fctx.lut_ptr;
    let ctx = fctx.ctx;
    let row_b0 = fctx.row_b0;
    let row_gx0 = fctx.row_gx0;
    let row_gy0 = fctx.row_gy0;
    let row_lo = fctx.row_lo;
    let row_hi = fctx.row_hi;
    let flat_lo = fctx.flat_lo;
    let flat_hi = fctx.flat_hi;
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::focal_span_full_with_splits_slab_wasm::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) } else { Self::focal_span_full_with_splits_slab_wasm::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_focal_partial_slab_wasm($rp.add($x0), $len, $cov, $x0, row_b0, row_gx0, row_gy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_focal_px(col, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_wasm($rp.add(col), src, $cov);
      }};
    }
    sweep_row_linear_vary_sorted_slab_body!(
      row_ptr,
      row_len,
      row_px_ptr,
      fctx,
      opaque_lut,
      sweep_row_focal_sorted_clipped_slab_wasm,
      fill_vary_full,
      fill_vary_partial,
      blend_vary_edge_px
    )
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  /// # Safety
  /// `inline_ptr..inline_ptr.add(inline_len)` must be readable `SlabCell`s; `ctx.sc_ptr` must be
  /// valid for `ctx.w` `(i32, i32)` slots and `ctx.mk_ptr` for `(ctx.w + 63) >> 6` words, all zero
  /// on entry (they are re-zeroed before return) and not otherwise accessed during the call;
  /// `row_px_ptr..row_px_ptr.add(ctx.w)` must be one valid writable pixel row; `ctx.lut_ptr` must
  /// be valid for 1024 `u32` reads, and (linear) `ctx.vary_lo <= ctx.vary_hi`.
  #[allow(unsafe_code)]
  unsafe fn sweep_row_focal_scatter_slab_wasm(
    inline_ptr: *const SlabCell,
    inline_len: usize,
    overflow_head: u32,
    row_px_ptr: *mut u32,
    sctx: &ScatterFocalCtx<'_>,
      opaque_lut: bool,
  ) -> (usize, usize) {
    let lut_ptr = sctx.lut_ptr;
    let ctx = sctx.ctx;
    let row_b0 = sctx.row_b0;
    let row_gx0 = sctx.row_gx0;
    let row_gy0 = sctx.row_gy0;
    let row_lo = sctx.row_lo;
    let row_hi = sctx.row_hi;
    let flat_lo = sctx.flat_lo;
    let flat_hi = sctx.flat_hi;
    macro_rules! fill_vary_full {
      ($rp:expr, $x0:expr, $len:expr) => {{
        if opaque_lut { Self::focal_span_full_with_splits_slab_wasm::<true>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) } else { Self::focal_span_full_with_splits_slab_wasm::<false>(
          $rp.add($x0),
          $len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          $x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        ) };
      }};
    }
    macro_rules! fill_vary_partial {
      ($rp:expr, $x0:expr, $len:expr, $cov:expr) => {{
        Self::blend_focal_partial_slab_wasm($rp.add($x0), $len, $cov, $x0, row_b0, row_gx0, row_gy0, row_lo, row_hi, ctx, lut_ptr);
      }};
    }
    macro_rules! blend_vary_edge_px {
      ($rp:expr, $px:expr, $cov:expr) => {{
        let col = $px;
        let src = Self::sample_focal_px(col, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
        Self::blend_linear_partial_px_slab_wasm($rp.add(col), src, $cov);
      }};
    }
    sweep_row_linear_vary_scatter_slab_body!(inline_ptr, inline_len, overflow_head, row_px_ptr, sctx, fill_vary_full, fill_vary_partial, blend_vary_edge_px)
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn sweep_focal_nz_aa_slab_wasm(
    &mut self,
    pixels: &mut [u32],
    w: usize,
    y0: usize,
    y1: usize,
    lut: &[u32; 1024],
    ctx: &FocalHoisted,
    track_rows: bool,
    on_row: &mut dyn FnMut(usize, usize, usize),
      opaque_lut: bool,
  ) -> (usize, usize, usize, usize) {
    let lut_ptr_outer = lut.as_ptr();
    macro_rules! fill_uniform_full {
      ($dp:expr, $len:expr, $px:expr) => {{
        if opaque_lut { Self::fill_uniform_linear_wasm::<true>($dp, $len, $px) } else { Self::fill_uniform_linear_wasm::<false>($dp, $len, $px) };
      }};
    }
    macro_rules! fill_uniform_partial {
      ($dp:expr, $len:expr, $px:expr, $cov:expr) => {{
        let scaled = src_px_premult($cov, $px);
        if scaled != 0 {
          Self::fill_uniform_linear_wasm::<false>($dp, $len, scaled);
        }
      }};
    }
    macro_rules! blend_partial_px {
      ($dst_px:expr, $src:expr, $cov:expr) => {{
        Self::blend_linear_partial_px_slab_wasm($dst_px, $src, $cov);
      }};
    }
    macro_rules! over_full_px {
      ($dst_px:expr, $src:expr) => {{
        if opaque_lut {
          *$dst_px = $src;
        } else {
          crate::simd::over_px_k255(&mut *$dst_px, $src);
        }
      }};
    }
    macro_rules! fill_focal_full {
      ($dp:expr, $len:expr, $x0:expr, $b0:expr, $gx0:expr, $gy0:expr, $rlo:expr, $rhi:expr, $flo:expr, $fhi:expr) => {{
        if opaque_lut { Self::focal_span_full_with_splits_slab_wasm::<true>($dp, $len, lut_ptr_outer, ctx, $b0, $gx0, $gy0, $x0, $rlo, $rhi, $flo, $fhi) } else { Self::focal_span_full_with_splits_slab_wasm::<false>($dp, $len, lut_ptr_outer, ctx, $b0, $gx0, $gy0, $x0, $rlo, $rhi, $flo, $fhi) };
      }};
    }
    macro_rules! fill_focal_partial {
      ($dp:expr, $len:expr, $cov:expr, $x0:expr, $b0:expr, $gx0:expr, $gy0:expr, $rlo:expr, $rhi:expr) => {{
        Self::blend_focal_partial_slab_wasm($dp, $len, $cov, $x0, $b0, $gx0, $gy0, $rlo, $rhi, ctx, lut_ptr_outer);
      }};
    }
    sweep_focal_nz_aa_slab_loop!(
      self,
      pixels,
      w,
      y0,
      y1,
      lut,
      ctx,
      on_row,
      opaque_lut,
      track_rows,
      fill_uniform_full,
      fill_uniform_partial,
      blend_partial_px,
      over_full_px,
      fill_focal_full,
      fill_focal_partial,
      sweep_row_linear_uniform_sorted_slab_wasm,
      sweep_row_linear_uniform_scatter_slab_wasm,
      sweep_row_focal_sorted_slab_wasm,
      sweep_row_focal_scatter_slab_wasm
    )
  }

  /// Fused `(NonZero, antialias, !capture)` sweep + radial-gradient fill: eliminates
  /// `Vec<RowSpan>` round-trips, per-row closures, and per-row CPUID dispatch, while
  /// skipping `row_splits == None` rows before touching cells and using fast AVX-512BW
  /// `vpmovzxbw` + `vpmovuswb` translucent smooth-step blocks.
  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
  #[allow(clippy::too_many_arguments)]
  pub fn sweep_radial_nz_aa<const OPAQUE_LUT: bool, const TRACK_ROWS: bool>(
    &mut self,
    pixels: &mut [u32],
    h: usize,
    lut: &[u32; 1024],
    ctx: &RadialHoisted,
    mut on_row: impl FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    if self.min_y > self.max_y || self.w == 0 || h == 0 || (ctx.is_constant && ctx.outer_zero) {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let w = self.w;
    let h_lim = h.min(pixels.len() / w);
    if h_lim == 0 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let y0 = self.min_y;
    let y1 = self.max_y.min(self.h.saturating_sub(1)).min(h_lim.saturating_sub(1));
    if y0 > y1 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    if self.use_small {
      let y1 = y1
        .min(self.slab_lens.len().saturating_sub(1))
        .min(self.slab_inline.len().saturating_sub(1))
        .min(self.slab_overflow.len().saturating_sub(1));
      if y0 > y1 {
        return (usize::MAX, 0, usize::MAX, 0);
      }
      #[cfg(target_arch = "x86_64")]
      {
        #[cfg(feature = "std")]
        if use_avx512_bmi2() {
          // SAFETY: `use_avx512_bmi2()` verified AVX2 + AVX-512F/BW/DQ/VL + BMI1/BMI2 support.
          #[allow(unsafe_code)]
          return unsafe { self.sweep_radial_nz_aa_slab_avx512(pixels, w, y0, y1, lut, ctx, TRACK_ROWS, &mut on_row, OPAQUE_LUT) };
        }
        #[cfg(not(feature = "std"))]
        if crate::simd::use_avx512() {
          // SAFETY: `use_avx512()` verified AVX2 + AVX-512F/BW/DQ/VL support.
          #[allow(unsafe_code)]
          return unsafe { self.sweep_radial_nz_aa_slab_avx512(pixels, w, y0, y1, lut, ctx, TRACK_ROWS, &mut on_row, OPAQUE_LUT) };
        }
        if crate::simd::use_avx2() {
          // SAFETY: `use_avx2()` verified AVX2 support.
          #[allow(unsafe_code)]
          return unsafe { self.sweep_radial_nz_aa_slab_avx2(pixels, w, y0, y1, lut, ctx, TRACK_ROWS, &mut on_row, OPAQUE_LUT) };
        }
      }
      #[cfg(target_arch = "aarch64")]
      {
        // SAFETY: NEON is architecturally mandatory on aarch64.
        #[allow(unsafe_code)]
        return unsafe { self.sweep_radial_nz_aa_slab_neon(pixels, w, y0, y1, lut, ctx, TRACK_ROWS, &mut on_row, OPAQUE_LUT) };
      }
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      {
        return self.sweep_radial_nz_aa_slab_wasm(pixels, w, y0, y1, lut, ctx, TRACK_ROWS, &mut on_row, OPAQUE_LUT);
      }
    }
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;
    self.sweep_rows_nz_aa_dyn(&mut |y, row_spans| {
      let (Some(&first), Some(&last)) = (row_spans.first(), row_spans.last()) else {
        return;
      };
      let row_base = y.saturating_mul(w);
      let Some(row_px) = pixels.get_mut(row_base..row_base.saturating_add(w)) else {
        return;
      };
      let rx0 = first.x0();
      let rx1 = last.x0().saturating_add(last.len());
      min_x = min_x.min(rx0);
      max_x = max_x.max(rx1);
      min_y = min_y.min(y);
      max_y = max_y.max(y);
      if TRACK_ROWS {
        on_row(y, rx0, rx1);
      }
      radial_row_spans_hoisted::<OPAQUE_LUT>(row_px, row_spans, y, lut, ctx);
    });
    (min_x, max_x, min_y, max_y)
  }

  /// Fused `(NonZero, antialias, !capture)` sweep + focal-gradient fill.
  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
  #[allow(clippy::too_many_arguments)]
  pub fn sweep_focal_nz_aa<const OPAQUE_LUT: bool, const TRACK_ROWS: bool>(
    &mut self,
    pixels: &mut [u32],
    h: usize,
    lut: &[u32; 1024],
    ctx: &FocalHoisted,
    mut on_row: impl FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    if self.min_y > self.max_y || self.w == 0 || h == 0 || (ctx.is_constant && ctx.outer_zero) {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let w = self.w;
    let h_lim = h.min(pixels.len() / w);
    if h_lim == 0 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let y0 = self.min_y;
    let y1 = self.max_y.min(self.h.saturating_sub(1)).min(h_lim.saturating_sub(1));
    if y0 > y1 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    if self.use_small {
      let y1 = y1
        .min(self.slab_lens.len().saturating_sub(1))
        .min(self.slab_inline.len().saturating_sub(1))
        .min(self.slab_overflow.len().saturating_sub(1));
      if y0 > y1 {
        return (usize::MAX, 0, usize::MAX, 0);
      }
      #[cfg(target_arch = "x86_64")]
      {
        #[cfg(feature = "std")]
        if use_avx512_bmi2() {
          // SAFETY: `use_avx512_bmi2()` verified AVX2 + AVX-512F/BW/DQ/VL + BMI1/BMI2 support.
          #[allow(unsafe_code)]
          return unsafe { self.sweep_focal_nz_aa_slab_avx512(pixels, w, y0, y1, lut, ctx, TRACK_ROWS, &mut on_row, OPAQUE_LUT) };
        }
        #[cfg(not(feature = "std"))]
        if crate::simd::use_avx512() {
          // SAFETY: `use_avx512()` verified AVX2 + AVX-512F/BW/DQ/VL support.
          #[allow(unsafe_code)]
          return unsafe { self.sweep_focal_nz_aa_slab_avx512(pixels, w, y0, y1, lut, ctx, TRACK_ROWS, &mut on_row, OPAQUE_LUT) };
        }
      }
      #[cfg(target_arch = "aarch64")]
      {
        // SAFETY: NEON is architecturally mandatory on aarch64.
        #[allow(unsafe_code)]
        return unsafe { self.sweep_focal_nz_aa_slab_neon(pixels, w, y0, y1, lut, ctx, TRACK_ROWS, &mut on_row, OPAQUE_LUT) };
      }
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      {
        return self.sweep_focal_nz_aa_slab_wasm(pixels, w, y0, y1, lut, ctx, TRACK_ROWS, &mut on_row, OPAQUE_LUT);
      }
    }
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;
    self.sweep_rows_nz_aa_dyn(&mut |y, row_spans| {
      let (Some(&first), Some(&last)) = (row_spans.first(), row_spans.last()) else {
        return;
      };
      let row_base = y.saturating_mul(w);
      let Some(row_px) = pixels.get_mut(row_base..row_base.saturating_add(w)) else {
        return;
      };
      let rx0 = first.x0();
      let rx1 = last.x0().saturating_add(last.len());
      min_x = min_x.min(rx0);
      max_x = max_x.max(rx1);
      min_y = min_y.min(y);
      max_y = max_y.max(y);
      if TRACK_ROWS {
        on_row(y, rx0, rx1);
      }
      focal_row_spans_hoisted::<OPAQUE_LUT>(row_px, row_spans, y, lut, ctx);
    });
    (min_x, max_x, min_y, max_y)
  }

  #[cold]
  #[inline(never)]
  fn sweep_rows_dyn(&mut self, rule: FillRule, antialias: bool, f: &mut dyn FnMut(usize, &[RowSpan])) {
    self.flush_small_to_rows();
    let w = self.w;
    let y0 = self.min_y;
    let y1 = self.max_y.min(self.h.saturating_sub(1));
    let Some(rows_slice) = self.rows.get_mut(y0..=y1) else {
      return;
    };
    let row_spans = &mut self.row_spans;
    let scatter_cells = &mut self.scatter_cells;
    let scatter_mask = &mut self.scatter_mask;
    for (dy, row) in rows_slice.iter_mut().enumerate() {
      if row.is_empty() {
        continue;
      }
      match (rule, antialias) {
        (FillRule::NonZero, true) => Self::decode_row_spans::<true, true>(row.as_mut_slice(), w, row_spans, scatter_cells, scatter_mask),
        (FillRule::EvenOdd, true) => Self::decode_row_spans::<false, true>(row.as_mut_slice(), w, row_spans, scatter_cells, scatter_mask),
        (FillRule::NonZero, false) => Self::decode_row_spans::<true, false>(row.as_mut_slice(), w, row_spans, scatter_cells, scatter_mask),
        (FillRule::EvenOdd, false) => Self::decode_row_spans::<false, false>(row.as_mut_slice(), w, row_spans, scatter_cells, scatter_mask),
      }
      if !row_spans.is_empty() {
        f(y0 + dy, row_spans.as_slice());
      }
    }
  }

  /// Cold clipped fallback for `decode_row_spans_slab_ptr` when `first.x < 0` or `last.x >= w`.
  #[cold]
  #[inline(never)]
  #[allow(unsafe_code)]
  /// # Safety
  /// `out_base` must be valid for `row.len().saturating_mul(2)` consecutive `RowSpan` writes.
  unsafe fn decode_row_spans_slab_clipped_ptr(row: &[SlabCell], w: usize, out_base: *mut RowSpan) -> usize {
    let mut out_cur = out_base;
    let mut has_pend = false;
    let mut px0 = 0u32;
    let mut plen = 0u32;
    let mut pcov = 0u8;
    let w_u32 = w.min(i32::MAX as usize) as u32;
    // SAFETY: caller guarantees `out_base` has capacity >= `row.len() * 2`.
    unsafe {
      macro_rules! push_span {
        ($x0:expr, $len:expr, $cov:expr) => {{
          let (x0, len, cov) = ($x0 as u32, $len as u32, $cov);
          if has_pend && pcov == cov && px0 + plen == x0 {
            plen += len;
          } else {
            if has_pend {
              out_cur.write(RowSpan::new(px0, plen, pcov));
              out_cur = out_cur.add(1);
            }
            has_pend = true;
            px0 = x0;
            plen = len;
            pcov = cov;
          }
        }};
      }
      let mut cp = row.as_ptr();
      let cend = cp.add(row.len());
      let mut cover: i32 = 0;
      let mut prev_end: i32 = i32::MAX;
      while cp < cend {
        let first = *cp;
        cp = cp.add(1);
        let x = first.x_i32();
        let mut cell_cover = first.cover_i32();
        let mut cell_area = first.area();
        if cover != 0 && x > prev_end {
          let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
            255u8
          } else {
            Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
          };
          if cov != 0 {
            let x0 = prev_end.max(0) as usize;
            let x1 = (x.max(0) as usize).min(w);
            if x1 > x0 {
              push_span!(x0, x1 - x0, cov);
            }
          }
        }
        while cp < cend {
          let c = *cp;
          if c.x_i32() != x {
            break;
          }
          cell_cover = cell_cover.wrapping_add(c.cover_i32());
          cell_area = cell_area.wrapping_add(c.area());
          cp = cp.add(1);
        }
        cover = cover.wrapping_add(cell_cover);
        let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
        if area != 0 && (x as u32) < w_u32 {
          let cov = Self::coverage_const::<true, true>(area);
          if cov != 0 {
            push_span!(x as u32, 1u32, cov);
          }
        }
        prev_end = x.saturating_add(1);
      }
      if has_pend {
        out_cur.write(RowSpan::new(px0, plen, pcov));
        out_cur = out_cur.add(1);
      }
      out_cur.offset_from(out_base) as usize
    }
  }

  /// Fast `SlabCell` span decoder into a caller-provided buffer `out_base`
  /// with capacity `>= row.len() * 2` (used with stack `[MaybeUninit<RowSpan>; 32]`
  /// for `1..=16` inline rows and `Vec<RowSpan>` for fallback rows).
  ///
  /// # Safety
  /// Caller guarantees `out_base` is valid for `row.len().saturating_mul(2)`
  /// consecutive `RowSpan` writes.
  #[inline(never)]
  #[allow(unsafe_code)]
  unsafe fn decode_row_spans_slab_ptr(row: &mut [SlabCell], w: usize, out_base: *mut RowSpan) -> usize {
    if row.is_empty() || w == 0 {
      return 0;
    }
    let w_u32 = w.min(i32::MAX as usize) as u32;
    sort_slab_cells_by_x(row);
    // SAFETY: caller guarantees `out_base` has capacity >= `row.len() * 2`, and
    // each consumed cell emits at most 2 spans (1 gap + 1 cell).
    unsafe {
      let first_x = (*row.as_ptr()).x_i32();
      let last_x = (*row.as_ptr().add(row.len() - 1)).x_i32();
      if !((first_x as u32) < w_u32 && (last_x as u32) < w_u32) {
        return Self::decode_row_spans_slab_clipped_ptr(row, w, out_base);
      }
      let mut out_cur = out_base;
      let mut has_pend = false;
      let mut px0 = 0u32;
      let mut plen = 0u32;
      let mut pcov = 0u8;
      macro_rules! push_span {
        ($x0:expr, $len:expr, $cov:expr) => {{
          let (x0, len, cov) = ($x0 as u32, $len as u32, $cov);
          if has_pend && pcov == cov && px0 + plen == x0 {
            plen += len;
          } else {
            if has_pend {
              out_cur.write(RowSpan::new(px0, plen, pcov));
              out_cur = out_cur.add(1);
            }
            has_pend = true;
            px0 = x0;
            plen = len;
            pcov = cov;
          }
        }};
      }
      let mut cp = row.as_ptr();
      let cend = cp.add(row.len());
      let mut cover: i32 = 0;
      let mut prev_end: i32 = i32::MAX;
      let mut cur = *cp;
      let mut x = cur.x_i32();
      loop {
        let mut cell_cover = cur.cover_i32();
        let mut cell_area = cur.area();
        if cover != 0 && x > prev_end {
          let cov = if cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
            255u8
          } else {
            Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2))
          };
          if cov != 0 {
            let x0 = prev_end as usize;
            let x1 = x as usize;
            push_span!(x0, x1 - x0, cov);
          }
        }
        let mut has_next = false;
        let mut next_cell = ZERO_SLAB_CELL;
        let mut next_x = 0i32;
        cp = cp.add(1);
        while cp < cend {
          let c = *cp;
          let cx = c.x_i32();
          if cx != x {
            has_next = true;
            next_cell = c;
            next_x = cx;
            break;
          }
          cell_cover = cell_cover.wrapping_add(c.cover_i32());
          cell_area = cell_area.wrapping_add(c.area());
          cp = cp.add(1);
        }
        cover = cover.wrapping_add(cell_cover);
        let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
        if area != 0 {
          let cov = Self::coverage_const::<true, true>(area);
          if cov != 0 {
            push_span!(x as u32, 1u32, cov);
          }
        }
        if !has_next {
          break;
        }
        prev_end = x + 1;
        cur = next_cell;
        x = next_x;
      }
      if has_pend {
        out_cur.write(RowSpan::new(px0, plen, pcov));
        out_cur = out_cur.add(1);
      }
      out_cur.offset_from(out_base) as usize
    }
  }

  /// Fast 1-cache-line `SlabCell` span decoder for `(NonZero, antialias)` rows.
  #[inline]
  fn decode_row_spans_slab(row: &mut [SlabCell], w: usize, out: &mut Vec<RowSpan>) {
    out.clear();
    if row.is_empty() || w == 0 {
      return;
    }
    let max_spans = row.len().saturating_mul(2);
    out.reserve(max_spans);
    // SAFETY: `out` has spare capacity `>= max_spans == row.len() * 2`.
    #[allow(unsafe_code)]
    unsafe {
      let n = Self::decode_row_spans_slab_ptr(row, w, out.as_mut_ptr());
      out.set_len(n);
    }
  }

  /// Shared O(N) bitmask scatter-collect span decoder body.
  #[inline(always)]
  #[allow(unsafe_code, clippy::too_many_arguments)]
  /// # Safety
  /// `sc_ptr` must be valid for `w` `(i32, i32)` slots and `mk_ptr` for `(w + 63) >> 6` `u64` words, all
  /// zero on entry (they are re-zeroed before return) and not otherwise accessed during the call.
  unsafe fn decode_row_spans_scatter_slab_body<const NON_ZERO: bool, const AA: bool>(
    inline_row: &[SlabCell; INLINE_CELLS],
    overflow_head: u32,
    overflow_chunks: &[OverflowChunk],
    row_len: usize,
    w: usize,
    out: &mut Vec<RowSpan>,
    sc_ptr: *mut (i32, i32),
    mk_ptr: *mut u64,
  ) {
    out.clear();
    if row_len == 0 || w == 0 {
      return;
    }
    // Bound independent of `row_len` / chunk-chain bookkeeping: `scatter_slab_row` only sets
    // mask bits for columns `x < w_u32 <= w`, each distinct column emits <= 2 `push_span`
    // calls (gap + cell) and the right clip <= 1, and every write retires one call.
    let max_spans = w.saturating_mul(2).saturating_add(1);
    out.reserve(max_spans);
    let out_base = out.as_mut_ptr();
    let mut out_cur = out_base;
    let w_u32 = w.min(i32::MAX as usize) as u32;
    // SAFETY: `out` has capacity >= `max_spans`, caller guarantees `sc_ptr` has `>= w`
    // zeroed slots and `mk_ptr` has `>= (w + 63) >> 6` zeroed words; all touched
    // entries are cleared back to 0 before returning.
    unsafe {
      let (min_word, max_word, mut cover, mut prev_end, has_right_clip) =
        scatter_slab_row(inline_row.as_ptr(), row_len.min(INLINE_CELLS), overflow_head, overflow_chunks, sc_ptr, mk_ptr, w_u32);
      let mut has_pend = false;
      let mut px0 = 0u32;
      let mut plen = 0u32;
      let mut pcov = 0u8;
      macro_rules! push_span {
        ($x0:expr, $len:expr, $cov:expr) => {{
          let (x0, len, cov) = ($x0 as u32, $len as u32, $cov);
          if has_pend && pcov == cov && px0 + plen == x0 {
            plen += len;
          } else {
            if has_pend {
              out_cur.write(RowSpan::new(px0, plen, pcov));
              out_cur = out_cur.add(1);
            }
            has_pend = true;
            px0 = x0;
            plen = len;
            pcov = cov;
          }
        }};
      }
      if min_word <= max_word {
        let mut mk_cur = mk_ptr.add(min_word);
        let mk_end = mk_ptr.add(max_word + 1);
        let mut base_x = min_word << 6;
        while mk_cur < mk_end {
          let mut bits = *mk_cur;
          if bits != 0 {
            *mk_cur = 0;
            while bits != 0 {
              let tz = bits.trailing_zeros() as usize;
              bits &= bits - 1;
              let xu = base_x + tz;
              let x = xu as i32;
              let slot = sc_ptr.add(xu);
              let (cell_cover, cell_area) = *slot;
              *slot = (0, 0);
              if cover != 0 && x > prev_end {
                let cov = if NON_ZERO && cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
                  255u8
                } else {
                  Self::coverage_const::<NON_ZERO, AA>(cover.wrapping_mul(ONE * 2))
                };
                if cov != 0 {
                  let x0 = prev_end as usize;
                  push_span!(x0, xu - x0, cov);
                }
              }
              cover = cover.wrapping_add(cell_cover);
              let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
              if area != 0 {
                let cov = Self::coverage_const::<NON_ZERO, AA>(area);
                if cov != 0 {
                  push_span!(xu as u32, 1u32, cov);
                }
              }
              prev_end = x + 1;
            }
          }
          mk_cur = mk_cur.add(1);
          base_x += 64;
        }
      }
      if has_right_clip && cover != 0 && (w as i32) > prev_end {
        let cov = if NON_ZERO && cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
          255u8
        } else {
          Self::coverage_const::<NON_ZERO, AA>(cover.wrapping_mul(ONE * 2))
        };
        if cov != 0 {
          let x0 = prev_end as usize;
          push_span!(x0, w - x0, cov);
        }
      }
      if has_pend {
        out_cur.write(RowSpan::new(px0, plen, pcov));
        out_cur = out_cur.add(1);
      }
      out.set_len(out_cur.offset_from(out_base) as usize);
    }
  }

  /// BMI1+BMI2 specialized O(N) scatter-collect span decoder (`shlx`, `blsr`, `tzcnt`).
  #[cfg(all(target_arch = "x86_64", feature = "std"))]
  #[inline(never)]
  #[target_feature(enable = "bmi1,bmi2")]
  #[allow(unsafe_code, clippy::too_many_arguments)]
  /// # Safety
  /// `sc_ptr` must be valid for `w` `(i32, i32)` slots and `mk_ptr` for `(w + 63) >> 6` `u64` words, all
  /// zero on entry (they are re-zeroed before return) and not otherwise accessed during the call. The
  /// running CPU must support BMI1 + BMI2 (checked by `use_bmi2()`).
  unsafe fn decode_row_spans_scatter_slab_bmi2<const NON_ZERO: bool, const AA: bool>(
    inline_row: &[SlabCell; INLINE_CELLS],
    overflow_head: u32,
    overflow_chunks: &[OverflowChunk],
    row_len: usize,
    w: usize,
    out: &mut Vec<RowSpan>,
    sc_ptr: *mut (i32, i32),
    mk_ptr: *mut u64,
  ) {
    // SAFETY: caller upholds `decode_row_spans_scatter_slab_body` preconditions.
    unsafe {
      Self::decode_row_spans_scatter_slab_body::<NON_ZERO, AA>(inline_row, overflow_head, overflow_chunks, row_len, w, out, sc_ptr, mk_ptr);
    }
  }

  /// Portable O(N) bitmask scatter-collect span decoder walking inline slab +
  /// overflow chunk chain directly (zero intermediate copy).
  #[inline(never)]
  #[allow(unsafe_code, clippy::too_many_arguments)]
  /// # Safety
  /// `sc_ptr` must be valid for `w` `(i32, i32)` slots and `mk_ptr` for `(w + 63) >> 6` `u64` words, all
  /// zero on entry (they are re-zeroed before return) and not otherwise accessed during the call.
  unsafe fn decode_row_spans_scatter_slab_impl<const NON_ZERO: bool, const AA: bool>(
    inline_row: &[SlabCell; INLINE_CELLS],
    overflow_head: u32,
    overflow_chunks: &[OverflowChunk],
    row_len: usize,
    w: usize,
    out: &mut Vec<RowSpan>,
    sc_ptr: *mut (i32, i32),
    mk_ptr: *mut u64,
  ) {
    // SAFETY: caller upholds `decode_row_spans_scatter_slab_body` preconditions.
    unsafe {
      Self::decode_row_spans_scatter_slab_body::<NON_ZERO, AA>(inline_row, overflow_head, overflow_chunks, row_len, w, out, sc_ptr, mk_ptr);
    }
  }

  fn decode_row_spans<const NON_ZERO: bool, const AA: bool>(
    row: &mut [Cell],
    w: usize,
    out: &mut Vec<RowSpan>,
    _scatter_cells: &mut Vec<(i32, i32)>,
    _scatter_mask: &mut Vec<u64>,
  ) {
    out.clear();
    if row.is_empty() || w == 0 {
      return;
    }
    // Each outer iteration consumes >= 1 cell and emits at most 1 gap span +
    // 1 cell span, so `row.len() * 2` is an exact upper bound on emitted spans.
    let max_spans = row.len().saturating_mul(2);
    out.reserve(max_spans);
    let out_base = out.as_mut_ptr();
    let mut out_cur = out_base;
    let mut has_pend = false;
    let mut px0 = 0u32;
    let mut plen = 0u32;
    let mut pcov = 0u8;
    let w_u32 = w.min(i32::MAX as usize) as u32;

    sort_cells_by_x(row);
    // SAFETY: `out` has capacity >= `max_spans`, and `out_cur` advances by at
    // most 2 spans per consumed cell (strictly <= `max_spans`) before `set_len`.
    #[allow(unsafe_code)]
    unsafe {
      macro_rules! push_span {
        ($x0:expr, $len:expr, $cov:expr) => {{
          let (x0, len, cov) = ($x0 as u32, $len as u32, $cov);
          if has_pend && pcov == cov && px0 + plen == x0 {
            plen += len;
          } else {
            if has_pend {
              out_cur.write(RowSpan::new(px0, plen, pcov));
              out_cur = out_cur.add(1);
            }
            has_pend = true;
            px0 = x0;
            plen = len;
            pcov = cov;
          }
        }};
      }
      let mut cp = row.as_ptr();
      let cend = cp.add(row.len());
      let mut cover: i32 = 0;
      // Starting at `i32::MAX` makes `x > prev_end` false on the first cell
      // without needing a separate `prev_end != i32::MIN` check.
      let mut prev_end: i32 = i32::MAX;
      while cp < cend {
        let first = *cp;
        cp = cp.add(1);
        let x = first.x;
        let mut cell_cover = first.cover;
        let mut cell_area = first.area;
        if cover != 0 && x > prev_end {
          // Opaque-gap fast path: `256 <= |cover| < 256 + 2^21` guarantees
          // `|cover * 512| >= FULL_U32 (131072)` without wrapping `i32`, so
          // NonZero coverage is identically 255 without multiplying/shifting.
          let cov = if NON_ZERO && cover.unsigned_abs().wrapping_sub(ONE as u32) < (1 << 21) {
            255u8
          } else {
            Self::coverage_const::<NON_ZERO, AA>(cover.wrapping_mul(ONE * 2))
          };
          if cov != 0 {
            let x0 = prev_end.max(0) as usize;
            let x1 = (x.max(0) as usize).min(w);
            if x1 > x0 {
              push_span!(x0, x1 - x0, cov);
            }
          }
        }
        while cp < cend {
          let c = *cp;
          if c.x != x {
            break;
          }
          cell_cover = cell_cover.wrapping_add(c.cover);
          cell_area = cell_area.wrapping_add(c.area);
          cp = cp.add(1);
        }
        cover = cover.wrapping_add(cell_cover);
        let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
        if area != 0 && (x as u32) < w_u32 {
          let cov = Self::coverage_const::<NON_ZERO, AA>(area);
          if cov != 0 {
            push_span!(x as u32, 1u32, cov);
          }
        }
        prev_end = x.saturating_add(1);
      }
      if has_pend {
        out_cur.write(RowSpan::new(px0, plen, pcov));
        out_cur = out_cur.add(1);
      }
      out.set_len(out_cur.offset_from(out_base) as usize);
    }
  }

  /// Direct `(NonZero, antialias, !ALL_ROWS)` sweep: invokes `f(y, x0, len, cov)`
  /// with no `Option` wrapper or nested closure adapter.
  fn sweep_spans_nz_aa_direct(&mut self, f: &mut impl FnMut(usize, usize, usize, u8)) {
    if self.min_y > self.max_y {
      return;
    }
    let w = self.w;
    let y0 = self.min_y;
    let y1 = self.max_y.min(self.h.saturating_sub(1));
    let Some(rows_slice) = self.rows.get_mut(y0..=y1) else {
      return;
    };
    for (dy, row) in rows_slice.iter_mut().enumerate() {
      if row.is_empty() {
        continue;
      }
      let y = y0 + dy;
      sort_cells_by_x(row.as_mut_slice());
      let cells: &[Cell] = row.as_slice();
      let mut has_pend = false;
      let mut px0 = 0usize;
      let mut plen = 0usize;
      let mut pcov = 0u8;
      macro_rules! emit {
        ($x0:expr, $len:expr, $cov:expr) => {{
          let (x0, len, cov) = ($x0, $len, $cov);
          if has_pend && pcov == cov && px0 + plen == x0 {
            plen += len;
          } else {
            if has_pend {
              f(y, px0, plen, pcov);
            }
            has_pend = true;
            px0 = x0;
            plen = len;
            pcov = cov;
          }
        }};
      }
      let mut cover: i32 = 0;
      let mut i = 0usize;
      let mut prev_end: i32 = i32::MIN;
      while let Some(&Cell { x, .. }) = cells.get(i) {
        if prev_end != i32::MIN && x > prev_end && cover != 0 {
          let cov = Self::coverage_const::<true, true>(cover.wrapping_mul(ONE * 2));
          if cov != 0 {
            let x0 = prev_end.max(0) as usize;
            let x1 = (x.max(0) as usize).min(w);
            if x1 > x0 {
              emit!(x0, x1 - x0, cov);
            }
          }
        }
        let mut cell_cover = 0i32;
        let mut cell_area = 0i32;
        while let Some(&Cell { x: cx, cover: cc, area: ca }) = cells.get(i) {
          if cx != x {
            break;
          }
          cell_cover = cell_cover.wrapping_add(cc);
          cell_area = cell_area.wrapping_add(ca);
          i += 1;
        }
        cover = cover.wrapping_add(cell_cover);
        let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
        if area != 0 && x >= 0 && (x as usize) < w {
          let cov = Self::coverage_const::<true, true>(area);
          if cov != 0 {
            emit!(x as usize, 1, cov);
          }
        }
        prev_end = x + 1;
      }
      if has_pend {
        f(y, px0, plen, pcov);
      }
    }
  }

  fn sweep_spans_typed<const ALL_ROWS: bool, const NON_ZERO: bool, const AA: bool>(&mut self, f: &mut impl FnMut(usize, Option<(usize, usize, u8)>)) {
    if self.min_y > self.max_y {
      if ALL_ROWS {
        for y in 0..self.h {
          f(y, None);
        }
      }
      return;
    }
    let w = self.w;
    let y0 = if ALL_ROWS { 0 } else { self.min_y };
    let y1 = if ALL_ROWS { self.h.saturating_sub(1) } else { self.max_y.min(self.h.saturating_sub(1)) };
    for y in y0..=y1 {
      let Some(row) = self.rows.get_mut(y) else {
        if ALL_ROWS {
          f(y, None);
        }
        continue;
      };
      if row.is_empty() {
        if ALL_ROWS {
          f(y, None);
        }
        continue;
      }
      sort_cells_by_x(row.as_mut_slice());
      let cells: &[Cell] = row.as_slice();
      // Pending merged span: (x0, len, cov).
      let mut pend: Option<(usize, usize, u8)> = None;
      macro_rules! emit {
        ($x0:expr, $len:expr, $cov:expr) => {{
          let (x0, len, cov) = ($x0, $len, $cov);
          match &mut pend {
            Some((px0, plen, pcov)) if *pcov == cov && *px0 + *plen == x0 => {
              *plen += len;
            }
            Some((px0, plen, pcov)) => {
              f(y, Some((*px0, *plen, *pcov)));
              pend = Some((x0, len, cov));
            }
            None => pend = Some((x0, len, cov)),
          }
        }};
      }
      let mut cover: i32 = 0;
      let mut i = 0usize;
      let mut prev_end: i32 = i32::MIN;
      while let Some(&Cell { x, .. }) = cells.get(i) {
        // Gap span between previous cell and this one.
        if prev_end != i32::MIN && x > prev_end && cover != 0 {
          let cov = Self::coverage_const::<NON_ZERO, AA>(cover.wrapping_mul(ONE * 2));
          if cov != 0 {
            let x0 = prev_end.max(0) as usize;
            let x1 = (x.max(0) as usize).min(w);
            if x1 > x0 {
              emit!(x0, x1 - x0, cov);
            }
          }
        }
        // Merge all cells sharing this x.
        let mut cell_cover = 0i32;
        let mut cell_area = 0i32;
        while let Some(&Cell { x: cx, cover: cc, area: ca }) = cells.get(i) {
          if cx != x {
            break;
          }
          cell_cover = cell_cover.wrapping_add(cc);
          cell_area = cell_area.wrapping_add(ca);
          i += 1;
        }
        cover = cover.wrapping_add(cell_cover);
        let area = cover.wrapping_mul(ONE * 2).wrapping_sub(cell_area);
        if area != 0 && x >= 0 && (x as usize) < w {
          let cov = Self::coverage_const::<NON_ZERO, AA>(area);
          if cov != 0 {
            emit!(x as usize, 1, cov);
          }
        }
        prev_end = x + 1;
      }
      if let Some((px0, plen, pcov)) = pend.take() {
        f(y, Some((px0, plen, pcov)));
      }
      if ALL_ROWS {
        f(y, None);
      }
    }
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code)]
pub(crate) fn linear_row_spans_hoisted<const OPAQUE_LUT: bool>(
  row_px: &mut [u32],
  row_spans: &[RowSpan],
  y: usize,
  lut: &[u32; 1024],
  ctx: &LinearHoisted,
) {
  let w = row_px.len();
  let yf = (y as i32) as f32 + 0.5;
  let row_s0 = ctx.s_base0 + ctx.s_dy * yf;
  let plan = ctx.row_plan(w, row_s0, lut);
  let row_ptr = row_px.as_mut_ptr();
  let lut_ptr = lut.as_ptr();
  // SAFETY: every span is bounds-checked via `x0.saturating_add(len) <= w`.
  unsafe {
    match plan {
      LinearRowPlan::Skip => {}
      LinearRowPlan::Uniform(px) => {
        for &sp in row_spans {
          let cov = sp.cov();
          let len = sp.len();
          let x0 = sp.x0();
          if cov == 0 || len == 0 || x0.saturating_add(len) > w {
            continue;
          }
          if cov == 255 {
            CellRaster::fill_uniform_linear_wasm::<OPAQUE_LUT>(row_ptr.add(x0), len, px);
          } else {
            let scaled = src_px_premult(cov, px);
            if scaled != 0 {
              CellRaster::fill_uniform_linear_wasm::<false>(row_ptr.add(x0), len, scaled);
            }
          }
        }
      }
      LinearRowPlan::Vary { vary_lo, vary_hi } => {
        for &sp in row_spans {
          let cov = sp.cov();
          let len = sp.len();
          let x0 = sp.x0();
          if cov == 0 || len == 0 || x0.saturating_add(len) > w {
            continue;
          }
          if cov == 255 {
            CellRaster::linear_span_full_vary_slab_wasm::<OPAQUE_LUT>(row_ptr.add(x0), len, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi);
          } else {
            CellRaster::blend_linear_partial_vary_slab_wasm(row_ptr.add(x0), len, cov, x0, row_s0, vary_lo, vary_hi, ctx, lut);
          }
        }
      }
    }
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code)]
pub(crate) fn radial_row_spans_hoisted<const OPAQUE_LUT: bool>(
  row_px: &mut [u32],
  row_spans: &[RowSpan],
  y: usize,
  lut: &[u32; 1024],
  ctx: &RadialHoisted,
) {
  let w = row_px.len();
  let yf = (y as i32) as f32 + 0.5;
  let row_sx0 = ctx.base_sx0 + yf * ctx.sdc;
  let row_sy0 = ctx.base_sy0 + yf * ctx.sdd;
  let Some((row_lo, row_hi, flat_lo, flat_hi)) = ctx.row_splits(w, row_sx0, row_sy0) else {
    return;
  };
  let (core_lo, core_hi) = if ctx.tail_smooth_step > ctx.smooth_step && row_lo < row_hi {
    ctx.core_bounds(row_sx0, row_sy0, row_lo, row_hi)
  } else {
    (row_lo, row_lo)
  };
  let row_ptr = row_px.as_mut_ptr();
  let lut_ptr = lut.as_ptr();
  // SAFETY: every span is bounds-checked via `x0.saturating_add(len) <= w`.
  unsafe {
    for &sp in row_spans {
      let cov = sp.cov();
      let len = sp.len();
      let x0 = sp.x0();
      if cov == 0 || len == 0 || x0.saturating_add(len) > w {
        continue;
      }
      if cov == 255 {
        CellRaster::radial_span_full_with_splits_slab_wasm::<OPAQUE_LUT>(
          row_ptr.add(x0),
          len,
          lut_ptr,
          ctx,
          row_sx0,
          row_sy0,
          x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
          core_lo,
          core_hi,
        );
      } else {
        CellRaster::blend_radial_partial_slab_wasm(row_ptr.add(x0), len, cov, x0, row_sx0, row_sy0, row_lo, row_hi, ctx, lut_ptr);
      }
    }
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code)]
pub(crate) fn focal_row_spans_hoisted<const OPAQUE_LUT: bool>(
  row_px: &mut [u32],
  row_spans: &[RowSpan],
  y: usize,
  lut: &[u32; 1024],
  ctx: &FocalHoisted,
) {
  let w = row_px.len();
  let yf = (y as i32) as f32 + 0.5;
  let Some((row_lo, row_hi, flat_lo, flat_hi)) = ctx.row_splits(w, yf) else {
    return;
  };
  let row_b0 = ctx.base_b0 + yf * ctx.b_dc;
  let row_gx0 = ctx.base_gx0 + yf * ctx.bar_sc;
  let row_gy0 = ctx.base_gy0 + yf * ctx.bar_sd;
  let row_ptr = row_px.as_mut_ptr();
  let lut_ptr = lut.as_ptr();
  // SAFETY: every span is bounds-checked via `x0.saturating_add(len) <= w`.
  unsafe {
    for &sp in row_spans {
      let cov = sp.cov();
      let len = sp.len();
      let x0 = sp.x0();
      if cov == 0 || len == 0 || x0.saturating_add(len) > w {
        continue;
      }
      if cov == 255 {
        CellRaster::focal_span_full_with_splits_slab_wasm::<OPAQUE_LUT>(
          row_ptr.add(x0),
          len,
          lut_ptr,
          ctx,
          row_b0,
          row_gx0,
          row_gy0,
          x0,
          row_lo,
          row_hi,
          flat_lo,
          flat_hi,
        );
      } else {
        CellRaster::blend_focal_partial_slab_wasm(row_ptr.add(x0), len, cov, x0, row_b0, row_gx0, row_gy0, row_lo, row_hi, ctx, lut_ptr);
      }
    }
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn fill_spans_linear<const OPAQUE_LUT: bool, const TRACK_ROWS: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  spans: &[u64],
  lut: &[u32; 1024],
  ctx: &LinearHoisted,
  mut on_row: impl FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  fill_spans_linear_wasm_rt(pixels, w, h, spans, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
fn fill_spans_linear_wasm_rt(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  spans: &[u64],
  lut: &[u32; 1024],
  ctx: &LinearHoisted,
  opaque_lut: bool,
  track_rows: bool,
  on_row: &mut dyn FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  let h_lim = if w == 0 { 0 } else { h.min(pixels.len() / w) };
  if h_lim == 0 || spans.is_empty() || (ctx.is_constant && ctx.pre_px == 0) {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let mut cur_y = usize::MAX;
  let mut cur_s0 = 0.0f32;
  let mut cur_plan = LinearRowPlan::Skip;
  let px_ptr = pixels.as_mut_ptr();
  let lut_ptr = lut.as_ptr();
  // SAFETY: every span is checked `y < h_lim` and `x0 + len <= w`, so `y * w + x0 + len <= pixels.len()`.
  unsafe {
    for &s in spans {
      let (y, x0, len, cov) = ((s >> 44) as usize, ((s >> 24) & 0xf_ffff) as usize, ((s >> 8) & 0xffff) as usize, (s & 0xff) as u8);
      if y >= h_lim || cov == 0 || len == 0 || x0.saturating_add(len) > w {
        continue;
      }
      if y != cur_y {
        cur_y = y;
        let yf = (y as i32) as f32 + 0.5;
        cur_s0 = ctx.s_base0 + ctx.s_dy * yf;
        cur_plan = ctx.row_plan(w, cur_s0, lut);
      }
      if matches!(cur_plan, LinearRowPlan::Skip) {
        continue;
      }
      let x1 = x0 + len;
      min_x = min_x.min(x0);
      max_x = max_x.max(x1);
      min_y = min_y.min(y);
      max_y = max_y.max(y);
      if track_rows {
        on_row(y, x0, x1);
      }
      let dp = px_ptr.add(y * w + x0);
      match cur_plan {
        LinearRowPlan::Skip => {}
        LinearRowPlan::Uniform(px) => {
          if cov == 255 {
            if opaque_lut { CellRaster::fill_uniform_linear_wasm::<true>(dp, len, px) } else { CellRaster::fill_uniform_linear_wasm::<false>(dp, len, px) };
          } else {
            let scaled = src_px_premult(cov, px);
            if scaled != 0 {
              CellRaster::fill_uniform_linear_wasm::<false>(dp, len, scaled);
            }
          }
        }
        LinearRowPlan::Vary { vary_lo, vary_hi } => {
          if cov == 255 {
            if opaque_lut { CellRaster::linear_span_full_vary_slab_wasm::<true>(dp, len, lut_ptr, ctx, cur_s0, x0, vary_lo, vary_hi) } else { CellRaster::linear_span_full_vary_slab_wasm::<false>(dp, len, lut_ptr, ctx, cur_s0, x0, vary_lo, vary_hi) };
          } else {
            CellRaster::blend_linear_partial_vary_slab_wasm(dp, len, cov, x0, cur_s0, vary_lo, vary_hi, ctx, lut);
          }
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn fill_spans_radial<const OPAQUE_LUT: bool, const TRACK_ROWS: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  spans: &[u64],
  lut: &[u32; 1024],
  ctx: &RadialHoisted,
  mut on_row: impl FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  fill_spans_radial_wasm_rt(pixels, w, h, spans, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
fn fill_spans_radial_wasm_rt(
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
  let h_lim = if w == 0 { 0 } else { h.min(pixels.len() / w) };
  if h_lim == 0 || spans.is_empty() || (ctx.is_constant && ctx.outer_zero) {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let mut cur_y = usize::MAX;
  let mut cur_sx0 = 0.0f32;
  let mut cur_sy0 = 0.0f32;
  let mut cur_splits: Option<(usize, usize, usize, usize, usize, usize)> = None;
  let px_ptr = pixels.as_mut_ptr();
  let lut_ptr = lut.as_ptr();
  // SAFETY: every span is checked `y < h_lim` and `x0 + len <= w`, so `y * w + x0 + len <= pixels.len()`.
  unsafe {
    for &s in spans {
      let (y, x0, len, cov) = ((s >> 44) as usize, ((s >> 24) & 0xf_ffff) as usize, ((s >> 8) & 0xffff) as usize, (s & 0xff) as u8);
      if y >= h_lim || cov == 0 || len == 0 || x0.saturating_add(len) > w {
        continue;
      }
      if y != cur_y {
        cur_y = y;
        let yf = (y as i32) as f32 + 0.5;
        cur_sx0 = ctx.base_sx0 + yf * ctx.sdc;
        cur_sy0 = ctx.base_sy0 + yf * ctx.sdd;
        cur_splits = ctx.row_splits(w, cur_sx0, cur_sy0).map(|(rlo, rhi, flo, fhi)| {
          let (clo, chi) = if ctx.tail_smooth_step > ctx.smooth_step && rlo < rhi {
            ctx.core_bounds(cur_sx0, cur_sy0, rlo, rhi)
          } else {
            (rlo, rlo)
          };
          (rlo, rhi, flo, fhi, clo, chi)
        });
      }
      let Some((row_lo, row_hi, flat_lo, flat_hi, core_lo, core_hi)) = cur_splits else {
        continue;
      };
      let x1 = x0 + len;
      min_x = min_x.min(x0);
      max_x = max_x.max(x1);
      min_y = min_y.min(y);
      max_y = max_y.max(y);
      if track_rows {
        on_row(y, x0, x1);
      }
      let dp = px_ptr.add(y * w + x0);
      if cov == 255 {
        if opaque_lut { CellRaster::radial_span_full_with_splits_slab_wasm::<true>(
          dp, len, lut_ptr, ctx, cur_sx0, cur_sy0, x0, row_lo, row_hi, flat_lo, flat_hi, core_lo, core_hi,
        ) } else { CellRaster::radial_span_full_with_splits_slab_wasm::<false>(
          dp, len, lut_ptr, ctx, cur_sx0, cur_sy0, x0, row_lo, row_hi, flat_lo, flat_hi, core_lo, core_hi,
        ) };
      } else {
        CellRaster::blend_radial_partial_slab_wasm(dp, len, cov, x0, cur_sx0, cur_sy0, row_lo, row_hi, ctx, lut_ptr);
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn fill_spans_focal<const OPAQUE_LUT: bool, const TRACK_ROWS: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  spans: &[u64],
  lut: &[u32; 1024],
  ctx: &FocalHoisted,
  mut on_row: impl FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  fill_spans_focal_wasm_rt(pixels, w, h, spans, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
fn fill_spans_focal_wasm_rt(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  spans: &[u64],
  lut: &[u32; 1024],
  ctx: &FocalHoisted,
  opaque_lut: bool,
  track_rows: bool,
  on_row: &mut dyn FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  let h_lim = if w == 0 { 0 } else { h.min(pixels.len() / w) };
  if h_lim == 0 || spans.is_empty() || (ctx.is_constant && ctx.outer_zero) {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let mut cur_y = usize::MAX;
  let mut cur_b0 = 0.0f32;
  let mut cur_gx0 = 0.0f32;
  let mut cur_gy0 = 0.0f32;
  let mut cur_splits: Option<(usize, usize, usize, usize)> = None;
  let px_ptr = pixels.as_mut_ptr();
  let lut_ptr = lut.as_ptr();
  // SAFETY: every span is checked `y < h_lim` and `x0 + len <= w`, so `y * w + x0 + len <= pixels.len()`.
  unsafe {
    for &s in spans {
      let (y, x0, len, cov) = ((s >> 44) as usize, ((s >> 24) & 0xf_ffff) as usize, ((s >> 8) & 0xffff) as usize, (s & 0xff) as u8);
      if y >= h_lim || cov == 0 || len == 0 || x0.saturating_add(len) > w {
        continue;
      }
      if y != cur_y {
        cur_y = y;
        let yf = (y as i32) as f32 + 0.5;
        cur_splits = ctx.row_splits(w, yf);
        if cur_splits.is_some() {
          cur_b0 = ctx.base_b0 + yf * ctx.b_dc;
          cur_gx0 = ctx.base_gx0 + yf * ctx.bar_sc;
          cur_gy0 = ctx.base_gy0 + yf * ctx.bar_sd;
        }
      }
      let Some((row_lo, row_hi, flat_lo, flat_hi)) = cur_splits else {
        continue;
      };
      let x1 = x0 + len;
      min_x = min_x.min(x0);
      max_x = max_x.max(x1);
      min_y = min_y.min(y);
      max_y = max_y.max(y);
      if track_rows {
        on_row(y, x0, x1);
      }
      let dp = px_ptr.add(y * w + x0);
      if cov == 255 {
        if opaque_lut { CellRaster::focal_span_full_with_splits_slab_wasm::<true>(
          dp, len, lut_ptr, ctx, cur_b0, cur_gx0, cur_gy0, x0, row_lo, row_hi, flat_lo, flat_hi,
        ) } else { CellRaster::focal_span_full_with_splits_slab_wasm::<false>(
          dp, len, lut_ptr, ctx, cur_b0, cur_gx0, cur_gy0, x0, row_lo, row_hi, flat_lo, flat_hi,
        ) };
      } else {
        CellRaster::blend_focal_partial_slab_wasm(dp, len, cov, x0, cur_b0, cur_gx0, cur_gy0, row_lo, row_hi, ctx, lut_ptr);
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn count_eq_u8_wasm(slice: &[u8], val: u8) -> usize {
  use core::arch::wasm32::{u8x16_bitmask, u8x16_eq, u8x16_splat, v128, v128_load};
  let len = slice.len();
  let ptr = slice.as_ptr();
  let v = u8x16_splat(val);
  let mut i = 0usize;
  // SAFETY: `i + 16 <= len` keeps every 16-byte load strictly inside `slice`.
  #[allow(unsafe_code)]
  unsafe {
    while i + 16 <= len {
      let mask = u8x16_bitmask(u8x16_eq(v128_load(ptr.add(i).cast::<v128>()), v));
      if mask != 0xffff {
        return i + ((!mask) & 0xffff).trailing_zeros() as usize;
      }
      i += 16;
    }
    while i < len && *ptr.add(i) == val {
      i += 1;
    }
  }
  i
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn fill_cov_rows_linear<const OPAQUE_LUT: bool, const TRACK_ROWS: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  rows: &[(u32, u32, u32)],
  data: &[u8],
  lut: &[u32; 1024],
  ctx: &LinearHoisted,
  mut on_row: impl FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  fill_cov_rows_linear_wasm_rt(pixels, w, h, rows, data, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
fn fill_cov_rows_linear_wasm_rt(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  rows: &[(u32, u32, u32)],
  data: &[u8],
  lut: &[u32; 1024],
  ctx: &LinearHoisted,
  opaque_lut: bool,
  track_rows: bool,
  on_row: &mut dyn FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  let h_lim = if w == 0 { 0 } else { h.min(pixels.len() / w) };
  if h_lim == 0 || (ctx.is_constant && ctx.pre_px == 0) {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let mut off = 0usize;
  let px_ptr = pixels.as_mut_ptr();
  let lut_ptr = lut.as_ptr();
  // SAFETY: bounds checked `y < h_lim`, `x0 + len <= w`, `off + len <= data.len()`.
  unsafe {
    for &(y_u32, x0_u32, len_u32) in rows {
      let (y, x0, len) = (y_u32 as usize, x0_u32 as usize, len_u32 as usize);
      if off.saturating_add(len) > data.len() {
        break;
      }
      let cov_row = &data[off..off + len];
      off += len;
      if y >= h_lim || len == 0 || x0.saturating_add(len) > w {
        continue;
      }
      let yf = (y as i32) as f32 + 0.5;
      let row_s0 = ctx.s_base0 + ctx.s_dy * yf;
      let plan = ctx.row_plan(w, row_s0, lut);
      if matches!(plan, LinearRowPlan::Skip) {
        continue;
      }
      let x1 = x0 + len;
      min_x = min_x.min(x0);
      max_x = max_x.max(x1);
      min_y = min_y.min(y);
      max_y = max_y.max(y);
      if track_rows {
        on_row(y, x0, x1);
      }
      let row_dp = px_ptr.add(y * w + x0);
      let mut i = 0usize;
      match plan {
        LinearRowPlan::Skip => {}
        LinearRowPlan::Uniform(px) => {
          while i < len {
            let cov = *cov_row.get_unchecked(i);
            if cov == 255 {
              let run = count_eq_u8_wasm(&cov_row[i..], 255);
              if opaque_lut { CellRaster::fill_uniform_linear_wasm::<true>(row_dp.add(i), run, px) } else { CellRaster::fill_uniform_linear_wasm::<false>(row_dp.add(i), run, px) };
              i += run;
            } else if cov == 0 {
              i += count_eq_u8_wasm(&cov_row[i..], 0);
            } else {
              CellRaster::blend_linear_partial_px_slab_wasm(row_dp.add(i), px, cov);
              i += 1;
            }
          }
        }
        LinearRowPlan::Vary { vary_lo, vary_hi } => {
          while i < len {
            let cov = *cov_row.get_unchecked(i);
            if cov == 255 {
              let run = count_eq_u8_wasm(&cov_row[i..], 255);
              if opaque_lut { CellRaster::linear_span_full_vary_slab_wasm::<true>(row_dp.add(i), run, lut_ptr, ctx, row_s0, x0 + i, vary_lo, vary_hi) } else { CellRaster::linear_span_full_vary_slab_wasm::<false>(row_dp.add(i), run, lut_ptr, ctx, row_s0, x0 + i, vary_lo, vary_hi) };
              i += run;
            } else if cov == 0 {
              i += count_eq_u8_wasm(&cov_row[i..], 0);
            } else {
              let col = x0 + i;
              let src = if col < vary_lo {
                ctx.pre_px
              } else if col >= vary_hi {
                ctx.post_px
              } else {
                *lut_ptr.add(CellRaster::linear_idx_clamped_slab_wasm(row_s0 + (col as i32) as f32 * ctx.s_dx))
              };
              CellRaster::blend_linear_partial_px_slab_wasm(row_dp.add(i), src, cov);
              i += 1;
            }
          }
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn fill_cov_rows_radial_hoisted<const OPAQUE_LUT: bool, const TRACK_ROWS: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  rows: &[(u32, u32, u32)],
  data: &[u8],
  lut: &[u32; 1024],
  ctx: &RadialHoisted,
  mut on_row: impl FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  fill_cov_rows_radial_hoisted_wasm_rt(pixels, w, h, rows, data, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
fn fill_cov_rows_radial_hoisted_wasm_rt(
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
  let h_lim = if w == 0 { 0 } else { h.min(pixels.len() / w) };
  if h_lim == 0 || (ctx.is_constant && ctx.outer_zero) {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let mut off = 0usize;
  let px_ptr = pixels.as_mut_ptr();
  let lut_ptr = lut.as_ptr();
  // SAFETY: bounds checked `y < h_lim`, `x0 + len <= w`, `off + len <= data.len()`.
  unsafe {
    for &(y_u32, x0_u32, len_u32) in rows {
      let (y, x0, len) = (y_u32 as usize, x0_u32 as usize, len_u32 as usize);
      if off.saturating_add(len) > data.len() {
        break;
      }
      let cov_row = &data[off..off + len];
      off += len;
      if y >= h_lim || len == 0 || x0.saturating_add(len) > w {
        continue;
      }
      let yf = (y as i32) as f32 + 0.5;
      let row_sx0 = ctx.base_sx0 + yf * ctx.sdc;
      let row_sy0 = ctx.base_sy0 + yf * ctx.sdd;
      let Some((row_lo, row_hi, flat_lo, flat_hi)) = ctx.row_splits(w, row_sx0, row_sy0) else {
        continue;
      };
      let (core_lo, core_hi) = if ctx.tail_smooth_step > ctx.smooth_step && row_lo < row_hi {
        ctx.core_bounds(row_sx0, row_sy0, row_lo, row_hi)
      } else {
        (row_lo, row_lo)
      };
      let x1 = x0 + len;
      min_x = min_x.min(x0);
      max_x = max_x.max(x1);
      min_y = min_y.min(y);
      max_y = max_y.max(y);
      if track_rows {
        on_row(y, x0, x1);
      }
      let row_dp = px_ptr.add(y * w + x0);
      let mut i = 0usize;
      while i < len {
        let cov = *cov_row.get_unchecked(i);
        if cov == 255 {
          let run = count_eq_u8_wasm(&cov_row[i..], 255);
          if opaque_lut { CellRaster::radial_span_full_with_splits_slab_wasm::<true>(
            row_dp.add(i),
            run,
            lut_ptr,
            ctx,
            row_sx0,
            row_sy0,
            x0 + i,
            row_lo,
            row_hi,
            flat_lo,
            flat_hi,
            core_lo,
            core_hi,
          ) } else { CellRaster::radial_span_full_with_splits_slab_wasm::<false>(
            row_dp.add(i),
            run,
            lut_ptr,
            ctx,
            row_sx0,
            row_sy0,
            x0 + i,
            row_lo,
            row_hi,
            flat_lo,
            flat_hi,
            core_lo,
            core_hi,
          ) };
          i += run;
        } else if cov == 0 {
          i += count_eq_u8_wasm(&cov_row[i..], 0);
        } else {
          let src = CellRaster::sample_radial_px(x0 + i, row_lo, row_hi, row_sx0, row_sy0, ctx, lut_ptr);
          CellRaster::blend_linear_partial_px_slab_wasm(row_dp.add(i), src, cov);
          i += 1;
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn fill_cov_rows_focal<const OPAQUE_LUT: bool, const TRACK_ROWS: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  rows: &[(u32, u32, u32)],
  data: &[u8],
  lut: &[u32; 1024],
  ctx: &FocalHoisted,
  mut on_row: impl FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  fill_cov_rows_focal_wasm_rt(pixels, w, h, rows, data, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
fn fill_cov_rows_focal_wasm_rt(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  rows: &[(u32, u32, u32)],
  data: &[u8],
  lut: &[u32; 1024],
  ctx: &FocalHoisted,
  opaque_lut: bool,
  track_rows: bool,
  on_row: &mut dyn FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  let h_lim = if w == 0 { 0 } else { h.min(pixels.len() / w) };
  if h_lim == 0 || (ctx.is_constant && ctx.outer_zero) {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let mut off = 0usize;
  let px_ptr = pixels.as_mut_ptr();
  let lut_ptr = lut.as_ptr();
  // SAFETY: bounds checked `y < h_lim`, `x0 + len <= w`, `off + len <= data.len()`.
  unsafe {
    for &(y_u32, x0_u32, len_u32) in rows {
      let (y, x0, len) = (y_u32 as usize, x0_u32 as usize, len_u32 as usize);
      if off.saturating_add(len) > data.len() {
        break;
      }
      let cov_row = &data[off..off + len];
      off += len;
      if y >= h_lim || len == 0 || x0.saturating_add(len) > w {
        continue;
      }
      let yf = (y as i32) as f32 + 0.5;
      let Some((row_lo, row_hi, flat_lo, flat_hi)) = ctx.row_splits(w, yf) else {
        continue;
      };
      let row_b0 = ctx.base_b0 + yf * ctx.b_dc;
      let row_gx0 = ctx.base_gx0 + yf * ctx.bar_sc;
      let row_gy0 = ctx.base_gy0 + yf * ctx.bar_sd;
      let x1 = x0 + len;
      min_x = min_x.min(x0);
      max_x = max_x.max(x1);
      min_y = min_y.min(y);
      max_y = max_y.max(y);
      if track_rows {
        on_row(y, x0, x1);
      }
      let row_dp = px_ptr.add(y * w + x0);
      let mut i = 0usize;
      while i < len {
        let cov = *cov_row.get_unchecked(i);
        if cov == 255 {
          let run = count_eq_u8_wasm(&cov_row[i..], 255);
          if opaque_lut { CellRaster::focal_span_full_with_splits_slab_wasm::<true>(
            row_dp.add(i),
            run,
            lut_ptr,
            ctx,
            row_b0,
            row_gx0,
            row_gy0,
            x0 + i,
            row_lo,
            row_hi,
            flat_lo,
            flat_hi,
          ) } else { CellRaster::focal_span_full_with_splits_slab_wasm::<false>(
            row_dp.add(i),
            run,
            lut_ptr,
            ctx,
            row_b0,
            row_gx0,
            row_gy0,
            x0 + i,
            row_lo,
            row_hi,
            flat_lo,
            flat_hi,
          ) };
          i += run;
        } else if cov == 0 {
          i += count_eq_u8_wasm(&cov_row[i..], 0);
        } else {
          let src = CellRaster::sample_focal_px(x0 + i, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut_ptr);
          CellRaster::blend_linear_partial_px_slab_wasm(row_dp.add(i), src, cov);
          i += 1;
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

#[cfg(test)]
#[path = "tests/cells.rs"]
mod tests;

#[cfg(all(test, target_arch = "x86_64", feature = "std"))]
mod sort_avx512_tests {
  use super::{SlabCell, sort_slab_cells_by_x, sort_slab_cells_by_x_avx512};

  #[test]
  fn sort_slab_cells_avx512_matches_scalar() {
    if !(std::arch::is_x86_feature_detected!("avx2")
      && std::arch::is_x86_feature_detected!("avx512f")
      && std::arch::is_x86_feature_detected!("avx512bw")
      && std::arch::is_x86_feature_detected!("avx512dq")
      && std::arch::is_x86_feature_detected!("avx512vl")
      && std::arch::is_x86_feature_detected!("bmi1")
      && std::arch::is_x86_feature_detected!("bmi2"))
    {
      return;
    }
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || {
      rng ^= rng >> 12;
      rng ^= rng << 25;
      rng ^= rng >> 27;
      rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    for len in 0..=20 {
      for _ in 0..64 {
        let mut a = Vec::with_capacity(len);
        for _ in 0..len {
          let x = (next_u64() as i16).clamp(-2048, 2048);
          let c = (next_u64() as i16).clamp(-256, 256);
          let ar = (next_u64() as i32).clamp(-65536, 65536);
          a.push(SlabCell::new(x, c, ar));
        }
        let mut b = a.clone();
        sort_slab_cells_by_x(&mut a);
        // SAFETY: AVX-512 + BMI1/2 feature support checked above.
        #[allow(unsafe_code)]
        unsafe {
          sort_slab_cells_by_x_avx512(&mut b);
        }
        let ax: Vec<i64> = a.iter().map(|c| c.0 as i64).collect();
        let bx: Vec<i64> = b.iter().map(|c| c.0 as i64).collect();
        assert_eq!(ax, bx, "mismatch for len={len}");
      }
      // Edge cases: i64::MAX / i64::MIN / reversed / all equal
      for edge in [
        (0..len).map(|i| SlabCell((len - i) as u64)).collect::<Vec<_>>(),
        vec![SlabCell(i64::MAX as u64); len],
        vec![SlabCell(i64::MIN as u64); len],
        (0..len).map(|i| SlabCell(if i & 1 == 0 { i64::MAX as u64 } else { i64::MIN as u64 })).collect::<Vec<_>>(),
      ] {
        let mut a = edge.clone();
        let mut b = edge;
        sort_slab_cells_by_x(&mut a);
        // SAFETY: AVX-512 + BMI1/2 feature support checked above.
        #[allow(unsafe_code)]
        unsafe {
          sort_slab_cells_by_x_avx512(&mut b);
        }
        assert_eq!(a.iter().map(|c| c.0).collect::<Vec<_>>(), b.iter().map(|c| c.0).collect::<Vec<_>>());
      }
    }
  }
}

/// Miri differential self-checks for the arm32 asm models (exact-size buffers).
#[cfg(all(test, miri, target_arch = "arm"))]
#[allow(unsafe_code, dead_code)]
mod neon32_model_selfcheck {
  use super::*;
  fn rnd(s: &mut u64) -> u32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 16) as u32
  }
  fn premult(s: &mut u64) -> u32 {
    let w = rnd(s);
    match w & 7 {
      0 => 0,
      1 => 0xff00_0000 | (w & 0x00ff_ffff),
      _ => {
        let a = (w >> 24) & 0xff;
        let r = ((w >> 16) & 0xff).min(a);
        let g = ((w >> 8) & 0xff).min(a);
        let b = (w & 0xff).min(a);
        (a << 24) | (b << 16) | (g << 8) | r
      }
    }
  }
  /// Independent per-channel reference: `round(c * f / 255)`.
  fn mul255(c: u32, f: u32) -> u32 {
    (c * f + 127) / 255
  }
  fn scale_px(p: u32, f: u32) -> u32 {
    let mut o = 0;
    for k in 0..4 {
      o |= mul255((p >> (8 * k)) & 255, f) << (8 * k);
    }
    o
  }
  fn srcover_px(d: u32, s: u32, inv: u32) -> u32 {
    let mut o = 0;
    for k in 0..4 {
      let v = ((s >> (8 * k)) & 255) + ((((d >> (8 * k)) & 255) * (inv & 255)) >> 8);
      o |= v.min(255) << (8 * k);
    }
    o
  }

  #[test]
  fn cells_arm32_asm_models_match_reference() {
    let mut seed = 0xfeed_f00d_0042_0001u64;
    unsafe {
      for len in 0usize..=41 {
        let px = rnd(&mut seed);
        let mut d = vec![0u32; len];
        CellRaster::fill_opaque_16_arm32_neon(d.as_mut_ptr(), len, px);
        assert!(d.iter().all(|&x| x == px), "fill len={len}");
        let s = premult(&mut seed);
        let init: Vec<u32> = (0..len).map(|_| premult(&mut seed)).collect();
        let mut b = init.clone();
        CellRaster::blend_uniform_8_arm32_neon(b.as_mut_ptr(), len, s);
        let sa = s >> 24;
        for k in 0..len {
          let want = if s == 0 { init[k] } else { crate::simd::blend_over_premult_swar(init[k], s & 0x00ff_00ff, s & 0xff00_ff00, 256 - sa) };
          if s != 0 && sa != 0 {
            assert_eq!(b[k], srcover_px(init[k], s, 256 - sa), "len={len} k={k}");
          }
          assert_eq!(b[k], want, "blend len={len} k={k}");
        }
      }
    }
  }
}
