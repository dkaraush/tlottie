//! Gradient lookup tables, coordinate maps, and compositing kernels.

use super::*;
use alloc::vec::Vec;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use crate::simd::{
  fill_cov_rows_focal, fill_cov_rows_linear, fill_cov_rows_radial_hoisted, fill_spans_focal, fill_spans_linear, fill_spans_radial,
  focal_row_spans_hoisted, linear_row_spans_hoisted, radial_row_spans_hoisted, FocalHoisted, LinearHoisted, RadialHoisted,
};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::cells::{
  fill_cov_rows_focal, fill_cov_rows_linear, fill_cov_rows_radial_hoisted, fill_spans_focal, fill_spans_linear, fill_spans_radial,
  focal_row_spans_hoisted, linear_row_spans_hoisted, radial_row_spans_hoisted, FocalHoisted, LinearHoisted, RadialHoisted,
};

#[inline(always)]
fn lut_first_gt(x: f32, inv_lut_max: f32) -> usize {
  if x < 0.0 {
    return 0;
  }
  if x >= 1.0 {
    return GRADIENT_LUT_SIZE;
  }
  let mut i = ((x * (GRADIENT_LUT_SIZE - 1) as f32) as usize + 1).min(GRADIENT_LUT_SIZE);
  while i > 0 && ((i - 1) as f32) * inv_lut_max > x {
    i -= 1;
  }
  while i < GRADIENT_LUT_SIZE && (i as f32) * inv_lut_max <= x {
    i += 1;
  }
  i
}

#[inline(always)]
fn lut_first_ge(x: f32, inv_lut_max: f32) -> usize {
  if x <= 0.0 {
    return 0;
  }
  if x > 1.0 {
    return GRADIENT_LUT_SIZE;
  }
  let mut i = ((x * (GRADIENT_LUT_SIZE - 1) as f32) as usize).min(GRADIENT_LUT_SIZE);
  while i > 0 && ((i - 1) as f32) * inv_lut_max >= x {
    i -= 1;
  }
  while i < GRADIENT_LUT_SIZE && (i as f32) * inv_lut_max < x {
    i += 1;
  }
  i
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fill_lut_linear_const_alpha_scalar(dst: &mut [u32], r0: f32, dr: f32, g0: f32, dg: f32, b0: f32, db: f32, max_ch: f32, pa_shifted: u32) {
  for (k, slot) in dst.iter_mut().enumerate() {
    let kf = (k as i32) as f32;
    let pr = (r0 + kf * dr).clamp(0.5, max_ch) as u32;
    let pg = (g0 + kf * dg).clamp(0.5, max_ch) as u32;
    let pb = (b0 + kf * db).clamp(0.5, max_ch) as u32;
    *slot = pa_shifted | (pb << 16) | (pg << 8) | pr;
  }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fill_lut_linear_vary_alpha_scalar(dst: &mut [u32], r0: f32, dr: f32, g0: f32, dg: f32, b0: f32, db: f32, a0: f32, da: f32) {
  for (k, slot) in dst.iter_mut().enumerate() {
    let kf = (k as i32) as f32;
    let va = (a0 + kf * da).clamp(0.0, 255.0);
    let pa = (va + 0.5) as u32;
    let pr = ((r0 + kf * dr).clamp(0.0, 1.0) * va + 0.5) as u32;
    let pg = ((g0 + kf * dg).clamp(0.0, 1.0) * va + 0.5) as u32;
    let pb = ((b0 + kf * db).clamp(0.0, 1.0) * va + 0.5) as u32;
    *slot = crate::pixel::pack_premultiplied_rgba(pr, pg, pb, pa);
  }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_code, clippy::too_many_arguments)]
/// # Safety
///
/// NEON must be available (architecturally mandatory on aarch64). Stores are bounded by `k + 4 <=
/// dst.len()`; no memory precondition.
unsafe fn fill_lut_linear_const_alpha_neon(dst: &mut [u32], r0: f32, dr: f32, g0: f32, dg: f32, b0: f32, db: f32, max_ch: f32, pa_shifted: u32) {
  use core::arch::aarch64::{vaddq_f32, vcvtq_u32_f32, vdupq_n_f32, vdupq_n_u32, vfmaq_f32, vld1q_f32, vmaxq_f32, vminq_f32, vorrq_u32, vshlq_n_u32, vst1q_u32};
  let len = dst.len();
  let ptr = dst.as_mut_ptr();
  let vr0 = vdupq_n_f32(r0);
  let vdr = vdupq_n_f32(dr);
  let vg0 = vdupq_n_f32(g0);
  let vdg = vdupq_n_f32(dg);
  let vb0 = vdupq_n_f32(b0);
  let vdb = vdupq_n_f32(db);
  let vmin = vdupq_n_f32(0.5);
  let vmax = vdupq_n_f32(max_ch);
  let vpa = vdupq_n_u32(pa_shifted);
  let v4 = vdupq_n_f32(4.0);
  let k_init: [f32; 4] = [0.0, 1.0, 2.0, 3.0];
  // SAFETY: `k_init` has 4 `f32` elements; `k + 4 <= len` keeps every 4-lane store within `dst`.
  unsafe {
    let mut vk = vld1q_f32(k_init.as_ptr());
    let mut k = 0usize;
    while k + 4 <= len {
      let vr = vminq_f32(vmaxq_f32(vfmaq_f32(vr0, vk, vdr), vmin), vmax);
      let vg = vminq_f32(vmaxq_f32(vfmaq_f32(vg0, vk, vdg), vmin), vmax);
      let vb = vminq_f32(vmaxq_f32(vfmaq_f32(vb0, vk, vdb), vmin), vmax);
      let ir = vcvtq_u32_f32(vr);
      let ig = vshlq_n_u32::<8>(vcvtq_u32_f32(vg));
      let ib = vshlq_n_u32::<16>(vcvtq_u32_f32(vb));
      let px = vorrq_u32(vorrq_u32(ir, ig), vorrq_u32(ib, vpa));
      vst1q_u32(ptr.add(k), px);
      vk = vaddq_f32(vk, v4);
      k += 4;
    }
    if k < len {
      let kf = (k as i32) as f32;
      fill_lut_linear_const_alpha_scalar(&mut dst[k..], r0 + kf * dr, dr, g0 + kf * dg, dg, b0 + kf * db, db, max_ch, pa_shifted);
    }
  }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_code, clippy::too_many_arguments)]
/// # Safety
///
/// NEON must be available (architecturally mandatory on aarch64). Stores are bounded by `k + 4 <=
/// dst.len()`; no memory precondition.
unsafe fn fill_lut_linear_vary_alpha_neon(dst: &mut [u32], r0: f32, dr: f32, g0: f32, dg: f32, b0: f32, db: f32, a0: f32, da: f32) {
  use core::arch::aarch64::{vaddq_f32, vcvtq_u32_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmaxq_f32, vminq_f32, vorrq_u32, vshlq_n_u32, vst1q_u32};
  let len = dst.len();
  let ptr = dst.as_mut_ptr();
  let vr0 = vdupq_n_f32(r0);
  let vdr = vdupq_n_f32(dr);
  let vg0 = vdupq_n_f32(g0);
  let vdg = vdupq_n_f32(dg);
  let vb0 = vdupq_n_f32(b0);
  let vdb = vdupq_n_f32(db);
  let va0 = vdupq_n_f32(a0);
  let vda = vdupq_n_f32(da);
  let v0 = vdupq_n_f32(0.0);
  let v1 = vdupq_n_f32(1.0);
  let v255 = vdupq_n_f32(255.0);
  let vhalf = vdupq_n_f32(0.5);
  let v4 = vdupq_n_f32(4.0);
  let k_init: [f32; 4] = [0.0, 1.0, 2.0, 3.0];
  // SAFETY: `k_init` has 4 `f32` elements; `k + 4 <= len` keeps every 4-lane store within `dst`.
  unsafe {
    let mut vk = vld1q_f32(k_init.as_ptr());
    let mut k = 0usize;
    while k + 4 <= len {
      let va = vminq_f32(vmaxq_f32(vfmaq_f32(va0, vk, vda), v0), v255);
      let vr = vminq_f32(vmaxq_f32(vfmaq_f32(vr0, vk, vdr), v0), v1);
      let vg = vminq_f32(vmaxq_f32(vfmaq_f32(vg0, vk, vdg), v0), v1);
      let vb = vminq_f32(vmaxq_f32(vfmaq_f32(vb0, vk, vdb), v0), v1);
      let ia = vshlq_n_u32::<24>(vcvtq_u32_f32(vaddq_f32(va, vhalf)));
      let ir = vcvtq_u32_f32(vfmaq_f32(vhalf, vr, va));
      let ig = vshlq_n_u32::<8>(vcvtq_u32_f32(vfmaq_f32(vhalf, vg, va)));
      let ib = vshlq_n_u32::<16>(vcvtq_u32_f32(vfmaq_f32(vhalf, vb, va)));
      let px = vorrq_u32(vorrq_u32(ir, ig), vorrq_u32(ib, ia));
      vst1q_u32(ptr.add(k), px);
      vk = vaddq_f32(vk, v4);
      k += 4;
    }
    if k < len {
      let kf = (k as i32) as f32;
      fill_lut_linear_vary_alpha_scalar(&mut dst[k..], r0 + kf * dr, dr, g0 + kf * dg, dg, b0 + kf * db, db, a0 + kf * da, da);
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "avx512f", enable = "avx512bw", enable = "avx512dq", enable = "avx512vl")]
#[allow(unsafe_code, clippy::too_many_arguments)]
/// # Safety
///
/// The running CPU must support AVX2 + AVX-512F/BW/DQ/VL (callers check `crate::simd::use_avx512()`).
/// Stores are bounded by `k + 16 <= dst.len()`; no memory precondition.
unsafe fn fill_lut_linear_const_alpha_avx512(dst: &mut [u32], r0: f32, dr: f32, g0: f32, dg: f32, b0: f32, db: f32, max_ch: f32, pa_shifted: u32) {
  use core::arch::x86_64::*;
  let len = dst.len();
  let ptr = dst.as_mut_ptr();
  let vr0 = _mm512_set1_ps(r0);
  let vdr = _mm512_set1_ps(dr);
  let vg0 = _mm512_set1_ps(g0);
  let vdg = _mm512_set1_ps(dg);
  let vb0 = _mm512_set1_ps(b0);
  let vdb = _mm512_set1_ps(db);
  let vmin = _mm512_set1_ps(0.5);
  let vmax = _mm512_set1_ps(max_ch);
  let vpa = _mm512_set1_epi32(pa_shifted as i32);
  let v16 = _mm512_set1_ps(16.0);
  let mut vk = _mm512_set_ps(15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0);
  let mut k = 0usize;
  // SAFETY: `k + 16 <= len` keeps every 16-lane unaligned store strictly inside `dst`.
  unsafe {
    while k + 16 <= len {
      let vr = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(vk, vdr, vr0), vmin), vmax);
      let vg = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(vk, vdg, vg0), vmin), vmax);
      let vb = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(vk, vdb, vb0), vmin), vmax);
      let ir = _mm512_cvttps_epi32(vr);
      let ig = _mm512_slli_epi32::<8>(_mm512_cvttps_epi32(vg));
      let ib = _mm512_slli_epi32::<16>(_mm512_cvttps_epi32(vb));
      let px = _mm512_or_si512(_mm512_or_si512(ir, ig), _mm512_or_si512(ib, vpa));
      _mm512_storeu_si512(ptr.add(k).cast(), px);
      vk = _mm512_add_ps(vk, v16);
      k += 16;
    }
    if k < len {
      let kf = (k as i32) as f32;
      fill_lut_linear_const_alpha_scalar(&mut dst[k..], r0 + kf * dr, dr, g0 + kf * dg, dg, b0 + kf * db, db, max_ch, pa_shifted);
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2", enable = "avx512f", enable = "avx512bw", enable = "avx512dq", enable = "avx512vl")]
#[allow(unsafe_code, clippy::too_many_arguments)]
/// # Safety
///
/// The running CPU must support AVX2 + AVX-512F/BW/DQ/VL (callers check `crate::simd::use_avx512()`).
/// Stores are bounded by `k + 16 <= dst.len()`; no memory precondition.
unsafe fn fill_lut_linear_vary_alpha_avx512(dst: &mut [u32], r0: f32, dr: f32, g0: f32, dg: f32, b0: f32, db: f32, a0: f32, da: f32) {
  use core::arch::x86_64::*;
  let len = dst.len();
  let ptr = dst.as_mut_ptr();
  let vr0 = _mm512_set1_ps(r0);
  let vdr = _mm512_set1_ps(dr);
  let vg0 = _mm512_set1_ps(g0);
  let vdg = _mm512_set1_ps(dg);
  let vb0 = _mm512_set1_ps(b0);
  let vdb = _mm512_set1_ps(db);
  let va0 = _mm512_set1_ps(a0);
  let vda = _mm512_set1_ps(da);
  let v0 = _mm512_setzero_ps();
  let v1 = _mm512_set1_ps(1.0);
  let v255 = _mm512_set1_ps(255.0);
  let vhalf = _mm512_set1_ps(0.5);
  let v16 = _mm512_set1_ps(16.0);
  let mut vk = _mm512_set_ps(15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0);
  let mut k = 0usize;
  // SAFETY: `k + 16 <= len` keeps every 16-lane unaligned store strictly inside `dst`.
  unsafe {
    while k + 16 <= len {
      let va = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(vk, vda, va0), v0), v255);
      let vr = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(vk, vdr, vr0), v0), v1);
      let vg = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(vk, vdg, vg0), v0), v1);
      let vb = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(vk, vdb, vb0), v0), v1);
      let ia = _mm512_slli_epi32::<24>(_mm512_cvttps_epi32(_mm512_add_ps(va, vhalf)));
      let ir = _mm512_cvttps_epi32(_mm512_fmadd_ps(vr, va, vhalf));
      let ig = _mm512_slli_epi32::<8>(_mm512_cvttps_epi32(_mm512_fmadd_ps(vg, va, vhalf)));
      let ib = _mm512_slli_epi32::<16>(_mm512_cvttps_epi32(_mm512_fmadd_ps(vb, va, vhalf)));
      let px = _mm512_or_si512(_mm512_or_si512(ir, ig), _mm512_or_si512(ib, ia));
      _mm512_storeu_si512(ptr.add(k).cast(), px);
      vk = _mm512_add_ps(vk, v16);
      k += 16;
    }
    if k < len {
      let kf = (k as i32) as f32;
      fill_lut_linear_vary_alpha_scalar(&mut dst[k..], r0 + kf * dr, dr, g0 + kf * dg, dg, b0 + kf * db, db, a0 + kf * da, da);
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code, clippy::too_many_arguments)]
/// # Safety
///
/// The running CPU must support AVX2 (callers check `crate::simd::use_avx2()`). Stores are bounded by `k +
/// 8 <= dst.len()`; no memory precondition.
unsafe fn fill_lut_linear_const_alpha_avx2(dst: &mut [u32], r0: f32, dr: f32, g0: f32, dg: f32, b0: f32, db: f32, max_ch: f32, pa_shifted: u32) {
  use core::arch::x86_64::*;
  let len = dst.len();
  let ptr = dst.as_mut_ptr();
  let vr0 = _mm256_set1_ps(r0);
  let vdr = _mm256_set1_ps(dr);
  let vg0 = _mm256_set1_ps(g0);
  let vdg = _mm256_set1_ps(dg);
  let vb0 = _mm256_set1_ps(b0);
  let vdb = _mm256_set1_ps(db);
  let vmin = _mm256_set1_ps(0.5);
  let vmax = _mm256_set1_ps(max_ch);
  let vpa = _mm256_set1_epi32(pa_shifted as i32);
  let v8 = _mm256_set1_ps(8.0);
  let mut vk = _mm256_set_ps(7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0);
  let mut k = 0usize;
  // SAFETY: `k + 8 <= len` keeps every 8-lane unaligned store strictly inside `dst`.
  unsafe {
    while k + 8 <= len {
      let vr = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(vr0, _mm256_mul_ps(vk, vdr)), vmin), vmax);
      let vg = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(vg0, _mm256_mul_ps(vk, vdg)), vmin), vmax);
      let vb = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(vb0, _mm256_mul_ps(vk, vdb)), vmin), vmax);
      let ir = _mm256_cvttps_epi32(vr);
      let ig = _mm256_slli_epi32::<8>(_mm256_cvttps_epi32(vg));
      let ib = _mm256_slli_epi32::<16>(_mm256_cvttps_epi32(vb));
      let px = _mm256_or_si256(_mm256_or_si256(ir, ig), _mm256_or_si256(ib, vpa));
      _mm256_storeu_si256(ptr.add(k).cast(), px);
      vk = _mm256_add_ps(vk, v8);
      k += 8;
    }
    if k < len {
      let kf = (k as i32) as f32;
      fill_lut_linear_const_alpha_scalar(&mut dst[k..], r0 + kf * dr, dr, g0 + kf * dg, dg, b0 + kf * db, db, max_ch, pa_shifted);
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code, clippy::too_many_arguments)]
/// # Safety
///
/// The running CPU must support AVX2 (callers check `crate::simd::use_avx2()`). Stores are bounded by `k +
/// 8 <= dst.len()`; no memory precondition.
unsafe fn fill_lut_linear_vary_alpha_avx2(dst: &mut [u32], r0: f32, dr: f32, g0: f32, dg: f32, b0: f32, db: f32, a0: f32, da: f32) {
  use core::arch::x86_64::*;
  let len = dst.len();
  let ptr = dst.as_mut_ptr();
  let vr0 = _mm256_set1_ps(r0);
  let vdr = _mm256_set1_ps(dr);
  let vg0 = _mm256_set1_ps(g0);
  let vdg = _mm256_set1_ps(dg);
  let vb0 = _mm256_set1_ps(b0);
  let vdb = _mm256_set1_ps(db);
  let va0 = _mm256_set1_ps(a0);
  let vda = _mm256_set1_ps(da);
  let v0 = _mm256_setzero_ps();
  let v1 = _mm256_set1_ps(1.0);
  let v255 = _mm256_set1_ps(255.0);
  let vhalf = _mm256_set1_ps(0.5);
  let v8 = _mm256_set1_ps(8.0);
  let mut vk = _mm256_set_ps(7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0);
  let mut k = 0usize;
  // SAFETY: `k + 8 <= len` keeps every 8-lane unaligned store strictly inside `dst`.
  unsafe {
    while k + 8 <= len {
      let va = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(va0, _mm256_mul_ps(vk, vda)), v0), v255);
      let vr = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(vr0, _mm256_mul_ps(vk, vdr)), v0), v1);
      let vg = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(vg0, _mm256_mul_ps(vk, vdg)), v0), v1);
      let vb = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(vb0, _mm256_mul_ps(vk, vdb)), v0), v1);
      let ia = _mm256_slli_epi32::<24>(_mm256_cvttps_epi32(_mm256_add_ps(va, vhalf)));
      let ir = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(vr, va), vhalf));
      let ig = _mm256_slli_epi32::<8>(_mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(vg, va), vhalf)));
      let ib = _mm256_slli_epi32::<16>(_mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(vb, va), vhalf)));
      let px = _mm256_or_si256(_mm256_or_si256(ir, ig), _mm256_or_si256(ib, ia));
      _mm256_storeu_si256(ptr.add(k).cast(), px);
      vk = _mm256_add_ps(vk, v8);
      k += 8;
    }
    if k < len {
      let kf = (k as i32) as f32;
      fill_lut_linear_vary_alpha_scalar(&mut dst[k..], r0 + kf * dr, dr, g0 + kf * dg, dg, b0 + kf * db, db, a0 + kf * da, da);
    }
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code, clippy::too_many_arguments)]
fn fill_lut_linear_const_alpha_wasm(dst: &mut [u32], r0: f32, dr: f32, g0: f32, dg: f32, b0: f32, db: f32, max_ch: f32, pa_shifted: u32) {
  use core::arch::wasm32::{
    f32x4, f32x4_add, f32x4_mul, f32x4_pmax, f32x4_pmin, f32x4_splat, u32x4_shl, u32x4_splat, u32x4_trunc_sat_f32x4, v128, v128_or, v128_store,
  };
  let len = dst.len();
  let ptr = dst.as_mut_ptr();
  let vr0 = f32x4_splat(r0);
  let vdr = f32x4_splat(dr);
  let vg0 = f32x4_splat(g0);
  let vdg = f32x4_splat(dg);
  let vb0 = f32x4_splat(b0);
  let vdb = f32x4_splat(db);
  let vmin = f32x4_splat(0.5);
  let vmax = f32x4_splat(max_ch);
  let vpa = u32x4_splat(pa_shifted);
  let v4 = f32x4_splat(4.0);
  let mut vk = f32x4(0.0, 1.0, 2.0, 3.0);
  let mut k = 0usize;
  // SAFETY: `k + 4 <= len` keeps every 16-byte `v128_store` strictly within `dst`.
  unsafe {
    while k + 4 <= len {
      let vr = f32x4_pmin(f32x4_pmax(f32x4_add(vr0, f32x4_mul(vk, vdr)), vmin), vmax);
      let vg = f32x4_pmin(f32x4_pmax(f32x4_add(vg0, f32x4_mul(vk, vdg)), vmin), vmax);
      let vb = f32x4_pmin(f32x4_pmax(f32x4_add(vb0, f32x4_mul(vk, vdb)), vmin), vmax);
      let ir = u32x4_trunc_sat_f32x4(vr);
      let ig = u32x4_shl(u32x4_trunc_sat_f32x4(vg), 8);
      let ib = u32x4_shl(u32x4_trunc_sat_f32x4(vb), 16);
      let px = v128_or(v128_or(ir, ig), v128_or(ib, vpa));
      v128_store(ptr.add(k).cast::<v128>(), px);
      vk = f32x4_add(vk, v4);
      k += 4;
    }
  }
  if k < len {
    let kf = (k as i32) as f32;
    fill_lut_linear_const_alpha_scalar(&mut dst[k..], r0 + kf * dr, dr, g0 + kf * dg, dg, b0 + kf * db, db, max_ch, pa_shifted);
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code, clippy::too_many_arguments)]
fn fill_lut_linear_vary_alpha_wasm(dst: &mut [u32], r0: f32, dr: f32, g0: f32, dg: f32, b0: f32, db: f32, a0: f32, da: f32) {
  use core::arch::wasm32::{
    f32x4, f32x4_add, f32x4_mul, f32x4_pmax, f32x4_pmin, f32x4_splat, u32x4_shl, u32x4_trunc_sat_f32x4, v128, v128_or, v128_store,
  };
  let len = dst.len();
  let ptr = dst.as_mut_ptr();
  let vr0 = f32x4_splat(r0);
  let vdr = f32x4_splat(dr);
  let vg0 = f32x4_splat(g0);
  let vdg = f32x4_splat(dg);
  let vb0 = f32x4_splat(b0);
  let vdb = f32x4_splat(db);
  let va0 = f32x4_splat(a0);
  let vda = f32x4_splat(da);
  let v0 = f32x4_splat(0.0);
  let v1 = f32x4_splat(1.0);
  let v255 = f32x4_splat(255.0);
  let vhalf = f32x4_splat(0.5);
  let v4 = f32x4_splat(4.0);
  let mut vk = f32x4(0.0, 1.0, 2.0, 3.0);
  let mut k = 0usize;
  // SAFETY: `k + 4 <= len` keeps every 16-byte `v128_store` strictly within `dst`.
  unsafe {
    while k + 4 <= len {
      let va = f32x4_pmin(f32x4_pmax(f32x4_add(va0, f32x4_mul(vk, vda)), v0), v255);
      let vr = f32x4_pmin(f32x4_pmax(f32x4_add(vr0, f32x4_mul(vk, vdr)), v0), v1);
      let vg = f32x4_pmin(f32x4_pmax(f32x4_add(vg0, f32x4_mul(vk, vdg)), v0), v1);
      let vb = f32x4_pmin(f32x4_pmax(f32x4_add(vb0, f32x4_mul(vk, vdb)), v0), v1);
      let ia = u32x4_shl(u32x4_trunc_sat_f32x4(f32x4_add(va, vhalf)), 24);
      let ir = u32x4_trunc_sat_f32x4(f32x4_add(f32x4_mul(vr, va), vhalf));
      let ig = u32x4_shl(u32x4_trunc_sat_f32x4(f32x4_add(f32x4_mul(vg, va), vhalf)), 8);
      let ib = u32x4_shl(u32x4_trunc_sat_f32x4(f32x4_add(f32x4_mul(vb, va), vhalf)), 16);
      let px = v128_or(v128_or(ir, ig), v128_or(ib, ia));
      v128_store(ptr.add(k).cast::<v128>(), px);
      vk = f32x4_add(vk, v4);
      k += 4;
    }
  }
  if k < len {
    let kf = (k as i32) as f32;
    fill_lut_linear_vary_alpha_scalar(&mut dst[k..], r0 + kf * dr, dr, g0 + kf * dg, dg, b0 + kf * db, db, a0 + kf * da, da);
  }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fill_lut_linear_const_alpha(dst: &mut [u32], r0: f32, dr: f32, g0: f32, dg: f32, b0: f32, db: f32, max_ch: f32, pa_shifted: u32) {
  #[cfg(target_arch = "aarch64")]
  {
    if dst.len() >= 4 {
      // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        fill_lut_linear_const_alpha_neon(dst, r0, dr, g0, dg, b0, db, max_ch, pa_shifted);
      }
      return;
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    if dst.len() >= 4 {
      fill_lut_linear_const_alpha_wasm(dst, r0, dr, g0, dg, b0, db, max_ch, pa_shifted);
      return;
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if dst.len() >= 16 && crate::simd::use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      unsafe {
        fill_lut_linear_const_alpha_avx512(dst, r0, dr, g0, dg, b0, db, max_ch, pa_shifted);
      }
      return;
    }
    if dst.len() >= 8 && crate::simd::use_avx2() {
      // SAFETY: `use_avx2()` verified runtime AVX2 support.
      #[allow(unsafe_code)]
      unsafe {
        fill_lut_linear_const_alpha_avx2(dst, r0, dr, g0, dg, b0, db, max_ch, pa_shifted);
      }
      return;
    }
  }
  fill_lut_linear_const_alpha_scalar(dst, r0, dr, g0, dg, b0, db, max_ch, pa_shifted);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fill_lut_linear_vary_alpha(dst: &mut [u32], r0: f32, dr: f32, g0: f32, dg: f32, b0: f32, db: f32, a0: f32, da: f32) {
  #[cfg(target_arch = "aarch64")]
  {
    if dst.len() >= 4 {
      // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        fill_lut_linear_vary_alpha_neon(dst, r0, dr, g0, dg, b0, db, a0, da);
      }
      return;
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    if dst.len() >= 4 {
      fill_lut_linear_vary_alpha_wasm(dst, r0, dr, g0, dg, b0, db, a0, da);
      return;
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if dst.len() >= 16 && crate::simd::use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      unsafe {
        fill_lut_linear_vary_alpha_avx512(dst, r0, dr, g0, dg, b0, db, a0, da);
      }
      return;
    }
    if dst.len() >= 8 && crate::simd::use_avx2() {
      // SAFETY: `use_avx2()` verified runtime AVX2 support.
      #[allow(unsafe_code)]
      unsafe {
        fill_lut_linear_vary_alpha_avx2(dst, r0, dr, g0, dg, b0, db, a0, da);
      }
      return;
    }
  }
  fill_lut_linear_vary_alpha_scalar(dst, r0, dr, g0, dg, b0, db, a0, da);
}

struct ColorSeg {
  start: usize,
  end: usize,
  r0: f64,
  dr: f64,
  g0: f64,
  dg: f64,
  b0: f64,
  db: f64,
}

struct ColorSegIter<'a> {
  data: &'a [f32],
  n: usize,
  inv_lut_max: f32,
  prefix_end: usize,
  suffix_start: usize,
  ci: usize,
  k: usize,
  phase: u8,
}

impl<'a> ColorSegIter<'a> {
  #[inline(always)]
  fn new(data: &'a [f32], n: usize, inv_lut_max: f32) -> Self {
    let first_t = data[0];
    let last_t = data[(n - 1) * 4];
    let prefix_end = lut_first_gt(first_t, inv_lut_max);
    let suffix_start = lut_first_ge(last_t, inv_lut_max).max(prefix_end);
    Self {
      data,
      n,
      inv_lut_max,
      prefix_end,
      suffix_start,
      ci: 0,
      k: 1,
      phase: 0,
    }
  }

  #[inline(always)]
  fn next_seg(&mut self) -> Option<ColorSeg> {
    if self.ci >= GRADIENT_LUT_SIZE {
      return None;
    }
    if self.phase == 0 {
      self.phase = 1;
      if self.prefix_end > 0 {
        let end = self.prefix_end;
        self.ci = end;
        return Some(ColorSeg {
          start: 0,
          end,
          r0: self.data[1] as f64,
          dr: 0.0,
          g0: self.data[2] as f64,
          dg: 0.0,
          b0: self.data[3] as f64,
          db: 0.0,
        });
      }
    }
    if self.phase == 1 {
      let inv_lut_f64 = 1.0 / (GRADIENT_LUT_SIZE - 1) as f64;
      while self.ci < self.suffix_start && self.k < self.n {
        let k = self.k;
        self.k += 1;
        let b1 = k * 4;
        let t1 = self.data[b1];
        let seg_end = lut_first_gt(t1, self.inv_lut_max).min(self.suffix_start);
        if seg_end > self.ci {
          let start = self.ci;
          self.ci = seg_end;
          let b0 = (k - 1) * 4;
          let t0 = self.data[b0] as f64;
          let r0 = self.data[b0 + 1] as f64;
          let g0 = self.data[b0 + 2] as f64;
          let bb0 = self.data[b0 + 3] as f64;
          let r1 = self.data[b1 + 1] as f64;
          let g1 = self.data[b1 + 2] as f64;
          let bb1 = self.data[b1 + 3] as f64;
          let dt = t1 as f64 - t0;
          if dt > 0.0 {
            let inv_dt = 1.0 / dt;
            let f_start = ((start as f64 * inv_lut_f64 - t0) * inv_dt).clamp(0.0, 1.0);
            let df_di = inv_lut_f64 * inv_dt;
            return Some(ColorSeg {
              start,
              end: seg_end,
              r0: r0 + (r1 - r0) * f_start,
              dr: (r1 - r0) * df_di,
              g0: g0 + (g1 - g0) * f_start,
              dg: (g1 - g0) * df_di,
              b0: bb0 + (bb1 - bb0) * f_start,
              db: (bb1 - bb0) * df_di,
            });
          } else {
            return Some(ColorSeg {
              start,
              end: seg_end,
              r0: r1,
              dr: 0.0,
              g0: g1,
              dg: 0.0,
              b0: bb1,
              db: 0.0,
            });
          }
        }
      }
      self.phase = 2;
    }
    let start = self.ci;
    self.ci = GRADIENT_LUT_SIZE;
    let last = (self.n - 1) * 4;
    Some(ColorSeg {
      start,
      end: GRADIENT_LUT_SIZE,
      r0: self.data[last + 1] as f64,
      dr: 0.0,
      g0: self.data[last + 2] as f64,
      dg: 0.0,
      b0: self.data[last + 3] as f64,
      db: 0.0,
    })
  }
}

struct OpacSeg {
  start: usize,
  end: usize,
  a0: f64,
  da: f64,
}

struct OpacSegIter<'a> {
  opac: &'a [f32],
  count: usize,
  opacity_255: f64,
  inv_lut_max: f32,
  prefix_end: usize,
  suffix_start: usize,
  oi: usize,
  j: usize,
  phase: u8,
  uniform_a255: Option<f64>,
}

impl<'a> OpacSegIter<'a> {
  #[inline(always)]
  fn new(opac: &'a [f32], count: usize, uniform_stop_alpha: Option<f32>, opacity: f32, inv_lut_max: f32) -> Self {
    if let Some(sa) = uniform_stop_alpha {
      return Self {
        opac,
        count: 0,
        opacity_255: 0.0,
        inv_lut_max,
        prefix_end: 0,
        suffix_start: 0,
        oi: 0,
        j: 0,
        phase: 3,
        uniform_a255: Some((sa * opacity).clamp(0.0, 1.0) as f64 * 255.0),
      };
    }
    let first_t = opac[0];
    let last_t = opac[(count - 1) * 2];
    let prefix_end = lut_first_gt(first_t, inv_lut_max);
    // Opacity stops use `t > last_opac.0` (strict `>`) so duplicate endpoint stops keep the first stop.
    let suffix_start = lut_first_gt(last_t, inv_lut_max).max(prefix_end);
    Self {
      opac,
      count,
      opacity_255: opacity as f64 * 255.0,
      inv_lut_max,
      prefix_end,
      suffix_start,
      oi: 0,
      j: 1,
      phase: 0,
      uniform_a255: None,
    }
  }

  #[inline(always)]
  fn next_seg(&mut self) -> Option<OpacSeg> {
    if self.oi >= GRADIENT_LUT_SIZE {
      return None;
    }
    if let Some(a255) = self.uniform_a255 {
      self.oi = GRADIENT_LUT_SIZE;
      return Some(OpacSeg {
        start: 0,
        end: GRADIENT_LUT_SIZE,
        a0: a255,
        da: 0.0,
      });
    }
    if self.phase == 0 {
      self.phase = 1;
      if self.prefix_end > 0 {
        let end = self.prefix_end;
        self.oi = end;
        return Some(OpacSeg {
          start: 0,
          end,
          a0: (self.opac[1] as f64 * self.opacity_255).clamp(0.0, 255.0),
          da: 0.0,
        });
      }
    }
    if self.phase == 1 {
      let inv_lut_f64 = 1.0 / (GRADIENT_LUT_SIZE - 1) as f64;
      while self.oi < self.suffix_start && self.j < self.count {
        let j = self.j;
        self.j += 1;
        let b1 = j * 2;
        let t1 = self.opac[b1];
        let seg_end = lut_first_gt(t1, self.inv_lut_max).min(self.suffix_start);
        if seg_end > self.oi {
          let start = self.oi;
          self.oi = seg_end;
          let b0 = (j - 1) * 2;
          let t0 = self.opac[b0] as f64;
          let a0 = self.opac[b0 + 1] as f64 * self.opacity_255;
          let a1 = self.opac[b1 + 1] as f64 * self.opacity_255;
          let dt = t1 as f64 - t0;
          if dt > 0.0 {
            let inv_dt = 1.0 / dt;
            let f_start = ((start as f64 * inv_lut_f64 - t0) * inv_dt).clamp(0.0, 1.0);
            let df_di = inv_lut_f64 * inv_dt;
            return Some(OpacSeg {
              start,
              end: seg_end,
              a0: a0 + (a1 - a0) * f_start,
              da: (a1 - a0) * df_di,
            });
          } else {
            return Some(OpacSeg {
              start,
              end: seg_end,
              a0: a1.clamp(0.0, 255.0),
              da: 0.0,
            });
          }
        }
      }
      self.phase = 2;
    }
    let start = self.oi;
    self.oi = GRADIENT_LUT_SIZE;
    let last = (self.count - 1) * 2;
    Some(OpacSeg {
      start,
      end: GRADIENT_LUT_SIZE,
      a0: (self.opac[last + 1] as f64 * self.opacity_255).clamp(0.0, 255.0),
      da: 0.0,
    })
  }
}

/// Builds a premultiplied RGBA8 lookup table from independently interpolated
/// Lottie color and opacity stops.
#[inline(never)]
pub(crate) fn build_gradient_lut(stops: &FloatList, color_count: usize, opacity: f32) -> GradientLut {
  let data = &stops.0;
  let n = color_count.min(data.len() / 4);
  let opac = data.get(n * 4..).unwrap_or(&[]);
  let opacity_stop_count = if opac.len() >= 4 && opac.len() % 2 == 0 { opac.len() / 2 } else { 0 };
  let uniform_stop_alpha = if opacity_stop_count == 0 {
    Some(1.0)
  } else {
    let alpha = opac.get(1).copied().unwrap_or(1.0);
    opac.chunks_exact(2).all(|stop| stop.get(1).copied().unwrap_or(1.0) == alpha).then_some(alpha)
  };
  let uniform_alpha = uniform_stop_alpha.map(|alpha| ((alpha * opacity).clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
  let inv_lut_max = 1.0 / (GRADIENT_LUT_SIZE - 1) as f32;

  // Constant white fast path (`n == 0` with uniform alpha).
  if n == 0 {
    if let Some(sa) = uniform_stop_alpha {
      let a = (sa * opacity).clamp(0.0, 1.0);
      let pa = (a * 255.0 + 0.5) as u32;
      let px = crate::pixel::pack_premultiplied_rgba(pa, pa, pa, pa);
      return GradientLut::with_metadata([px; GRADIENT_LUT_SIZE], uniform_alpha, GRADIENT_LUT_SIZE as u16, 0, [0; 4]);
    }
  }

  // Piecewise-linear SIMD fast path for monotonic, finite stops (99.8%+ of all gradients).
  if n >= 1 && opacity.is_finite() {
    let mut monotonic = true;
    let mut prev_t = f32::NEG_INFINITY;
    for chunk in data[..n * 4].chunks_exact(4) {
      let t = chunk[0];
      if !(t.is_finite() && t >= prev_t && chunk[1].is_finite() && chunk[2].is_finite() && chunk[3].is_finite()) {
        monotonic = false;
        break;
      }
      prev_t = t;
    }
    if monotonic && uniform_stop_alpha.is_none() {
      let mut prev_ot = f32::NEG_INFINITY;
      for chunk in opac[..opacity_stop_count * 2].chunks_exact(2) {
        let t = chunk[0];
        if !(t.is_finite() && t >= prev_ot && chunk[1].is_finite()) {
          monotonic = false;
          break;
        }
        prev_ot = t;
      }
    }
    if monotonic {
      let mut lut = [0u32; GRADIENT_LUT_SIZE];
      let mut color_iter = ColorSegIter::new(&data[..n * 4], n, inv_lut_max);
      let mut opac_iter = OpacSegIter::new(&opac[..opacity_stop_count * 2], opacity_stop_count, uniform_stop_alpha, opacity, inv_lut_max);
      if let (Some(mut cseg), Some(mut oseg)) = (color_iter.next_seg(), opac_iter.next_seg()) {
        let mut i = 0usize;
        while i < GRADIENT_LUT_SIZE {
          let seg_end = cseg.end.min(oseg.end);
          if seg_end > i {
            let c_off = (i - cseg.start) as f64;
            let o_off = (i - oseg.start) as f64;
            let dst = &mut lut[i..seg_end];
            if oseg.da == 0.0 {
              let a_255 = oseg.a0.clamp(0.0, 255.0);
              let pa = (a_255 + 0.5) as u32;
              if cseg.dr == 0.0 && cseg.dg == 0.0 && cseg.db == 0.0 {
                let pr = (cseg.r0.clamp(0.0, 1.0) * a_255 + 0.5) as u32;
                let pg = (cseg.g0.clamp(0.0, 1.0) * a_255 + 0.5) as u32;
                let pb = (cseg.b0.clamp(0.0, 1.0) * a_255 + 0.5) as u32;
                dst.fill(crate::pixel::pack_premultiplied_rgba(pr, pg, pb, pa));
              } else {
                let r0 = ((cseg.r0 + c_off * cseg.dr) * a_255 + 0.5) as f32;
                let g0 = ((cseg.g0 + c_off * cseg.dg) * a_255 + 0.5) as f32;
                let b0 = ((cseg.b0 + c_off * cseg.db) * a_255 + 0.5) as f32;
                let dr = (cseg.dr * a_255) as f32;
                let dg = (cseg.dg * a_255) as f32;
                let db = (cseg.db * a_255) as f32;
                let max_ch = (a_255 + 0.5) as f32;
                fill_lut_linear_const_alpha(dst, r0, dr, g0, dg, b0, db, max_ch, pa << 24);
              }
            } else {
              let r0 = (cseg.r0 + c_off * cseg.dr) as f32;
              let g0 = (cseg.g0 + c_off * cseg.dg) as f32;
              let b0 = (cseg.b0 + c_off * cseg.db) as f32;
              let a0 = (oseg.a0 + o_off * oseg.da) as f32;
              fill_lut_linear_vary_alpha(dst, r0, cseg.dr as f32, g0, cseg.dg as f32, b0, cseg.db as f32, a0, oseg.da as f32);
            }
            i = seg_end;
          }
          if i >= cseg.end && i < GRADIENT_LUT_SIZE {
            let Some(next_c) = color_iter.next_seg() else {
              break;
            };
            cseg = next_c;
          }
          if i >= oseg.end && i < GRADIENT_LUT_SIZE {
            let Some(next_o) = opac_iter.next_seg() else {
              break;
            };
            oseg = next_o;
          }
        }
        return GradientLut::new(lut, uniform_alpha);
      }
    }
  }

  build_gradient_lut_slow(data, opac, n, opacity_stop_count, opacity, uniform_alpha, inv_lut_max)
}

#[cold]
#[inline(never)]
fn build_gradient_lut_slow(
  data: &[f32],
  opac: &[f32],
  n: usize,
  opacity_stop_count: usize,
  opacity: f32,
  uniform_alpha: Option<u8>,
  inv_lut_max: f32,
) -> GradientLut {
  // Exact scalar fallback for non-monotonic, NaN/infinite, or empty-color varying-opacity stops.
  let mut lut = [core::mem::MaybeUninit::<u32>::uninit(); GRADIENT_LUT_SIZE];
  let color = |index: usize| {
    let base = index.saturating_mul(4);
    (
      data.get(base).copied().unwrap_or(0.0),
      data.get(base + 1).copied().unwrap_or(0.0),
      data.get(base + 2).copied().unwrap_or(0.0),
      data.get(base + 3).copied().unwrap_or(0.0),
    )
  };
  let opacity_stop = |index: usize| {
    let base = index.saturating_mul(2);
    (opac.get(base).copied().unwrap_or(0.0), opac.get(base + 1).copied().unwrap_or(1.0))
  };
  let first_color = color(0);
  let last_color = color(n.saturating_sub(1));
  let first_opac = opacity_stop(0);
  let last_opac = opacity_stop(opacity_stop_count.saturating_sub(1));
  let mut color_idx = 1usize;
  let mut opac_idx = 1usize;
  let mut cp0 = first_color;
  let mut cp1 = if n > 1 { color(1) } else { first_color };
  let mut inv_c_dt = if cp1.0 > cp0.0 { 1.0 / (cp1.0 - cp0.0) } else { 0.0 };
  let mut op0 = first_opac;
  let mut op1 = if opacity_stop_count > 1 { opacity_stop(1) } else { first_opac };
  let mut inv_o_dt = if op1.0 > op0.0 { 1.0 / (op1.0 - op0.0) } else { 0.0 };

  for (i, slot) in lut.iter_mut().enumerate() {
    let t = (i as i32) as f32 * inv_lut_max;
    let (r, g, b) = if n == 0 {
      (1.0, 1.0, 1.0)
    } else if t <= first_color.0 {
      (first_color.1, first_color.2, first_color.3)
    } else if t >= last_color.0 {
      (last_color.1, last_color.2, last_color.3)
    } else {
      if color_idx < n && cp1.0 < t {
        while color_idx < n && color(color_idx).0 < t {
          color_idx += 1;
        }
        if color_idx < n {
          cp0 = color(color_idx - 1);
          cp1 = color(color_idx);
          inv_c_dt = if cp1.0 > cp0.0 { 1.0 / (cp1.0 - cp0.0) } else { 0.0 };
        }
      }
      if color_idx < n {
        let f = if inv_c_dt > 0.0 { ((t - cp0.0) * inv_c_dt).clamp(0.0, 1.0) } else { 1.0 };
        (cp0.1 + (cp1.1 - cp0.1) * f, cp0.2 + (cp1.2 - cp0.2) * f, cp0.3 + (cp1.3 - cp0.3) * f)
      } else {
        (last_color.1, last_color.2, last_color.3)
      }
    };
    let stop_alpha = if opacity_stop_count == 0 {
      1.0
    } else if t <= first_opac.0 {
      first_opac.1
    } else if t > last_opac.0 {
      last_opac.1
    } else {
      if opac_idx < opacity_stop_count && op1.0 < t {
        while opac_idx < opacity_stop_count && opacity_stop(opac_idx).0 < t {
          opac_idx += 1;
        }
        if opac_idx < opacity_stop_count {
          op0 = opacity_stop(opac_idx - 1);
          op1 = opacity_stop(opac_idx);
          inv_o_dt = if op1.0 > op0.0 { 1.0 / (op1.0 - op0.0) } else { 0.0 };
        }
      }
      if opac_idx < opacity_stop_count {
        let f = if inv_o_dt > 0.0 { ((t - op0.0) * inv_o_dt).clamp(0.0, 1.0) } else { 1.0 };
        op0.1 + (op1.1 - op0.1) * f
      } else {
        last_opac.1
      }
    };
    let a = (stop_alpha * opacity).clamp(0.0, 1.0);
    let pa = (a * 255.0 + 0.5) as u32;
    let pr = (r.clamp(0.0, 1.0) * a * 255.0 + 0.5) as u32;
    let pg = (g.clamp(0.0, 1.0) * a * 255.0 + 0.5) as u32;
    let pb = (b.clamp(0.0, 1.0) * a * 255.0 + 0.5) as u32;
    slot.write(crate::pixel::pack_premultiplied_rgba(pr, pg, pb, pa));
  }
  // SAFETY: every slot in `0..GRADIENT_LUT_SIZE` was initialized in the loop above.
  #[allow(unsafe_code)]
  let lut = unsafe { core::mem::transmute::<[core::mem::MaybeUninit<u32>; GRADIENT_LUT_SIZE], [u32; GRADIENT_LUT_SIZE]>(lut) };
  GradientLut::new(lut, uniform_alpha)
}

/// Gradient parametrization. The shape geometry (`sx/sy/…`) lives in LOCAL
/// (shape) space and each device pixel is pulled back through `inv`, the
/// inverse CTM — this is what makes a radial gradient an ellipse under
/// non-uniform scale/shear, matching rlottie (vdrawhelper.cpp setupMatrix:
/// spans are inverse-transformed before the radial distance is measured).
#[derive(Clone)]
pub(crate) struct GradientMap {
  pub(crate) inv: Mat2x3,
  pub(crate) kind: GradientMapKind,
}

#[derive(Clone)]
pub(crate) enum GradientMapKind {
  Linear {
    sx: f32,
    sy: f32,
    dx: f32,
    dy: f32,
    inv_len_sq: f32,
  },
  Radial {
    sx: f32,
    sy: f32,
    inv_r: f32,
  },
  /// Two-point (focal) radial, rlottie/Qt semantics: focal circle
  /// (fx,fy,r=0) → outer circle (C,r). `dx/dy = C−F`, `a = r² − |C−F|²`.
  Focal {
    fx: f32,
    fy: f32,
    dx: f32,
    dy: f32,
    a: f32,
    r: f32,
  },
}

impl GradientMap {
  /// Exact-bits content hash (for the source-plane cache key).
  pub(crate) fn content_hash(&self) -> u64 {
    let mut h = Hasher128::new();
    for v in [self.inv.a, self.inv.b, self.inv.c, self.inv.d, self.inv.tx, self.inv.ty] {
      h.mix(v.to_bits());
    }
    match &self.kind {
      GradientMapKind::Linear { sx, sy, dx, dy, inv_len_sq } => {
        for v in [*sx, *sy, *dx, *dy, *inv_len_sq] {
          h.mix(v.to_bits());
        }
        h.mix(1);
      }
      GradientMapKind::Radial { sx, sy, inv_r } => {
        for v in [*sx, *sy, *inv_r] {
          h.mix(v.to_bits());
        }
        h.mix(2);
      }
      GradientMapKind::Focal { fx, fy, dx, dy, a, r } => {
        for v in [*fx, *fy, *dx, *dy, *a, *r] {
          h.mix(v.to_bits());
        }
        h.mix(3);
      }
    }
    h.finish() as u64
  }
}

/// Builds the radial/focal gradient map from LOCAL-space points; `inv` is
/// the inverse CTM used to pull device pixels back into that space.
pub(crate) fn radial_map(start: Vec2, end: Vec2, inv: Mat2x3, hl_len_pct: f32, hl_angle_deg: f32) -> GradientMap {
  let dx = end.x - start.x;
  let dy = end.y - start.y;
  // rlottie measures the radius with its approximate metric
  // (radial.cradius = VLine::length(start, end)).
  let r = crate::geometry::seg_len_rlottie(dx, dy);
  if hl_len_pct.abs() < 0.01 || r < 1e-6 {
    return GradientMap {
      inv,
      kind: GradientMapKind::Radial {
        sx: start.x,
        sy: start.y,
        inv_r: if r > 1e-6 { 1.0 / r } else { 0.0 },
      },
    };
  }
  // Focal point (rlottie lottiemodel.cpp): at highlight-length % of the
  // radius from the center, along the start→end direction rotated by the
  // highlight angle. Only exactly-100% is nudged to 99%.
  let mut progress = hl_len_pct / 100.0;
  if (progress - 1.0).abs() < 1e-4 {
    progress = 0.99;
  }
  let base_angle = dy.atan2(dx) + hl_angle_deg.to_radians();
  let fx = start.x + r * progress * base_angle.cos();
  let fy = start.y + r * progress * base_angle.sin();
  let cdx = start.x - fx;
  let cdy = start.y - fy;
  let a = r * r - (cdx * cdx + cdy * cdy);
  GradientMap {
    inv,
    kind: GradientMapKind::Focal { fx, fy, dx: cdx, dy: cdy, a, r },
  }
}

impl Canvas<'_> {
  #[cfg(test)]
  pub(crate) fn fill_gradient<const TRACK_ROWS: bool>(
    &mut self,
    cache: &mut CovCache,
    key: u128,
    src_key: u128,
    contours: &[Contour],
    rule: FillRule,
    lut: &[u32; GRADIENT_LUT_SIZE],
    map: &GradientMap,
  ) {
    self.fill_gradient_translated::<TRACK_ROWS>(cache, key, src_key, contours, crate::renderer::frame::Point::default(), rule, lut, map);
  }

  pub(crate) fn fill_gradient_translated<const TRACK_ROWS: bool>(
    &mut self,
    cache: &mut CovCache,
    key: u128,
    src_key: u128,
    contours: &[Contour],
    translation: crate::renderer::frame::Point,
    rule: FillRule,
    lut: &[u32; GRADIENT_LUT_SIZE],
    map: &GradientMap,
  ) {
    let lut_opaque = lut.iter().all(|&pixel| pixel >> 24 == 255);
    self.fill_gradient_translated_impl::<TRACK_ROWS>(cache, key, src_key, contours, translation, rule, lut, None, map, lut_opaque);
  }

  #[allow(clippy::too_many_arguments)]
  pub(crate) fn fill_gradient_translated_with_metadata<const TRACK_ROWS: bool>(
    &mut self,
    cache: &mut CovCache,
    key: u128,
    src_key: u128,
    contours: &[Contour],
    translation: crate::renderer::frame::Point,
    rule: FillRule,
    lut: &GradientLut,
    map: &GradientMap,
    lut_opaque: bool,
  ) {
    self.fill_gradient_translated_impl::<TRACK_ROWS>(cache, key, src_key, contours, translation, rule, lut, Some(lut), map, lut_opaque);
  }

  #[allow(clippy::too_many_arguments)]
  fn fill_gradient_translated_impl<const TRACK_ROWS: bool>(
    &mut self,
    cache: &mut CovCache,
    key: u128,
    src_key: u128,
    contours: &[Contour],
    translation: crate::renderer::frame::Point,
    rule: FillRule,
    lut: &[u32; GRADIENT_LUT_SIZE],
    lut_meta: Option<&GradientLut>,
    map: &GradientMap,
    lut_opaque: bool,
  ) {
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
    let _ = lut_meta;
    let w = self.w;
    let antialias = self.antialias;
    let dst_clear = self.dirty.is_empty();
    // Fastest path: the paint's premultiplied coverage-scaled SOURCE
    // pixels are cached (geometry + LUT + map all repeat) — replay as a
    // pure composite; bit-exact vs blend_gradient_px (same formula).
    if let Some(e) = cache.get(src_key) {
      let PlaneData::Src(data) = &e.data else {
        return;
      };
      #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
      {
        let h = self.h.min(self.pixels.len() / w.max(1));
        let dirty_rows = &mut self.dirty_rows;
        let (min_x, max_x, min_y, max_y) = crate::simd::composite_over_src_rows_hoisted::<TRACK_ROWS>(self.pixels, w, h, &e.rows, data, 255, dst_clear, |y, rx0, rx1| {
          mark_row_bounds(dirty_rows, y, rx0, rx1);
        });
        if min_y <= max_y && min_x < max_x {
          self.dirty.mark_row(min_y, min_x, max_x);
          self.dirty.mark_row(max_y, min_x, max_x);
        }
        return;
      }
      #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
      {
        let mut off = 0usize;
        for &(y, x0, len) in &e.rows {
          let (y, x0, len) = (y as usize, x0 as usize, len as usize);
          let lo = y.saturating_mul(w).saturating_add(x0);
          let hi = lo.saturating_add(len);
          let (Some(dst_row), Some(src_row)) = (self.pixels.get_mut(lo..hi), data.get(off..off + len)) else {
            break;
          };
          self.dirty.mark_row(y, x0, x0 + len);
          if TRACK_ROWS {
            mark_row_bounds(&mut self.dirty_rows, y, x0, x0 + len);
          }
          if dst_clear {
            dst_row.copy_from_slice(src_row);
          } else {
            crate::simd::composite_over_span(dst_row, src_row, 255);
          }
          off += len;
        }
        return;
      }
    }
    let mut src_entry = CovEntry {
      rows: Vec::new(),
      data: PlaneData::Src(Vec::new()),
    };
    let mut had_cov_hit = false;
    // Hoisted out of the `cache.get` borrow — `capture_enabled` must be
    // read before the mutable borrow extends through the cov entry.
    let capture_enabled = cache.capture_enabled();
    if let Some(e) = cache.get(key) {
      if let PlaneData::Spans(spans) = &e.data {
        // Mode-S coverage hit: replay spans through the identical
        // per-pixel gradient math via a synthesized uniform cov
        // row, and (size permitting) capture the source plane so
        // later frames replay as a pure composite — same
        // proven-to-repeat rule as the Cov arm (profiled:
        // gradient_srcs was the top cost at 720 without this).
        let px_total: usize = spans.iter().map(|&s| unpack_span(s).2).sum();
        // Only capture the source plane when it will actually be
        // admitted AND the cache is still learning — when frozen
        // `insert` is a no-op, so paying the two-pass
        // gradient_row_capture (src plane materialized to DRAM) for
        // every cov hit throws the bytes away. The fused gradient_row
        // is bit-identical and round-trip-free.
        let capture = capture_enabled && px_total * 4 + spans.len() * 12 + 64 <= SRC_ENTRY_MAX;
        if capture {
          src_entry.rows.reserve_exact(spans.len());
          if let PlaneData::Src(sd) = &mut src_entry.data {
            sd.reserve_exact(px_total);
          }
        }
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
        if !capture {
          #[cfg(target_arch = "x86_64")]
          let allow_hoisted = crate::simd::use_avx2();
          #[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
          let allow_hoisted = true;
          if allow_hoisted {
            match map.kind {
              GradientMapKind::Radial { sx, sy, inv_r } => {
                let ctx = match lut_meta {
                  Some(meta) => RadialHoisted::new_with_meta(meta, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, sx, sy, inv_r),
                  None => RadialHoisted::new(lut, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, sx, sy, inv_r),
                };
                if let Some(ctx) = ctx {
                  let dirty_rows = &mut self.dirty_rows;
                  let (fx0, fx1, fy0, fy1) = if lut_opaque || dst_clear {
                    fill_spans_radial::<true, TRACK_ROWS>(self.pixels, w, self.h, spans, lut, &ctx, |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1))
                  } else {
                    fill_spans_radial::<false, TRACK_ROWS>(self.pixels, w, self.h, spans, lut, &ctx, |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1))
                  };
                  if fy0 <= fy1 && fx0 < fx1 {
                    self.dirty.mark_row(fy0, fx0, fx1);
                    self.dirty.mark_row(fy1, fx0, fx1);
                  }
                  return;
                }
              }
              GradientMapKind::Linear { sx, sy, dx, dy, inv_len_sq } => {
                let ctx = match lut_meta {
                  Some(meta) => LinearHoisted::new_with_meta(meta, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, sx, sy, dx, dy, inv_len_sq),
                  None => LinearHoisted::new(lut, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, sx, sy, dx, dy, inv_len_sq),
                };
                if let Some(ctx) = ctx {
                  let dirty_rows = &mut self.dirty_rows;
                  let (fx0, fx1, fy0, fy1) = if lut_opaque || dst_clear {
                    fill_spans_linear::<true, TRACK_ROWS>(self.pixels, w, self.h, spans, lut, &ctx, |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1))
                  } else {
                    fill_spans_linear::<false, TRACK_ROWS>(self.pixels, w, self.h, spans, lut, &ctx, |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1))
                  };
                  if fy0 <= fy1 && fx0 < fx1 {
                    self.dirty.mark_row(fy0, fx0, fx1);
                    self.dirty.mark_row(fy1, fx0, fx1);
                  }
                  return;
                }
              }
              GradientMapKind::Focal { fx, fy, dx, dy, a, r } => {
                let ctx = match lut_meta {
                  Some(meta) => FocalHoisted::new_with_meta(meta, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, fx, fy, dx, dy, a, r),
                  None => FocalHoisted::new(lut, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, fx, fy, dx, dy, a, r),
                };
                if let Some(ctx) = ctx {
                  let dirty_rows = &mut self.dirty_rows;
                  let (fx0, fx1, fy0, fy1) = if lut_opaque || dst_clear {
                    fill_spans_focal::<true, TRACK_ROWS>(self.pixels, w, self.h, spans, lut, &ctx, |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1))
                  } else {
                    fill_spans_focal::<false, TRACK_ROWS>(self.pixels, w, self.h, spans, lut, &ctx, |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1))
                  };
                  if fy0 <= fy1 && fx0 < fx1 {
                    self.dirty.mark_row(fy0, fx0, fx1);
                    self.dirty.mark_row(fy1, fx0, fx1);
                  }
                  return;
                }
              }
            }
          }
        }
        for &s in spans {
          let (y, x0, len, cov) = unpack_span(s);
          let lo = y.saturating_mul(w).saturating_add(x0);
          let Some(dst_row) = self.pixels.get_mut(lo..lo.saturating_add(len)) else {
            break;
          };
          self.dirty.mark_row(y, x0, x0 + len);
          if TRACK_ROWS {
            mark_row_bounds(&mut self.dirty_rows, y, x0, x0 + len);
          }
          if capture {
            // Source-plane capture needs actual per-pixel bytes.
            if cov == 255 && self.row_ones.len() < len {
              self.row_ones.resize(len, 255);
            }
            if cov != 255 {
              self.row_cov.clear();
              self.row_cov.resize(len, cov);
            }
            let cr: &[u8] = if cov == 255 { self.row_ones.get(..len).unwrap_or(&[]) } else { &self.row_cov };
            src_entry.rows.push((y as u32, x0 as u32, len as u32));
            if let PlaneData::Src(sd) = &mut src_entry.data {
              if dst_clear {
                gradient_row_capture_clear(dst_row, cr, y, x0, lut, map, sd);
              } else {
                gradient_row_capture(dst_row, cr, y, x0, lut, map, sd);
              }
            }
          } else if dst_clear {
            gradient_span_uniform_clear(dst_row, cov, y, x0, lut, map);
          } else {
            gradient_span_uniform(dst_row, cov, y, x0, lut, map, lut_opaque);
          }
        }
        if !capture {
          return;
        }
        had_cov_hit = true;
      } else {
        let PlaneData::Cov(data) = &e.data else {
          return;
        };
        had_cov_hit = true;
        // Only capture the source plane if it will actually be admitted:
        // 4 bytes/pixel, size known exactly from the coverage entry.
        // Oversized planes (720px gradients) previously re-captured every
        // frame just to be rejected by insert — measured at 49% of the
        // worst effects file.
        let capture = capture_enabled && data.len() * 4 + e.rows.len() * 12 + 64 <= SRC_ENTRY_MAX;
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
        if !capture {
          #[cfg(target_arch = "x86_64")]
          let allow_hoisted = crate::simd::use_avx2();
          #[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
          let allow_hoisted = true;
          if allow_hoisted {
            match map.kind {
              GradientMapKind::Radial { sx, sy, inv_r } => {
                let ctx = match lut_meta {
                  Some(meta) => RadialHoisted::new_with_meta(meta, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, sx, sy, inv_r),
                  None => RadialHoisted::new(lut, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, sx, sy, inv_r),
                };
                if let Some(ctx) = ctx {
                  let dirty_rows = &mut self.dirty_rows;
                  let (fx0, fx1, fy0, fy1) = if lut_opaque || dst_clear {
                    fill_cov_rows_radial_hoisted::<true, TRACK_ROWS>(self.pixels, w, self.h, &e.rows, data, lut, &ctx, |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1))
                  } else {
                    fill_cov_rows_radial_hoisted::<false, TRACK_ROWS>(self.pixels, w, self.h, &e.rows, data, lut, &ctx, |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1))
                  };
                  if fy0 <= fy1 && fx0 < fx1 {
                    self.dirty.mark_row(fy0, fx0, fx1);
                    self.dirty.mark_row(fy1, fx0, fx1);
                  }
                  return;
                }
              }
              GradientMapKind::Linear { sx, sy, dx, dy, inv_len_sq } => {
                let ctx = match lut_meta {
                  Some(meta) => LinearHoisted::new_with_meta(meta, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, sx, sy, dx, dy, inv_len_sq),
                  None => LinearHoisted::new(lut, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, sx, sy, dx, dy, inv_len_sq),
                };
                if let Some(ctx) = ctx {
                  let dirty_rows = &mut self.dirty_rows;
                  let (fx0, fx1, fy0, fy1) = if lut_opaque || dst_clear {
                    fill_cov_rows_linear::<true, TRACK_ROWS>(self.pixels, w, self.h, &e.rows, data, lut, &ctx, |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1))
                  } else {
                    fill_cov_rows_linear::<false, TRACK_ROWS>(self.pixels, w, self.h, &e.rows, data, lut, &ctx, |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1))
                  };
                  if fy0 <= fy1 && fx0 < fx1 {
                    self.dirty.mark_row(fy0, fx0, fx1);
                    self.dirty.mark_row(fy1, fx0, fx1);
                  }
                  return;
                }
              }
              GradientMapKind::Focal { fx, fy, dx, dy, a, r } => {
                let ctx = match lut_meta {
                  Some(meta) => FocalHoisted::new_with_meta(meta, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, fx, fy, dx, dy, a, r),
                  None => FocalHoisted::new(lut, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, fx, fy, dx, dy, a, r),
                };
                if let Some(ctx) = ctx {
                  let dirty_rows = &mut self.dirty_rows;
                  let (fx0, fx1, fy0, fy1) = if lut_opaque || dst_clear {
                    fill_cov_rows_focal::<true, TRACK_ROWS>(self.pixels, w, self.h, &e.rows, data, lut, &ctx, |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1))
                  } else {
                    fill_cov_rows_focal::<false, TRACK_ROWS>(self.pixels, w, self.h, &e.rows, data, lut, &ctx, |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1))
                  };
                  if fy0 <= fy1 && fx0 < fx1 {
                    self.dirty.mark_row(fy0, fx0, fx1);
                    self.dirty.mark_row(fy1, fx0, fx1);
                  }
                  return;
                }
              }
            }
          }
        }
        let mut off = 0usize;
        if capture {
          src_entry.rows.reserve_exact(e.rows.len());
          if let PlaneData::Src(sd) = &mut src_entry.data {
            sd.reserve_exact(data.len());
          }
        }
        for &(y, x0, len) in &e.rows {
          let (y, x0, len) = (y as usize, x0 as usize, len as usize);
          let lo = y.saturating_mul(w).saturating_add(x0);
          let hi = lo.saturating_add(len);
          let (Some(dst_row), Some(cov_row)) = (self.pixels.get_mut(lo..hi), data.get(off..off + len)) else {
            break;
          };
          self.dirty.mark_row(y, x0, x0 + len);
          if TRACK_ROWS {
            mark_row_bounds(&mut self.dirty_rows, y, x0, x0 + len);
          }
          if capture {
            src_entry.rows.push((y as u32, x0 as u32, len as u32));
            if let PlaneData::Src(sd) = &mut src_entry.data {
              if dst_clear {
                gradient_row_capture_clear(dst_row, cov_row, y, x0, lut, map, sd);
              } else {
                gradient_row_capture(dst_row, cov_row, y, x0, lut, map, sd);
              }
            }
          } else if dst_clear {
            gradient_srcs(dst_row, cov_row, y, x0, lut, map);
          } else {
            gradient_row(dst_row, cov_row, y, x0, lut, map, lut_opaque);
          }
          off += len;
        }
        if !capture {
          return;
        }
      }
    }
    if had_cov_hit {
      cache.insert(src_key, src_entry);
      return;
    }
    if contours.is_empty() {
      return;
    }
    let pixels = &mut *self.pixels;
    let dirty = &mut self.dirty;
    let dirty_rows = &mut self.dirty_rows;
    if self.raster_mode.unwrap_or_else(|| mode_s_wins(contours, w * self.h)) {
      // Mode S: spans feed the same gradient_row math through a
      // synthesized uniform cov row.
      drop(src_entry);
      // A `retained` paint skips rasterizer allocation (backend.rs
      // `paint_is_retained`); if the cache lookup above then misses, draw
      // nothing instead of aborting.
      let Some(cells) = self.cells.as_mut() else {
        return;
      };
      cells.reset();
      cells.fill_contours_translated(contours, translation.x, translation.y);
      let capture = cache.capture_enabled();
      #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
      let (radial_ctx, linear_ctx, focal_ctx) = {
        #[cfg(target_arch = "x86_64")]
        let allow_hoisted = crate::simd::use_avx2();
        #[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
        let allow_hoisted = true;
        if allow_hoisted {
          match map.kind {
            GradientMapKind::Radial { sx, sy, inv_r } => (
              match lut_meta {
                Some(meta) => RadialHoisted::new_with_meta(meta, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, sx, sy, inv_r),
                None => RadialHoisted::new(lut, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, sx, sy, inv_r),
              },
              None,
              None,
            ),
            GradientMapKind::Linear { sx, sy, dx, dy, inv_len_sq } => (
              None,
              match lut_meta {
                Some(meta) => LinearHoisted::new_with_meta(meta, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, sx, sy, dx, dy, inv_len_sq),
                None => LinearHoisted::new(lut, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, sx, sy, dx, dy, inv_len_sq),
              },
              None,
            ),
            GradientMapKind::Focal { fx, fy, dx, dy, a, r } => (
              None,
              None,
              match lut_meta {
                Some(meta) => FocalHoisted::new_with_meta(meta, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, fx, fy, dx, dy, a, r),
                None => FocalHoisted::new(lut, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, fx, fy, dx, dy, a, r),
              },
            ),
          }
        } else {
          (None, None, None)
        }
      };
      #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
      if !capture && matches!(rule, FillRule::NonZero) && antialias {
        if let Some(ref ctx) = linear_ctx {
          let (fx0, fx1, fy0, fy1) = if lut_opaque || dst_clear {
            cells.sweep_linear_nz_aa::<true, TRACK_ROWS>(pixels, self.h, lut, ctx, |y, rx0, rx1| {
              mark_row_bounds(dirty_rows, y, rx0, rx1);
            })
          } else {
            cells.sweep_linear_nz_aa::<false, TRACK_ROWS>(pixels, self.h, lut, ctx, |y, rx0, rx1| {
              mark_row_bounds(dirty_rows, y, rx0, rx1);
            })
          };
          if fy0 <= fy1 && fx0 < fx1 {
            dirty.mark_row(fy0, fx0, fx1);
            dirty.mark_row(fy1, fx0, fx1);
          }
          return;
        }
        if let Some(ref ctx) = radial_ctx {
          let (fx0, fx1, fy0, fy1) = if lut_opaque || dst_clear {
            cells.sweep_radial_nz_aa::<true, TRACK_ROWS>(pixels, self.h, lut, ctx, |y, rx0, rx1| {
              mark_row_bounds(dirty_rows, y, rx0, rx1);
            })
          } else {
            cells.sweep_radial_nz_aa::<false, TRACK_ROWS>(pixels, self.h, lut, ctx, |y, rx0, rx1| {
              mark_row_bounds(dirty_rows, y, rx0, rx1);
            })
          };
          if fy0 <= fy1 && fx0 < fx1 {
            dirty.mark_row(fy0, fx0, fx1);
            dirty.mark_row(fy1, fx0, fx1);
          }
          return;
        }
        if let Some(ref ctx) = focal_ctx {
          let (fx0, fx1, fy0, fy1) = if lut_opaque || dst_clear {
            cells.sweep_focal_nz_aa::<true, TRACK_ROWS>(pixels, self.h, lut, ctx, |y, rx0, rx1| {
              mark_row_bounds(dirty_rows, y, rx0, rx1);
            })
          } else {
            cells.sweep_focal_nz_aa::<false, TRACK_ROWS>(pixels, self.h, lut, ctx, |y, rx0, rx1| {
              mark_row_bounds(dirty_rows, y, rx0, rx1);
            })
          };
          if fy0 <= fy1 && fx0 < fx1 {
            dirty.mark_row(fy0, fx0, fx1);
            dirty.mark_row(fy1, fx0, fx1);
          }
          return;
        }
      }
      let mut spans: Vec<u64> = core::mem::take(&mut self.span_buf);
      spans.clear();
      let mut px_total = 0usize;
      let mut overflow = false;
      cells.sweep_rows(rule, antialias, |y, row_spans| {
        let (Some(&first), Some(&last)) = (row_spans.first(), row_spans.last()) else {
          return;
        };
        let row_base = y.saturating_mul(w);
        let Some(row_px) = pixels.get_mut(row_base..row_base.saturating_add(w)) else {
          return;
        };
        let rx0 = first.x0();
        let rx1 = last.x0().saturating_add(last.len());
        dirty.mark_row(y, rx0, rx1);
        if TRACK_ROWS {
          mark_row_bounds(dirty_rows, y, rx0, rx1);
        }
        if capture {
          for &span in row_spans {
            let x0 = span.x0();
            let len = span.len();
            if spans.len() < SPAN_CAPTURE_MAX {
              spans.push(pack_span(y, x0, len, span.cov()));
              px_total += len;
            } else {
              overflow = true;
            }
          }
        }
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
        if let Some(ref ctx) = radial_ctx {
          if lut_opaque || dst_clear {
            radial_row_spans_hoisted::<true>(row_px, row_spans, y, lut, ctx);
          } else {
            radial_row_spans_hoisted::<false>(row_px, row_spans, y, lut, ctx);
          }
          return;
        }
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
        if let Some(ref ctx) = linear_ctx {
          if lut_opaque || dst_clear {
            linear_row_spans_hoisted::<true>(row_px, row_spans, y, lut, ctx);
          } else {
            linear_row_spans_hoisted::<false>(row_px, row_spans, y, lut, ctx);
          }
          return;
        }
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
        if let Some(ref ctx) = focal_ctx {
          if lut_opaque || dst_clear {
            focal_row_spans_hoisted::<true>(row_px, row_spans, y, lut, ctx);
          } else {
            focal_row_spans_hoisted::<false>(row_px, row_spans, y, lut, ctx);
          }
          return;
        }
        if dst_clear {
          gradient_row_spans_clear(row_px, row_spans, y, lut, map);
        } else {
          gradient_row_spans(row_px, row_spans, y, lut, map, lut_opaque);
        }
      });
      if overflow || !capture {
        self.span_buf = spans; // recycle
        return; // uncacheable either way; skip entry construction
      }
      let entry = if spans_fragmented(&spans, px_total) {
        let e = spans_to_cov_entry(&spans);
        self.span_buf = spans; // recycle
        e
      } else {
        CovEntry {
          rows: Vec::new(),
          data: PlaneData::Spans(spans),
        }
      };
      cache.insert(key, entry);
      return;
    }
    let Some(raster) = self.raster.as_mut() else {
      return;
    };
    raster.reset();
    raster.fill_contours_translated(contours, translation.x, translation.y);
    let (row_len, data_len, row_cap, data_cap) = if cache.capture_enabled() { raster.capture_sizes() } else { (0, 0, 0, 0) };
    let grown_bytes = row_cap.saturating_mul(12).saturating_add(data_cap);
    let capture = cache.capture_enabled() && grown_bytes <= COV_ENTRY_MAX;
    let mut entry = if capture {
      let (alloc_rows, alloc_data) = if w.saturating_mul(self.h) <= 160 * 160 {
        (row_cap, data_cap)
      } else {
        (row_len, data_len)
      };
      CovEntry {
        rows: Vec::with_capacity(alloc_rows),
        data: PlaneData::Cov(Vec::with_capacity(alloc_data)),
      }
    } else {
      CovEntry::default()
    };
    // Fresh rasterization: do NOT capture the source plane here — most
    // fresh geometry is animated and never repeats, and the capture
    // (resize + per-pixel src writes) measured 13.6% of gradient-heavy
    // 320px frames. The src plane is captured on the first COV hit
    // instead, i.e. only for geometry proven to repeat.
    drop(src_entry);
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    if matches!(rule, FillRule::NonZero) && antialias {
      let effective_opaque = lut_opaque || dst_clear;
      match map.kind {
        GradientMapKind::Radial { sx, sy, inv_r } => {
          if capture {
            if let PlaneData::Cov(d) = &mut entry.data {
              if let Some((fx0, fx1, fy0, fy1)) = raster.sweep_and_fill_radial_nz_aa::<TRACK_ROWS, true>(
                pixels,
                self.h,
                lut,
                effective_opaque,
                map.inv.a,
                map.inv.b,
                map.inv.c,
                map.inv.d,
                map.inv.tx,
                map.inv.ty,
                sx,
                sy,
                inv_r,
                &mut entry.rows,
                d,
                |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1),
              ) {
                if fy0 <= fy1 && fx0 < fx1 {
                  dirty.mark_row(fy0, fx0, fx1);
                  dirty.mark_row(fy1, fx0, fx1);
                }
                cache.insert_sized(key, entry, grown_bytes.saturating_add(64));
                return;
              }
            }
          } else {
            let mut dummy_rows = Vec::new();
            let mut dummy_data = Vec::new();
            if let Some((fx0, fx1, fy0, fy1)) = raster.sweep_and_fill_radial_nz_aa::<TRACK_ROWS, false>(
              pixels,
              self.h,
              lut,
              effective_opaque,
              map.inv.a,
              map.inv.b,
              map.inv.c,
              map.inv.d,
              map.inv.tx,
              map.inv.ty,
              sx,
              sy,
              inv_r,
              &mut dummy_rows,
              &mut dummy_data,
              |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1),
            ) {
              if fy0 <= fy1 && fx0 < fx1 {
                dirty.mark_row(fy0, fx0, fx1);
                dirty.mark_row(fy1, fx0, fx1);
              }
              return;
            }
          }
        }
        GradientMapKind::Linear { sx, sy, dx, dy, inv_len_sq } => {
          if capture {
            if let PlaneData::Cov(d) = &mut entry.data {
              if let Some((fx0, fx1, fy0, fy1)) = raster.sweep_and_fill_linear_nz_aa::<TRACK_ROWS, true>(
                pixels,
                self.h,
                lut,
                effective_opaque,
                map.inv.a,
                map.inv.b,
                map.inv.c,
                map.inv.d,
                map.inv.tx,
                map.inv.ty,
                sx,
                sy,
                dx,
                dy,
                inv_len_sq,
                &mut entry.rows,
                d,
                |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1),
              ) {
                if fy0 <= fy1 && fx0 < fx1 {
                  dirty.mark_row(fy0, fx0, fx1);
                  dirty.mark_row(fy1, fx0, fx1);
                }
                cache.insert_sized(key, entry, grown_bytes.saturating_add(64));
                return;
              }
            }
          } else {
            let mut dummy_rows = Vec::new();
            let mut dummy_data = Vec::new();
            if let Some((fx0, fx1, fy0, fy1)) = raster.sweep_and_fill_linear_nz_aa::<TRACK_ROWS, false>(
              pixels,
              self.h,
              lut,
              effective_opaque,
              map.inv.a,
              map.inv.b,
              map.inv.c,
              map.inv.d,
              map.inv.tx,
              map.inv.ty,
              sx,
              sy,
              dx,
              dy,
              inv_len_sq,
              &mut dummy_rows,
              &mut dummy_data,
              |y, rx0, rx1| mark_row_bounds(dirty_rows, y, rx0, rx1),
            ) {
              if fy0 <= fy1 && fx0 < fx1 {
                dirty.mark_row(fy0, fx0, fx1);
                dirty.mark_row(fy1, fx0, fx1);
              }
              return;
            }
          }
        }
        _ => {}
      }
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    let dense_focal_ctx = {
      #[cfg(target_arch = "x86_64")]
      let allow_hoisted = crate::simd::use_avx2();
      #[cfg(target_arch = "aarch64")]
      let allow_hoisted = true;
      if allow_hoisted {
        if let GradientMapKind::Focal { fx, fy, dx, dy, a, r } = map.kind {
          match lut_meta {
            Some(meta) => crate::simd::FocalHoisted::new_with_meta(meta, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, fx, fy, dx, dy, a, r),
            None => crate::simd::FocalHoisted::new(lut, w, self.h, map.inv.a, map.inv.b, map.inv.c, map.inv.d, map.inv.tx, map.inv.ty, fx, fy, dx, dy, a, r),
          }
        } else {
          None
        }
      } else {
        None
      }
    };
    if capture {
      if let PlaneData::Cov(d) = &mut entry.data {
        raster.sweep_into_cov(rule, antialias, &mut entry.rows, d, |y, x0, cov_row| {
          let lo = y.saturating_mul(w).saturating_add(x0);
          let hi = lo.saturating_add(cov_row.len());
          let Some(dst_row) = pixels.get_mut(lo..hi) else {
            return;
          };
          dirty.mark_row(y, x0, x0 + cov_row.len());
          if TRACK_ROWS {
            mark_row_bounds(dirty_rows, y, x0, x0 + cov_row.len());
          }
          #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
          if let Some(ref ctx) = dense_focal_ctx {
            if lut_opaque || dst_clear {
              crate::simd::focal_cov_row_hoisted::<true>(dst_row, cov_row, w, y, x0, lut, ctx);
            } else {
              crate::simd::focal_cov_row_hoisted::<false>(dst_row, cov_row, w, y, x0, lut, ctx);
            }
            return;
          }
          if dst_clear {
            gradient_srcs(dst_row, cov_row, y, x0, lut, map);
          } else {
            gradient_row(dst_row, cov_row, y, x0, lut, map, lut_opaque);
          }
        });
      }
      cache.insert_sized(key, entry, grown_bytes.saturating_add(64));
    } else {
      raster.sweep(rule, antialias, |y, x0, cov_row| {
        let lo = y.saturating_mul(w).saturating_add(x0);
        let hi = lo.saturating_add(cov_row.len());
        let Some(dst_row) = pixels.get_mut(lo..hi) else {
          return;
        };
        dirty.mark_row(y, x0, x0 + cov_row.len());
        if TRACK_ROWS {
          mark_row_bounds(dirty_rows, y, x0, x0 + cov_row.len());
        }
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if let Some(ref ctx) = dense_focal_ctx {
          if lut_opaque || dst_clear {
            crate::simd::focal_cov_row_hoisted::<true>(dst_row, cov_row, w, y, x0, lut, ctx);
          } else {
            crate::simd::focal_cov_row_hoisted::<false>(dst_row, cov_row, w, y, x0, lut, ctx);
          }
          return;
        }
        if dst_clear {
          gradient_srcs(dst_row, cov_row, y, x0, lut, map);
        } else {
          gradient_row(dst_row, cov_row, y, x0, lut, map, lut_opaque);
        }
      });
    }
  }

  pub(crate) fn fill_gradient_translated_alpha<const TRACK_ROWS: bool>(
    &mut self,
    cache: &mut CovCache,
    key: u128,
    src_key: u128,
    contours: &[Contour],
    translation: crate::renderer::frame::Point,
    rule: FillRule,
    lut: &[u32; GRADIENT_LUT_SIZE],
    map: &GradientMap,
    alpha: u8,
  ) {
    let k = u32::from(alpha);
    if k == 255 {
      self.fill_gradient_translated::<TRACK_ROWS>(cache, key, src_key, contours, translation, rule, lut, map);
      return;
    }
    let w = self.w;
    let antialias = self.antialias;
    // Fastest: the frozen source plane is already cached - replay as a pure
    // composite over the covered pixels.
    if let Some(e) = cache.get(src_key) {
      let PlaneData::Src(data) = &e.data else {
        return;
      };
      #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
      {
        let h = self.h.min(self.pixels.len() / w.max(1));
        let dirty_rows = &mut self.dirty_rows;
        let (min_x, max_x, min_y, max_y) = crate::simd::composite_over_src_rows_hoisted::<TRACK_ROWS>(self.pixels, w, h, &e.rows, data, alpha, false, |y, rx0, rx1| {
          mark_row_bounds(dirty_rows, y, rx0, rx1);
        });
        if min_y <= max_y && min_x < max_x {
          self.dirty.mark_row(min_y, min_x, max_x);
          self.dirty.mark_row(max_y, min_x, max_x);
        }
        return;
      }
      #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
      {
        let mut off = 0usize;
        for &(y, x0, len) in &e.rows {
          let (y, x0, len) = (y as usize, x0 as usize, len as usize);
          let lo = y.saturating_mul(w).saturating_add(x0);
          let hi = lo.saturating_add(len);
          let (Some(dst_row), Some(src_row)) = (self.pixels.get_mut(lo..hi), data.get(off..off + len)) else {
            break;
          };
          self.dirty.mark_row(y, x0, x0 + len);
          if TRACK_ROWS {
            mark_row_bounds(&mut self.dirty_rows, y, x0, x0 + len);
          }
          crate::simd::composite_over_span(dst_row, src_row, k);
          off += len;
        }
        return;
      }
    }
    let capture_enabled = cache.capture_enabled();
    let mut row_scratch: Vec<u32> = Vec::new();
    let mut src_rows: Vec<(u32, u32, u32)> = Vec::new();
    let mut src_data: Vec<u32> = Vec::new();
    let pixels = &mut *self.pixels;
    let dirty = &mut self.dirty;
    let dirty_rows = &mut self.dirty_rows;
    // Synthesize the source for coverage row `cr` and composite with `k`. When
    // `capture`, append the source to the source plane for later pure-composite
    // replay; otherwise reuse `row_scratch`.
    let mut emit_row = |dst_row: &mut [u32], cr: &[u8], y: usize, x0: usize, capture: bool| {
      if capture {
        let base = src_data.len();
        src_data.resize(base + cr.len(), 0);
        gradient_srcs(&mut src_data[base..base + cr.len()], cr, y, x0, lut, map);
        dirty.mark_row(y, x0, x0 + cr.len());
        if TRACK_ROWS {
          mark_row_bounds(dirty_rows, y, x0, x0 + cr.len());
        }
        crate::simd::composite_over_span(dst_row, &src_data[base..base + cr.len()], k);
      } else {
        row_scratch.resize(cr.len(), 0);
        gradient_srcs(&mut row_scratch[..cr.len()], cr, y, x0, lut, map);
        dirty.mark_row(y, x0, x0 + cr.len());
        if TRACK_ROWS {
          mark_row_bounds(dirty_rows, y, x0, x0 + cr.len());
        }
        crate::simd::composite_over_span(dst_row, &row_scratch[..cr.len()], k);
      }
    };
    // Coverage hit: reuse cached coverage, capture the source plane when
    // admissible so later frames replay as a pure composite.
    if let Some(e) = cache.get(key) {
      let mut had = false;
      match &e.data {
        PlaneData::Cov(data) => {
          let caps = capture_enabled && data.len() * 4 + e.rows.len() * 12 + 64 <= SRC_ENTRY_MAX;
          let mut off = 0usize;
          for &(y, x0, len) in &e.rows {
            let (y, x0, len) = (y as usize, x0 as usize, len as usize);
            let lo = y.saturating_mul(w).saturating_add(x0);
            let hi = lo.saturating_add(len);
            let (Some(dst_row), Some(cov_row)) = (pixels.get_mut(lo..hi), data.get(off..off + len)) else {
              break;
            };
            had = true;
            if caps {
              src_rows.push((y as u32, x0 as u32, len as u32));
              emit_row(dst_row, cov_row, y, x0, true);
            } else {
              emit_row(dst_row, cov_row, y, x0, false);
            }
            off += len;
          }
        }
        PlaneData::Spans(spans) => {
          let px_total: usize = spans.iter().map(|&s| unpack_span(s).2).sum();
          let caps = capture_enabled && px_total * 4 + spans.len() * 12 + 64 <= SRC_ENTRY_MAX;
          for &s in spans {
            let (y, x0, len, cov) = unpack_span(s);
            let lo = y.saturating_mul(w).saturating_add(x0);
            let Some(dst_row) = pixels.get_mut(lo..lo.saturating_add(len)) else {
              break;
            };
            had = true;
            let cr: &[u8] = if cov == 255 && self.row_ones.len() < len {
              self.row_ones.resize(len, 255);
              self.row_ones.get(..len).unwrap_or(&[])
            } else if cov != 255 {
              self.row_cov.clear();
              self.row_cov.resize(len, cov);
              &self.row_cov
            } else {
              &self.row_ones[..len.min(self.row_ones.len())]
            };
            if caps {
              src_rows.push((y as u32, x0 as u32, len as u32));
              emit_row(dst_row, cr, y, x0, true);
            } else {
              emit_row(dst_row, cr, y, x0, false);
            }
          }
        }
        PlaneData::Src(_) => {}
      }
      if had && !src_rows.is_empty() {
        cache.insert(
          src_key,
          CovEntry {
            rows: src_rows,
            data: PlaneData::Src(src_data),
          },
        );
      }
      return;
    }
    if contours.is_empty() {
      return;
    }
    let capture = capture_enabled;
    if self.raster_mode.unwrap_or_else(|| mode_s_wins(contours, w * self.h)) {
      // Mode S: spans feed the same source math through a synthesized row.
      // A `retained` paint skips rasterizer allocation (backend.rs
      // `paint_is_retained`); if the cache lookup above then misses, draw
      // nothing instead of aborting.
      let Some(cells) = self.cells.as_mut() else {
        return;
      };
      cells.reset();
      cells.fill_contours_translated(contours, translation.x, translation.y);
      let mut spans: Vec<u64> = core::mem::take(&mut self.span_buf);
      spans.clear();
      let mut px_total = 0usize;
      let mut overflow = false;
      cells.sweep_spans(rule, antialias, |y, x0, len, cov| {
        let lo = y.saturating_mul(w).saturating_add(x0);
        let Some(dst_row) = pixels.get_mut(lo..lo.saturating_add(len)) else {
          return;
        };
        if capture {
          if spans.len() < SPAN_CAPTURE_MAX {
            spans.push(pack_span(y, x0, len, cov));
            px_total += len;
          } else {
            overflow = true;
          }
        }
        let cr: &[u8] = if cov == 255 {
          if self.row_ones.len() < len {
            self.row_ones.resize(len, 255);
          }
          &self.row_ones[..len.min(self.row_ones.len())]
        } else {
          self.row_cov.clear();
          self.row_cov.resize(len, cov);
          &self.row_cov
        };
        emit_row(dst_row, cr, y, x0, false);
      });
      if capture && !overflow && px_total * 4 + spans.len() * 12 + 64 <= COV_ENTRY_MAX {
        let entry = if spans_fragmented(&spans, px_total) {
          let e = spans_to_cov_entry(&spans);
          self.span_buf = spans; // recycle
          e
        } else {
          CovEntry {
            rows: Vec::new(),
            data: PlaneData::Spans(spans),
          }
        };
        cache.insert(key, entry);
      } else {
        self.span_buf = spans; // recycle
      }
      return;
    }
    let Some(raster) = self.raster.as_mut() else {
      return;
    };
    raster.reset();
    raster.fill_contours_translated(contours, translation.x, translation.y);
    let (row_len, data_len, row_cap, data_cap) = if capture { raster.capture_sizes() } else { (0, 0, 0, 0) };
    let grown_bytes = row_cap.saturating_mul(12).saturating_add(data_cap);
    let capture = capture && grown_bytes <= COV_ENTRY_MAX;
    let mut entry = if capture {
      let (alloc_rows, alloc_data) = if w.saturating_mul(self.h) <= 160 * 160 {
        (row_cap, data_cap)
      } else {
        (row_len, data_len)
      };
      CovEntry {
        rows: Vec::with_capacity(alloc_rows),
        data: PlaneData::Cov(Vec::with_capacity(alloc_data)),
      }
    } else {
      CovEntry::default()
    };
    // Fresh rasterization captures only the COVERAGE; the source plane is
    // captured on the first cov hit later (same policy as the legacy path).
    if capture {
      if let PlaneData::Cov(d) = &mut entry.data {
        raster.sweep_into_cov(rule, antialias, &mut entry.rows, d, |y, x0, cov_row| {
          let lo = y.saturating_mul(w).saturating_add(x0);
          let hi = lo.saturating_add(cov_row.len());
          let Some(dst_row) = pixels.get_mut(lo..hi) else {
            return;
          };
          emit_row(dst_row, cov_row, y, x0, false);
        });
      }
      cache.insert_sized(key, entry, grown_bytes.saturating_add(64));
    } else {
      raster.sweep(rule, antialias, |y, x0, cov_row| {
        let lo = y.saturating_mul(w).saturating_add(x0);
        let hi = lo.saturating_add(cov_row.len());
        let Some(dst_row) = pixels.get_mut(lo..hi) else {
          return;
        };
        emit_row(dst_row, cov_row, y, x0, false);
      });
    }
  }
}

/// Counts leading bytes equal to `val` using 8-byte unaligned word comparisons.
#[inline(always)]
fn count_eq_u8(slice: &[u8], val: u8) -> usize {
  let word = u64::from(val).wrapping_mul(0x0101_0101_0101_0101);
  let len = slice.len();
  let ptr = slice.as_ptr();
  let mut i = 0usize;
  // SAFETY: `i + 8 <= len` guarantees 8 readable bytes at `ptr.add(i)`.
  #[allow(unsafe_code)]
  unsafe {
    while i + 8 <= len {
      let w = ptr.add(i).cast::<u64>().read_unaligned();
      if w != word {
        #[cfg(target_endian = "little")]
        return i + ((w ^ word).trailing_zeros() >> 3) as usize;
        #[cfg(target_endian = "big")]
        return i + ((w ^ word).leading_zeros() >> 3) as usize;
      }
      i += 8;
    }
    while i < len && *ptr.add(i) == val {
      i += 1;
    }
  }
  i
}

/// gradient_row variant that also CAPTURES the premultiplied,
/// coverage-scaled source pixel per position (0 where the paint leaves the
/// destination untouched). Blending src over dst here uses the identical
/// integer formula as blend_gradient_px, so captured-replay via
/// composite_over_span(k=255) is bit-exact.
fn gradient_row_capture(dst_row: &mut [u32], cov_row: &[u8], y: usize, x0: usize, lut: &[u32; GRADIENT_LUT_SIZE], map: &GradientMap, out: &mut Vec<u32>) {
  let base = out.len();
  out.resize(base + dst_row.len(), 0);
  let Some(srcs) = out.get_mut(base..) else {
    return;
  };
  gradient_srcs(srcs, cov_row, y, x0, lut, map);
  crate::simd::composite_over_span(dst_row, srcs, 255);
}

/// Clear-destination form of [`gradient_row_capture`]: source-over onto
/// transparent pixels is exactly the coverage-scaled premultiplied source.
fn gradient_row_capture_clear(dst_row: &mut [u32], cov_row: &[u8], y: usize, x0: usize, lut: &[u32; GRADIENT_LUT_SIZE], map: &GradientMap, out: &mut Vec<u32>) {
  let base = out.len();
  out.resize(base + dst_row.len(), 0);
  let Some(srcs) = out.get_mut(base..) else {
    return;
  };
  gradient_srcs(srcs, cov_row, y, x0, lut, map);
  dst_row.copy_from_slice(srcs);
}

/// Computes the premultiplied coverage-scaled source pixels of one gradient
/// row into `srcs` (same per-pixel math as gradient_row's t/LUT sampling).
fn gradient_srcs(srcs: &mut [u32], cov_row: &[u8], y: usize, x0: usize, lut: &[u32; GRADIENT_LUT_SIZE], map: &GradientMap) {
  let inv = map.inv;
  let yf = y as f32 + 0.5;
  // Row origin: local coords at device column 0 (pixel-center x = 0.5).
  // Every position below is anchored to the ABSOLUTE device column X and
  // computed as one rounded `base + X·step`, so a pixel's bits do not
  // depend on the span/row/sub-run x0 it is reached through
  // (segmentation-invariant — the strong byte-exact-cache invariant).
  let lx0 = inv.a * 0.5 + inv.c * yf + inv.tx;
  let ly0 = inv.b * 0.5 + inv.d * yf + inv.ty;
  match &map.kind {
    GradientMapKind::Linear { sx, sy, dx, dy, inv_len_sq } => {
      let n = srcs.len().min(cov_row.len());
      let row_base = ((lx0 - sx) * dx + (ly0 - sy) * dy) * inv_len_sq;
      let dt = (inv.a * dx + inv.b * dy) * inv_len_sq;
      // Run-batched like the radial/focal arms; `row_base + X·dt` form
      // at absolute column X (corpus-gated association change).
      let mut i = 0usize;
      while i < n {
        let cov = cov_row.get(i).copied().unwrap_or(0);
        if cov == 255 {
          let run = count_eq_u8(&cov_row[i..n], 255);
          if run >= 4 {
            if let Some(out) = srcs.get_mut(i..i + run) {
              crate::simd::linear_lut_fill(out, lut, row_base, dt, (x0 + i) as f32);
            }
            i += run;
            continue;
          }
          if let Some(out) = srcs.get_mut(i..i + run) {
            for (k, s) in out.iter_mut().enumerate() {
              *s = lut_sample(lut, row_base + (x0 + i + k) as f32 * dt);
            }
          }
          i += run;
          continue;
        }
        if cov == 0 {
          let run = count_eq_u8(&cov_row[i..n], 0);
          if let Some(out) = srcs.get_mut(i..i + run) {
            out.fill(0);
          }
          i += run;
          continue;
        }
        let t = row_base + (x0 + i) as f32 * dt;
        if let Some(s) = srcs.get_mut(i) {
          *s = src_px(cov, lut_sample(lut, t));
        }
        i += 1;
      }
    }
    GradientMapKind::Radial { sx, sy, inv_r } => {
      // Full-coverage runs (interiors; every mode-S span) go through
      // the 4-lane kernel — the post-span profile had this loop as
      // the single largest 720px cost (gradient_srcs 74 samples).
      // `dd` positions are computed as `dd0 + X·step` at absolute
      // column X in BOTH paths (not sequential adds): sub-ULP
      // different from the historical loop, corpus-gated like round 2.
      let (dd0x, dd0y) = (lx0 - sx, ly0 - sy);
      let n = srcs.len().min(cov_row.len());
      let mut i = 0usize;
      while i < n {
        let cov = cov_row.get(i).copied().unwrap_or(0);
        if cov == 255 {
          let run = count_eq_u8(&cov_row[i..n], 255);
          if run >= 4 {
            if let Some(out) = srcs.get_mut(i..i + run) {
              crate::simd::radial_lut_fill(out, lut, dd0x, dd0y, inv.a, inv.b, *inv_r, (x0 + i) as f32);
            }
            i += run;
            continue;
          }
          if let Some(out) = srcs.get_mut(i..i + run) {
            for (k, s) in out.iter_mut().enumerate() {
              let xf = (x0 + i + k) as f32;
              let ddx = dd0x + xf * inv.a;
              let ddy = dd0y + xf * inv.b;
              *s = lut_sample(lut, (ddx * ddx + ddy * ddy).sqrt() * inv_r);
            }
          }
          i += run;
          continue;
        }
        if cov == 0 {
          let run = count_eq_u8(&cov_row[i..n], 0);
          if let Some(out) = srcs.get_mut(i..i + run) {
            out.fill(0);
          }
          i += run;
          continue;
        }
        let xf = (x0 + i) as f32;
        let ddx = dd0x + xf * inv.a;
        let ddy = dd0y + xf * inv.b;
        if let Some(s) = srcs.get_mut(i) {
          let t = (ddx * ddx + ddy * ddy).sqrt() * inv_r;
          *s = src_px(cov, lut_sample(lut, t));
        }
        i += 1;
      }
    }
    GradientMapKind::Focal { fx, fy, dx, dy, a, r } => {
      if a.abs() < 1e-9 {
        srcs.fill(0); // callers assume every pixel was stored
        return;
      }
      let inv2a = 1.0 / (2.0 * a);
      // Same run-batched structure as the Radial arm; positions in
      // `g0 + X·step` form at absolute column X (corpus-gated).
      let (g0x, g0y) = (lx0 - fx, ly0 - fy);
      let n = srcs.len().min(cov_row.len());
      let mut i = 0usize;
      while i < n {
        let run = cov_row.get(i..).map(|c| c.iter().take_while(|&&v| v == 255).count()).unwrap_or(0);
        if run >= 16 {
          if let Some(out) = srcs.get_mut(i..i + run) {
            crate::simd::focal_lut_fill(out, lut, g0x, g0y, inv.a, inv.b, *dx, *dy, *a, inv2a, *r, (x0 + i) as f32);
          }
          i += run;
          continue;
        }
        let xf = (x0 + i) as f32;
        let gx = g0x + xf * inv.a;
        let gy = g0y + xf * inv.b;
        if let (Some(s), Some(&cov)) = (srcs.get_mut(i), cov_row.get(i)) {
          // Every pixel gets a store (transparent cases write 0)
          // so gradient_row's scratch stays dirty across rows.
          let mut v = 0u32;
          if cov != 0 {
            let b = 2.0 * (gx * dx + gy * dy);
            let gg = gx * gx + gy * gy;
            let det = b * b + 4.0 * a * gg;
            if det >= 0.0 {
              let sq = det.sqrt();
              let sroot = ((-b - sq) * inv2a).max((-b + sq) * inv2a);
              if r * sroot >= 0.0 {
                let c = lut_sample(lut, sroot);
                v = if cov == 255 { c } else { src_px(cov, c) };
              }
            }
          }
          *s = v;
        }
        i += 1;
      }
    }
  }
}

/// Coverage-scales a premultiplied LUT color: the s_* terms of
/// blend_gradient_px, packed.
#[inline(always)]
fn src_px(cov: u8, src: u32) -> u32 {
  let s_a0 = src >> 24;
  if s_a0 == 0 {
    return 0;
  }
  let covu = u32::from(cov);
  let s_rb = crate::simd::div255_round_pair(src & 0x00ff_00ff, covu);
  let s_ga_hi = crate::simd::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
  s_rb | s_ga_hi
}

/// Blends one coverage row of a gradient paint into `dst_row` (row `y`,
/// starting column `x0`) in a SINGLE fused pass: each source pixel's
/// coverage-scaled premultiplied color is computed (t/LUT stepping identical
/// to gradient_srcs) and immediately source-overed into `dst_row`, with NO
/// materialized src plane.
fn gradient_row(dst_row: &mut [u32], cov_row: &[u8], y: usize, x0: usize, lut: &[u32; GRADIENT_LUT_SIZE], map: &GradientMap, lut_opaque: bool) {
  let n = dst_row.len().min(cov_row.len());
  // Short rows: the tight per-pixel fused loop — no run scan, no runs long
  // enough to reach the batched SIMD kernels anyway. Keeping the 32px cutoff
  // for focal gradients preserves exact floating-point association with the
  // scalar quadratic solver.
  let min_len = if matches!(map.kind, GradientMapKind::Focal { .. }) { 32 } else { 8 };
  if n < min_len {
    let (Some(d), Some(c)) = (dst_row.get_mut(..n), cov_row.get(..n)) else {
      return;
    };
    gradient_row_scalar(d, c, y, x0, lut, map);
    return;
  }
  let (Some(d), Some(c)) = (dst_row.get_mut(..n), cov_row.get(..n)) else {
    return;
  };
  gradient_over(d, c, y, x0, lut, map, lut_opaque);
}

/// Blends all mode-S uniform-coverage gradient spans on one scanline `y`,
/// hoisting the row-constant gradient origin (`lx0`, `ly0`, `row_base`, `dt` /
/// `dd0` / `g0`) out of the per-span loop. Bit-exact with calling
/// [`gradient_span_uniform`] on each span.
fn gradient_row_spans(row_px: &mut [u32], row_spans: &[crate::cells::RowSpan], y: usize, lut: &[u32; GRADIENT_LUT_SIZE], map: &GradientMap, lut_opaque: bool) {
  let inv = map.inv;
  let yf = (y as i32) as f32 + 0.5;
  let lx0 = inv.a * 0.5 + inv.c * yf + inv.tx;
  let ly0 = inv.b * 0.5 + inv.d * yf + inv.ty;
  match &map.kind {
    GradientMapKind::Linear { sx, sy, dx, dy, inv_len_sq } => {
      let row_base = ((lx0 - sx) * dx + (ly0 - sy) * dy) * inv_len_sq;
      let dt = (inv.a * dx + inv.b * dy) * inv_len_sq;
      for &span in row_spans {
        let cov = span.cov();
        let len = span.len();
        if cov == 0 || len == 0 {
          continue;
        }
        let x0 = span.x0();
        let Some(dst_row) = row_px.get_mut(x0..x0.saturating_add(len)) else {
          continue;
        };
        if cov == 255 {
          let x0f = (x0 as i32) as f32;
          let last_x = x0f + (len.saturating_sub(1) as i32) as f32;
          let span_finite = (row_base + x0f * dt).is_finite() && (row_base + last_x * dt).is_finite();
          if lut_opaque && span_finite {
            crate::simd::linear_lut_fill(dst_row, lut, row_base, dt, x0f);
          } else {
            crate::simd::linear_lut_over(dst_row, lut, row_base, dt, x0f);
          }
        } else if len >= 16 {
          linear_lut_over_cov_wide(dst_row, lut, row_base, dt, x0, cov);
        } else {
          for (i, dst) in dst_row.iter_mut().enumerate() {
            let t = row_base + ((x0 + i) as i32) as f32 * dt;
            blend_gradient_px(dst, cov, lut_sample(lut, t));
          }
        }
      }
    }
    GradientMapKind::Radial { sx, sy, inv_r } => {
      let (dd0x, dd0y) = (lx0 - sx, ly0 - sy);
      for &span in row_spans {
        let cov = span.cov();
        let len = span.len();
        if cov == 0 || len == 0 {
          continue;
        }
        let x0 = span.x0();
        let Some(dst_row) = row_px.get_mut(x0..x0.saturating_add(len)) else {
          continue;
        };
        if cov == 255 {
          let x0f = (x0 as i32) as f32;
          if lut_opaque {
            crate::simd::radial_lut_fill(dst_row, lut, dd0x, dd0y, inv.a, inv.b, *inv_r, x0f);
          } else {
            crate::simd::radial_lut_over(dst_row, lut, dd0x, dd0y, inv.a, inv.b, *inv_r, x0f);
          }
        } else if len >= 16 {
          radial_lut_over_cov_wide(dst_row, lut, dd0x, dd0y, inv.a, inv.b, *inv_r, x0, cov);
        } else {
          for (i, dst) in dst_row.iter_mut().enumerate() {
            let xf = ((x0 + i) as i32) as f32;
            let ddx = dd0x + xf * inv.a;
            let ddy = dd0y + xf * inv.b;
            let t = (ddx * ddx + ddy * ddy).sqrt() * inv_r;
            blend_gradient_px(dst, cov, lut_sample(lut, t));
          }
        }
      }
    }
    GradientMapKind::Focal { fx, fy, dx, dy, a, r } => {
      if a.abs() < 1e-9 {
        return;
      }
      let inv2a = 1.0 / (2.0 * a);
      let (g0x, g0y) = (lx0 - fx, ly0 - fy);
      let opaque_fill_ok = lut_opaque && *a > 1e-9 && *r >= 0.0 && inv2a.is_finite() && g0x.is_finite() && g0y.is_finite() && inv.a.is_finite() && inv.b.is_finite() && dx.is_finite() && dy.is_finite();
      for &span in row_spans {
        let cov = span.cov();
        let len = span.len();
        if cov == 0 || len == 0 {
          continue;
        }
        let x0 = span.x0();
        let Some(dst_row) = row_px.get_mut(x0..x0.saturating_add(len)) else {
          continue;
        };
        if cov == 255 {
          let x0f = (x0 as i32) as f32;
          if opaque_fill_ok {
            crate::simd::focal_lut_fill(dst_row, lut, g0x, g0y, inv.a, inv.b, *dx, *dy, *a, inv2a, *r, x0f);
          } else {
            crate::simd::focal_lut_over(dst_row, lut, g0x, g0y, inv.a, inv.b, *dx, *dy, *a, inv2a, *r, x0f);
          }
        } else {
          for (i, dst) in dst_row.iter_mut().enumerate() {
            let xf = ((x0 + i) as i32) as f32;
            let gx = g0x + xf * inv.a;
            let gy = g0y + xf * inv.b;
            let b = 2.0 * (gx * dx + gy * dy);
            let gg = gx * gx + gy * gy;
            let det = b * b + 4.0 * a * gg;
            if det >= 0.0 {
              let sq = det.sqrt();
              let sroot = ((-b - sq) * inv2a).max((-b + sq) * inv2a);
              if r * sroot >= 0.0 {
                blend_gradient_px(dst, cov, lut_sample(lut, sroot));
              }
            }
          }
        }
      }
    }
  }
}

#[inline(never)]
fn linear_lut_over_cov_wide(dst_row: &mut [u32], lut: &[u32; GRADIENT_LUT_SIZE], row_base: f32, dt: f32, x0: usize, cov: u8) {
  let mut tmp = [0u32; 256];
  let len = dst_row.len();
  let mut off = 0usize;
  while off < len {
    let chunk = (len - off).min(tmp.len());
    if let (Some(dst_chunk), Some(src_chunk)) = (dst_row.get_mut(off..off + chunk), tmp.get_mut(..chunk)) {
      crate::simd::linear_lut_fill(src_chunk, lut, row_base, dt, ((x0 + off) as i32) as f32);
      crate::simd::composite_over_span(dst_chunk, src_chunk, u32::from(cov));
    }
    off += chunk;
  }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn radial_lut_over_cov_wide(dst_row: &mut [u32], lut: &[u32; GRADIENT_LUT_SIZE], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x0: usize, cov: u8) {
  let mut tmp = [0u32; 256];
  let len = dst_row.len();
  let mut off = 0usize;
  while off < len {
    let chunk = (len - off).min(tmp.len());
    if let (Some(dst_chunk), Some(src_chunk)) = (dst_row.get_mut(off..off + chunk), tmp.get_mut(..chunk)) {
      crate::simd::radial_lut_fill(src_chunk, lut, dd0x, dd0y, da, db, inv_r, ((x0 + off) as i32) as f32);
      crate::simd::composite_over_span(dst_chunk, src_chunk, u32::from(cov));
    }
    off += chunk;
  }
}

/// Blends a mode-S uniform-coverage gradient span directly. This is the
/// same math as `gradient_row` over a synthetic constant coverage row, but
/// full-coverage spans can jump straight to the fused LUT-over kernels and
/// partial spans avoid allocating/filling a temporary coverage slice.
fn gradient_span_uniform(dst_row: &mut [u32], cov: u8, y: usize, x0: usize, lut: &[u32; GRADIENT_LUT_SIZE], map: &GradientMap, lut_opaque: bool) {
  if cov == 0 || dst_row.is_empty() {
    return;
  }
  let inv = map.inv;
  let yf = (y as i32) as f32 + 0.5;
  let lx0 = inv.a * 0.5 + inv.c * yf + inv.tx;
  let ly0 = inv.b * 0.5 + inv.d * yf + inv.ty;
  match &map.kind {
    GradientMapKind::Linear { sx, sy, dx, dy, inv_len_sq } => {
      let row_base = ((lx0 - sx) * dx + (ly0 - sy) * dy) * inv_len_sq;
      let dt = (inv.a * dx + inv.b * dy) * inv_len_sq;
      if cov == 255 {
        let x0f = (x0 as i32) as f32;
        let last_x = x0f + (dst_row.len().saturating_sub(1) as i32) as f32;
        let span_finite = (row_base + x0f * dt).is_finite() && (row_base + last_x * dt).is_finite();
        if lut_opaque && span_finite {
          crate::simd::linear_lut_fill(dst_row, lut, row_base, dt, x0f);
        } else {
          crate::simd::linear_lut_over(dst_row, lut, row_base, dt, x0f);
        }
        return;
      }
      for (i, dst) in dst_row.iter_mut().enumerate() {
        let t = row_base + ((x0 + i) as i32) as f32 * dt;
        blend_gradient_px(dst, cov, lut_sample(lut, t));
      }
    }
    GradientMapKind::Radial { sx, sy, inv_r } => {
      let (dd0x, dd0y) = (lx0 - sx, ly0 - sy);
      if cov == 255 {
        let x0f = (x0 as i32) as f32;
        if lut_opaque {
          crate::simd::radial_lut_fill(dst_row, lut, dd0x, dd0y, inv.a, inv.b, *inv_r, x0f);
        } else {
          crate::simd::radial_lut_over(dst_row, lut, dd0x, dd0y, inv.a, inv.b, *inv_r, x0f);
        }
        return;
      }
      for (i, dst) in dst_row.iter_mut().enumerate() {
        let xf = ((x0 + i) as i32) as f32;
        let ddx = dd0x + xf * inv.a;
        let ddy = dd0y + xf * inv.b;
        let t = (ddx * ddx + ddy * ddy).sqrt() * inv_r;
        blend_gradient_px(dst, cov, lut_sample(lut, t));
      }
    }
    GradientMapKind::Focal { fx, fy, dx, dy, a, r } => {
      if a.abs() < 1e-9 {
        return;
      }
      let inv2a = 1.0 / (2.0 * a);
      let (g0x, g0y) = (lx0 - fx, ly0 - fy);
      if cov == 255 {
        let x0f = (x0 as i32) as f32;
        if lut_opaque && *a > 1e-9 && *r >= 0.0 && inv2a.is_finite() && g0x.is_finite() && g0y.is_finite() && inv.a.is_finite() && inv.b.is_finite() && dx.is_finite() && dy.is_finite() {
          crate::simd::focal_lut_fill(dst_row, lut, g0x, g0y, inv.a, inv.b, *dx, *dy, *a, inv2a, *r, x0f);
        } else {
          crate::simd::focal_lut_over(dst_row, lut, g0x, g0y, inv.a, inv.b, *dx, *dy, *a, inv2a, *r, x0f);
        }
        return;
      }
      for (i, dst) in dst_row.iter_mut().enumerate() {
        let xf = ((x0 + i) as i32) as f32;
        let gx = g0x + xf * inv.a;
        let gy = g0y + xf * inv.b;
        let b = 2.0 * (gx * dx + gy * dy);
        let gg = gx * gx + gy * gy;
        let det = b * b + 4.0 * a * gg;
        if det >= 0.0 {
          let sq = det.sqrt();
          let sroot = ((-b - sq) * inv2a).max((-b + sq) * inv2a);
          if r * sroot >= 0.0 {
            blend_gradient_px(dst, cov, lut_sample(lut, sroot));
          }
        }
      }
    }
  }
}

/// Clear-destination form of [`gradient_row_spans`]: hoists the row-constant
/// gradient origin out of the per-span loop and writes coverage-scaled source
/// pixels directly (zero stack `[0u8; 1024]` memset).
fn gradient_row_spans_clear(row_px: &mut [u32], row_spans: &[crate::cells::RowSpan], y: usize, lut: &[u32; GRADIENT_LUT_SIZE], map: &GradientMap) {
  let inv = map.inv;
  let yf = y as f32 + 0.5;
  let lx0 = inv.a * 0.5 + inv.c * yf + inv.tx;
  let ly0 = inv.b * 0.5 + inv.d * yf + inv.ty;
  match &map.kind {
    GradientMapKind::Linear { sx, sy, dx, dy, inv_len_sq } => {
      let row_base = ((lx0 - sx) * dx + (ly0 - sy) * dy) * inv_len_sq;
      let dt = (inv.a * dx + inv.b * dy) * inv_len_sq;
      for &span in row_spans {
        let cov = span.cov();
        let len = span.len();
        if cov == 0 || len == 0 {
          continue;
        }
        let x0 = span.x0();
        let Some(dst_row) = row_px.get_mut(x0..x0.saturating_add(len)) else {
          continue;
        };
        if cov == 255 {
          crate::simd::linear_lut_fill(dst_row, lut, row_base, dt, x0 as f32);
        } else {
          for (i, dst) in dst_row.iter_mut().enumerate() {
            let t = row_base + (x0 + i) as f32 * dt;
            *dst = src_px(cov, lut_sample(lut, t));
          }
        }
      }
    }
    GradientMapKind::Radial { sx, sy, inv_r } => {
      let (dd0x, dd0y) = (lx0 - sx, ly0 - sy);
      for &span in row_spans {
        let cov = span.cov();
        let len = span.len();
        if cov == 0 || len == 0 {
          continue;
        }
        let x0 = span.x0();
        let Some(dst_row) = row_px.get_mut(x0..x0.saturating_add(len)) else {
          continue;
        };
        if cov == 255 {
          crate::simd::radial_lut_fill(dst_row, lut, dd0x, dd0y, inv.a, inv.b, *inv_r, x0 as f32);
        } else {
          for (i, dst) in dst_row.iter_mut().enumerate() {
            let xf = (x0 + i) as f32;
            let ddx = dd0x + xf * inv.a;
            let ddy = dd0y + xf * inv.b;
            let t = (ddx * ddx + ddy * ddy).sqrt() * inv_r;
            *dst = src_px(cov, lut_sample(lut, t));
          }
        }
      }
    }
    GradientMapKind::Focal { fx, fy, dx, dy, a, r } => {
      if a.abs() < 1e-9 {
        return;
      }
      let inv2a = 1.0 / (2.0 * a);
      let (g0x, g0y) = (lx0 - fx, ly0 - fy);
      for &span in row_spans {
        let cov = span.cov();
        let len = span.len();
        if cov == 0 || len == 0 {
          continue;
        }
        let x0 = span.x0();
        let Some(dst_row) = row_px.get_mut(x0..x0.saturating_add(len)) else {
          continue;
        };
        if cov == 255 {
          crate::simd::focal_lut_fill(dst_row, lut, g0x, g0y, inv.a, inv.b, *dx, *dy, *a, inv2a, *r, x0 as f32);
        } else {
          for (i, dst) in dst_row.iter_mut().enumerate() {
            let xf = (x0 + i) as f32;
            let gx = g0x + xf * inv.a;
            let gy = g0y + xf * inv.b;
            let b = 2.0 * (gx * dx + gy * dy);
            let gg = gx * gx + gy * gy;
            let det = b * b + 4.0 * a * gg;
            let mut v = 0u32;
            if det >= 0.0 {
              let sq = det.sqrt();
              let sroot = ((-b - sq) * inv2a).max((-b + sq) * inv2a);
              if r * sroot >= 0.0 {
                v = src_px(cov, lut_sample(lut, sroot));
              }
            }
            *dst = v;
          }
        }
      }
    }
  }
}

/// Clear-destination form of [`gradient_span_uniform`].
fn gradient_span_uniform_clear(dst_row: &mut [u32], cov: u8, y: usize, x0: usize, lut: &[u32; GRADIENT_LUT_SIZE], map: &GradientMap) {
  if cov == 0 || dst_row.is_empty() {
    return;
  }
  let inv = map.inv;
  let yf = y as f32 + 0.5;
  let lx0 = inv.a * 0.5 + inv.c * yf + inv.tx;
  let ly0 = inv.b * 0.5 + inv.d * yf + inv.ty;
  match &map.kind {
    GradientMapKind::Linear { sx, sy, dx, dy, inv_len_sq } => {
      let row_base = ((lx0 - sx) * dx + (ly0 - sy) * dy) * inv_len_sq;
      let dt = (inv.a * dx + inv.b * dy) * inv_len_sq;
      if cov == 255 {
        crate::simd::linear_lut_fill(dst_row, lut, row_base, dt, x0 as f32);
      } else {
        for (i, dst) in dst_row.iter_mut().enumerate() {
          let t = row_base + (x0 + i) as f32 * dt;
          *dst = src_px(cov, lut_sample(lut, t));
        }
      }
    }
    GradientMapKind::Radial { sx, sy, inv_r } => {
      let (dd0x, dd0y) = (lx0 - sx, ly0 - sy);
      if cov == 255 {
        crate::simd::radial_lut_fill(dst_row, lut, dd0x, dd0y, inv.a, inv.b, *inv_r, x0 as f32);
      } else {
        for (i, dst) in dst_row.iter_mut().enumerate() {
          let xf = (x0 + i) as f32;
          let ddx = dd0x + xf * inv.a;
          let ddy = dd0y + xf * inv.b;
          let t = (ddx * ddx + ddy * ddy).sqrt() * inv_r;
          *dst = src_px(cov, lut_sample(lut, t));
        }
      }
    }
    GradientMapKind::Focal { fx, fy, dx, dy, a, r } => {
      if a.abs() < 1e-9 {
        return;
      }
      let inv2a = 1.0 / (2.0 * a);
      let (g0x, g0y) = (lx0 - fx, ly0 - fy);
      if cov == 255 {
        crate::simd::focal_lut_fill(dst_row, lut, g0x, g0y, inv.a, inv.b, *dx, *dy, *a, inv2a, *r, x0 as f32);
      } else {
        for (i, dst) in dst_row.iter_mut().enumerate() {
          let xf = (x0 + i) as f32;
          let gx = g0x + xf * inv.a;
          let gy = g0y + xf * inv.b;
          let b = 2.0 * (gx * dx + gy * dy);
          let gg = gx * gx + gy * gy;
          let det = b * b + 4.0 * a * gg;
          let mut v = 0u32;
          if det >= 0.0 {
            let sq = det.sqrt();
            let sroot = ((-b - sq) * inv2a).max((-b + sq) * inv2a);
            if r * sroot >= 0.0 {
              v = src_px(cov, lut_sample(lut, sroot));
            }
          }
          *dst = v;
        }
      }
    }
  }
}

/// Fused generate+blend of one gradient coverage row — the single-pass form
/// of `gradient_srcs` + `composite_over_span(k=255)`. Full-coverage runs
/// (>=16px, the bulk of gradient pixels) go through the fused `*_lut_over`
/// NEON kernels; partial-coverage and short-run pixels blend scalar via
/// `blend_gradient_px`. The per-pixel LUT math is byte-identical to
/// gradient_srcs (same segmentation-invariant `base + X·step` form), and the
/// blend is the identical integer source-over composite_over_span uses, so
/// the output matches the two-pass path bit-for-bit.
fn gradient_over(dst_row: &mut [u32], cov_row: &[u8], y: usize, x0: usize, lut: &[u32; GRADIENT_LUT_SIZE], map: &GradientMap, lut_opaque: bool) {
  let inv = map.inv;
  let yf = (y as i32) as f32 + 0.5;
  // Row origin: local coords at device column 0 (pixel-center x = 0.5) —
  // identical anchoring to gradient_srcs/gradient_row_scalar.
  let lx0 = inv.a * 0.5 + inv.c * yf + inv.tx;
  let ly0 = inv.b * 0.5 + inv.d * yf + inv.ty;
  match &map.kind {
    GradientMapKind::Linear { sx, sy, dx, dy, inv_len_sq } => {
      let n = dst_row.len().min(cov_row.len());
      let row_base = ((lx0 - sx) * dx + (ly0 - sy) * dy) * inv_len_sq;
      let dt = (inv.a * dx + inv.b * dy) * inv_len_sq;
      let mut i = 0usize;
      while i < n {
        let cov = cov_row.get(i).copied().unwrap_or(0);
        if cov == 255 {
          let run = count_eq_u8(&cov_row[i..n], 255);
          let j = i + run;
          if run >= 4 {
            if let Some(out) = dst_row.get_mut(i..j) {
              let x_start = ((x0 + i) as i32) as f32;
              let last_x = ((x0 + j - 1) as i32) as f32;
              if lut_opaque && (row_base + x_start * dt).is_finite() && (row_base + last_x * dt).is_finite() {
                crate::simd::linear_lut_fill(out, lut, row_base, dt, x_start);
              } else {
                crate::simd::linear_lut_over(out, lut, row_base, dt, x_start);
              }
            }
          } else if let Some(out) = dst_row.get_mut(i..j) {
            for (k, d) in out.iter_mut().enumerate() {
              let t = row_base + ((x0 + i + k) as i32) as f32 * dt;
              blend_gradient_px_full_cov(d, lut_sample(lut, t));
            }
          }
          i = j;
          continue;
        }
        if cov == 0 {
          i += count_eq_u8(&cov_row[i..n], 0);
          continue;
        }
        if let Some(d) = dst_row.get_mut(i) {
          let t = row_base + ((x0 + i) as i32) as f32 * dt;
          blend_gradient_px(d, cov, lut_sample(lut, t));
        }
        i += 1;
      }
    }
    GradientMapKind::Radial { sx, sy, inv_r } => {
      let (dd0x, dd0y) = (lx0 - sx, ly0 - sy);
      let n = dst_row.len().min(cov_row.len());
      let mut i = 0usize;
      while i < n {
        let cov = cov_row.get(i).copied().unwrap_or(0);
        if cov == 255 {
          let run = count_eq_u8(&cov_row[i..n], 255);
          let j = i + run;
          if run >= 4 {
            if let Some(out) = dst_row.get_mut(i..j) {
              let x_start = ((x0 + i) as i32) as f32;
              if lut_opaque {
                crate::simd::radial_lut_fill(out, lut, dd0x, dd0y, inv.a, inv.b, *inv_r, x_start);
              } else {
                crate::simd::radial_lut_over(out, lut, dd0x, dd0y, inv.a, inv.b, *inv_r, x_start);
              }
            }
          } else if let Some(out) = dst_row.get_mut(i..j) {
            for (k, d) in out.iter_mut().enumerate() {
              let xf = ((x0 + i + k) as i32) as f32;
              let ddx = dd0x + xf * inv.a;
              let ddy = dd0y + xf * inv.b;
              let t = (ddx * ddx + ddy * ddy).sqrt() * inv_r;
              blend_gradient_px_full_cov(d, lut_sample(lut, t));
            }
          }
          i = j;
          continue;
        }
        if cov == 0 {
          i += count_eq_u8(&cov_row[i..n], 0);
          continue;
        }
        if let Some(d) = dst_row.get_mut(i) {
          let xf = ((x0 + i) as i32) as f32;
          let ddx = dd0x + xf * inv.a;
          let ddy = dd0y + xf * inv.b;
          let t = (ddx * ddx + ddy * ddy).sqrt() * inv_r;
          blend_gradient_px(d, cov, lut_sample(lut, t));
        }
        i += 1;
      }
    }
    GradientMapKind::Focal { fx, fy, dx, dy, a, r } => {
      if a.abs() < 1e-9 {
        return; // gradient_srcs fills 0 (all transparent) → dst untouched
      }
      let inv2a = 1.0 / (2.0 * a);
      let (g0x, g0y) = (lx0 - fx, ly0 - fy);
      let opaque_fill_ok = lut_opaque && *a > 1e-9 && *r >= 0.0 && inv2a.is_finite() && g0x.is_finite() && g0y.is_finite() && inv.a.is_finite() && inv.b.is_finite() && dx.is_finite() && dy.is_finite();
      let n = dst_row.len().min(cov_row.len());
      let mut i = 0usize;
      while i < n {
        let cov = cov_row.get(i).copied().unwrap_or(0);
        if cov == 255 {
          let run = count_eq_u8(&cov_row[i..n], 255);
          let j = i + run;
          if run >= 8 {
            if let Some(out) = dst_row.get_mut(i..j) {
              let x0f = ((x0 + i) as i32) as f32;
              if opaque_fill_ok {
                crate::simd::focal_lut_fill(out, lut, g0x, g0y, inv.a, inv.b, *dx, *dy, *a, inv2a, *r, x0f);
              } else {
                crate::simd::focal_lut_over(out, lut, g0x, g0y, inv.a, inv.b, *dx, *dy, *a, inv2a, *r, x0f);
              }
            }
          } else if let Some(out) = dst_row.get_mut(i..j) {
            for (k, d) in out.iter_mut().enumerate() {
              let xf = ((x0 + i + k) as i32) as f32;
              let gx = g0x + xf * inv.a;
              let gy = g0y + xf * inv.b;
              let b = 2.0 * (gx * dx + gy * dy);
              let gg = gx * gx + gy * gy;
              let det = b * b + 4.0 * a * gg;
              if det >= 0.0 {
                let sq = det.sqrt();
                let sroot = ((-b - sq) * inv2a).max((-b + sq) * inv2a);
                if r * sroot >= 0.0 {
                  blend_gradient_px_full_cov(d, lut_sample(lut, sroot));
                }
              }
            }
          }
          i = j;
          continue;
        }
        if cov == 0 {
          i += count_eq_u8(&cov_row[i..n], 0);
          continue;
        }
        if let Some(d) = dst_row.get_mut(i) {
          let xf = ((x0 + i) as i32) as f32;
          let gx = g0x + xf * inv.a;
          let gy = g0y + xf * inv.b;
          let b = 2.0 * (gx * dx + gy * dy);
          let gg = gx * gx + gy * gy;
          let det = b * b + 4.0 * a * gg;
          if det >= 0.0 {
            let sq = det.sqrt();
            let sroot = ((-b - sq) * inv2a).max((-b + sq) * inv2a);
            if r * sroot >= 0.0 {
              blend_gradient_px(d, cov, lut_sample(lut, sroot));
            }
          }
        }
        i += 1;
      }
    }
  }
}

/// Fused scalar row blend (short rows; also the reference form for
/// gradient_srcs' batched kernels).
fn gradient_row_scalar(dst_row: &mut [u32], cov_row: &[u8], y: usize, x0: usize, lut: &[u32; GRADIENT_LUT_SIZE], map: &GradientMap) {
  let inv = map.inv;
  let yf = (y as i32) as f32 + 0.5;
  // Row origin at device column 0 (pixel-center x = 0.5). Positions are
  // anchored to the ABSOLUTE device column X = x0 + i and computed as one
  // rounded `base + X·step` per pixel — identical to gradient_srcs, so a
  // pixel's bits are the same via this short-row path, the batched
  // kernels, or any span/row segmentation (segmentation-invariant).
  let lx0 = inv.a * 0.5 + inv.c * yf + inv.tx;
  let ly0 = inv.b * 0.5 + inv.d * yf + inv.ty;
  match &map.kind {
    GradientMapKind::Linear { sx, sy, dx, dy, inv_len_sq } => {
      let row_base = ((lx0 - sx) * dx + (ly0 - sy) * dy) * inv_len_sq;
      let dt = (inv.a * dx + inv.b * dy) * inv_len_sq;
      for (i, (dst, &cov)) in dst_row.iter_mut().zip(cov_row.iter()).enumerate() {
        if cov == 255 {
          let t = row_base + ((x0 + i) as i32) as f32 * dt;
          blend_gradient_px_full_cov(dst, lut_sample(lut, t));
        } else if cov != 0 {
          let t = row_base + ((x0 + i) as i32) as f32 * dt;
          blend_gradient_px(dst, cov, lut_sample(lut, t));
        }
      }
    }
    GradientMapKind::Radial { sx, sy, inv_r } => {
      let (dd0x, dd0y) = (lx0 - sx, ly0 - sy);
      for (i, (dst, &cov)) in dst_row.iter_mut().zip(cov_row.iter()).enumerate() {
        if cov != 0 {
          let xf = ((x0 + i) as i32) as f32;
          let ddx = dd0x + xf * inv.a;
          let ddy = dd0y + xf * inv.b;
          let t = (ddx * ddx + ddy * ddy).sqrt() * inv_r;
          if cov == 255 {
            blend_gradient_px_full_cov(dst, lut_sample(lut, t));
          } else {
            blend_gradient_px(dst, cov, lut_sample(lut, t));
          }
        }
      }
    }
    GradientMapKind::Focal { fx, fy, dx, dy, a, r } => {
      if a.abs() < 1e-9 {
        return; // rlottie: vIsZero(a) → transparent
      }
      let inv2a = 1.0 / (2.0 * a);
      let (g0x, g0y) = (lx0 - fx, ly0 - fy);
      for (i, (dst, &cov)) in dst_row.iter_mut().zip(cov_row.iter()).enumerate() {
        if cov != 0 {
          let xf = ((x0 + i) as i32) as f32;
          let gx = g0x + xf * inv.a;
          let gy = g0y + xf * inv.b;
          let b = 2.0 * (gx * dx + gy * dy);
          let gg = gx * gx + gy * gy;
          let det = b * b + 4.0 * a * gg;
          if det >= 0.0 {
            let sq = det.sqrt();
            let s = ((-b - sq) * inv2a).max((-b + sq) * inv2a);
            if r * s >= 0.0 {
              blend_gradient_px(dst, cov, lut_sample(lut, s));
            }
          }
        }
      }
    }
  }
}

/// Clamped LUT sample at gradient position `t`. Non-finite `t` (degenerate
/// transform, focal edge cases) yields transparent, like the old NaN skip.
#[inline(always)]
fn lut_sample(lut: &[u32; GRADIENT_LUT_SIZE], t: f32) -> u32 {
  if !t.is_finite() {
    return 0;
  }
  let t = if t > 0.0 { t } else { 0.0 };
  let t = if t < 1.0 { t } else { 1.0 };
  // SAFETY: `t` is finite and clamped into `[0.0, 1.0]`, so
  // `t * (GRADIENT_LUT_SIZE - 1) + 0.5 ∈ [0.5, 1023.5] ⊂ (i32::MIN, i32::MAX)`.
  #[allow(unsafe_code)]
  let idx = unsafe { (t * (GRADIENT_LUT_SIZE - 1) as f32 + 0.5).to_int_unchecked::<i32>() } as usize;
  lut.get(idx & (GRADIENT_LUT_SIZE - 1)).copied().unwrap_or(0)
}

/// Full-coverage premultiplied source-over of one gradient pixel (`cov == 255`).
#[inline(always)]
fn blend_gradient_px_full_cov(dst: &mut u32, src: u32) {
  let s_a = src >> 24;
  if s_a == 0 {
    return;
  }
  if s_a == 255 {
    *dst = src;
    return;
  }
  *dst = crate::simd::blend_over_premult_swar(*dst, src & 0x00ff_00ff, src & 0xff00_ff00, 256 - s_a);
}

/// Coverage-modulated premultiplied source-over of one gradient pixel.
#[inline(always)]
fn blend_gradient_px(dst: &mut u32, cov: u8, src: u32) {
  let s_a0 = src >> 24;
  if s_a0 == 0 {
    return;
  }
  let covu = u32::from(cov);
  let s_rb = crate::simd::div255_round_pair(src & 0x00ff_00ff, covu);
  let s_ga_hi = crate::simd::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
  let s_a = s_ga_hi >> 24;
  *dst = crate::simd::blend_over_premult_swar(*dst, s_rb, s_ga_hi, 256 - s_a);
}

#[cfg(test)]
#[path = "tests/gradient.rs"]
mod tests;
