//! Geometry: shape → device-space polygons (flattened cubic beziers).
//!
//! v0 uses uniform flattening with a segment count derived from the control
//! polygon length in device space; the adaptive/scale-aware flattener comes
//! with the quality/perf phases.

#[cfg(not(feature = "std"))]
use crate::compat::FloatExt as _;
use crate::math::{Mat2x3, Vec2};
use crate::model::PathData;
use alloc::vec;
use alloc::vec::Vec;

/// One closed (or open) contour as a device-space polyline.
#[derive(Debug, Clone, Default)]
pub(crate) struct Contour {
  pub points: Vec<Vec2>,
  /// Per-point provenance: `true` = authored path vertex (anchor),
  /// `false` = point inserted by curve flattening. EMPTY means every
  /// point is an anchor (polylines built from straight segments).
  /// FreeType strokes curves directly and rounds cusps INSIDE a curve
  /// while applying the real line join at authored corners — the stroker
  /// needs this distinction (GameEmoji impact spikes vs Froggo cusps).
  pub anchors: Vec<bool>,
  /// Inverse LINEAR part (a,b,c,d — no translation; deltas only) of the
  /// matrix this contour was flattened with. Trim/dash arclength must be
  /// measured in the shape's LOCAL space (rlottie trims localPath():
  /// under non-uniform scale, device fractions diverge — HalloweenTeam /
  /// HandDrawn / SpookyLetters BROKEN family). None = measure in device
  /// space (repeater copies, synthetic contours).
  pub inv_lin: Option<[f32; 4]>,
}

/// Circle-from-cubics constant.
const KAPPA: f32 = 0.552_284_8;

/// Max line segments a single cubic can flatten to.
pub(crate) const MAX_SEGS: usize = 128;

/// Segment length as rlottie measures it (VLine::length, vline.h):
/// `max(|dx|,|dy|) + 0.375·min(|dx|,|dy|)` — a fast non-Euclidean hypot
/// (exact at 0°/90°, +6.8% near 20.5°, −2.7% at 45°; ~+4% around a circle).
/// Dash and trim boundaries must be placed with THIS metric or they drift
/// visibly out of phase with rlottie along curves. Geometry itself
/// (flattening, stroking) stays Euclidean.
#[inline(always)]
pub(crate) fn seg_len_rlottie(dx: f32, dy: f32) -> f32 {
  let (ax, ay) = (dx.abs(), dy.abs());
  if ax > ay {
    ax + 0.375 * ay
  } else {
    ay + 0.375 * ax
  }
}

#[inline(always)]
fn fmax_fast(a: f32, b: f32) -> f32 {
  if a > b { a } else { b }
}

#[inline(always)]
fn cubic_segments_with_coeff(p0: Vec2, c1: Vec2, c2: Vec2, p1: Vec2, coefficient: f32) -> usize {
  let d2a = fmax_fast((p0.x - 2.0 * c1.x + c2.x).abs(), (p0.y - 2.0 * c1.y + c2.y).abs());
  let d2b = fmax_fast((c1.x - 2.0 * c2.x + p1.x).abs(), (c1.y - 2.0 * c2.y + p1.y).abs());
  let m_norm = fmax_fast(d2a, d2b);
  let m_scaled = m_norm * coefficient;
  if !(m_scaled > 1.0) {
    return 1;
  }
  if m_scaled <= 4.0 {
    return 2;
  }
  if m_scaled <= 9.0 {
    return 3;
  }
  if m_scaled <= 16.0 {
    return 4;
  }
  let s = m_scaled.sqrt();
  if s >= MAX_SEGS as f32 {
    return MAX_SEGS;
  }
  let i = s as i32;
  (i + i32::from(s > i as f32)) as usize
}

pub(crate) fn cubic_segments(p0: Vec2, c1: Vec2, c2: Vec2, p1: Vec2, tolerance: f32) -> usize {
  // Wang's error-bounded uniform flattening: for n segments the worst-case
  // sagitta bound is 0.75·M/n², so n = ceil(sqrt((0.75 / tol) · M)).
  let coefficient = 0.75 / tolerance.clamp(0.01, 4.0);
  cubic_segments_with_coeff(p0, c1, c2, p1, coefficient)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[allow(clippy::too_many_arguments, unsafe_code)]
/// # Safety
///
/// SSE2 must be available (statically guaranteed by the `target_feature = "sse2"` cfg gate on this item);
/// `dst` must be valid for writes of `rem & !3` `Vec2`s.
unsafe fn eval_cubic_sse2_loop(
  mut dst: *mut Vec2,
  mut rem: usize,
  mut t: f32,
  step: f32,
  ax: f32,
  bx: f32,
  cx: f32,
  dx: f32,
  ay: f32,
  by: f32,
  cy: f32,
  dy: f32,
) -> (usize, f32) {
  use core::arch::x86_64::{_mm_add_ps, _mm_mul_ps, _mm_set1_ps, _mm_setr_ps, _mm_storeu_ps, _mm_unpackhi_ps, _mm_unpacklo_ps};
  let mut written = 0usize;
  // SAFETY: SSE2 is statically enabled via `target_feature = "sse2"`; caller
  // guarantees `dst` has space for at least `rem` `#[repr(C)] Vec2`s (8 f32s per 4 points).
  unsafe {
    let axv = _mm_set1_ps(ax);
    let bxv = _mm_set1_ps(bx);
    let cxv = _mm_set1_ps(cx);
    let dxv = _mm_set1_ps(dx);
    let ayv = _mm_set1_ps(ay);
    let byv = _mm_set1_ps(by);
    let cyv = _mm_set1_ps(cy);
    let dyv = _mm_set1_ps(dy);
    let step4 = _mm_set1_ps(step * 4.0);
    let mut tv = _mm_setr_ps(t, t + step, t + 2.0 * step, t + 3.0 * step);
    while rem >= 4 {
      let x = _mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(axv, tv), bxv), tv), cxv), tv), dxv);
      let y = _mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(ayv, tv), byv), tv), cyv), tv), dyv);
      let xy01 = _mm_unpacklo_ps(x, y);
      let xy23 = _mm_unpackhi_ps(x, y);
      let p = dst.cast::<f32>();
      _mm_storeu_ps(p, xy01);
      _mm_storeu_ps(p.add(4), xy23);
      dst = dst.add(4);
      tv = _mm_add_ps(tv, step4);
      t += 4.0 * step;
      written += 4;
      rem -= 4;
    }
  }
  (written, t)
}

#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code, clippy::too_many_arguments)]
/// # Safety
///
/// The running CPU must support AVX2 (callers check `crate::simd::use_avx2()`); `dst` must be valid for
/// writes of `rem & !7` `Vec2`s.
unsafe fn eval_cubic_avx2_loop(
  mut dst: *mut Vec2,
  mut rem: usize,
  mut t: f32,
  step: f32,
  ax: f32,
  bx: f32,
  cx: f32,
  dx: f32,
  ay: f32,
  by: f32,
  cy: f32,
  dy: f32,
) -> (usize, f32) {
  use core::arch::x86_64::{_mm256_add_ps, _mm256_mul_ps, _mm256_permute2f128_ps, _mm256_set1_ps, _mm256_setr_ps, _mm256_storeu_ps, _mm256_unpackhi_ps, _mm256_unpacklo_ps};
  let mut written = 0usize;
  // SAFETY: Caller verified AVX2 via CPUID and guarantees `dst` has space for
  // at least `rem` `#[repr(C)] Vec2`s (16 f32s per 8 points).
  unsafe {
    let axv = _mm256_set1_ps(ax);
    let bxv = _mm256_set1_ps(bx);
    let cxv = _mm256_set1_ps(cx);
    let dxv = _mm256_set1_ps(dx);
    let ayv = _mm256_set1_ps(ay);
    let byv = _mm256_set1_ps(by);
    let cyv = _mm256_set1_ps(cy);
    let dyv = _mm256_set1_ps(dy);
    let step8 = _mm256_set1_ps(step * 8.0);
    let mut tv = _mm256_setr_ps(
      t,
      t + step,
      t + 2.0 * step,
      t + 3.0 * step,
      t + 4.0 * step,
      t + 5.0 * step,
      t + 6.0 * step,
      t + 7.0 * step,
    );
    while rem >= 8 {
      let x = _mm256_add_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(axv, tv), bxv), tv), cxv), tv), dxv);
      let y = _mm256_add_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(ayv, tv), byv), tv), cyv), tv), dyv);
      let lo = _mm256_unpacklo_ps(x, y);
      let hi = _mm256_unpackhi_ps(x, y);
      let p0123 = _mm256_permute2f128_ps::<0x20>(lo, hi);
      let p4567 = _mm256_permute2f128_ps::<0x31>(lo, hi);
      let p = dst.cast::<f32>();
      _mm256_storeu_ps(p, p0123);
      _mm256_storeu_ps(p.add(8), p4567);
      dst = dst.add(8);
      tv = _mm256_add_ps(tv, step8);
      t += 8.0 * step;
      written += 8;
      rem -= 8;
    }
  }
  (written, t)
}

/// 4-wide NEON Horner-form FMA cubic evaluation loop (`3 fmla` per axis +
/// direct `st2` interleave into `#[repr(C)] Vec2` output).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
#[allow(clippy::too_many_arguments, unsafe_code)]
///
/// # Safety
///
/// NEON must be available (architecturally mandatory on aarch64); `dst` must be valid for writes of `rem &
/// !3` `Vec2`s.
unsafe fn eval_cubic_neon_loop(mut dst: *mut Vec2, mut rem: usize, mut t: f32, step: f32, ax: f32, bx: f32, cx: f32, dx: f32, ay: f32, by: f32, cy: f32, dy: f32) -> (usize, f32) {
  use core::arch::aarch64::{float32x4x2_t, vaddq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vst2q_f32};
  let axv = vdupq_n_f32(ax);
  let bxv = vdupq_n_f32(bx);
  let cxv = vdupq_n_f32(cx);
  let dxv = vdupq_n_f32(dx);
  let ayv = vdupq_n_f32(ay);
  let byv = vdupq_n_f32(by);
  let cyv = vdupq_n_f32(cy);
  let dyv = vdupq_n_f32(dy);
  let step4 = vdupq_n_f32(step * 4.0);
  let t_init = [t, t + step, t + 2.0 * step, t + 3.0 * step];
  let mut written = 0usize;
  // SAFETY: Caller guarantees `dst` has space for at least `rem` `#[repr(C)] Vec2`s (8 f32s per 4 points).
  unsafe {
    let mut tv = vld1q_f32(t_init.as_ptr());
    while rem >= 4 {
      let x = vfmaq_f32(dxv, tv, vfmaq_f32(cxv, tv, vfmaq_f32(bxv, tv, axv)));
      let y = vfmaq_f32(dyv, tv, vfmaq_f32(cyv, tv, vfmaq_f32(byv, tv, ayv)));
      vst2q_f32(dst.cast::<f32>(), float32x4x2_t(x, y));
      dst = dst.add(4);
      tv = vaddq_f32(tv, step4);
      t += 4.0 * step;
      written += 4;
      rem -= 4;
    }
  }
  (written, t)
}

/// 4-wide WASM `simd128` Horner-form cubic evaluation loop + interleave store
/// into `#[repr(C)] Vec2` output (matches `eval_cubic_sse2_loop`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[allow(clippy::too_many_arguments, unsafe_code)]
///
/// # Safety
///
/// `simd128` must be available (statically guaranteed by the `target_feature = "simd128"` cfg gate on this
/// item); `dst` must be valid for writes of `rem & !3` `Vec2`s.
unsafe fn eval_cubic_wasm_loop(
  mut dst: *mut Vec2,
  mut rem: usize,
  mut t: f32,
  step: f32,
  ax: f32,
  bx: f32,
  cx: f32,
  dx: f32,
  ay: f32,
  by: f32,
  cy: f32,
  dy: f32,
) -> (usize, f32) {
  use core::arch::wasm32::{f32x4, f32x4_add, f32x4_mul, f32x4_splat, i32x4_shuffle, v128, v128_store};
  let axv = f32x4_splat(ax);
  let bxv = f32x4_splat(bx);
  let cxv = f32x4_splat(cx);
  let dxv = f32x4_splat(dx);
  let ayv = f32x4_splat(ay);
  let byv = f32x4_splat(by);
  let cyv = f32x4_splat(cy);
  let dyv = f32x4_splat(dy);
  let mut written = 0usize;
  // SAFETY: `simd128` is statically enabled via `target_feature = "simd128"`; caller
  // guarantees `dst` has space for at least `rem` `#[repr(C)] Vec2`s (8 f32s per 4 points).
  unsafe {
    while rem >= 4 {
      // Advance `t` with identical scalar `t += step` rounding so every lane matches
      // the scalar Horner loop bit-for-bit.
      let t0 = t;
      let t1 = t0 + step;
      let t2 = t1 + step;
      let t3 = t2 + step;
      t = t3 + step;
      let tv = f32x4(t0, t1, t2, t3);
      let x = f32x4_add(f32x4_mul(f32x4_add(f32x4_mul(f32x4_add(f32x4_mul(axv, tv), bxv), tv), cxv), tv), dxv);
      let y = f32x4_add(f32x4_mul(f32x4_add(f32x4_mul(f32x4_add(f32x4_mul(ayv, tv), byv), tv), cyv), tv), dyv);
      let xy01 = i32x4_shuffle::<0, 4, 1, 5>(x, y);
      let xy23 = i32x4_shuffle::<2, 6, 3, 7>(x, y);
      v128_store(dst.cast::<v128>(), xy01);
      v128_store(dst.add(2).cast::<v128>(), xy23);
      dst = dst.add(4);
      written += 4;
      rem -= 4;
    }
  }
  (written, t)
}

/// Bit-exact WASM `simd128` affine point transform (2 `Vec2`s per `f32x4`,
/// identical rounding order to `Mat2x3::apply` when `m.is_affine()`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub(crate) fn transform_points_affine_wasm(pts: &[Vec2], m: &Mat2x3) -> Vec<Vec2> {
  use core::arch::wasm32::{f32x4, f32x4_add, f32x4_mul, i32x4_shuffle, v128, v128_load, v128_store};
  let n = pts.len();
  let mut out = Vec::with_capacity(n);
  if n == 0 {
    return out;
  }
  let mab = f32x4(m.a, m.b, m.a, m.b);
  let mcd = f32x4(m.c, m.d, m.c, m.d);
  let mtxy = f32x4(m.tx, m.ty, m.tx, m.ty);
  let src_ptr = pts.as_ptr();
  let dst_ptr = out.as_mut_ptr();
  let mut i = 0usize;
  // SAFETY: `out` has capacity `n`, `Vec2` is `#[repr(C)] { x: f32, y: f32 }` (8 bytes),
  // and every `i + 2 <= n` reads/writes 16 bytes strictly in bounds before `set_len(n)`.
  #[allow(unsafe_code)]
  unsafe {
    while i + 2 <= n {
      let v = v128_load(src_ptr.add(i).cast::<v128>());
      let px = i32x4_shuffle::<0, 0, 2, 2>(v, v);
      let py = i32x4_shuffle::<1, 1, 3, 3>(v, v);
      let res = f32x4_add(f32x4_add(f32x4_mul(mab, px), f32x4_mul(mcd, py)), mtxy);
      v128_store(dst_ptr.add(i).cast::<v128>(), res);
      i += 2;
    }
    if i < n {
      let p = *src_ptr.add(i);
      dst_ptr.add(i).write(Vec2::new(m.a * p.x + m.c * p.y + m.tx, m.b * p.x + m.d * p.y + m.ty));
    }
    out.set_len(n);
  }
  out
}

#[inline]
fn flatten_cubic_with_coeff<const NEED_ANCHORS: bool>(out: &mut Vec<Vec2>, anchors: &mut Vec<bool>, p0: Vec2, c1: Vec2, c2: Vec2, p1: Vec2, coefficient: f32) {
  let n = cubic_segments_with_coeff(p0, c1, c2, p1, coefficient);
  if n == 1 {
    out.push(p1);
    if NEED_ANCHORS {
      anchors.push(true);
    }
    return;
  }
  if n == 2 {
    // Midpoint `t = 0.5`: `0.125*(p0 + p1) + 0.375*(c1 + c2)` — zero `fdiv`, zero loop.
    let mid = Vec2::new(0.125 * (p0.x + p1.x) + 0.375 * (c1.x + c2.x), 0.125 * (p0.y + p1.y) + 0.375 * (c1.y + c2.y));
    out.reserve(2);
    let base = out.len();
    // SAFETY: `out.reserve(2)` guarantees `base + 2 <= out.capacity()`.
    #[allow(unsafe_code)]
    unsafe {
      let dst = out.as_mut_ptr().add(base);
      dst.write(mid);
      dst.add(1).write(p1);
      out.set_len(base + 2);
    }
    if NEED_ANCHORS {
      anchors.reserve(2);
      let ab = anchors.len();
      // SAFETY: `anchors.reserve(2)` guarantees `ab + 2 <= anchors.capacity()`.
      #[allow(unsafe_code)]
      unsafe {
        let ap = anchors.as_mut_ptr().add(ab);
        ap.write(false);
        ap.add(1).write(true);
        anchors.set_len(ab + 2);
      }
    }
    return;
  }
  if n == 3 {
    // Exact Bernstein weights at `t = 1/3, 2/3` — zero Horner setup, zero loop.
    const INV27: f32 = 1.0 / 27.0;
    let q1 = Vec2::new(
      (8.0 * p0.x + 12.0 * c1.x + 6.0 * c2.x + p1.x) * INV27,
      (8.0 * p0.y + 12.0 * c1.y + 6.0 * c2.y + p1.y) * INV27,
    );
    let q2 = Vec2::new(
      (p0.x + 6.0 * c1.x + 12.0 * c2.x + 8.0 * p1.x) * INV27,
      (p0.y + 6.0 * c1.y + 12.0 * c2.y + 8.0 * p1.y) * INV27,
    );
    out.reserve(3);
    let base = out.len();
    // SAFETY: `out.reserve(3)` guarantees `base + 3 <= out.capacity()`.
    #[allow(unsafe_code)]
    unsafe {
      let dst = out.as_mut_ptr().add(base);
      dst.write(q1);
      dst.add(1).write(q2);
      dst.add(2).write(p1);
      out.set_len(base + 3);
    }
    if NEED_ANCHORS {
      anchors.reserve(3);
      let ab = anchors.len();
      // SAFETY: `anchors.reserve(3)` guarantees `ab + 3 <= anchors.capacity()`.
      #[allow(unsafe_code)]
      unsafe {
        let ap = anchors.as_mut_ptr().add(ab);
        ap.write(false);
        ap.add(1).write(false);
        ap.add(2).write(true);
        anchors.set_len(ab + 3);
      }
    }
    return;
  }
  if n == 4 {
    // Exact Bernstein weights at `t = 1/4, 1/2, 3/4` (exact powers of two).
    const INV64: f32 = 1.0 / 64.0;
    let q1 = Vec2::new(
      (27.0 * (p0.x + c1.x) + 9.0 * c2.x + p1.x) * INV64,
      (27.0 * (p0.y + c1.y) + 9.0 * c2.y + p1.y) * INV64,
    );
    let q2 = Vec2::new(0.125 * (p0.x + p1.x) + 0.375 * (c1.x + c2.x), 0.125 * (p0.y + p1.y) + 0.375 * (c1.y + c2.y));
    let q3 = Vec2::new(
      (p0.x + 9.0 * c1.x + 27.0 * (c2.x + p1.x)) * INV64,
      (p0.y + 9.0 * c1.y + 27.0 * (c2.y + p1.y)) * INV64,
    );
    out.reserve(4);
    let base = out.len();
    // SAFETY: `out.reserve(4)` guarantees `base + 4 <= out.capacity()`.
    #[allow(unsafe_code)]
    unsafe {
      let dst = out.as_mut_ptr().add(base);
      dst.write(q1);
      dst.add(1).write(q2);
      dst.add(2).write(q3);
      dst.add(3).write(p1);
      out.set_len(base + 4);
    }
    if NEED_ANCHORS {
      anchors.reserve(4);
      let ab = anchors.len();
      // SAFETY: `anchors.reserve(4)` guarantees `ab + 4 <= anchors.capacity()`.
      #[allow(unsafe_code)]
      unsafe {
        let ap = anchors.as_mut_ptr().add(ab);
        ap.cast::<u32>().write_unaligned(u32::from_ne_bytes([0, 0, 0, 1]));
        anchors.set_len(ab + 4);
      }
    }
    return;
  }
  const INV_SEGS: [f32; 17] = [
    0.0,
    1.0,
    0.5,
    1.0 / 3.0,
    0.25,
    0.2,
    1.0 / 6.0,
    1.0 / 7.0,
    0.125,
    1.0 / 9.0,
    0.1,
    1.0 / 11.0,
    1.0 / 12.0,
    1.0 / 13.0,
    1.0 / 14.0,
    1.0 / 15.0,
    0.0625,
  ];
  let count = n - 1;
  let step = if n < INV_SEGS.len() { INV_SEGS[n] } else { 1.0 / (n as i32) as f32 };
  let mut t = step;
  #[allow(unused_mut)]
  let mut rem = count;
  // Horner polynomial coefficients: `((a*t + b)*t + c)*t + d`.
  let ax = -p0.x + 3.0 * (c1.x - c2.x) + p1.x;
  let bx = 3.0 * (p0.x - 2.0 * c1.x + c2.x);
  let cx = 3.0 * (c1.x - p0.x);
  let dx = p0.x;
  let ay = -p0.y + 3.0 * (c1.y - c2.y) + p1.y;
  let by = 3.0 * (p0.y - 2.0 * c1.y + c2.y);
  let cy = 3.0 * (c1.y - p0.y);
  let dy = p0.y;
  // Reserve once for all `n = count + 1` points to eliminate per-point capacity
  // checks inside the curve evaluation loops.
  out.reserve(n);
  let base_len = out.len();
  let mut written = 0usize;
  let dst = out.as_mut_ptr();
  // SAFETY: `out.reserve(n)` guarantees `base_len + n <= out.capacity()`, and
  // we write exactly `count + 1 == n` initialized `Vec2`s before `set_len`.
  #[allow(unsafe_code)]
  unsafe {
    #[cfg(all(feature = "cpu", target_arch = "x86_64"))]
    if rem >= 8 && crate::simd::use_avx2() {
      let (done, next_t) = eval_cubic_avx2_loop(dst.add(base_len + written), rem, t, step, ax, bx, cx, dx, ay, by, cy, dy);
      written += done;
      rem -= done;
      t = next_t;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if rem >= 4 {
      let (done, next_t) = eval_cubic_sse2_loop(dst.add(base_len + written), rem, t, step, ax, bx, cx, dx, ay, by, cy, dy);
      written += done;
      rem -= done;
      t = next_t;
    }
    #[cfg(target_arch = "aarch64")]
    if rem >= 4 {
      let (done, next_t) = eval_cubic_neon_loop(dst.add(base_len + written), rem, t, step, ax, bx, cx, dx, ay, by, cy, dy);
      written += done;
      rem -= done;
      t = next_t;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if rem >= 4 {
      let (done, next_t) = eval_cubic_wasm_loop(dst.add(base_len + written), rem, t, step, ax, bx, cx, dx, ay, by, cy, dy);
      written += done;
      rem -= done;
      t = next_t;
    }
    for _ in 0..rem {
      let x = ((ax * t + bx) * t + cx) * t + dx;
      let y = ((ay * t + by) * t + cy) * t + dy;
      dst.add(base_len + written).write(Vec2::new(x, y));
      written += 1;
      t += step;
    }
    dst.add(base_len + written).write(p1);
    written += 1;
    out.set_len(base_len + written);
  }
  if NEED_ANCHORS {
    anchors.reserve(n);
    let a_base = anchors.len();
    // SAFETY: `anchors.reserve(n)` guarantees `a_base + count + 1 == a_base + n <= capacity`.
    // Explicit 8/4/2/1-byte unaligned stores prevent LLVM LoopIdiomRecognize
    // from lowering short counts into ~350k libc `memset(3 B)` PLT calls.
    #[allow(unsafe_code)]
    unsafe {
      let mut ap = anchors.as_mut_ptr().add(a_base).cast::<u8>();
      let mut rem_z = count;
      if rem_z <= 16 {
        if rem_z >= 8 {
          ap.cast::<u64>().write_unaligned(0);
          ap = ap.add(8);
          rem_z -= 8;
        }
        if rem_z >= 8 {
          ap.cast::<u64>().write_unaligned(0);
          ap = ap.add(8);
          rem_z -= 8;
        }
        if rem_z >= 4 {
          ap.cast::<u32>().write_unaligned(0);
          ap = ap.add(4);
          rem_z -= 4;
        }
        if rem_z >= 2 {
          ap.cast::<u16>().write_unaligned(0);
          ap = ap.add(2);
          rem_z -= 2;
        }
        if rem_z != 0 {
          ap.write(0);
          ap = ap.add(1);
        }
        ap.write(1);
      } else {
        core::ptr::write_bytes(ap, 0, count);
        ap.add(count).write(1);
      }
      anchors.set_len(a_base + n);
    }
  }
}

/// Reverses a path's winding in place: vertex order flips and each
/// vertex's in/out tangents swap (rlottie's direction()==CCW branches).
pub(crate) fn reverse_path(data: &mut PathData) {
  data.vertices.reverse();
  data.in_tangents.reverse();
  data.out_tangents.reverse();
  core::mem::swap(&mut data.in_tangents, &mut data.out_tangents);
}

/// Flattens Lottie path data (vertices + relative tangents) under `m`.
pub(crate) fn flatten_path(data: &PathData, m: &Mat2x3, tolerance: f32) -> Contour {
  flatten_path_reusing(data, m, tolerance, Contour::default())
}

/// Flattens into a recycled contour, retaining its point and anchor vector
/// capacities across frames. The output is identical to [`flatten_path`].
pub(crate) fn flatten_path_reusing(data: &PathData, m: &Mat2x3, tolerance: f32, contour: Contour) -> Contour {
  flatten_path_reusing_opt::<true>(data, m, tolerance, contour)
}

/// Like [`flatten_path_reusing`], but when `NEED_ANCHORS` is `false` (fill-only
/// shape scopes with no strokes or round-corners), skips all `anchors` reserves
/// and writes.
pub(crate) fn flatten_path_reusing_opt<const NEED_ANCHORS: bool>(data: &PathData, m: &Mat2x3, tolerance: f32, contour: Contour) -> Contour {
  flatten_slices_reusing_opt::<NEED_ANCHORS>(&data.vertices, &data.in_tangents, &data.out_tangents, data.closed, m, tolerance, contour)
}

fn flatten_slices_reusing_opt<const NEED_ANCHORS: bool>(
  vertices: &[Vec2],
  in_tangents: &[Vec2],
  out_tangents: &[Vec2],
  closed: bool,
  m: &Mat2x3,
  tolerance: f32,
  mut contour: Contour,
) -> Contour {
  let n = vertices.len();
  contour.points.clear();
  contour.anchors.clear();
  contour.inv_lin = None;
  // Straight paths need one point per vertex, plus the closing endpoint.
  // Curves grow on demand under the flattener preflight budget.
  contour.points.reserve(n.saturating_add(1));
  if NEED_ANCHORS {
    contour.anchors.reserve(n.saturating_add(1));
  }
  if n == 0 {
    return contour;
  }
  let points = &mut contour.points;
  let anchors = &mut contour.anchors;
  let vert = |i: usize| -> Vec2 { vertices.get(i).copied().unwrap_or(Vec2::ZERO) };
  let tan_in = |i: usize| -> Vec2 { in_tangents.get(i).copied().unwrap_or(Vec2::ZERO) };
  let tan_out = |i: usize| -> Vec2 { out_tangents.get(i).copied().unwrap_or(Vec2::ZERO) };

  let affine = m.is_affine();
  if !affine {
    return flatten_slices_projective::<NEED_ANCHORS>(vertices, in_tangents, out_tangents, closed, m, tolerance, contour);
  }
  let (ma, mb, mc, md, mtx, mty) = (m.a, m.b, m.c, m.d, m.tx, m.ty);
  let apply_pt = |p: Vec2| -> Vec2 { Vec2::new(ma * p.x + mc * p.y + mtx, mb * p.x + md * p.y + mty) };

  let first = apply_pt(vert(0));
  points.push(first);
  if NEED_ANCHORS {
    anchors.push(true);
  }
  let segs = if closed { n } else { n.saturating_sub(1) };
  let coefficient = 0.75 / tolerance.clamp(0.01, 4.0);
  let mut prev_dev = first;
  let full_tangents = in_tangents.len() >= n && out_tangents.len() >= n;
  for s in 0..segs {
    let i0 = s;
    let i1 = if s + 1 == n { 0 } else { s + 1 };
    let (p1, t_out, t_in) = if full_tangents {
      // SAFETY: `i0 < n == vertices.len()`, `i1 < n`, and `full_tangents` guarantees
      // `in_tangents.len() >= n` and `out_tangents.len() >= n`.
      #[allow(unsafe_code)]
      unsafe {
        (*vertices.get_unchecked(i1), *out_tangents.get_unchecked(i0), *in_tangents.get_unchecked(i1))
      }
    } else {
      (vert(i1), tan_out(i0), tan_in(i1))
    };
    let p1d = apply_pt(p1);
    // Straight-line fast path: zero tangents skip transforming c1/c2.
    let tan_bits = (t_out.x.to_bits() | t_out.y.to_bits() | t_in.x.to_bits() | t_in.y.to_bits()) & 0x7fff_ffff;
    if tan_bits == 0 {
      if p1d.x != prev_dev.x || p1d.y != prev_dev.y {
        points.push(p1d);
        if NEED_ANCHORS {
          anchors.push(true);
        }
      } else if NEED_ANCHORS {
        if let Some(last) = anchors.last_mut() {
          *last = true;
        }
      }
    } else {
      let c1 = if ((t_out.x.to_bits() | t_out.y.to_bits()) & 0x7fff_ffff) == 0 {
        prev_dev
      } else {
        Vec2::new(prev_dev.x + ma * t_out.x + mc * t_out.y, prev_dev.y + mb * t_out.x + md * t_out.y)
      };
      let c2 = if ((t_in.x.to_bits() | t_in.y.to_bits()) & 0x7fff_ffff) == 0 {
        p1d
      } else {
        Vec2::new(p1d.x + ma * t_in.x + mc * t_in.y, p1d.y + mb * t_in.x + md * t_in.y)
      };
      let segment_start = points.len().saturating_sub(1);
      flatten_cubic_with_coeff::<NEED_ANCHORS>(points, anchors, prev_dev, c1, c2, p1d, coefficient);
      // Open stroke caps use the first/last flattened chord direction.
      // Pin those chords to the authored cubic endpoint tangents so two
      // separately-authored butt-capped curves which meet C1-continuously
      // cannot expose a triangular gap from independent flattening.
      if NEED_ANCHORS && !closed && s == 0 && points.len() > segment_start + 1 {
        let tangent = if (c1.x - prev_dev.x).abs() + (c1.y - prev_dev.y).abs() > 1e-6 {
          Vec2::new(c1.x - prev_dev.x, c1.y - prev_dev.y)
        } else {
          Vec2::new(c2.x - prev_dev.x, c2.y - prev_dev.y)
        };
        align_endpoint_chord(points, segment_start, segment_start + 1, tangent, false);
      }
      if NEED_ANCHORS && !closed && s + 1 == segs && points.len() > segment_start + 1 {
        let end = points.len() - 1;
        let tangent = if (p1d.x - c2.x).abs() + (p1d.y - c2.y).abs() > 1e-6 {
          Vec2::new(p1d.x - c2.x, p1d.y - c2.y)
        } else {
          Vec2::new(p1d.x - c1.x, p1d.y - c1.y)
        };
        align_endpoint_chord(points, end, end - 1, tangent, true);
      }
    }
    prev_dev = p1d;
  }
  if ma == 1.0 && mb == 0.0 && mc == 0.0 && md == 1.0 {
    contour.inv_lin = Some([1.0, 0.0, 0.0, 1.0]);
  } else {
    let det = ma * md - mb * mc;
    if det.abs() < 1e-12 || !det.is_finite() {
      contour.inv_lin = Some([1.0, 0.0, 0.0, 1.0]);
    } else {
      let inv = 1.0 / det;
      contour.inv_lin = Some([md * inv, -mb * inv, -mc * inv, ma * inv]);
    }
  }
  contour
}

#[cold]
#[inline(never)]
fn flatten_slices_projective<const NEED_ANCHORS: bool>(
  vertices: &[Vec2],
  in_tangents: &[Vec2],
  out_tangents: &[Vec2],
  closed: bool,
  m: &Mat2x3,
  tolerance: f32,
  mut contour: Contour,
) -> Contour {
  let n = vertices.len();
  let points = &mut contour.points;
  let anchors = &mut contour.anchors;
  let vert = |i: usize| -> Vec2 { vertices.get(i).copied().unwrap_or(Vec2::ZERO) };
  let tan_in = |i: usize| -> Vec2 { in_tangents.get(i).copied().unwrap_or(Vec2::ZERO) };
  let tan_out = |i: usize| -> Vec2 { out_tangents.get(i).copied().unwrap_or(Vec2::ZERO) };
  let mut prev_local = vert(0);
  let first = m.apply(prev_local);
  points.push(first);
  if NEED_ANCHORS {
    anchors.push(true);
  }
  let segs = if closed { n } else { n.saturating_sub(1) };
  let coefficient = 0.75 / tolerance.clamp(0.01, 4.0);
  let mut prev_dev = first;
  for s in 0..segs {
    let i0 = s;
    let i1 = if s + 1 == n { 0 } else { s + 1 };
    let p1 = vert(i1);
    let p1d = m.apply(p1);
    let t_out = tan_out(i0);
    let t_in = tan_in(i1);
    if t_out.x == 0.0 && t_out.y == 0.0 && t_in.x == 0.0 && t_in.y == 0.0 {
      if p1d.x != prev_dev.x || p1d.y != prev_dev.y {
        points.push(p1d);
        if NEED_ANCHORS {
          anchors.push(true);
        }
      } else if NEED_ANCHORS {
        if let Some(last) = anchors.last_mut() {
          *last = true;
        }
      }
    } else {
      let c1 = m.apply(Vec2::new(prev_local.x + t_out.x, prev_local.y + t_out.y));
      let c2 = m.apply(Vec2::new(p1.x + t_in.x, p1.y + t_in.y));
      let segment_start = points.len().saturating_sub(1);
      flatten_cubic_with_coeff::<NEED_ANCHORS>(points, anchors, prev_dev, c1, c2, p1d, coefficient);
      if NEED_ANCHORS && !closed && s == 0 && points.len() > segment_start + 1 {
        let tangent = if (c1.x - prev_dev.x).abs() + (c1.y - prev_dev.y).abs() > 1e-6 {
          Vec2::new(c1.x - prev_dev.x, c1.y - prev_dev.y)
        } else {
          Vec2::new(c2.x - prev_dev.x, c2.y - prev_dev.y)
        };
        align_endpoint_chord(points, segment_start, segment_start + 1, tangent, false);
      }
      if NEED_ANCHORS && !closed && s + 1 == segs && points.len() > segment_start + 1 {
        let end = points.len() - 1;
        let tangent = if (p1d.x - c2.x).abs() + (p1d.y - c2.y).abs() > 1e-6 {
          Vec2::new(p1d.x - c2.x, p1d.y - c2.y)
        } else {
          Vec2::new(p1d.x - c1.x, p1d.y - c1.y)
        };
        align_endpoint_chord(points, end, end - 1, tangent, true);
      }
    }
    prev_local = p1;
    prev_dev = p1d;
  }
  let inv = m.inverse();
  contour.inv_lin = Some([inv.a, inv.b, inv.c, inv.d]);
  contour
}

fn align_endpoint_chord(points: &mut [Vec2], endpoint: usize, neighbor: usize, tangent: Vec2, reverse: bool) {
  let len = (tangent.x * tangent.x + tangent.y * tangent.y).sqrt();
  let Some((&end, old)) = points.get(endpoint).zip(points.get(neighbor).copied()) else {
    return;
  };
  let chord = ((old.x - end.x) * (old.x - end.x) + (old.y - end.y) * (old.y - end.y)).sqrt();
  if !(len > 1e-6 && chord > 0.0 && len.is_finite() && chord.is_finite()) {
    return;
  }
  let sign = if reverse { -1.0 } else { 1.0 };
  if let Some(point) = points.get_mut(neighbor) {
    *point = Vec2::new(end.x + sign * tangent.x * chord / len, end.y + sign * tangent.y * chord / len);
  }
}

/// Ellipse centered at `pos` with `size` (width/height), as 4 cubic arcs.
#[cfg(test)]
pub(crate) fn ellipse_contour(pos: Vec2, size: Vec2, reversed: bool, m: &Mat2x3, tolerance: f32) -> Contour {
  ellipse_contour_reusing::<true>(pos, size, reversed, m, tolerance, Contour::default())
}

/// Zero-allocation stack-array ellipse flattening into a recycled [`Contour`]:
/// eliminates 3 temporary `PathData` `Vec` allocations and reuses contour storage.
pub(crate) fn ellipse_contour_reusing<const NEED_ANCHORS: bool>(pos: Vec2, size: Vec2, reversed: bool, m: &Mat2x3, tolerance: f32, contour: Contour) -> Contour {
  let rx = size.x * 0.5;
  let ry = size.y * 0.5;
  let (cx, cy) = (pos.x, pos.y);
  let kx = rx * KAPPA;
  let ky = ry * KAPPA;
  // Start at top, clockwise (matches AE/rlottie direction 1).
  let mut verts = [Vec2::new(cx, cy - ry), Vec2::new(cx + rx, cy), Vec2::new(cx, cy + ry), Vec2::new(cx - rx, cy)];
  let mut out_t = [Vec2::new(kx, 0.0), Vec2::new(0.0, ky), Vec2::new(-kx, 0.0), Vec2::new(0.0, -ky)];
  let mut in_t = [Vec2::new(-kx, 0.0), Vec2::new(0.0, -ky), Vec2::new(kx, 0.0), Vec2::new(0.0, ky)];
  if reversed {
    verts.reverse();
    in_t.reverse();
    out_t.reverse();
    core::mem::swap(&mut in_t, &mut out_t);
  }
  flatten_slices_reusing_opt::<NEED_ANCHORS>(&verts, &in_t, &out_t, true, m, tolerance, contour)
}

/// Axis-aligned (in local space) rounded rect centered at `pos`.
pub(crate) fn rect_contour(pos: Vec2, size: Vec2, radius: f32, reversed: bool, m: &Mat2x3, tolerance: f32) -> Contour {
  rect_contour_reusing::<true>(pos, size, radius, reversed, m, tolerance, Contour::default())
}

/// Zero-allocation stack-array rounded-rect flattening into a recycled [`Contour`].
pub(crate) fn rect_contour_reusing<const NEED_ANCHORS: bool>(pos: Vec2, size: Vec2, radius: f32, reversed: bool, m: &Mat2x3, tolerance: f32, mut contour: Contour) -> Contour {
  let w = size.x.max(0.0);
  let h = size.y.max(0.0);
  let r = radius.clamp(0.0, 0.5 * w.min(h));
  let (l, t) = (pos.x - w * 0.5, pos.y - h * 0.5);
  let (rt, bt) = (l + w, t + h);
  if r <= 0.0 {
    let mut pts = [Vec2::new(rt, t), Vec2::new(rt, bt), Vec2::new(l, bt), Vec2::new(l, t)];
    if reversed {
      pts.reverse();
    }
    contour.points.clear();
    contour.anchors.clear();
    contour.points.reserve(4);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if m.is_affine() {
      use core::arch::wasm32::{f32x4, f32x4_add, f32x4_mul, i32x4_shuffle, v128, v128_load, v128_store};
      let mab = f32x4(m.a, m.b, m.a, m.b);
      let mcd = f32x4(m.c, m.d, m.c, m.d);
      let mtxy = f32x4(m.tx, m.ty, m.tx, m.ty);
      // SAFETY: `pts` has 4 `#[repr(C)] Vec2`s (32 bytes) and `contour.points` reserved 4 slots.
      #[allow(unsafe_code)]
      unsafe {
        let src = pts.as_ptr();
        let dst = contour.points.as_mut_ptr();
        let v0 = v128_load(src.cast::<v128>());
        let v1 = v128_load(src.add(2).cast::<v128>());
        let r0 = f32x4_add(
          f32x4_add(f32x4_mul(mab, i32x4_shuffle::<0, 0, 2, 2>(v0, v0)), f32x4_mul(mcd, i32x4_shuffle::<1, 1, 3, 3>(v0, v0))),
          mtxy,
        );
        let r1 = f32x4_add(
          f32x4_add(f32x4_mul(mab, i32x4_shuffle::<0, 0, 2, 2>(v1, v1)), f32x4_mul(mcd, i32x4_shuffle::<1, 1, 3, 3>(v1, v1))),
          mtxy,
        );
        v128_store(dst.cast::<v128>(), r0);
        v128_store(dst.add(2).cast::<v128>(), r1);
        contour.points.set_len(4);
      }
      let inv = m.inverse();
      contour.inv_lin = Some([inv.a, inv.b, inv.c, inv.d]);
      return contour;
    }
    for p in pts {
      contour.points.push(m.apply(p));
    }
    let inv = m.inverse();
    contour.inv_lin = Some([inv.a, inv.b, inv.c, inv.d]);
    return contour;
  }
  let k = r * KAPPA;
  // Clockwise, STARTING on the right edge just below the top-right corner
  // arc — rlottie's addRoundRect does moveTo(x+w, y+ry/2), and the start
  // vertex is the origin for trim/dash parametrization (Paris swoosh bug:
  // starting at the top apex rotated every trim by a quarter corner arc).
  let mut verts = [
    Vec2::new(rt, t + r),
    Vec2::new(rt, bt - r),
    Vec2::new(rt - r, bt),
    Vec2::new(l + r, bt),
    Vec2::new(l, bt - r),
    Vec2::new(l, t + r),
    Vec2::new(l + r, t),
    Vec2::new(rt - r, t),
  ];
  let mut out_t = [
    Vec2::ZERO,
    Vec2::new(0.0, k),
    Vec2::ZERO,
    Vec2::new(-k, 0.0),
    Vec2::ZERO,
    Vec2::new(0.0, -k),
    Vec2::ZERO,
    Vec2::new(k, 0.0),
  ];
  let mut in_t = [
    Vec2::new(0.0, -k),
    Vec2::ZERO,
    Vec2::new(k, 0.0),
    Vec2::ZERO,
    Vec2::new(0.0, k),
    Vec2::ZERO,
    Vec2::new(-k, 0.0),
    Vec2::ZERO,
  ];
  if reversed {
    verts.reverse();
    in_t.reverse();
    out_t.reverse();
    core::mem::swap(&mut in_t, &mut out_t);
  }
  flatten_slices_reusing_opt::<NEED_ANCHORS>(&verts, &in_t, &out_t, true, m, tolerance, contour)
}

/// Sutherland–Hodgman clip of a polygon to an arbitrary convex quad
/// (device-space precomp viewport). Winding of the subject is preserved.
/// True when the axis-aligned box `(x0,y0)..(x1,y1)` lies fully on the
/// inside of `quad` under clip_to_quad's OWN non-strict test (same sign
/// convention, same `>= 0.0`). The edge cross product is affine in the
/// point, so its minimum over the box is at a corner: all four corners
/// inside ⟹ every contained point inside ⟹ the Sutherland–Hodgman pass
/// would return the polygon unchanged and can be skipped bit-exactly.
/// rlottie's VLine metric on a delta pulled back to LOCAL space via the
/// contour's inverse linear matrix (None = device space).
#[inline]
pub(crate) fn seg_len_measured(dx: f32, dy: f32, inv: Option<[f32; 4]>) -> f32 {
  match inv {
    Some([a, b, c, d]) => seg_len_rlottie(a * dx + c * dy, b * dx + d * dy),
    None => seg_len_rlottie(dx, dy),
  }
}

#[inline(always)]
pub(crate) fn quad_contains_box(quad: &[Vec2; 4], x0: f32, y0: f32, x1: f32, y1: f32) -> bool {
  let (lx, rx) = if x0 <= x1 {
    (x0, x1)
  } else if x1 < x0 {
    (x1, x0)
  } else {
    return false;
  };
  let (ly, ry) = if y0 <= y1 {
    (y0, y1)
  } else if y1 < y0 {
    (y1, y0)
  } else {
    return false;
  };
  let area = (quad[1].x - quad[0].x) * (quad[2].y - quad[0].y) - (quad[2].x - quad[0].x) * (quad[1].y - quad[0].y);
  let sign = if area >= 0.0 { 1.0f32 } else { -1.0f32 };
  #[inline(always)]
  fn edge_ok(a: Vec2, b: Vec2, sign: f32, lx: f32, ly: f32, rx: f32, ry: f32) -> bool {
    let sx = sign * (b.x - a.x);
    let sy = sign * (b.y - a.y);
    // Minimize `sx * (py - a.y) - sy * (px - a.x)` over `[lx, rx] × [ly, ry]`.
    let px = if sy > 0.0 { rx } else { lx };
    let py = if sx < 0.0 { ry } else { ly };
    sx * (py - a.y) - sy * (px - a.x) >= 0.0
  }
  edge_ok(quad[0], quad[1], sign, lx, ly, rx, ry)
    && edge_ok(quad[1], quad[2], sign, lx, ly, rx, ry)
    && edge_ok(quad[2], quad[3], sign, lx, ly, rx, ry)
    && edge_ok(quad[3], quad[0], sign, lx, ly, rx, ry)
}

pub(crate) fn clip_to_quad(c: &Contour, quad: &[Vec2; 4], budget: &crate::renderer::frame::budget::Budget) -> crate::Result<Contour> {
  // Orientation of the quad decides which side is "inside".
  let area = (quad[1].x - quad[0].x) * (quad[2].y - quad[0].y) - (quad[2].x - quad[0].x) * (quad[1].y - quad[0].y);
  let sign = if area >= 0.0 { 1.0f32 } else { -1.0f32 };
  budget.points(c.points.len())?;
  let mut pts = Vec::new();
  pts.try_reserve_exact(c.points.len()).map_err(|_| crate::Error::LimitExceeded(crate::Limit::RenderMemory))?;
  pts.extend_from_slice(&c.points);
  let mut out: Vec<Vec2> = Vec::new();
  for e in 0..4usize {
    if pts.len() < 3 {
      return Ok(Contour::default());
    }
    let a = quad[e];
    let b = quad[(e + 1) & 3];
    let (ex, ey) = (b.x - a.x, b.y - a.y);
    let inside = |p: Vec2| -> bool { sign * (ex * (p.y - a.y) - ey * (p.x - a.x)) >= 0.0 };
    if pts.iter().all(|&p| inside(p)) {
      continue;
    }
    let maximum = pts.len().saturating_mul(2);
    budget.points(maximum)?;
    out.clear();
    if out.capacity() < maximum {
      out.try_reserve_exact(maximum - out.capacity()).map_err(|_| crate::Error::LimitExceeded(crate::Limit::RenderMemory))?;
    }
    let mut prev = *pts.last().unwrap();
    let mut prev_in = inside(prev);
    for &cur in &pts {
      let cur_in = inside(cur);
      if cur_in != prev_in {
        let dpx = cur.x - prev.x;
        let dpy = cur.y - prev.y;
        let denom = ex * dpy - ey * dpx;
        let inter = if denom.abs() < 1e-12 {
          cur
        } else {
          let t = ((ex * (a.y - prev.y) - ey * (a.x - prev.x)) / denom).clamp(0.0, 1.0);
          Vec2::new(prev.x + dpx * t, prev.y + dpy * t)
        };
        out.push(inter);
      }
      if cur_in {
        out.push(cur);
      }
      prev = cur;
      prev_in = cur_in;
    }
    core::mem::swap(&mut pts, &mut out);
  }
  Ok(Contour {
    points: pts,
    anchors: Vec::new(),
    inv_lin: None,
  })
}

/// Sutherland–Hodgman clip of a polygon to the rect [0,w]×[0,h].
/// Keeps winding; coverage outside the viewport is discarded exactly.
pub(crate) fn clip_contour(c: &Contour, w: f32, h: f32, budget: &crate::renderer::frame::budget::Budget) -> crate::Result<Contour> {
  budget.points(c.points.len())?;
  let mut pts = Vec::new();
  pts.try_reserve_exact(c.points.len()).map_err(|_| crate::Error::LimitExceeded(crate::Limit::RenderMemory))?;
  pts.extend_from_slice(&c.points);
  let mut out: Vec<Vec2> = Vec::new();
  for edge in 0..4u8 {
    if pts.len() < 3 {
      return Ok(Contour::default());
    }
    let inside = |p: Vec2| -> bool {
      match edge {
        0 => p.x >= 0.0,
        1 => p.x <= w,
        2 => p.y >= 0.0,
        _ => p.y <= h,
      }
    };
    if pts.iter().all(|&p| inside(p)) {
      continue;
    }
    let maximum = pts.len().saturating_mul(2);
    budget.points(maximum)?;
    out.clear();
    if out.capacity() < maximum {
      out.try_reserve_exact(maximum - out.capacity()).map_err(|_| crate::Error::LimitExceeded(crate::Limit::RenderMemory))?;
    }
    let (bound, vertical) = match edge {
      0 => (0.0, true),
      1 => (w, true),
      2 => (0.0, false),
      _ => (h, false),
    };
    let mut prev = *pts.last().unwrap();
    let mut prev_in = inside(prev);
    for &cur in &pts {
      let cur_in = inside(cur);
      if cur_in != prev_in {
        let inter = if vertical {
          let dx = cur.x - prev.x;
          let t = if dx.abs() > 1e-9 { (bound - prev.x) / dx } else { 0.0 };
          Vec2::new(bound, prev.y + (cur.y - prev.y) * t)
        } else {
          let dy = cur.y - prev.y;
          let t = if dy.abs() > 1e-9 { (bound - prev.y) / dy } else { 0.0 };
          Vec2::new(prev.x + (cur.x - prev.x) * t, bound)
        };
        out.push(inter);
      }
      if cur_in {
        out.push(cur);
      }
      prev = cur;
      prev_in = cur_in;
    }
    core::mem::swap(&mut pts, &mut out);
  }
  Ok(Contour {
    points: pts,
    anchors: Vec::new(),
    inv_lin: None,
  })
}

/// Extracts the sub-polyline covering arclength range [l0, l1] of a contour.
/// On closed contours the range may wrap past the end (walk is modulo total
/// length). Returns an open polyline plus per-point anchor flags (cut
/// points are non-anchors; copied original points inherit their flag).
pub(crate) fn extract_by_length(points: &[Vec2], anchors: &[bool], closed: bool, l0: f32, l1: f32, inv: Option<[f32; 4]>) -> (Vec<Vec2>, Vec<bool>) {
  let mut out = Vec::new();
  let mut out_anchor: Vec<bool> = Vec::new();
  let anchor_of = |i: usize| anchors.get(i).copied().unwrap_or(true);
  if points.len() < 2 || !(l1 > l0) {
    return (out, out_anchor);
  }
  // Segment list (closed contours include the wrap segment).
  let n = points.len();
  let seg_count = if closed { n } else { n - 1 };
  let mut stack_lens = [0.0f32; 128];
  let mut heap_lens: Vec<f32> = Vec::new();
  let lengths: &mut [f32] = if seg_count <= stack_lens.len() {
    &mut stack_lens[..seg_count]
  } else {
    heap_lens.resize(seg_count, 0.0);
    &mut heap_lens
  };
  let mut total = 0.0f32;
  for (i, slot) in lengths.iter_mut().enumerate() {
    let a = points[i];
    let b = points[if i + 1 == n { 0 } else { i + 1 }];
    // Trim arclength is measured in LOCAL space (rlottie trims
    // localPath()): under non-uniform scale device fractions diverge.
    let len = seg_len_measured(b.x - a.x, b.y - a.y, inv);
    *slot = len;
    total += len;
  }
  if !(total > 1e-6) || !total.is_finite() {
    return (out, out_anchor);
  }
  let span = (l1 - l0).min(total);
  let start = if closed { l0.rem_euclid(total) } else { l0.clamp(0.0, total) };
  let end = if closed { start + span } else { l1.clamp(0.0, total) };
  if !(end > start) {
    return (out, out_anchor);
  }

  let est = ((span / total) * (seg_count as f32)) as usize + 4;
  out.reserve(est.min(seg_count + 2));
  out_anchor.reserve(est.min(seg_count + 2));
  let mut walked = 0.0f32;
  // Walk up to twice around for wrapped ranges on closed contours.
  let rounds = if closed { 2 } else { 1 };
  'outer: for _round in 0..rounds {
    for (i, &seg_len) in lengths.iter().enumerate() {
      if !(seg_len > 0.0) {
        continue;
      }
      let next_i = if i + 1 == n { 0 } else { i + 1 };
      let a = points[i];
      let b = points[next_i];
      let occ_start = walked;
      let occ_end = walked + seg_len;
      walked = occ_end;
      let lo = start.max(occ_start);
      let hi = end.min(occ_end);
      if hi <= lo {
        if occ_start > end {
          break 'outer;
        }
        continue;
      }
      let inv_seg = 1.0 / seg_len;
      let t0 = (lo - occ_start) * inv_seg;
      let t1 = (hi - occ_start) * inv_seg;
      let dx = b.x - a.x;
      let dy = b.y - a.y;
      let p0 = Vec2::new(a.x + dx * t0, a.y + dy * t0);
      let p1 = Vec2::new(a.x + dx * t1, a.y + dy * t1);
      if out.is_empty() {
        out.push(p0);
        out_anchor.push(t0 <= 1e-6 && anchor_of(i));
      }
      out.push(p1);
      out_anchor.push(t1 >= 1.0 - 1e-6 && anchor_of(next_i));
      if end <= occ_end {
        break 'outer;
      }
    }
    if !closed {
      break;
    }
    // Second round continues walking with accumulated `walked`.
  }
  (out, out_anchor)
}

/// Builds a star/polygon path (lottie-web / rlottie algorithm), local space.
#[allow(clippy::too_many_arguments)]
pub(crate) fn polystar_path(
  star: bool,
  reversed: bool,
  points: f32,
  position: Vec2,
  rotation_deg: f32,
  inner_radius: f32,
  outer_radius: f32,
  inner_roundness_pct: f32,
  outer_roundness_pct: f32,
) -> PathData {
  let mut data = PathData { closed: true, ..PathData::default() };
  let num_points = points.clamp(2.0, 256.0);
  let n = (if star { num_points * 2.0 } else { num_points }) as usize;
  if n == 0 {
    return data;
  }
  let pi = core::f32::consts::PI;
  let half_angle = pi / num_points;
  let angle_per = if star { half_angle } else { 2.0 * half_angle };
  // rlottie applies the polystar rotation TWICE (addPolystar bakes it,
  // then the item matrix rotates again — lottieitem.cpp:1290-1298); this
  // double-rotation is present in both trees, so it is the contract.
  let mut angle = -pi / 2.0 + 2.0 * rotation_deg.to_radians();
  let out_round = outer_roundness_pct / 100.0;
  let in_round = inner_roundness_pct / 100.0;
  // Tangent length factor per lottie-web: r * roundness * perimeter_seg / 4
  // where perimeter_seg = 2*pi*r/(2*num_points) for stars.
  for i in 0..n {
    let outer_vertex = !star || i % 2 == 0;
    let (radius, roundness) = if outer_vertex { (outer_radius, out_round) } else { (inner_radius, in_round) };
    let (sin_a, cos_a) = angle.sin_cos();
    let v = Vec2::new(position.x + radius * cos_a, position.y + radius * sin_a);
    // Perpendicular (tangential direction along the circle).
    let perp = Vec2::new(-sin_a, cos_a);
    let seg = 2.0 * pi * radius / (n as f32);
    let tan_len = roundness * seg * 0.25;
    data.vertices.push(v);
    data.in_tangents.push(Vec2::new(-perp.x * tan_len, -perp.y * tan_len));
    data.out_tangents.push(Vec2::new(perp.x * tan_len, perp.y * tan_len));
    angle += angle_per;
  }
  if reversed {
    reverse_path(&mut data);
  }
  data
}

/// Rounds sharp corners of a device-space polyline in place: each corner is
/// replaced by two points pulled back along the adjacent segments plus a
/// short arc. Smooth (flattened-curve) corners are near-collinear and are
/// left alone.
pub(crate) fn round_polyline_corners(c: &Contour, closed: bool, radius: f32) -> Contour {
  let pts = &c.points;
  let n = pts.len();
  if radius <= 0.0 || n < 3 {
    return c.clone();
  }
  let mut out: Vec<Vec2> = Vec::with_capacity(n * 2);
  let range = if closed { 0..n } else { 1..n - 1 };
  if !closed {
    if let Some(p) = pts.first() {
      out.push(*p);
    }
  }
  let first_prev = if closed { pts[n - 1] } else { pts[0] };
  let first_here = if closed { pts[0] } else { pts[1] };
  let mut d0 = Vec2::new(first_here.x - first_prev.x, first_here.y - first_prev.y);
  let mut l0 = (d0.x * d0.x + d0.y * d0.y).sqrt();
  for i in range {
    let here = pts[i];
    let next = pts[if i + 1 == n { 0 } else { i + 1 }];
    let d1 = Vec2::new(next.x - here.x, next.y - here.y);
    let l1 = (d1.x * d1.x + d1.y * d1.y).sqrt();
    if l0 < 1e-6 || l1 < 1e-6 {
      out.push(here);
      d0 = d1;
      l0 = l1;
      continue;
    }
    let cos_turn = (d0.x * d1.x + d0.y * d1.y) / (l0 * l1);
    if cos_turn > 0.985 {
      out.push(here);
      d0 = d1;
      l0 = l1;
      continue;
    }
    let r = radius.min(l0 * 0.5).min(l1 * 0.5);
    let inv0 = r / l0;
    let inv1 = r / l1;
    let a = Vec2::new(here.x - d0.x * inv0, here.y - d0.y * inv0);
    let b = Vec2::new(here.x + d1.x * inv1, here.y + d1.y * inv1);
    out.reserve(5);
    out.push(a);
    // Exact quadratic Bezier at t = 1/4, 1/2, 3/4 (exact power-of-two weights).
    out.push(Vec2::new(0.5625 * a.x + 0.375 * here.x + 0.0625 * b.x, 0.5625 * a.y + 0.375 * here.y + 0.0625 * b.y));
    out.push(Vec2::new(0.25 * a.x + 0.5 * here.x + 0.25 * b.x, 0.25 * a.y + 0.5 * here.y + 0.25 * b.y));
    out.push(Vec2::new(0.0625 * a.x + 0.375 * here.x + 0.5625 * b.x, 0.0625 * a.y + 0.375 * here.y + 0.5625 * b.y));
    out.push(b);
    d0 = d1;
    l0 = l1;
  }
  if !closed {
    if let Some(p) = pts.last() {
      out.push(*p);
    }
  }
  Contour {
    points: out,
    anchors: Vec::new(),
    inv_lin: c.inv_lin,
  }
}

#[cfg(test)]
#[path = "tests/geometry.rs"]
mod round_corners_tests;

/// Splits a polyline into dash sub-polylines. `pattern` is (dash, gap)
/// lengths already resolved; `offset` shifts the pattern start.
#[cfg(test)]
pub(crate) fn dash_polyline(points: &[Vec2], anchors: &[bool], closed: bool, pattern: &[f32], offset: f32) -> Vec<(Vec<Vec2>, Vec<bool>)> {
  let mut d = VDasher::new(points, anchors, closed, pattern, offset);
  d.run();
  d.out
}

/// Renderer entry: account for dash iterations before they scan or allocate.
#[cfg(feature = "cpu")]
pub(crate) fn dash_polyline_bounded<'a>(
  points: &'a [Vec2],
  anchors: &'a [bool],
  closed: bool,
  pattern: &[f32],
  offset: f32,
  budget: &'a crate::renderer::frame::budget::Budget,
) -> crate::Result<Vec<(Vec<Vec2>, Vec<bool>)>> {
  budget.points(points.len())?;
  let mut d = VDasher::new(points, anchors, closed, pattern, offset);
  d.budget = Some(budget);
  d.run();
  match d.error {
    Some(error) => Err(error),
    None => Ok(d.out),
  }
}

/// Faithful port of rlottie's VDasher (vdasher.cpp) operating over the
/// flattened polyline: it walks the path ELEMENT by element (an element =
/// the span between two authored anchors, mirroring one lineTo/cubicTo in
/// rlottie's unflattened VPath) and applies the exact 1px thresholds and
/// per-element `updateActiveSegment` phase snapping. rlottie dashes on the
/// unflattened cubics, but its VBezier::length equals our flattened
/// chord-sum in the VLine metric to <0.1%, so measuring per-element on the
/// flattened sub-polyline reproduces its boundaries; what actually diverged
/// was a *continuous* arclength walk (the previous code) vs rlottie's
/// element-quantized one, which drops sub-pixel remainders at element ends
/// and snaps the phase — visible as fused dashes at a path's tail
/// (DuckEmoji chain).
struct VDasher<'a> {
  #[cfg(feature = "cpu")]
  budget: Option<&'a crate::renderer::frame::budget::Budget>,
  #[cfg(feature = "cpu")]
  error: Option<crate::Error>,
  #[cfg(feature = "cpu")]
  cycle_length: f64,
  points: &'a [Vec2],
  anchors: &'a [bool],
  /// pattern as (length, gap) pairs
  pairs: Vec<(f32, f32)>,
  dash_offset: f32,
  index: usize,
  current_length: f32,
  discard: bool,
  start_new_segment: bool,
  out: Vec<(Vec<Vec2>, Vec<bool>)>,
}

const VDASH_EPS: f32 = 1e-3;

impl<'a> VDasher<'a> {
  fn new(points: &'a [Vec2], anchors: &'a [bool], _closed: bool, pattern: &[f32], offset: f32) -> Self {
    // Reconstruct (length, gap) pairs from the flat [d,g,d,g,...] list.
    let mut pairs = Vec::with_capacity(pattern.len() / 2 + 1);
    let mut i = 0;
    while i + 1 < pattern.len() {
      let l = pattern.get(i).copied().unwrap_or(0.0).max(0.0);
      let g = pattern.get(i + 1).copied().unwrap_or(0.0).max(0.0);
      pairs.push((l, g));
      i += 2;
    }
    if pairs.is_empty() {
      if let Some(first) = pattern.first() {
        pairs.push((first.max(0.0), 0.0));
      }
    }
    #[cfg(feature = "cpu")]
    let cycle_length = pairs.iter().flat_map(|&(l, g)| [l, g]).filter(|v| *v >= 1e-4).map(f64::from).sum();
    VDasher {
      #[cfg(feature = "cpu")]
      cycle_length,
      #[cfg(feature = "cpu")]
      budget: None,
      #[cfg(feature = "cpu")]
      error: None,
      points,
      anchors,
      pairs,
      dash_offset: offset,
      index: 0,
      current_length: 0.0,
      discard: false,
      start_new_segment: true,
      out: Vec::new(),
    }
  }

  fn anchor_of(&self, i: usize) -> bool {
    self.anchors.get(i).copied().unwrap_or(true)
  }

  /// rlottie VDasher::moveTo — resets phase at a subpath start, applying
  /// the dash offset. The offset normalizes modulo the LAST dash+gap pair
  /// only: rlottie computes `totalLength =` (assignment, not +=) inside
  /// its loop, so multi-pair patterns barely shift with animated offsets.
  fn move_to(&mut self) {
    self.discard = false;
    self.start_new_segment = true;
    self.index = 0;
    if self.dash_offset.abs() > VDASH_EPS && !self.pairs.is_empty() {
      let total_length = self.pairs.last().map(|(l, g)| l + g).unwrap_or(0.0);
      let mut n = if total_length > 0.0 { self.dash_offset % total_length } else { 0.0 };
      if n < 0.0 {
        n += total_length;
      }
      let mut placed = false;
      for (i, &(l, g)) in self.pairs.iter().enumerate() {
        if n < l {
          self.index = i;
          self.current_length = l - n;
          self.discard = false;
          placed = true;
          break;
        }
        n -= l;
        if n < g {
          self.index = i;
          self.current_length = g - n;
          self.discard = true;
          placed = true;
          break;
        }
        n -= g;
      }
      if !placed {
        self.current_length = self.pairs.first().map(|(l, _)| *l).unwrap_or(0.0);
      }
    } else {
      self.current_length = self.pairs.get(self.index).map(|(l, _)| *l).unwrap_or(0.0);
    }
    if self.current_length.abs() < 1e-4 {
      self.update_active_segment();
    }
  }

  /// rlottie VDasher::updateActiveSegment — advance to the next dash/gap.
  /// Iterative where rlottie recurses, so a hostile pattern of near-zero
  /// phases cannot overflow the stack; run() already rejected all-zero
  /// patterns, so a non-zero phase exists within one full cycle.
  fn update_active_segment(&mut self) {
    self.start_new_segment = true;
    if self.pairs.is_empty() {
      return;
    }
    for _ in 0..2 * self.pairs.len() + 2 {
      if self.discard {
        self.discard = false;
        self.index = (self.index + 1) % self.pairs.len();
        self.current_length = self.pairs.get(self.index).map(|(l, _)| *l).unwrap_or(0.0);
      } else {
        self.discard = true;
        self.current_length = self.pairs.get(self.index).map(|(_, g)| *g).unwrap_or(0.0);
      }
      if self.current_length.abs() >= 1e-4 {
        break;
      }
    }
  }

  /// rlottie VDasher::addLine/addCubic — appends `span` (points from the
  /// piece start to the split end, inclusive) to the active piece when not
  /// discarding.
  fn add_span(&mut self, span: &[(Vec2, bool)]) {
    if self.discard || span.is_empty() {
      return;
    }
    #[cfg(feature = "cpu")]
    if let Some(budget) = self.budget {
      // Charge the output on both dash branches. A whole-element dash may
      // skip the split loop, but still allocates points and two Vec headers.
      if let Err(error) = budget.dash_output(span.len(), self.start_new_segment) {
        self.error = Some(error);
        return;
      }
    }
    if self.start_new_segment {
      let mut piece = (Vec::new(), Vec::new());
      for &(p, a) in span {
        piece.0.push(p);
        piece.1.push(a);
      }
      self.out.push(piece);
      self.start_new_segment = false;
    } else if let Some(piece) = self.out.last_mut() {
      // shared junction vertex already present — skip span[0]
      for &(p, a) in span.iter().skip(1) {
        piece.0.push(p);
        piece.1.push(a);
      }
    }
  }

  /// Process one element: a sub-polyline `verts` (with anchor flags) whose
  /// endpoints are authored anchors; interior points are flattening
  /// vertices. Mirrors rlottie VDasher::cubicTo/lineTo on that element,
  /// measuring length with the VLine metric.
  fn process_element(&mut self, verts: &[(Vec2, bool)]) {
    let m = verts.len();
    if m < 2 {
      return;
    }
    // cumulative arclength at each vertex
    let mut cum = vec![0.0f32; m];
    for i in 1..m {
      let a = verts.get(i - 1).map(|v| v.0).unwrap_or(Vec2::new(0.0, 0.0));
      let b = verts.get(i).map(|v| v.0).unwrap_or(a);
      let prev = cum.get(i - 1).copied().unwrap_or(0.0);
      if let Some(slot) = cum.get_mut(i) {
        *slot = prev + seg_len_rlottie(b.x - a.x, b.y - a.y);
      }
    }
    let elem_len = cum.last().copied().unwrap_or(0.0);
    let first = verts.first().copied().unwrap_or((Vec2::new(0.0, 0.0), true));
    let last = verts.last().copied().unwrap_or(first);
    let interp = |s: f32| -> (Vec2, bool) {
      if s <= 0.0 {
        return first;
      }
      if s >= elem_len {
        return last;
      }
      let mut j = 1;
      while j + 1 < m && cum.get(j).copied().unwrap_or(f32::MAX) < s {
        j += 1;
      }
      let (a, _) = verts.get(j - 1).copied().unwrap_or(first);
      let (b, _) = verts.get(j).copied().unwrap_or(last);
      let c1 = cum.get(j - 1).copied().unwrap_or(0.0);
      let c2 = cum.get(j).copied().unwrap_or(elem_len);
      let seg = (c2 - c1).max(1e-9);
      let t = (s - c1) / seg;
      (Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t), false)
    };
    // collect vertices from local arclength s0..s1 inclusive, preserving
    // interior vertices strictly between.
    let collect = |s0: f32, s1: f32| -> Vec<(Vec2, bool)> {
      let mut span = Vec::new();
      span.push(interp(s0));
      for (i, v) in verts.iter().enumerate() {
        let c = cum.get(i).copied().unwrap_or(0.0);
        if c > s0 + 1e-6 && c < s1 - 1e-6 {
          span.push(*v);
        }
      }
      span.push(interp(s1));
      span
    };

    let mut local = 0.0f32;
    let mut remaining = elem_len;
    if remaining <= self.current_length {
      self.current_length -= remaining;
      self.add_span(&collect(0.0, elem_len));
    } else {
      // A complete pattern cycle consumes cycle_length. Allow an initial
      // partial cycle and a factor of two for f32 subtraction rounding. The
      // generated-point cap bounds the possible splits before entering the
      // dash loop, including discarded gaps.
      #[cfg(feature = "cpu")]
      if let Some(budget) = self.budget {
        let cycles = ((2.0 * elem_len as f64 / self.cycle_length).ceil() as usize).saturating_add(1);
        let iterations = cycles.saturating_mul(2 * self.pairs.len());
        if let Err(error) = budget.points(iterations.saturating_mul(4)) {
          self.error = Some(error);
          return;
        }
      }
      while remaining > self.current_length {
        #[cfg(feature = "cpu")]
        if self.error.is_some() {
          return;
        }
        remaining -= self.current_length;
        let target = local + self.current_length;
        self.add_span(&collect(local, target));
        self.update_active_segment();
        local = target;
      }
      // rlottie drops a sub-pixel path remainder at an element end
      // (vdasher.cpp `if (length > 1.0f)`).
      if remaining > 1.0 {
        self.current_length -= remaining;
        self.add_span(&collect(local, elem_len));
      }
    }
    // ... and snaps a sub-pixel dash remainder to the next phase
    // (vdasher.cpp `if (mCurrentLength < 1.0f) updateActiveSegment()`).
    if self.current_length < 1.0 {
      self.update_active_segment();
    }
  }

  fn run(&mut self) {
    let n = self.points.len();
    if self.pairs.is_empty() || n < 2 {
      return;
    }
    // rlottie VDasher::dashed() early-out order (must match exactly):
    //   1. mNoLength && mNoGap → return path (solid)
    //   2. mNoLength          → return {} (empty)
    //   3. mNoGap             → return path (solid)
    let no_length = self.pairs.iter().all(|(l, _)| l.abs() < VDASH_EPS);
    let no_gap = self.pairs.iter().all(|(_, g)| g.abs() < VDASH_EPS);
    if no_length && !no_gap {
      return;
    }
    if no_length || no_gap {
      #[cfg(feature = "cpu")]
      if let Some(budget) = self.budget {
        if let Err(error) = budget.dash_output(self.points.len(), true) {
          self.error = Some(error);
          return;
        }
      }
      let mut piece = (Vec::new(), Vec::new());
      for (i, p) in self.points.iter().enumerate() {
        piece.0.push(*p);
        piece.1.push(self.anchor_of(i));
      }
      self.out.push(piece);
      return;
    }

    // Element boundaries: authored-anchor indices. Empty anchors ⇒ every
    // point authored ⇒ each segment is its own element (rlottie lineTo
    // per segment).
    let mut bounds: Vec<usize> = Vec::new();
    bounds.push(0);
    for i in 1..n {
      if self.anchor_of(i) {
        bounds.push(i);
      }
    }
    if bounds.last().copied() != Some(n - 1) {
      bounds.push(n - 1);
    }

    self.move_to();

    for w in bounds.windows(2) {
      #[cfg(feature = "cpu")]
      if self.error.is_some() {
        return;
      }
      let (Some(&a), Some(&b)) = (w.first(), w.get(1)) else {
        continue;
      };
      let verts: Vec<(Vec2, bool)> = (a..=b).filter_map(|i| self.points.get(i).map(|p| (*p, self.anchor_of(i)))).collect();
      self.process_element(&verts);
    }
    // NOTE: closed contours would append a wrap element back to
    // points[0]; flatten_path already emits the closing vertex for
    // closed contours, and rlottie's VPath Close is a no-op in the
    // dasher (no first/last dash stitching), so open handling matches.

    // drop degenerate 1-point pieces
    self.out.retain(|p| p.0.len() >= 2);
  }
}

/// AVX2 AoS bbox + Manhattan perimeter kernel for `RasterMetrics::new` (4 `Vec2`s/iter,
/// no deinterleave, NaN-ignoring min/max matching `f32::min`/`f32::max`, NaN/Inf-propagating perim).
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
///
/// # Safety
///
/// The running CPU must support AVX2 (callers check `crate::simd::use_avx2()`). Loads are bounded by `1 <=
/// i && i + 4 <= pts.len()`; no memory precondition.
unsafe fn raster_metrics_avx2(pts: &[Vec2], x0: &mut f32, y0: &mut f32, x1: &mut f32, y1: &mut f32, perim: &mut f32) -> usize {
  use core::arch::x86_64::{_mm256_add_ps, _mm256_andnot_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_min_ps, _mm256_set1_ps, _mm256_setr_ps, _mm256_storeu_ps, _mm256_sub_ps};
  let len = pts.len();
  let ptr = pts.as_ptr();
  let mut i = 1usize;
  // SAFETY: Caller verified AVX2 and `len >= 5`; `Vec2` is `#[repr(C)] { x: f32, y: f32 }`
  // (8 bytes), so `i >= 1 && i + 4 <= len` ensures both `ptr.add(i)` and `ptr.add(i - 1)`
  // have 8 readable `f32`s in bounds.
  unsafe {
    let mut min_xy = _mm256_setr_ps(*x0, *y0, *x0, *y0, *x0, *y0, *x0, *y0);
    let mut max_xy = _mm256_setr_ps(*x1, *y1, *x1, *y1, *x1, *y1, *x1, *y1);
    let mut perim_v = _mm256_set1_ps(0.0);
    let sign_mask = _mm256_set1_ps(-0.0);
    while i + 4 <= len {
      let cur = _mm256_loadu_ps(ptr.add(i).cast::<f32>());
      let prv = _mm256_loadu_ps(ptr.add(i - 1).cast::<f32>());
      // Note operand order: x86 `_mm256_min_ps(cur, min_xy)` returns `min_xy` when `cur` is NaN,
      // matching Rust `f32::min` / ARM64 `vminnmq_f32` (since `min_xy` is never NaN).
      min_xy = _mm256_min_ps(cur, min_xy);
      max_xy = _mm256_max_ps(cur, max_xy);
      perim_v = _mm256_add_ps(perim_v, _mm256_andnot_ps(sign_mask, _mm256_sub_ps(cur, prv)));
      i += 4;
    }
    let mut mins = [0.0f32; 8];
    let mut maxs = [0.0f32; 8];
    let mut ps = [0.0f32; 8];
    _mm256_storeu_ps(mins.as_mut_ptr(), min_xy);
    _mm256_storeu_ps(maxs.as_mut_ptr(), max_xy);
    _mm256_storeu_ps(ps.as_mut_ptr(), perim_v);
    *x0 = mins[0].min(mins[2]).min(mins[4].min(mins[6]));
    *y0 = mins[1].min(mins[3]).min(mins[5].min(mins[7]));
    *x1 = maxs[0].max(maxs[2]).max(maxs[4].max(maxs[6]));
    *y1 = maxs[1].max(maxs[3]).max(maxs[5].max(maxs[7]));
    *perim += (ps[0] + ps[1]) + (ps[2] + ps[3]) + (ps[4] + ps[5]) + (ps[6] + ps[7]);
  }
  i
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[allow(unsafe_code)]
/// # Safety
///
/// SSE2 must be available (statically guaranteed by the `target_feature = "sse2"` cfg gate on this item).
/// Loads are bounded by `1 <= i && i + 2 <= pts.len()`; no memory precondition.
unsafe fn raster_metrics_sse2(pts: &[Vec2], x0: &mut f32, y0: &mut f32, x1: &mut f32, y1: &mut f32, perim: &mut f32) -> usize {
  use core::arch::x86_64::{_mm_add_ps, _mm_andnot_ps, _mm_loadu_ps, _mm_max_ps, _mm_min_ps, _mm_set1_ps, _mm_setr_ps, _mm_storeu_ps, _mm_sub_ps};
  let len = pts.len();
  let ptr = pts.as_ptr();
  let mut i = 1usize;
  // SAFETY: SSE2 is statically enabled; `i >= 1 && i + 2 <= len` ensures 4 readable `f32`s
  // at both `ptr.add(i)` and `ptr.add(i - 1)`.
  unsafe {
    let mut min_xy = _mm_setr_ps(*x0, *y0, *x0, *y0);
    let mut max_xy = _mm_setr_ps(*x1, *y1, *x1, *y1);
    let mut perim_v = _mm_set1_ps(0.0);
    let sign_mask = _mm_set1_ps(-0.0);
    while i + 2 <= len {
      let cur = _mm_loadu_ps(ptr.add(i).cast::<f32>());
      let prv = _mm_loadu_ps(ptr.add(i - 1).cast::<f32>());
      min_xy = _mm_min_ps(cur, min_xy);
      max_xy = _mm_max_ps(cur, max_xy);
      perim_v = _mm_add_ps(perim_v, _mm_andnot_ps(sign_mask, _mm_sub_ps(cur, prv)));
      i += 2;
    }
    let mut mins = [0.0f32; 4];
    let mut maxs = [0.0f32; 4];
    let mut ps = [0.0f32; 4];
    _mm_storeu_ps(mins.as_mut_ptr(), min_xy);
    _mm_storeu_ps(maxs.as_mut_ptr(), max_xy);
    _mm_storeu_ps(ps.as_mut_ptr(), perim_v);
    *x0 = mins[0].min(mins[2]);
    *y0 = mins[1].min(mins[3]);
    *x1 = maxs[0].max(maxs[2]);
    *y1 = maxs[1].max(maxs[3]);
    *perim += (ps[0] + ps[1]) + (ps[2] + ps[3]);
  }
  i
}

/// WASM `simd128` AoS bbox + Manhattan perimeter kernel for `RasterMetrics::new`
/// (2 `Vec2`s/iter, exact NaN-ignoring `f32x4_pmin`/`f32x4_pmax` matching `f32::min`/`f32::max`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[allow(unsafe_code)]
///
/// # Safety
///
/// `simd128` must be available (statically guaranteed by the `target_feature = "simd128"` cfg gate on this
/// item); `pts` must be non-empty (`pts[0]` is read unconditionally).
unsafe fn raster_metrics_wasm(pts: &[Vec2], x0: &mut f32, y0: &mut f32, x1: &mut f32, y1: &mut f32, perim: &mut f32) -> usize {
  use core::arch::wasm32::{f32x4, f32x4_abs, f32x4_add, f32x4_extract_lane, f32x4_pmax, f32x4_pmin, f32x4_splat, f32x4_sub, i32x4_shuffle, v128, v128_load};
  let len = pts.len();
  let ptr = pts.as_ptr();
  let mut i = 1usize;
  // SAFETY: `simd128` is statically enabled and caller ensures `len >= 3`; `Vec2` is
  // `#[repr(C)] { x: f32, y: f32 }` (8 bytes), so `i >= 1 && i + 2 <= len` guarantees
  // 4 readable `f32`s at `ptr.add(i)`.
  unsafe {
    let p0 = *ptr;
    let mut min_xy = f32x4(*x0, *y0, *x0, *y0);
    let mut max_xy = f32x4(*x1, *y1, *x1, *y1);
    let mut perim_v = f32x4_splat(0.0);
    let mut prev_q = f32x4(0.0, 0.0, p0.x, p0.y);
    while i + 2 <= len {
      let cur = v128_load(ptr.add(i).cast::<v128>());
      // WASM `f32x4_pmin(a, b)` = `(b < a) ? b : a` and `f32x4_pmax(a, b)` = `(a < b) ? b : a`,
      // returning the non-NaN first operand `min_xy`/`max_xy` whenever `cur` is NaN,
      // matching Rust `f32::min`/`f32::max`, x86 `_mm_min_ps(cur, min_xy)`, and ARM64 `vminnmq_f32`.
      min_xy = f32x4_pmin(min_xy, cur);
      max_xy = f32x4_pmax(max_xy, cur);
      let prv = i32x4_shuffle::<2, 3, 4, 5>(prev_q, cur);
      perim_v = f32x4_add(perim_v, f32x4_abs(f32x4_sub(cur, prv)));
      prev_q = cur;
      i += 2;
    }
    *x0 = f32x4_extract_lane::<0>(min_xy).min(f32x4_extract_lane::<2>(min_xy));
    *y0 = f32x4_extract_lane::<1>(min_xy).min(f32x4_extract_lane::<3>(min_xy));
    *x1 = f32x4_extract_lane::<0>(max_xy).max(f32x4_extract_lane::<2>(max_xy));
    *y1 = f32x4_extract_lane::<1>(max_xy).max(f32x4_extract_lane::<3>(max_xy));
    *perim += (f32x4_extract_lane::<0>(perim_v) + f32x4_extract_lane::<1>(perim_v))
      + (f32x4_extract_lane::<2>(perim_v) + f32x4_extract_lane::<3>(perim_v));
  }
  i
}

/// Shared allocation/work estimate and raster-mode selection. Built once per
/// uncached paint, then passed through to the backend.
pub(crate) struct RasterMetrics {
  pub(crate) x0: f32,
  pub(crate) y0: f32,
  pub(crate) x1: f32,
  pub(crate) y1: f32,
  pub(crate) perim: f32,
  pub(crate) points: usize,
}
impl RasterMetrics {
  pub(crate) fn new(contours: &[Contour]) -> Self {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    let mut perim = 0.0f32;
    let mut points = 0usize;
    #[cfg(all(feature = "cpu", target_arch = "x86_64"))]
    let has_avx2 = crate::simd::use_avx2();
    for c in contours {
      let pts = c.points.as_slice();
      let Some(&last) = pts.last() else {
        continue;
      };
      let len = pts.len();
      points = points.saturating_add(len);
      let mut prev = last;
      #[allow(unused_mut)]
      let mut i = 0usize;
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      if len >= 3 {
        let p0 = pts[0];
        x0 = x0.min(p0.x);
        y0 = y0.min(p0.y);
        x1 = x1.max(p0.x);
        y1 = y1.max(p0.y);
        perim += (p0.x - last.x).abs() + (p0.y - last.y).abs();
        #[cfg(feature = "cpu")]
        let done = if len >= 5 && has_avx2 {
          // SAFETY: `has_avx2` verified AVX2 via CPUID and `len >= 5`.
          #[allow(unsafe_code)]
          unsafe {
            raster_metrics_avx2(pts, &mut x0, &mut y0, &mut x1, &mut y1, &mut perim)
          }
        } else {
          // SAFETY: SSE2 is statically enabled and `len >= 3`.
          #[allow(unsafe_code)]
          unsafe {
            raster_metrics_sse2(pts, &mut x0, &mut y0, &mut x1, &mut y1, &mut perim)
          }
        };
        #[cfg(not(feature = "cpu"))]
        let done = {
          // SAFETY: SSE2 is statically enabled and `len >= 3`.
          #[allow(unsafe_code)]
          unsafe {
            raster_metrics_sse2(pts, &mut x0, &mut y0, &mut x1, &mut y1, &mut perim)
          }
        };
        i = done;
        prev = pts[i - 1];
      }
      #[cfg(target_arch = "aarch64")]
      if len >= 4 {
        use core::arch::aarch64::{vabsq_f32, vaddq_f32, vaddvq_f32, vdupq_n_f32, vextq_f32, vld1q_f32, vmaxnmq_f32, vminnmq_f32, vsubq_f32};
        let ptr = pts.as_ptr();
        let p0 = pts[0];
        x0 = x0.min(p0.x);
        y0 = y0.min(p0.y);
        x1 = x1.max(p0.x);
        y1 = y1.max(p0.y);
        perim += (p0.x - last.x).abs() + (p0.y - last.y).abs();
        // SAFETY: `Vec2` is `#[repr(C)] { x: f32, y: f32 }` (8 bytes); `i >= 1 && i + 2 <= len`
        // guarantees 4 readable `f32`s at `ptr.add(i)` with AoS `vld1q_f32` (no deinterleave).
        #[allow(unsafe_code)]
        unsafe {
          let init_min = [x0, y0, x0, y0];
          let init_max = [x1, y1, x1, y1];
          let mut min_xy = vld1q_f32(init_min.as_ptr());
          let mut max_xy = vld1q_f32(init_max.as_ptr());
          let mut perim_v = vdupq_n_f32(0.0);
          let mut prev_q = vld1q_f32([0.0f32, 0.0, p0.x, p0.y].as_ptr());
          i = 1;
          while i + 2 <= len {
            let cur = vld1q_f32(ptr.add(i).cast::<f32>());
            min_xy = vminnmq_f32(min_xy, cur);
            max_xy = vmaxnmq_f32(max_xy, cur);
            let prv = vextq_f32::<2>(prev_q, cur);
            perim_v = vaddq_f32(perim_v, vabsq_f32(vsubq_f32(cur, prv)));
            prev_q = cur;
            i += 2;
          }
          let mut mins = [0.0f32; 4];
          let mut maxs = [0.0f32; 4];
          core::arch::aarch64::vst1q_f32(mins.as_mut_ptr(), min_xy);
          core::arch::aarch64::vst1q_f32(maxs.as_mut_ptr(), max_xy);
          x0 = mins[0].min(mins[2]);
          y0 = mins[1].min(mins[3]);
          x1 = maxs[0].max(maxs[2]);
          y1 = maxs[1].max(maxs[3]);
          perim += vaddvq_f32(perim_v);
          prev = *ptr.add(i - 1);
        }
      }
      #[cfg(all(feature = "cpu", target_arch = "arm"))]
      if len >= 4 {
        // Same lane layout and reduction order as the AArch64 path above.
        let p0 = pts[0];
        x0 = x0.min(p0.x);
        y0 = y0.min(p0.y);
        x1 = x1.max(p0.x);
        y1 = y1.max(p0.y);
        perim += (p0.x - last.x).abs() + (p0.y - last.y).abs();
        let mut st = [x0, y0, x0, y0, x1, y1, x1, y1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, p0.x, p0.y];
        let done = crate::simd::arm32_raster_metrics(pts, &mut st);
        if done > 0 {
          x0 = st[0].min(st[2]);
          y0 = st[1].min(st[3]);
          x1 = st[4].max(st[6]);
          y1 = st[5].max(st[7]);
          perim += (st[8] + st[9]) + (st[10] + st[11]);
          i = done;
          prev = pts[i - 1];
        } else {
          i = 1;
          prev = p0;
        }
      }
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      if len >= 3 {
        let p0 = pts[0];
        x0 = x0.min(p0.x);
        y0 = y0.min(p0.y);
        x1 = x1.max(p0.x);
        y1 = y1.max(p0.y);
        perim += (p0.x - last.x).abs() + (p0.y - last.y).abs();
        // SAFETY: `simd128` is statically enabled and `len >= 3`.
        #[allow(unsafe_code)]
        let done = unsafe { raster_metrics_wasm(pts, &mut x0, &mut y0, &mut x1, &mut y1, &mut perim) };
        i = done;
        prev = pts[i - 1];
      }
      for &p in &pts[i..] {
        x0 = x0.min(p.x);
        y0 = y0.min(p.y);
        x1 = x1.max(p.x);
        y1 = y1.max(p.y);
        perim += (p.x - prev.x).abs() + (p.y - prev.y).abs();
        prev = p;
      }
    }
    Self { x0, y0, x1, y1, perim, points }
  }
  pub(crate) fn sparse(&self, canvas_px: usize) -> bool {
    self.sparse_for(canvas_px, false)
  }

  /// Selects sparse `CellRaster` vs dense `Rasterizer` for a paint. On ARM64,
  /// solid fills run a single-pass fused NEON `sweep_and_fill_solid_rows_neon`
  /// (16-float cache-line zero-scan, no intermediate `cov` buffer), so dense
  /// wins up to much larger/more complex shapes, while gradients still prefer
  /// sparse spans (`gradient_row_spans`).
  pub(crate) fn sparse_for(&self, canvas_px: usize, _is_solid: bool) -> bool {
    let Self { x0, y0, x1, y1, perim, .. } = *self;
    if !(x1 > x0 && y1 > y0) {
      return false;
    }
    if ((x1 - x0).max(y1 - y0)) <= 42.0 {
      return false;
    }
    #[cfg(target_arch = "aarch64")]
    let density = if canvas_px <= 448 * 448 {
      128.0
    } else if canvas_px <= 1024 * 1024 {
      64.0
    } else {
      24.0
    };
    #[cfg(not(target_arch = "aarch64"))]
    let density = if canvas_px <= 448 * 448 { 64.0 } else { 8.0 };
    perim * density < (x1 - x0) * (y1 - y0)
  }
}

#[cfg(test)]
mod flatten_tests {
  use super::*;
  use alloc::vec;

  #[test]
  fn flatten_path_collapses_consecutive_duplicate_straight_vertices() {
    let mut vertices = vec![Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), Vec2::new(10.0, 10.0)];
    vertices.extend(core::iter::repeat_n(Vec2::new(10.0, 10.0), 400));
    let zeros = vec![Vec2::ZERO; vertices.len()];
    let data = PathData {
      vertices,
      in_tangents: zeros.clone(),
      out_tangents: zeros,
      closed: true,
    };
    let contour = flatten_path(&data, &Mat2x3::IDENTITY, 0.125);
    assert_eq!(contour.points, vec![Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), Vec2::new(10.0, 10.0), Vec2::new(0.0, 0.0)]);
    assert_eq!(contour.anchors, vec![true; 4]);
  }
}
