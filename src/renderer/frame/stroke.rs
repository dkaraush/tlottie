//! Converts flattened paths into connected stroke outlines.
//!
//! Open paths emit one contour; closed paths emit an outer and inner ring
//! with opposite winding. Input cleanup lives here so every renderer sees
//! identical stroke geometry.

#[cfg(not(feature = "std"))]
use crate::compat::FloatExt as _;
use crate::geometry::Contour;
use crate::math::Vec2;
use crate::renderer::frame::budget::Budget;
use crate::{Error, Limit, Result};
use alloc::vec::Vec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cap {
  Butt,
  Round,
  Square,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Join {
  Miter,
  Round,
  Bevel,
}

/// Tangent-turn threshold at non-anchor (curve-sample) vertices: below it
/// the vertex is a flattening artifact of a smooth curve (no join at all);
/// above it FT inserts a ROUND corner regardless of the configured join
/// (VFT:1385-1396, SW_FT_SMALL_CUBIC_THRESHOLD/4 = pi/32).
const COS_SMOOTH: f32 = 0.995_184_7; // cos(pi/32)

/// Straight-continuation epsilon on the turn cross product (matches the
/// legacy stroker's collinearity test).
const EPS_TURN: f32 = 1e-6;

/// Sagitta tolerance for polygonal join/cap arcs, in device px (~1/5px,
/// sub-pixel smooth while halving round-cap/join vertex count vs 0.05px).
const ARC_TOL: f32 = 0.18;

/// Do not retain pathological stroke-segment buffers between calls.
const SEGMENT_REUSE_CAP: usize = 512;

struct Border {
  pts: Vec<Vec2>,
  /// FT `movable` (VFT:392-423): the last point is a straight-segment
  /// end offset that the next corner may REPLACE instead of append.
  movable: bool,
}

impl Border {
  fn new(pts: Vec<Vec2>) -> Border {
    Border { pts, movable: false }
  }

  /// FT border_lineto: replace-if-movable, else append (with the 1/32px
  /// dedupe of VFT:404-407); then adopt `movable`. CRITICAL: a deduped
  /// (skipped) lineto returns BEFORE the flag update (VFT:407 `return`),
  /// leaving the border non-movable — updating the flag on the skip
  /// path let the next lineto REPLACE a point that was never emitted
  /// (measured: ate a notch wall on GameEmoji's slit glyphs, a
  /// 2,217px phantom-coverage needle).
  #[inline(always)]
  fn line_to(&mut self, p: Vec2, movable: bool) {
    if self.movable {
      if let Some(last) = self.pts.last_mut() {
        *last = p;
      }
    } else {
      if let Some(q) = self.pts.last() {
        if (q.x - p.x).abs() < 0.03125 && (q.y - p.y).abs() < 0.03125 {
          return;
        }
      }
      self.pts.push(p);
    }
    self.movable = movable;
  }

  /// Fast path for `push_dedup` when caller already ensured `self.pts.len() < self.pts.capacity()`
  /// (or falls back to `push` safely), and optionally sets `self.movable = next_movable`.
  #[inline(always)]
  fn push_dedup_with_movable(&mut self, p: Vec2, next_movable: bool) {
    let len = self.pts.len();
    if len > 0 {
      // SAFETY: `len > 0` guarantees `len - 1 < self.pts.len()`.
      #[allow(unsafe_code)]
      let q = unsafe { *self.pts.get_unchecked(len - 1) };
      if (q.x - p.x).abs() < 0.03125 && (q.y - p.y).abs() < 0.03125 {
        return;
      }
    }
    if len < self.pts.capacity() {
      // SAFETY: `len < self.pts.capacity()` guarantees slot `len` is writable.
      #[allow(unsafe_code)]
      unsafe {
        self.pts.as_mut_ptr().add(len).write(p);
        self.pts.set_len(len + 1);
      }
    } else {
      self.pts.push(p);
    }
    self.movable = next_movable;
  }

  /// Appends `p` with 1/32px dedupe and clears `movable`, skipping the
  /// replace-if-movable check when the caller always disables `movable`.
  #[inline(always)]
  fn push_dedup(&mut self, p: Vec2) {
    self.movable = false;
    self.push_dedup_with_movable(p, false);
  }

  /// Polygonal arc around `center`, radius `r`, from unit vector `start`
  /// to unit vector `end` while sweeping `sweep` radians. The start point
  /// is already present, so emission starts at step 1.
  #[cfg(test)]
  fn arc_to(&mut self, center: Vec2, r: f32, start: Vec2, end: Vec2, sweep: f32) {
    let step = (8.0 * ARC_TOL / r.max(1e-3)).sqrt().clamp(0.0655, 0.35);
    self.arc_to_step(center, r, start, end, sweep, step);
  }

  fn arc_to_step(&mut self, center: Vec2, r: f32, start: Vec2, end: Vec2, sweep: f32, step: f32) {
    self.movable = false;
    let steps = ceil_pos_fast((sweep.abs() / step).min(48.0)).clamp(1, 48);
    self.pts.reserve(steps);
    if steps == 1 {
      self.pts.push(Vec2::new(center.x + r * end.x, center.y + r * end.y));
      return;
    }
    // Single polynomial `sin_cos_small` (`|delta| <= step <= 0.35`) + 2D rotation
    // recurrence: zero `atan2f`, zero `ceilf`, zero `sincosf` libm calls!
    let delta = sweep / (steps as f32);
    let (sin_d, cos_d) = if delta.abs() <= 0.4 { sin_cos_small(delta) } else { delta.sin_cos() };
    let mut cx = start.x;
    let mut cy = start.y;
    for _ in 1..steps {
      let nx = cx * cos_d - cy * sin_d;
      let ny = cx * sin_d + cy * cos_d;
      cx = nx;
      cy = ny;
      self.pts.push(Vec2::new(center.x + r * cx, center.y + r * cy));
    }
    self.pts.push(Vec2::new(center.x + r * end.x, center.y + r * end.y));
  }
}

/// One cleaned polyline segment.
pub(crate) struct StrokeSegment {
  /// Segment start point.
  p: Vec2,
  /// Unit direction.
  d: Vec2,
  /// Euclidean length.
  len: f32,
  /// FT "line status": true when both endpoints are authored anchors —
  /// the only case the inside-corner intersection optimization applies
  /// (curve chords behave as FT curve pieces, line_length = 0).
  is_line: bool,
  /// Whether the start vertex `p` is an authored anchor (avoids indexing
  /// `anchors[start_idx]` inside the corner loop and shrinks the struct to 24B).
  start_anchor: bool,
  /// A sub-1/64px segment was dropped immediately before this one: the
  /// corner spanning the gap is a trim/authoring seam that rlottie's
  /// 26.6 grid never sees — it joins the real segments with the
  /// CONFIGURED join (never the inserted cusp round; RestrictedEmoji
  /// rainbow fold tips are flat over-limit bevels in rlottie).
  gap_before: bool,
}

/// Fast exact `ceil` for non-negative finite `x < 2^23` (eliminates `libm ceilf`
/// PLT calls on x86_64 without SSE4.1).
#[inline(always)]
fn ceil_pos_fast(x: f32) -> usize {
  let i = x as i32;
  (i + i32::from(x > i as f32)) as usize
}

/// Full-`f32`-precision `sin_cos(d)` for `|d| <= 0.4` rad (`step <= 0.35` rad):
/// max error `< 1.3e-7` for sin, `< 6e-9` for cos; eliminates `libm sincosf`/`cosf`.
#[inline(always)]
fn sin_cos_small(d: f32) -> (f32, f32) {
  let d2 = d * d;
  let sin = d * (1.0 + d2 * (-0.166_666_67 + d2 * 0.008_333_334));
  let cos = 1.0 + d2 * (-0.5 + d2 * (0.041_666_668 - d2 * 0.001_388_889));
  (sin, cos)
}

/// Full-`f32`-precision `atan2(y, x)` using degree-7 minimax polynomial on `[0, 1]`
/// (max error `< 3e-7` rad, eliminates `libm atan2f` PLT calls on round joins).
#[inline(always)]
fn atan2_fast(y: f32, x: f32) -> f32 {
  let ax = x.abs();
  let ay = y.abs();
  let swap = ay > ax;
  let (num, den) = if swap { (ax, ay) } else { (ay, ax) };
  if den == 0.0 {
    return 0.0;
  }
  let u = num / den;
  let u2 = u * u;
  // Minimax polynomial for `atan(u) / u` on `[0, 1]` (max error < 2.5e-7).
  let p = ((((-0.013_480_47 * u2 + 0.057_477_314) * u2 - 0.121_239_07) * u2 + 0.195_635_93) * u2 - 0.332_994_6) * u2 + 0.999_995_65;
  let mut a = u * p;
  if swap {
    a = core::f32::consts::FRAC_PI_2 - a;
  }
  if x < 0.0 {
    a = core::f32::consts::PI - a;
  }
  if y < 0.0 { -a } else { a }
}

const MIN_LEN_SQ: f32 = 0.015625 * 0.015625; // exact 2^-12

/// AVX2 8-segment direction/length batch builder for contiguous `pts[s..s+9]`.
/// Returns `Some(8)` if all 8 segments are finite and `len_sq > MIN_LEN_SQ`,
/// writing all 8 `StrokeSegment`s into `dst`; returns `None` if any segment in
/// the batch is degenerate (caller falls back to scalar for those 8 segments).
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
///
/// # Safety
///
/// The running CPU must support AVX2 (callers check `crate::simd::use_avx2()`); `s + 9 <= pts.len()`; if
/// `has_all_anchors`, `anchors.len() >= s + 9`; `dst` must be valid for writes of 8 `StrokeSegment`s.
unsafe fn build_segments_batch8_avx2(
  pts: &[Vec2],
  anchors: &[bool],
  has_all_anchors: bool,
  s: usize,
  dst: *mut StrokeSegment,
  dropped_gap: &mut bool,
) -> bool {
  use core::arch::x86_64::{
    _mm256_add_ps, _mm256_and_ps, _mm256_cmp_ps, _mm256_div_ps, _mm256_loadu_ps, _mm256_movemask_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_shuffle_ps, _mm256_sqrt_ps, _mm256_storeu_ps,
    _mm256_sub_ps, _CMP_GT_OQ, _CMP_LT_OQ,
  };
  // SAFETY: Caller verified AVX2, `s + 8 < pts.len()`, and `dst` has 8 writable slots.
  unsafe {
    let ptr = pts.as_ptr().add(s);
    let p0_a = _mm256_loadu_ps(ptr.cast::<f32>());
    let p0_b = _mm256_loadu_ps(ptr.add(4).cast::<f32>());
    let p1_a = _mm256_loadu_ps(ptr.add(1).cast::<f32>());
    let p1_b = _mm256_loadu_ps(ptr.add(5).cast::<f32>());
    let d_a = _mm256_sub_ps(p1_a, p0_a); // [dx0, dy0, dx1, dy1 | dx2, dy2, dx3, dy3]
    let d_b = _mm256_sub_ps(p1_b, p0_b); // [dx4, dy4, dx5, dy5 | dx6, dy6, dx7, dy7]
    // Lane order after shuffle: [0, 1, 4, 5 | 2, 3, 6, 7]
    let dx = _mm256_shuffle_ps::<0x88>(d_a, d_b);
    let dy = _mm256_shuffle_ps::<0xDD>(d_a, d_b);
    let len_sq = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
    let gt_min = _mm256_cmp_ps::<_CMP_GT_OQ>(len_sq, _mm256_set1_ps(MIN_LEN_SQ));
    let lt_inf = _mm256_cmp_ps::<_CMP_LT_OQ>(len_sq, _mm256_set1_ps(f32::INFINITY));
    if _mm256_movemask_ps(_mm256_and_ps(gt_min, lt_inf)) != 0xFF {
      return false;
    }
    let len = _mm256_sqrt_ps(len_sq);
    let inv_len = _mm256_div_ps(_mm256_set1_ps(1.0), len);
    let ux = _mm256_mul_ps(dx, inv_len);
    let uy = _mm256_mul_ps(dy, inv_len);
    let mut lens = [0.0f32; 8];
    let mut uxs = [0.0f32; 8];
    let mut uys = [0.0f32; 8];
    _mm256_storeu_ps(lens.as_mut_ptr(), len);
    _mm256_storeu_ps(uxs.as_mut_ptr(), ux);
    _mm256_storeu_ps(uys.as_mut_ptr(), uy);
    // Map lane order [0, 1, 4, 5, 2, 3, 6, 7] back to segment indices 0..8.
    const MAP: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];
    let first_gap = core::mem::take(dropped_gap);
    if has_all_anchors {
      for (k, &lane) in MAP.iter().enumerate() {
        let a0 = *anchors.get_unchecked(s + k);
        let a1 = *anchors.get_unchecked(s + k + 1);
        dst.add(k).write(StrokeSegment {
          p: *ptr.add(k),
          d: Vec2::new(uxs[lane], uys[lane]),
          len: lens[lane],
          is_line: a0 && a1,
          start_anchor: a0,
          gap_before: k == 0 && first_gap,
        });
      }
    } else {
      for (k, &lane) in MAP.iter().enumerate() {
        let a0 = anchors.get(s + k).copied().unwrap_or(true);
        let a1 = anchors.get(s + k + 1).copied().unwrap_or(true);
        dst.add(k).write(StrokeSegment {
          p: *ptr.add(k),
          d: Vec2::new(uxs[lane], uys[lane]),
          len: lens[lane],
          is_line: a0 && a1,
          start_anchor: a0,
          gap_before: k == 0 && first_gap,
        });
      }
    }
  }
  true
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[allow(unsafe_code)]
/// # Safety
///
/// SSE2 must be available (statically guaranteed by the `target_feature = "sse2"` cfg gate on this item);
/// `s + 5 <= pts.len()`; if `has_all_anchors`, `anchors.len() >= s + 5`; `dst` must be valid for writes of 4 `StrokeSegment`s.
unsafe fn build_segments_batch4_sse2(
  pts: &[Vec2],
  anchors: &[bool],
  has_all_anchors: bool,
  s: usize,
  dst: *mut StrokeSegment,
  dropped_gap: &mut bool,
) -> bool {
  use core::arch::x86_64::{
    _mm_add_ps, _mm_and_ps, _mm_cmpgt_ps, _mm_cmplt_ps, _mm_div_ps, _mm_loadu_ps, _mm_movemask_ps, _mm_mul_ps, _mm_set1_ps, _mm_shuffle_ps, _mm_sqrt_ps, _mm_storeu_ps, _mm_sub_ps,
  };
  // SAFETY: SSE2 is statically enabled, `s + 4 < pts.len()`, and `dst` has 4 writable slots.
  unsafe {
    let ptr = pts.as_ptr().add(s);
    let p0_a = _mm_loadu_ps(ptr.cast::<f32>());
    let p0_b = _mm_loadu_ps(ptr.add(2).cast::<f32>());
    let p1_a = _mm_loadu_ps(ptr.add(1).cast::<f32>());
    let p1_b = _mm_loadu_ps(ptr.add(3).cast::<f32>());
    let d_a = _mm_sub_ps(p1_a, p0_a); // [dx0, dy0, dx1, dy1]
    let d_b = _mm_sub_ps(p1_b, p0_b); // [dx2, dy2, dx3, dy3]
    let dx = _mm_shuffle_ps::<0x88>(d_a, d_b);
    let dy = _mm_shuffle_ps::<0xDD>(d_a, d_b);
    let len_sq = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy));
    let valid = _mm_and_ps(_mm_cmpgt_ps(len_sq, _mm_set1_ps(MIN_LEN_SQ)), _mm_cmplt_ps(len_sq, _mm_set1_ps(f32::INFINITY)));
    if _mm_movemask_ps(valid) != 0xF {
      return false;
    }
    let len = _mm_sqrt_ps(len_sq);
    let inv_len = _mm_div_ps(_mm_set1_ps(1.0), len);
    let ux = _mm_mul_ps(dx, inv_len);
    let uy = _mm_mul_ps(dy, inv_len);
    let mut lens = [0.0f32; 4];
    let mut uxs = [0.0f32; 4];
    let mut uys = [0.0f32; 4];
    _mm_storeu_ps(lens.as_mut_ptr(), len);
    _mm_storeu_ps(uxs.as_mut_ptr(), ux);
    _mm_storeu_ps(uys.as_mut_ptr(), uy);
    let first_gap = core::mem::take(dropped_gap);
    if has_all_anchors {
      for k in 0..4 {
        let a0 = *anchors.get_unchecked(s + k);
        let a1 = *anchors.get_unchecked(s + k + 1);
        dst.add(k).write(StrokeSegment {
          p: *ptr.add(k),
          d: Vec2::new(uxs[k], uys[k]),
          len: lens[k],
          is_line: a0 && a1,
          start_anchor: a0,
          gap_before: k == 0 && first_gap,
        });
      }
    } else {
      for k in 0..4 {
        let a0 = anchors.get(s + k).copied().unwrap_or(true);
        let a1 = anchors.get(s + k + 1).copied().unwrap_or(true);
        dst.add(k).write(StrokeSegment {
          p: *ptr.add(k),
          d: Vec2::new(uxs[k], uys[k]),
          len: lens[k],
          is_line: a0 && a1,
          start_anchor: a0,
          gap_before: k == 0 && first_gap,
        });
      }
    }
  }
  true
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(unsafe_code)]
/// # Safety
///
/// NEON must be available (architecturally mandatory on aarch64); `s + 5 <= pts.len()`; if
/// `has_all_anchors`, `anchors.len() >= s + 5`; `dst` must be valid for writes of 4 `StrokeSegment`s.
unsafe fn build_segments_batch4_neon(
  pts: &[Vec2],
  anchors: &[bool],
  has_all_anchors: bool,
  s: usize,
  dst: *mut StrokeSegment,
  dropped_gap: &mut bool,
) -> bool {
  use core::arch::aarch64::{vandq_u32, vcgtq_f32, vcltq_f32, vdivq_f32, vdupq_n_f32, vfmaq_f32, vld2q_f32, vminvq_u32, vmulq_f32, vsqrtq_f32, vst1q_f32, vsubq_f32};
  // SAFETY: NEON is mandatory on aarch64, `s + 4 < pts.len()`, and `dst` has 4 writable slots.
  unsafe {
    let ptr = pts.as_ptr().add(s);
    let p0 = vld2q_f32(ptr.cast::<f32>());
    let p1 = vld2q_f32(ptr.add(1).cast::<f32>());
    let dx = vsubq_f32(p1.0, p0.0);
    let dy = vsubq_f32(p1.1, p0.1);
    let len_sq = vfmaq_f32(vmulq_f32(dx, dx), dy, dy);
    let valid = vandq_u32(vcgtq_f32(len_sq, vdupq_n_f32(MIN_LEN_SQ)), vcltq_f32(len_sq, vdupq_n_f32(f32::INFINITY)));
    if vminvq_u32(valid) == 0 {
      return false;
    }
    let len = vsqrtq_f32(len_sq);
    let inv_len = vdivq_f32(vdupq_n_f32(1.0), len);
    let ux = vmulq_f32(dx, inv_len);
    let uy = vmulq_f32(dy, inv_len);
    let mut lens = [0.0f32; 4];
    let mut uxs = [0.0f32; 4];
    let mut uys = [0.0f32; 4];
    vst1q_f32(lens.as_mut_ptr(), len);
    vst1q_f32(uxs.as_mut_ptr(), ux);
    vst1q_f32(uys.as_mut_ptr(), uy);
    let first_gap = core::mem::take(dropped_gap);
    if has_all_anchors {
      for k in 0..4 {
        let a0 = *anchors.get_unchecked(s + k);
        let a1 = *anchors.get_unchecked(s + k + 1);
        dst.add(k).write(StrokeSegment {
          p: *ptr.add(k),
          d: Vec2::new(uxs[k], uys[k]),
          len: lens[k],
          is_line: a0 && a1,
          start_anchor: a0,
          gap_before: k == 0 && first_gap,
        });
      }
    } else {
      for k in 0..4 {
        let a0 = anchors.get(s + k).copied().unwrap_or(true);
        let a1 = anchors.get(s + k + 1).copied().unwrap_or(true);
        dst.add(k).write(StrokeSegment {
          p: *ptr.add(k),
          d: Vec2::new(uxs[k], uys[k]),
          len: lens[k],
          is_line: a0 && a1,
          start_anchor: a0,
          gap_before: k == 0 && first_gap,
        });
      }
    }
  }
  true
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[allow(unsafe_code)]
/// # Safety
///
/// `simd128` must be available (statically guaranteed by the `target_feature = "simd128"` cfg gate on this
/// item); `s + 5 <= pts.len()`; if `has_all_anchors`, `anchors.len() >= s + 5`; `dst` must be valid for writes of 4
/// `StrokeSegment`s.
unsafe fn build_segments_batch4_wasm(
  pts: &[Vec2],
  anchors: &[bool],
  has_all_anchors: bool,
  s: usize,
  dst: *mut StrokeSegment,
  dropped_gap: &mut bool,
) -> bool {
  use core::arch::wasm32::{
    f32x4_add, f32x4_div, f32x4_extract_lane, f32x4_gt, f32x4_lt, f32x4_mul, f32x4_splat, f32x4_sqrt, f32x4_sub, i32x4_all_true, i32x4_shuffle, v128, v128_and, v128_load,
  };
  // SAFETY: `simd128` is statically enabled, `s + 4 < pts.len()`, and `dst` has 4 writable slots.
  unsafe {
    let ptr = pts.as_ptr().add(s);
    let p0_a = v128_load(ptr.cast::<v128>());
    let p0_b = v128_load(ptr.add(2).cast::<v128>());
    let p1_a = i32x4_shuffle::<2, 3, 4, 5>(p0_a, p0_b);
    let p1_b = v128_load(ptr.add(3).cast::<v128>());
    let d_a = f32x4_sub(p1_a, p0_a); // [dx0, dy0, dx1, dy1]
    let d_b = f32x4_sub(p1_b, p0_b); // [dx2, dy2, dx3, dy3]
    let dx = i32x4_shuffle::<0, 2, 4, 6>(d_a, d_b);
    let dy = i32x4_shuffle::<1, 3, 5, 7>(d_a, d_b);
    let len_sq = f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy));
    let valid = v128_and(f32x4_gt(len_sq, f32x4_splat(MIN_LEN_SQ)), f32x4_lt(len_sq, f32x4_splat(f32::INFINITY)));
    if !i32x4_all_true(valid) {
      return false;
    }
    let len = f32x4_sqrt(len_sq);
    let inv_len = f32x4_div(f32x4_splat(1.0), len);
    let ux = f32x4_mul(dx, inv_len);
    let uy = f32x4_mul(dy, inv_len);
    let lens = [
      f32x4_extract_lane::<0>(len),
      f32x4_extract_lane::<1>(len),
      f32x4_extract_lane::<2>(len),
      f32x4_extract_lane::<3>(len),
    ];
    let uxs = [
      f32x4_extract_lane::<0>(ux),
      f32x4_extract_lane::<1>(ux),
      f32x4_extract_lane::<2>(ux),
      f32x4_extract_lane::<3>(ux),
    ];
    let uys = [
      f32x4_extract_lane::<0>(uy),
      f32x4_extract_lane::<1>(uy),
      f32x4_extract_lane::<2>(uy),
      f32x4_extract_lane::<3>(uy),
    ];
    let first_gap = core::mem::take(dropped_gap);
    if has_all_anchors {
      for k in 0..4 {
        let a0 = *anchors.get_unchecked(s + k);
        let a1 = *anchors.get_unchecked(s + k + 1);
        dst.add(k).write(StrokeSegment {
          p: *ptr.add(k),
          d: Vec2::new(uxs[k], uys[k]),
          len: lens[k],
          is_line: a0 && a1,
          start_anchor: a0,
          gap_before: k == 0 && first_gap,
        });
      }
    } else {
      for k in 0..4 {
        let a0 = anchors.get(s + k).copied().unwrap_or(true);
        let a1 = anchors.get(s + k + 1).copied().unwrap_or(true);
        dst.add(k).write(StrokeSegment {
          p: *ptr.add(k),
          d: Vec2::new(uxs[k], uys[k]),
          len: lens[k],
          is_line: a0 && a1,
          start_anchor: a0,
          gap_before: k == 0 && first_gap,
        });
      }
    }
  }
  true
}

/// Strokes one flattened, deduplicated subpath (caller: `stroke_polyline`
/// after its sanitizer). Appends 1 contour (open) or up to 2 rings
/// (closed) to `out`. Winding: bands +1, closed inner rings -1.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stroke_outline(
  pts: &[Vec2],
  anchors: &[bool],
  closed: bool,
  hw: f32,
  cap: Cap,
  join: Join,
  miter_limit: f32,
  pool: &mut Vec<Vec<Vec2>>,
  segments: &mut Vec<StrokeSegment>,
  out: &mut Vec<Contour>,
  budget: &Budget,
) -> Result<()> {
  let ml = if miter_limit.is_finite() { miter_limit.max(1.0) } else { 4.0 };
  let anchor_at = |i: usize| anchors.get(i).copied().unwrap_or(true);

  // Segment list; degenerate directions (post-dedupe pathologies) are
  // dropped, merging their neighbors.
  let n = pts.len();
  let seg_count = if closed { n } else { n.saturating_sub(1) };
  segments.clear();
  segments.try_reserve(seg_count).map_err(|_| Error::LimitExceeded(Limit::RenderMemory))?;
  out.try_reserve(2).map_err(|_| Error::LimitExceeded(Limit::RenderMemory))?;
  let mut dropped_gap = false;
  if seg_count > 0 {
    let has_all_anchors = anchors.len() >= n;
    let dst_segs = segments.spare_capacity_mut();
    #[allow(unused_variables)]
    let dst_ptr = dst_segs.as_mut_ptr().cast::<StrokeSegment>();
    let mut seg_out = 0usize;
    let mut s = 0usize;
    #[allow(unused_variables)]
    let contig_end = seg_count.min(n.saturating_sub(1));
    #[cfg(all(feature = "cpu", target_arch = "x86_64"))]
    if contig_end >= 8 && crate::simd::use_avx2() {
      while s + 8 <= contig_end {
        // SAFETY: AVX2 verified via CPUID, `s + 8 <= n - 1 < n`, and `seg_out + 8 <= seg_count <= capacity`.
        #[allow(unsafe_code)]
        let ok = unsafe { build_segments_batch8_avx2(pts, anchors, has_all_anchors, s, dst_ptr.add(seg_out), &mut dropped_gap) };
        if ok {
          seg_out += 8;
          s += 8;
          continue;
        }
        let end = s + 8;
        let mut prev_anchor = if has_all_anchors { anchors[s] } else { anchor_at(s) };
        while s < end {
          let p0 = pts[s];
          let p1 = pts[s + 1];
          let next_anchor = if has_all_anchors { anchors[s + 1] } else { anchor_at(s + 1) };
          let dx = p1.x - p0.x;
          let dy = p1.y - p0.y;
          let len_sq = dx * dx + dy * dy;
          if !(len_sq > MIN_LEN_SQ) || !len_sq.is_finite() {
            dropped_gap = true;
            prev_anchor = next_anchor;
            s += 1;
            continue;
          }
          let len = len_sq.sqrt();
          let inv_len = 1.0 / len;
          dst_segs[seg_out].write(StrokeSegment {
            p: p0,
            d: Vec2::new(dx * inv_len, dy * inv_len),
            len,
            is_line: prev_anchor && next_anchor,
            start_anchor: prev_anchor,
            gap_before: core::mem::take(&mut dropped_gap),
          });
          seg_out += 1;
          prev_anchor = next_anchor;
          s += 1;
        }
      }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    while s + 4 <= contig_end {
      // SAFETY: SSE2 statically enabled, `s + 4 <= n - 1 < n`, and `seg_out + 4 <= seg_count <= capacity`.
      #[allow(unsafe_code)]
      let ok = unsafe { build_segments_batch4_sse2(pts, anchors, has_all_anchors, s, dst_ptr.add(seg_out), &mut dropped_gap) };
      if ok {
        seg_out += 4;
        s += 4;
        continue;
      }
      let end = s + 4;
      let mut prev_anchor = if has_all_anchors { anchors[s] } else { anchor_at(s) };
      while s < end {
        let p0 = pts[s];
        let p1 = pts[s + 1];
        let next_anchor = if has_all_anchors { anchors[s + 1] } else { anchor_at(s + 1) };
        let dx = p1.x - p0.x;
        let dy = p1.y - p0.y;
        let len_sq = dx * dx + dy * dy;
        if !(len_sq > MIN_LEN_SQ) || !len_sq.is_finite() {
          dropped_gap = true;
          prev_anchor = next_anchor;
          s += 1;
          continue;
        }
        let len = len_sq.sqrt();
        let inv_len = 1.0 / len;
        dst_segs[seg_out].write(StrokeSegment {
          p: p0,
          d: Vec2::new(dx * inv_len, dy * inv_len),
          len,
          is_line: prev_anchor && next_anchor,
          start_anchor: prev_anchor,
          gap_before: core::mem::take(&mut dropped_gap),
        });
        seg_out += 1;
        prev_anchor = next_anchor;
        s += 1;
      }
    }
    #[cfg(target_arch = "aarch64")]
    while s + 4 <= contig_end {
      // SAFETY: NEON is mandatory on aarch64, `s + 4 <= n - 1 < n`, and `seg_out + 4 <= seg_count <= capacity`.
      #[allow(unsafe_code)]
      let ok = unsafe { build_segments_batch4_neon(pts, anchors, has_all_anchors, s, dst_ptr.add(seg_out), &mut dropped_gap) };
      if ok {
        seg_out += 4;
        s += 4;
        continue;
      }
      let end = s + 4;
      let mut prev_anchor = if has_all_anchors { anchors[s] } else { anchor_at(s) };
      while s < end {
        let p0 = pts[s];
        let p1 = pts[s + 1];
        let next_anchor = if has_all_anchors { anchors[s + 1] } else { anchor_at(s + 1) };
        let dx = p1.x - p0.x;
        let dy = p1.y - p0.y;
        let len_sq = dx * dx + dy * dy;
        if !(len_sq > MIN_LEN_SQ) || !len_sq.is_finite() {
          dropped_gap = true;
          prev_anchor = next_anchor;
          s += 1;
          continue;
        }
        let len = len_sq.sqrt();
        let inv_len = 1.0 / len;
        dst_segs[seg_out].write(StrokeSegment {
          p: p0,
          d: Vec2::new(dx * inv_len, dy * inv_len),
          len,
          is_line: prev_anchor && next_anchor,
          start_anchor: prev_anchor,
          gap_before: core::mem::take(&mut dropped_gap),
        });
        seg_out += 1;
        prev_anchor = next_anchor;
        s += 1;
      }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    while s + 4 <= contig_end {
      // SAFETY: `simd128` is statically enabled, `s + 4 <= n - 1 < n`, and `seg_out + 4 <= seg_count <= capacity`.
      #[allow(unsafe_code)]
      let ok = unsafe { build_segments_batch4_wasm(pts, anchors, has_all_anchors, s, dst_ptr.add(seg_out), &mut dropped_gap) };
      if ok {
        seg_out += 4;
        s += 4;
        continue;
      }
      let end = s + 4;
      let mut prev_anchor = if has_all_anchors { anchors[s] } else { anchor_at(s) };
      while s < end {
        let p0 = pts[s];
        let p1 = pts[s + 1];
        let next_anchor = if has_all_anchors { anchors[s + 1] } else { anchor_at(s + 1) };
        let dx = p1.x - p0.x;
        let dy = p1.y - p0.y;
        let len_sq = dx * dx + dy * dy;
        if !(len_sq > MIN_LEN_SQ) || !len_sq.is_finite() {
          dropped_gap = true;
          prev_anchor = next_anchor;
          s += 1;
          continue;
        }
        let len = len_sq.sqrt();
        let inv_len = 1.0 / len;
        dst_segs[seg_out].write(StrokeSegment {
          p: p0,
          d: Vec2::new(dx * inv_len, dy * inv_len),
          len,
          is_line: prev_anchor && next_anchor,
          start_anchor: prev_anchor,
          gap_before: core::mem::take(&mut dropped_gap),
        });
        seg_out += 1;
        prev_anchor = next_anchor;
        s += 1;
      }
    }
    if s < seg_count {
      let mut prev_anchor = if has_all_anchors { anchors[s] } else { anchor_at(s) };
      while s < seg_count {
        let p0 = pts[s];
        let j = if s + 1 == n { 0 } else { s + 1 };
        let p1 = pts[j];
        let next_anchor = if has_all_anchors { anchors[j] } else { anchor_at(j) };
        let dx = p1.x - p0.x;
        let dy = p1.y - p0.y;
        let len_sq = dx * dx + dy * dy;
        if !(len_sq > MIN_LEN_SQ) || !len_sq.is_finite() {
          dropped_gap = true;
          prev_anchor = next_anchor;
          s += 1;
          continue;
        }
        let len = len_sq.sqrt();
        let inv_len = 1.0 / len;
        dst_segs[seg_out].write(StrokeSegment {
          p: p0,
          d: Vec2::new(dx * inv_len, dy * inv_len),
          len,
          is_line: prev_anchor && next_anchor,
          start_anchor: prev_anchor,
          gap_before: core::mem::take(&mut dropped_gap),
        });
        seg_out += 1;
        prev_anchor = next_anchor;
        s += 1;
      }
    }
    // SAFETY: `segments.try_reserve(seg_count)` succeeded above and `seg_out <= seg_count`,
    // and every slot in `0..seg_out` was initialized via `MaybeUninit::write`.
    #[allow(unsafe_code)]
    unsafe {
      segments.set_len(seg_out);
    }
  }
  // Trailing drops wrap onto the closed seam (or are absorbed by the
  // open end cap).
  let seam_gap = dropped_gap || segments.first().is_some_and(|s| s.gap_before);
  if segments.is_empty() {
    return Ok(());
  }

  // A corner emits at most one inside point and max(2, arc_steps)
  // outside points; segment ends add two, and the initial offsets add two.
  // Open assembly may copy either complete border and adds two round caps.
  // Charge this upper bound once, before growing either outline vector.
  let step = (8.0 * ARC_TOL / hw.max(1e-3)).sqrt().clamp(0.0655, 0.35);
  let (_, cos_step) = sin_cos_small(step);
  let cos_step_safe = cos_step + 1e-4;
  let cos_step_lo = cos_step - 1e-4;
  let cos_2step = 2.0 * cos_step * cos_step - 1.0;
  let cos_2step_safe = cos_2step + 1e-4;
  let cos_3step = 4.0 * cos_step * cos_step * cos_step - 3.0 * cos_step;
  let cos_3step_lo = cos_3step - 1e-4;
  let cos_4step_safe = (2.0 * cos_2step * cos_2step - 1.0) + 1e-4;
  let arc_steps = ceil_pos_fast(core::f32::consts::PI / step).clamp(1, 48);
  let border_points = segments.len().saturating_mul(arc_steps.max(2) + 3).saturating_add(2);
  let reserved = border_points.saturating_mul(if closed { 1 } else { 2 }).saturating_add(2 * arc_steps);
  budget.points(reserved)?;
  let mut b0 = Border::new(pool.pop().unwrap_or_default());
  let mut b1 = Border::new(pool.pop().unwrap_or_default());
  b0.pts.clear();
  b1.pts.clear();
  // Reserve enough for straight/smooth borders (2*segs + 2 covers moveto + all
  // corners + closed seam without a final realloc; extra slack for round joins),
  // capped by `border_points` already charged to `budget`.
  let extra_cap = if matches!(join, Join::Round) { 16 } else { 4 };
  let initial_cap = segments.len().saturating_mul(2).saturating_add(extra_cap).min(border_points);
  b0.pts.try_reserve(initial_cap).map_err(|_| Error::LimitExceeded(Limit::RenderMemory))?;
  b1.pts.try_reserve(initial_cap).map_err(|_| Error::LimitExceeded(Limit::RenderMemory))?;

  // Subpath start: moveto on each border (movable = false).
  let first_seg = &segments[0];
  let first_d = first_seg.d;
  let first_p = first_seg.p;
  let n0 = Vec2::new(-first_d.y * hw, first_d.x * hw);
  b0.pts.push(Vec2::new(first_p.x + n0.x, first_p.y + n0.y));
  b1.pts.push(Vec2::new(first_p.x - n0.x, first_p.y - n0.y));

  let half_hw = 0.5 * hw;
  let mut prev_d = first_d;
  let mut prev_len = if first_seg.is_line { first_seg.len } else { 0.0 };
  let mut prev_raw = first_seg.len;

  // Segment 0 end offsets (no corner before segment 0).
  {
    let q = Vec2::new(first_p.x + first_d.x * first_seg.len, first_p.y + first_d.y * first_seg.len);
    b0.line_to(Vec2::new(q.x + n0.x, q.y + n0.y), true);
    b1.line_to(Vec2::new(q.x - n0.x, q.y - n0.y), true);
  }

  for seg in &segments[1..] {
    let cross = prev_d.x * seg.d.y - prev_d.y * seg.d.x;
    let dot = prev_d.x * seg.d.x + prev_d.y * seg.d.y;
    let nn_x = -seg.d.y * hw;
    let nn_y = seg.d.x * hw;
    if !(cross.abs() < EPS_TURN && dot >= 0.0) {
      let vertex_anchor = seg.start_anchor;
      if !vertex_anchor && !seg.gap_before && dot >= COS_SMOOTH {
        // Inline smooth-curve fast path (~90%+ of vertices in flattened curves):
        // `!vertex_anchor` guarantees `seg.is_line == false` (`cur_len == 0`), so
        // the inside border never intersects and the outside border always uses the
        // smooth offset-line intersection without calling `process_corner`.
        // Since `dot in [0.9951847, 1.0]`, `e = 0.5*(1 - dot) <= 0.00241`, so
        // `0.5 * (1 + e + e^2)` matches `1 / (1 + dot)` to <= 1 ULP without `divss`/`fdiv`.
        let e = 0.5 * (1.0 - dot);
        let k = half_hw * (1.0 + e * (1.0 + e));
        let sum_x = (-prev_d.y - seg.d.y) * k;
        let sum_y = (prev_d.x + seg.d.x) * k;
        if cross > 0.0 {
          b0.push_dedup(Vec2::new(seg.p.x + nn_x, seg.p.y + nn_y));
          b1.line_to(Vec2::new(seg.p.x - sum_x, seg.p.y - sum_y), false);
        } else {
          b1.push_dedup(Vec2::new(seg.p.x - nn_x, seg.p.y - nn_y));
          b0.line_to(Vec2::new(seg.p.x + sum_x, seg.p.y + sum_y), false);
        }
        // Both borders now have `movable == false`: push segment end offsets directly.
        let q = Vec2::new(seg.p.x + seg.d.x * seg.len, seg.p.y + seg.d.y * seg.len);
        b0.push_dedup_with_movable(Vec2::new(q.x + nn_x, q.y + nn_y), true);
        b1.push_dedup_with_movable(Vec2::new(q.x - nn_x, q.y - nn_y), true);
        prev_d = seg.d;
        prev_len = 0.0;
        prev_raw = seg.len;
        continue;
      } else {
        let cur_len = if seg.is_line { seg.len } else { 0.0 };
        process_corner(
          &mut b0,
          &mut b1,
          seg.p,
          prev_d,
          seg.d,
          cross,
          dot,
          prev_len,
          cur_len,
          prev_raw,
          seg.len,
          vertex_anchor,
          seg.gap_before,
          hw,
          join,
          ml,
          step,
          cos_step_safe,
          cos_step_lo,
          cos_2step_safe,
          cos_3step_lo,
          cos_4step_safe,
        );
      }
    }
    // Segment end offsets (movable — the next inside intersection may
    // replace them).
    let q = Vec2::new(seg.p.x + seg.d.x * seg.len, seg.p.y + seg.d.y * seg.len);
    b0.line_to(Vec2::new(q.x + nn_x, q.y + nn_y), true);
    b1.line_to(Vec2::new(q.x - nn_x, q.y - nn_y), true);
    prev_d = seg.d;
    prev_len = if seg.is_line { seg.len } else { 0.0 };
    prev_raw = seg.len;
  }

  let mut generated;
  if closed {
    // Seam corner back into the first segment (VFT:1640-1660), then
    // close border 0 unreversed / border 1 reversed (VFT:1663-1664).
    let cross = prev_d.x * first_d.y - prev_d.y * first_d.x;
    let dot = prev_d.x * first_d.x + prev_d.y * first_d.y;
    if !(cross.abs() < EPS_TURN && dot >= 0.0) {
      let first_len = if first_seg.is_line { first_seg.len } else { 0.0 };
      let first_raw = first_seg.len;
      process_corner(
        &mut b0,
        &mut b1,
        first_p,
        prev_d,
        first_d,
        cross,
        dot,
        prev_len,
        first_len,
        prev_raw,
        first_raw,
        anchor_at(0),
        seam_gap,
        hw,
        join,
        ml,
        step,
        cos_step_safe,
        cos_step_lo,
        cos_2step_safe,
        cos_3step_lo,
        cos_4step_safe,
      );
    }
    generated = b0.pts.len() + b1.pts.len();
    ring_close(&mut b0.pts);
    // Canonical flip: FT-natural band winding is opposite the legacy
    // normalized() pieces; reverse b0 so bands land at +1.
    b0.pts.reverse();
    // For b1, `ring_close(&mut b1.pts, true)` followed by `b1.pts.reverse()`
    // cancels both reversals and leaves `b1.pts[1..]` in original forward order.
    if b1.pts.len() < 3 {
      b1.pts.clear();
    } else {
      b1.pts.copy_within(1.., 0);
      b1.pts.pop();
    }
    // Fully-inverted inset (shape thinner than the band EVERYWHERE:
    // min bbox dim <= 2*hw): no true hole can exist, but the inset
    // ring still traces an opposite-winding loop that would cancel
    // the disc interior — rlottie renders these FILLED (its inverted
    // offset cubics loop-the-loop and "cover the negative sector",
    // VFT:1527-1531 comment; the piece-era corpus, which cannot make
    // holes, graded CLEAN against it: FinanceEmoji dot discs).
    // Emit the outer (larger-|area|) ring alone in exactly that
    // regime; anything bigger keeps both rings (a broader 2*hw rule
    // measured -182 CLEAN on the corpus).
    let (drop_inner, keep_b0) = {
      let limit = 2.0 * hw;
      let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
      let mut within = true;
      for p in pts {
        x0 = x0.min(p.x);
        y0 = y0.min(p.y);
        x1 = x1.max(p.x);
        y1 = y1.max(p.y);
        if x1 - x0 > limit || y1 - y0 > limit {
          within = false;
          break;
        }
      }
      if !within {
        (false, true)
      } else {
        // ... and ONLY for a genuine annulus pair (opposite ring
        // orientations). Degenerate self-retracing dot paths emit two
        // SAME-sign displaced discs whose union is the disc rlottie
        // draws — dropping one carved half-moons out of NewsEmoji's
        // round planets. Elongated closed strokes still need both loops.
        let width = x1 - x0;
        let height = y1 - y0;
        let max_dim = width.max(height);
        let min_dim = width.min(height);
        if x1 >= x0 && y1 >= y0 && max_dim <= limit && min_dim >= 0.9 * max_dim {
          let a0 = ring_area(&b0.pts);
          let a1 = ring_area(&b1.pts);
          if a0 * a1 < 0.0 {
            (true, a0.abs() >= a1.abs())
          } else {
            (false, true)
          }
        } else {
          (false, true)
        }
      }
    };
    for (ring, keep) in [(b0.pts, keep_b0), (b1.pts, !drop_inner || !keep_b0)] {
      if keep && ring.len() >= 3 {
        out.push(Contour {
          points: ring,
          anchors: Vec::new(),
          inv_lin: None,
        });
      } else {
        pool.push(ring);
      }
    }
  } else {
    // Open assembly in canonical (+1) winding directly without a full-loop
    // reverse: border1 forward, reversed end cap (-n -> +n), border0 reversed,
    // reversed start cap (+n -> -n). Cyclic polygon is identical to reversing
    // `[b0, end_cap, b1_rev, start_cap]`.
    let last = match segments.last() {
      Some(s) => s,
      None => return Ok(()),
    };
    let end_center = Vec2::new(last.p.x + last.d.x * last.len, last.p.y + last.d.y * last.len);
    generated = b0.pts.len() + b1.pts.len();
    let original_len = b1.pts.len();
    let mut loop_pts = b1.pts;
    let cap_extra = match cap {
      Cap::Butt => 0,
      Cap::Square => 4,
      Cap::Round => 2 * arc_steps,
    };
    loop_pts.try_reserve(b0.pts.len() + cap_extra).map_err(|_| Error::LimitExceeded(Limit::RenderMemory))?;
    // Precompute reversed round-cap rotation (+PI / steps) once for both caps.
    // Note `arc_steps >= 9` always (`PI / 0.35 = 8.98`), so `PI / arc_steps <= 0.35`.
    let cap_rot = if matches!(cap, Cap::Round) && arc_steps > 1 && hw > 0.0 {
      let delta = core::f32::consts::PI / (arc_steps as f32);
      Some(if delta <= 0.4 { sin_cos_small(delta) } else { delta.sin_cos() })
    } else {
      None
    };
    emit_cap_rev(&mut loop_pts, end_center, last.d, hw, cap, arc_steps, cap_rot);
    loop_pts.extend(b0.pts.iter().rev().copied());
    pool.push(b0.pts);
    emit_cap_rev(&mut loop_pts, first_p, Vec2::new(-first_d.x, -first_d.y), hw, cap, arc_steps, cap_rot);
    generated += loop_pts.len() - original_len;
    if loop_pts.len() >= 3 {
      out.push(Contour {
        points: loop_pts,
        anchors: Vec::new(),
        inv_lin: None,
      });
    } else {
      pool.push(loop_pts);
    }
  }
  debug_assert!(generated <= reserved);
  budget.finish_expansion(reserved, generated);
  Ok(())
}

/// FT process_corner (VFT:1033-1060) + inside (VFT:846-897) + outside
/// (VFT:899-1031) with rlottie's fixed enum choices (MITER_FIXED; conics
/// unreachable). `d_in`/`d_out` unit; `prev_len`/`next_len` are 0 for
/// curve chords (disables the inside intersection, VFT:861-871).
#[allow(clippy::too_many_arguments)]
fn process_corner(
  b0: &mut Border,
  b1: &mut Border,
  p: Vec2,
  d_in: Vec2,
  d_out: Vec2,
  cross: f32,
  dot: f32,
  prev_len: f32,
  next_len: f32,
  prev_raw: f32,
  next_raw: f32,
  vertex_anchor: bool,
  gap_before: bool,
  hw: f32,
  join: Join,
  ml: f32,
  arc_step: f32,
  cos_step_safe: f32,
  cos_step_lo: f32,
  cos_2step_safe: f32,
  cos_3step_lo: f32,
  cos_4step_safe: f32,
) {
  // Reversal: turn == +pi by convention (VFT:776, 926-928).
  let reversal = cross.abs() < EPS_TURN && dot < 0.0;
  // turn > 0 -> inside is border 0 (VFT:1043-1049).
  let inside_is_b0 = if reversal { true } else { cross > 0.0 };

  let n_in = Vec2::new(-d_in.y, d_in.x);
  let n_out = Vec2::new(-d_out.y, d_out.x);

  // Corner classification (the legacy stroker's corpus-proven rules,
  // stroke.rs:313-352 + 395-411, mapped onto FT semantics):
  // - smooth curve samples get continuation geometry;
  // - a sharp turn between two flattening-scale segments (min raw len
  //   < hw) at a non-anchor vertex is a curve-interior CUSP — FT's
  //   inserted ROUND (VFT:1387-1396);
  // - a sharp non-anchor turn between REAL-length segments is a path
  //   corner whose anchors were lost (trim splices) — configured join;
  // - a corner spanning a dropped sub-1/64px segment is a seam rlottie
  //   never sees: configured join (over-limit miters go FLAT — the
  //   RestrictedEmoji rainbow fold tips).
  let smooth = !vertex_anchor && dot >= COS_SMOOTH && !reversal && !gap_before;
  let cusp = !vertex_anchor && !gap_before && dot < COS_SMOOTH && prev_raw.min(next_raw) < hw;
  let eff_join = if cusp { Join::Round } else { join };

  let (si, so) = if inside_is_b0 { (1.0f32, -1.0f32) } else { (-1.0, 1.0) };

  // ---- inside border ----
  {
    let bi: &mut Border = if inside_is_b0 { b0 } else { b1 };
    // Intersection needs both neighbors straight and long enough:
    // len >= |hw tan(theta)| with theta = half turn (VFT:861-871).
    let denom = 1.0 + dot;
    let can_intersect = !reversal && denom > 1e-6 && bi.movable && prev_len > 0.0 && next_len > 0.0 && {
      let t = (hw * cross / denom).abs();
      prev_len >= t && next_len >= t
    };
    if can_intersect {
      let k = hw / denom;
      let ip = Vec2::new(p.x + si * (n_in.x + n_out.x) * k, p.y + si * (n_in.y + n_out.y) * k);
      bi.line_to(ip, false);
    } else {
      // Double-back: keep incoming end offset, append outgoing start
      // offset (VFT:874-894).
      bi.push_dedup(Vec2::new(p.x + si * n_out.x * hw, p.y + si * n_out.y * hw));
    }
  }

  // ---- outside border ----
  {
    let bo: &mut Border = if inside_is_b0 { b1 } else { b0 };
    if smooth {
      // Offset-line intersection: the polyline analogue of FT's
      // translated-control-point bulge (overshoot ~hw*phi^2/8).
      let denom = 1.0 + dot;
      if denom > 1e-6 {
        let k = hw / denom;
        bo.line_to(Vec2::new(p.x + so * (n_in.x + n_out.x) * k, p.y + so * (n_in.y + n_out.y) * k), false);
      }
      return;
    }
    match eff_join {
      Join::Round => {
        let end = Vec2::new(so * n_out.x, so * n_out.y);
        if !reversal && dot >= cos_step_safe {
          // Turn angle is strictly `< arc_step` (guaranteed `steps == 1`), so
          // skip both `atan2f` and `arc_to` division/ceil completely.
          bo.movable = false;
          bo.pts.push(Vec2::new(p.x + hw * end.x, p.y + hw * end.y));
          return;
        }
        let start = Vec2::new(so * n_in.x, so * n_in.y);
        if !reversal && dot <= cos_step_lo && dot >= cos_2step_safe {
          // Turn angle is strictly in `(arc_step, 2 * arc_step)` (guaranteed `steps == 2`):
          // the single intermediate arc point is the exact unit bisector, skipping both
          // `atan2f` and `sincosf`.
          let inv = hw / (2.0 + 2.0 * dot).sqrt();
          bo.movable = false;
          bo.pts.reserve(2);
          bo.pts.push(Vec2::new(p.x + (start.x + end.x) * inv, p.y + (start.y + end.y) * inv));
          bo.pts.push(Vec2::new(p.x + hw * end.x, p.y + hw * end.y));
          return;
        }
        if !reversal && dot <= cos_3step_lo && dot >= cos_4step_safe {
          // Turn angle is strictly in `(3 * arc_step, 4 * arc_step)` (guaranteed `steps == 4`):
          // exact 3-bisector construction with 2 sqrts, skipping `atan2f` and `sincosf`.
          let inv_m = 1.0 / (2.0 + 2.0 * dot).sqrt();
          let mx = (start.x + end.x) * inv_m;
          let my = (start.y + end.y) * inv_m;
          let dot_half = start.x * mx + start.y * my;
          let inv_q = hw / (2.0 + 2.0 * dot_half).sqrt();
          bo.movable = false;
          bo.pts.reserve(4);
          bo.pts.push(Vec2::new(p.x + (start.x + mx) * inv_q, p.y + (start.y + my) * inv_q));
          bo.pts.push(Vec2::new(p.x + hw * mx, p.y + hw * my));
          bo.pts.push(Vec2::new(p.x + (mx + end.x) * inv_q, p.y + (my + end.y) * inv_q));
          bo.pts.push(Vec2::new(p.x + hw * end.x, p.y + hw * end.y));
          return;
        }
        let sweep = if reversal {
          // VFT:776 — turn == pi resolves to -rotate*2 of the
          // outside side; in vector terms the semicircle bulges
          // through the reversal direction.
          -so * core::f32::consts::PI
        } else {
          atan2_fast(cross, dot)
        };
        bo.arc_to_step(p, hw, start, end, sweep, arc_step);
      }
      Join::Bevel | Join::Miter => {
        let denom = 1.0 + dot;
        // Over-limit test: ml * cos(theta/2) < 1, with
        // cos^2(theta/2) = (1+dot)/2 (VFT:934-938). Reversals have
        // denom -> 0: always over-limit -> bevel stub.
        let within = matches!(join, Join::Miter) && denom > 1e-6 && ml * ml * denom * 0.5 >= 1.0;
        if within && matches!(eff_join, Join::Miter) {
          // Miter tip lies ON the incoming offset line, so the
          // replace-if-movable lineto is collinear-safe
          // (VFT:1004-1013 keeps `movable` set).
          let k = hw / denom;
          bo.line_to(Vec2::new(p.x + so * (n_in.x + n_out.x) * k, p.y + so * (n_in.y + n_out.y) * k), false);
          if next_len <= 0.0 {
            // Curve corner: FT appends the outgoing start
            // offset too (VFT:1016-1025).
            bo.push_dedup(Vec2::new(p.x + so * n_out.x * hw, p.y + so * n_out.y * hw));
          }
        } else {
          // Fixed bevel: the chord needs BOTH the incoming end
          // offset and the outgoing start offset — clear movable
          // FIRST so the lineto appends instead of replacing
          // (VFT:957-958; replacing here ate a sliver of the
          // band — the OutlineEmoji "notch" corpus signature).
          bo.push_dedup(Vec2::new(p.x + so * n_out.x * hw, p.y + so * n_out.y * hw));
        }
      }
    }
  }
}

/// Signed shoelace area of a ring (inner/outer + orientation-pair
/// classification for the fully-inverted-inset rule).
fn ring_area(pts: &[Vec2]) -> f32 {
  let Some(&(mut prev)) = pts.last() else {
    return 0.0;
  };
  let mut a = 0.0f32;
  for &p in pts {
    a += prev.x * p.y - p.x * prev.y;
    prev = p;
  }
  a
}

/// FT border_close (VFT:337-390): the provisional start offset (moveto) is
/// superseded by the final corner point — copy last into slot 0 and drop
/// it; optionally reverse the interior (winding canonicalization).
fn ring_close(pts: &mut Vec<Vec2>) {
  if pts.len() < 3 {
    pts.clear();
    return;
  }
  if let Some(&last) = pts.last() {
    if let Some(first) = pts.first_mut() {
      *first = last;
    }
    pts.pop();
  }
}

/// Reversed cap boundary from the `-n` side to the `+n` side of direction `d`
/// at `end`, bulging through `d` (matches reversing `emit_cap` directly).
fn emit_cap_rev(out: &mut Vec<Vec2>, end: Vec2, d: Vec2, hw: f32, cap: Cap, arc_steps: usize, cap_rot: Option<(f32, f32)>) {
  let n = Vec2::new(-d.y * hw, d.x * hw);
  match cap {
    Cap::Butt => {}
    Cap::Square => {
      let e = Vec2::new(end.x + d.x * hw, end.y + d.y * hw);
      out.push(Vec2::new(e.x - n.x, e.y - n.y));
      out.push(Vec2::new(e.x + n.x, e.y + n.y));
    }
    Cap::Round => {
      // Semicircle from -n = (d.y, -d.x)*hw to +n bulging through d:
      // 1 `sin_cos` (hoisted across both caps) + 2D rotation recurrence avoids
      // `atan2f` and per-step `sincosf`.
      let steps = arc_steps;
      if steps <= 1 {
        return;
      }
      out.reserve(steps - 1);
      let (sin_d, cos_d) = if let Some(rot) = cap_rot {
        rot
      } else {
        (core::f32::consts::PI / (steps as f32)).sin_cos()
      };
      let mut cx = d.y;
      let mut cy = -d.x;
      for _ in 1..steps {
        let nx = cx * cos_d - cy * sin_d;
        let ny = cx * sin_d + cy * cos_d;
        cx = nx;
        cy = ny;
        out.push(Vec2::new(end.x + hw * cx, end.y + hw * cy));
      }
    }
  }
}

/// Sanitizes and strokes a flattened polyline.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stroke_polyline(
  points: &[Vec2],
  point_anchors: &[bool],
  closed: bool,
  hw: f32,
  cap: Cap,
  join: Join,
  miter_limit: f32,
  pool: &mut Vec<Vec<Vec2>>,
  segments: &mut Vec<StrokeSegment>,
  anchors: &mut Vec<bool>,
  out: &mut Vec<Contour>,
  _solo: bool,
  budget: &Budget,
) -> Result<()> {
  if !(hw > 0.0) || !hw.is_finite() {
    return Ok(());
  }

  let mut pts = pool.pop().unwrap_or_default();
  pts.clear();
  budget.points(points.len())?;
  pts.try_reserve(points.len()).map_err(|_| Error::LimitExceeded(Limit::RenderMemory))?;
  anchors.clear();
  anchors.try_reserve(points.len()).map_err(|_| Error::LimitExceeded(Limit::RenderMemory))?;
  if !points.is_empty() {
    let dst_pts = pts.spare_capacity_mut();
    let dst_anchors = anchors.spare_capacity_mut();
    let mut out_len = 0usize;
    let mut last_x = 0.0f32;
    let mut last_y = 0.0f32;
    if point_anchors.len() >= points.len() {
      for (&point, &anchor) in points.iter().zip(point_anchors.iter()) {
        if !(point.x.is_finite() && point.y.is_finite()) {
          continue;
        }
        if out_len == 0 || (last_x - point.x).abs() > 1e-6 || (last_y - point.y).abs() > 1e-6 {
          dst_pts[out_len].write(point);
          dst_anchors[out_len].write(anchor);
          last_x = point.x;
          last_y = point.y;
          out_len += 1;
        } else if anchor {
          // SAFETY: `out_len > 0`, so `dst_anchors[out_len - 1]` was initialized above.
          #[allow(unsafe_code)]
          unsafe {
            *dst_anchors[out_len - 1].assume_init_mut() = true;
          }
        }
      }
    } else if point_anchors.is_empty() {
      for &point in points {
        if !(point.x.is_finite() && point.y.is_finite()) {
          continue;
        }
        if out_len == 0 || (last_x - point.x).abs() > 1e-6 || (last_y - point.y).abs() > 1e-6 {
          dst_pts[out_len].write(point);
          dst_anchors[out_len].write(true);
          last_x = point.x;
          last_y = point.y;
          out_len += 1;
        }
      }
    } else {
      for (index, &point) in points.iter().enumerate() {
        if !(point.x.is_finite() && point.y.is_finite()) {
          continue;
        }
        let anchor = point_anchors.get(index).copied().unwrap_or(true);
        if out_len == 0 || (last_x - point.x).abs() > 1e-6 || (last_y - point.y).abs() > 1e-6 {
          dst_pts[out_len].write(point);
          dst_anchors[out_len].write(anchor);
          last_x = point.x;
          last_y = point.y;
          out_len += 1;
        } else if anchor {
          // SAFETY: `out_len > 0`, so `dst_anchors[out_len - 1]` was initialized above.
          #[allow(unsafe_code)]
          unsafe {
            *dst_anchors[out_len - 1].assume_init_mut() = true;
          }
        }
      }
    }
    // SAFETY: Both `pts` and `anchors` reserved `points.len()`, `out_len <= points.len()`,
    // and every element in `0..out_len` was initialized via `MaybeUninit::write`.
    #[allow(unsafe_code)]
    unsafe {
      pts.set_len(out_len);
      anchors.set_len(out_len);
    }
  }

  if closed
    && pts.len() > 1
    && pts
      .first()
      .zip(pts.last())
      .is_some_and(|(first, last)| (first.x - last.x).abs() < 1e-6 && (first.y - last.y).abs() < 1e-6)
  {
    pts.pop();
    anchors.pop();
  }

  if pts.len() < 2 {
    if anchors.capacity() > SEGMENT_REUSE_CAP {
      *anchors = Vec::new();
    }
    pool.push(pts);
    return Ok(());
  }

  stroke_outline(&pts, anchors, closed, hw, cap, join, miter_limit, pool, segments, out, budget)?;
  if segments.capacity() > SEGMENT_REUSE_CAP {
    *segments = Vec::new();
  }
  if anchors.capacity() > SEGMENT_REUSE_CAP {
    *anchors = Vec::new();
  }
  pts.clear();
  pool.push(pts);
  Ok(())
}

#[cfg(test)]
#[path = "tests/stroke.rs"]
mod tests;
