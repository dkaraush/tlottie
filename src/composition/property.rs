//! Animated properties: keyframes, temporal easing, evaluation.
//!
//! Evaluation is pure (no caching yet); the monotonic-cursor fast path and
//! interned easing LUTs come with the performance phases.

use crate::math::{Color, Vec2};
use alloc::vec::Vec;

/// Temporal easing between two keyframes: a cubic bezier through (0,0),
/// (ox,oy), (ix,iy), (1,1) mapping normalized time to normalized progress.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Easing {
  pub ox: f32,
  pub oy: f32,
  pub ix: f32,
  pub iy: f32,
  pub hold: bool,
}

impl Easing {
  pub const LINEAR: Easing = Easing {
    ox: 1.0 / 3.0,
    oy: 1.0 / 3.0,
    ix: 2.0 / 3.0,
    iy: 2.0 / 3.0,
    hold: false,
  };
  pub const HOLD: Easing = Easing {
    ox: 0.0,
    oy: 0.0,
    ix: 1.0,
    iy: 1.0,
    hold: true,
  };

  /// Maps normalized segment time `t` in [0,1] to eased progress.
  #[inline(always)]
  pub fn ease(&self, t: f32) -> f32 {
    if self.hold || !(t > 0.0) {
      return 0.0;
    }
    if t >= 1.0 {
      return 1.0;
    }
    // Fast path: control points on the diagonal = linear (55%+ of keyframes).
    if (self.ox - self.oy).abs() < 1e-6 && (self.ix - self.iy).abs() < 1e-6 {
      return t;
    }
    // Fast path: uniform X (`x(u) == u`), skip root solve completely.
    if (self.ox - (1.0 / 3.0)).abs() < 1e-6 && (self.ix - (2.0 / 3.0)).abs() < 1e-6 {
      return cubic_at(self.oy, self.iy, t);
    }
    ease_cubic(self.ox, self.oy, self.ix, self.iy, t)
  }
}

/// Cubic bezier value with endpoints 0 and 1: B(t) = ((a*t + b)*t + c)*t.
#[inline(always)]
fn cubic_at(c1: f32, c2: f32, t: f32) -> f32 {
  let a = 3.0 * (c1 - c2) + 1.0;
  let b = 3.0 * (c2 - 2.0 * c1);
  let c = 3.0 * c1;
  ((a * t + b) * t + c) * t
}

/// Solves `x(u) == target` via cubically-convergent Halley iteration (with fast
/// reciprocal on x86_64 SSE2 and aarch64 NEON) and evaluates `y(u)`.
/// Kept out of line so [`Easing::ease`] inlines its linear/hold fast paths into
/// `Timeline::segment` without code bloat.
#[inline(never)]
fn ease_cubic(ox: f32, oy: f32, ix: f32, iy: f32, target: f32) -> f32 {
  let u = solve_bezier_parameter(ox, ix, target);
  cubic_at(oy, iy, u)
}

#[inline(always)]
fn fast_rcp_pos(d: f32) -> f32 {
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON FP reciprocal estimate/step are mandatory on aarch64;
    // one Newton-Raphson step produces full f32 precision for positive `d`.
    #[allow(unsafe_code)]
    unsafe {
      use core::arch::aarch64::{vrecpes_f32, vrecpss_f32};
      let e = vrecpes_f32(d);
      e * vrecpss_f32(d, e)
    }
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    // SAFETY: SSE2 is guaranteed by `target_feature = "sse2"`; one NR step
    // refines `_mm_rcp_ss` (~12-bit) to full 23-bit f32 precision without `divss`.
    #[allow(unsafe_code)]
    unsafe {
      use core::arch::x86_64::{_mm_cvtss_f32, _mm_rcp_ss, _mm_set_ss};
      let e = _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(d)));
      e * (2.0 - d * e)
    }
  }
  #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "sse2"))))]
  {
    1.0 / d
  }
}

#[cold]
#[inline(never)]
fn bisect_bezier_parameter(a: f32, b: f32, c: f32, target: f32) -> f32 {
  // Bisection fallback: x(u) is monotonic in u for valid easing curves.
  // 16 iterations give 2^-16 ≈ 1.5e-5 precision (matching solver's 1e-5 tol).
  let (mut lo, mut hi) = (0.0f32, 1.0f32);
  for _ in 0..16 {
    let mid = 0.5 * (lo + hi);
    if ((a * mid + b) * mid + c) * mid < target {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  0.5 * (lo + hi)
}

/// Finds parameter `u` such that x(u) == target, via Newton iteration (using
/// fast hardware reciprocal + 1 NR step on x86_64/aarch64) with cold bisection
/// fallback.
#[inline(always)]
fn solve_bezier_parameter(c1: f32, c2: f32, target: f32) -> f32 {
  let a = 3.0 * (c1 - c2) + 1.0;
  let b = 3.0 * (c2 - 2.0 * c1);
  let c = 3.0 * c1;
  let a3 = 3.0 * a;
  let b2 = 2.0 * b;
  let mut u = target;
  for _ in 0..8 {
    let x = ((a * u + b) * u + c) * u - target;
    if x.abs() < 1e-5 {
      return u;
    }
    let d = (a3 * u + b2) * u + c;
    if d.abs() < 1e-6 {
      break;
    }
    let step = if d > 0.0 {
      x * fast_rcp_pos(d)
    } else {
      x / d
    };
    let u_next = u - step;
    u = if u_next <= 0.0 {
      0.0
    } else if u_next >= 1.0 {
      1.0
    } else {
      u_next
    };
  }
  bisect_bezier_parameter(a, b, c, target)
}

/// One keyframe: value at frame `t`, eased toward the next keyframe.
#[derive(Debug, Clone)]
pub(crate) struct Keyframe<T> {
  pub t: f32,
  pub value: T,
  /// Explicit segment end value (legacy `e` field); `None` means the next
  /// keyframe's `value` is the end.
  pub end: Option<T>,
  pub easing: Easing,
  /// Spatial bezier tangents `[to.x, to.y, ti.x, ti.y]` (position tracks
  /// only): the value travels a cubic curve, not a straight line.
  pub spatial: Option<[f32; 4]>,
}

/// Keyframe list that is non-empty *by construction* — the first keyframe is
/// stored inline, so evaluation never faces an empty list. Keyframes are in
/// FILE order; `sorted` says whether times are non-decreasing (the normal
/// case, evaluated by binary search). Unsorted lists exist in real files and
/// must be evaluated with rlottie's file-order semantics (lottiemodel.h
/// LOTAnimInfo::value): front/back range checks first, then the FIRST
/// segment in file order containing the frame.
#[derive(Debug, Clone)]
pub(crate) struct Timeline<T> {
  pub first: Keyframe<T>,
  pub rest: Vec<Keyframe<T>>,
  pub sorted: bool,
}

/// A possibly-animated property.
#[derive(Debug, Clone)]
pub(crate) enum Property<T> {
  Static(T),
  Animated(Timeline<T>),
}

/// Types that can be interpolated between keyframes.
pub(crate) trait Lerp: Clone {
  /// Heap storage allocated by cloning this value (scalar values allocate none).
  fn clone_heap_bytes(&self) -> usize {
    0
  }

  fn lerp(&self, other: &Self, t: f32) -> Self;

  /// Interpolation honoring spatial tangents; only meaningful for Vec2
  /// (positions). Default ignores the tangents.
  fn lerp_spatial(&self, other: &Self, t: f32, _spatial: &Option<[f32; 4]>) -> Self {
    self.lerp(other, t)
  }
}

impl Lerp for f32 {
  fn lerp(&self, other: &Self, t: f32) -> Self {
    self + (other - self) * t
  }
}

impl Lerp for Vec2 {
  fn lerp(&self, other: &Self, t: f32) -> Self {
    Vec2::lerp(*self, *other, t)
  }

  fn lerp_spatial(&self, other: &Self, t: f32, spatial: &Option<[f32; 4]>) -> Self {
    let Some(&[tox, toy, tix, tiy]) = spatial.as_ref() else {
      return Vec2::lerp(*self, *other, t);
    };
    if !(t > 0.0) {
      return *self;
    }
    if t >= 1.0 {
      return *other;
    }
    // Zero tangents reduce the spatial cubic to a straight line (common in AE exports).
    if tox == 0.0 && toy == 0.0 && tix == 0.0 && tiy == 0.0 {
      return Vec2::lerp(*self, *other, t);
    }
    // Cubic bezier P0 → P0+to → P1+ti → P1, walked by *arc length*:
    // eased progress means distance travelled along the curve, not curve
    // parameter (rlottie VBezier::tAtLength / lottie-web bezierData).
    let c1x = self.x + tox;
    let c1y = self.y + toy;
    let c2x = other.x + tix;
    let c2y = other.y + tiy;
    // Horner polynomial coefficients: `((a*u + b)*u + c)*u + d`.
    let ax = -self.x + 3.0 * (c1x - c2x) + other.x;
    let bx = 3.0 * (self.x - 2.0 * c1x + c2x);
    let cx = 3.0 * (c1x - self.x);
    let dx = self.x;
    let ay = -self.y + 3.0 * (c1y - c2y) + other.y;
    let by = 3.0 * (self.y - 2.0 * c1y + c2y);
    let cy = 3.0 * (c1y - self.y);
    let dy = self.y;
    let at = |u: f32| -> Vec2 { Vec2::new(((ax * u + bx) * u + cx) * u + dx, ((ay * u + by) * u + cy) * u + dy) };
    const N: usize = 32;
    const INV_N: f32 = 1.0 / (N as f32); // exact binary float 0.03125
    let mut cum = [0.0f32; N + 1];
    let mut total = 0.0f32;
    #[cfg(target_arch = "aarch64")]
    {
      use core::arch::aarch64::{vabsq_f32, vaddq_f32, vdupq_n_f32, vextq_f32, vfmaq_f32, vld1q_f32, vmaxq_f32, vminq_f32, vst1q_f32, vsubq_f32};
      let u_init = [INV_N, 2.0 * INV_N, 3.0 * INV_N, 4.0 * INV_N];
      // SAFETY: NEON is mandatory on aarch64; stack arrays are fixed-size and in bounds.
      #[allow(unsafe_code)]
      unsafe {
        let axv = vdupq_n_f32(ax);
        let bxv = vdupq_n_f32(bx);
        let cxv = vdupq_n_f32(cx);
        let dxv = vdupq_n_f32(dx);
        let ayv = vdupq_n_f32(ay);
        let byv = vdupq_n_f32(by);
        let cyv = vdupq_n_f32(cy);
        let dyv = vdupq_n_f32(dy);
        let step4 = vdupq_n_f32(4.0 * INV_N);
        let c375 = vdupq_n_f32(0.375);
        let mut uv = vld1q_f32(u_init.as_ptr());
        let mut prev_xv = vdupq_n_f32(self.x);
        let mut prev_yv = vdupq_n_f32(self.y);
        let mut ds = [0.0f32; 4];
        for blk in 0..8 {
          let xv = vfmaq_f32(dxv, uv, vfmaq_f32(cxv, uv, vfmaq_f32(bxv, uv, axv)));
          let yv = vfmaq_f32(dyv, uv, vfmaq_f32(cyv, uv, vfmaq_f32(byv, uv, ayv)));
          let adx = vabsq_f32(vsubq_f32(xv, vextq_f32::<3>(prev_xv, xv)));
          let ady = vabsq_f32(vsubq_f32(yv, vextq_f32::<3>(prev_yv, yv)));
          let segs = vfmaq_f32(vmaxq_f32(adx, ady), vminq_f32(adx, ady), c375);
          vst1q_f32(ds.as_mut_ptr(), segs);
          let base = blk * 4 + 1;
          total += ds[0];
          cum[base] = total;
          total += ds[1];
          cum[base + 1] = total;
          total += ds[2];
          cum[base + 2] = total;
          total += ds[3];
          cum[base + 3] = total;
          prev_xv = xv;
          prev_yv = yv;
          uv = vaddq_f32(uv, step4);
        }
      }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
      use core::arch::x86_64::{_mm_add_ps, _mm_and_ps, _mm_castsi128_ps, _mm_loadu_ps, _mm_max_ps, _mm_min_ps, _mm_mul_ps, _mm_set1_epi32, _mm_set1_ps, _mm_shuffle_ps, _mm_storeu_ps, _mm_sub_ps};
      let u_init = [INV_N, 2.0 * INV_N, 3.0 * INV_N, 4.0 * INV_N];
      // SAFETY: SSE2 is guaranteed by `target_feature = "sse2"`; stack arrays are fixed-size and in bounds.
      #[allow(unsafe_code)]
      unsafe {
        let axv = _mm_set1_ps(ax);
        let bxv = _mm_set1_ps(bx);
        let cxv = _mm_set1_ps(cx);
        let dxv = _mm_set1_ps(dx);
        let ayv = _mm_set1_ps(ay);
        let byv = _mm_set1_ps(by);
        let cyv = _mm_set1_ps(cy);
        let dyv = _mm_set1_ps(dy);
        let step4 = _mm_set1_ps(4.0 * INV_N);
        let c375 = _mm_set1_ps(0.375);
        let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
        let mut uv = _mm_loadu_ps(u_init.as_ptr());
        let mut prev_xv = _mm_set1_ps(self.x);
        let mut prev_yv = _mm_set1_ps(self.y);
        let mut ds = [0.0f32; 4];
        for blk in 0..8 {
          let xv = _mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(axv, uv), bxv), uv), cxv), uv), dxv);
          let yv = _mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(ayv, uv), byv), uv), cyv), uv), dyv);
          // Shift `[prev[3], cur[0], cur[1], cur[2]]` in two FP-domain shuffles.
          let px_shift = _mm_shuffle_ps::<0x98>(_mm_shuffle_ps::<0x4F>(prev_xv, xv), xv);
          let py_shift = _mm_shuffle_ps::<0x98>(_mm_shuffle_ps::<0x4F>(prev_yv, yv), yv);
          let adx = _mm_and_ps(_mm_sub_ps(xv, px_shift), abs_mask);
          let ady = _mm_and_ps(_mm_sub_ps(yv, py_shift), abs_mask);
          let segs = _mm_add_ps(_mm_max_ps(adx, ady), _mm_mul_ps(_mm_min_ps(adx, ady), c375));
          _mm_storeu_ps(ds.as_mut_ptr(), segs);
          let base = blk * 4 + 1;
          total += ds[0];
          cum[base] = total;
          total += ds[1];
          cum[base + 1] = total;
          total += ds[2];
          cum[base + 2] = total;
          total += ds[3];
          cum[base + 3] = total;
          prev_xv = xv;
          prev_yv = yv;
          uv = _mm_add_ps(uv, step4);
        }
      }
    }
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "sse2"))))]
    {
      let mut prev = *self;
      let mut u = INV_N;
      for slot in cum.iter_mut().skip(1) {
        let p = at(u);
        total += crate::geometry::seg_len_rlottie(p.x - prev.x, p.y - prev.y);
        *slot = total;
        prev = p;
        u += INV_N;
      }
    }
    if !(total > 1e-6) || !total.is_finite() {
      return at(t);
    }
    let target = t * total;
    // First sample index whose cumulative length reaches the target.
    let hi = cum.partition_point(|&len| len < target).min(N);
    let lo = hi.saturating_sub(1);
    let (l0, l1) = (cum.get(lo).copied().unwrap_or(0.0), cum.get(hi).copied().unwrap_or(total));
    let frac = if l1 > l0 { (target - l0) / (l1 - l0) } else { 0.0 };
    at((lo as f32 + frac) * INV_N)
  }
}

impl Lerp for Color {
  fn lerp(&self, other: &Self, t: f32) -> Self {
    Color::lerp(*self, *other, t)
  }
}

impl<T: Lerp> Property<T> {
  /// Borrows the stored value when this property is static.
  ///
  /// Large values such as authored paths otherwise get cloned by [`Self::eval`]
  /// even though their backing data never changes.
  #[cfg(test)]
  pub(crate) fn static_value(&self) -> Option<&T> {
    match self {
      Property::Static(value) => Some(value),
      Property::Animated(_) => None,
    }
  }

  #[inline(always)]
  pub fn eval(&self, frame: f32) -> T {
    match self {
      Property::Static(v) => v.clone(),
      Property::Animated(tl) => tl.eval(frame),
    }
  }

  /// Borrows the property value when static or clamped to a keyframe endpoint,
  /// otherwise interpolates into `scratch` (eliminating per-frame heap clones
  /// and allocations for `PathData` and `FloatList`).
  #[inline]
  pub(crate) fn eval_ref<'a, F>(&'a self, frame: f32, scratch: &'a mut T, lerp_into: F) -> &'a T
  where
    F: FnOnce(&T, &T, f32, &mut T),
  {
    match self {
      Property::Static(v) => v,
      Property::Animated(tl) => tl.eval_ref(frame, scratch, lerp_into),
    }
  }

  pub(crate) fn map_values(&mut self, mut map: impl FnMut(&mut T)) {
    match self {
      Property::Static(value) => map(value),
      Property::Animated(timeline) => {
        map(&mut timeline.first.value);
        if let Some(end) = &mut timeline.first.end {
          map(end);
        }
        for keyframe in &mut timeline.rest {
          map(&mut keyframe.value);
          if let Some(end) = &mut keyframe.end {
            map(end);
          }
        }
      }
    }
  }

  pub fn is_static(&self) -> bool {
    matches!(self, Property::Static(_))
  }

  #[inline(always)]
  pub fn as_static(&self) -> Option<&T> {
    match self {
      Property::Static(v) => Some(v),
      Property::Animated(_) => None,
    }
  }
}

impl<T: Lerp> Timeline<T> {
  /// Finds the active `(k0, k1)` segment for a sorted timeline when
  /// `self.first.t < frame < last.t` and `!self.rest.is_empty()`.
  /// Uses direct lookup for 2-keyframe tracks and linear scan for `<= 10`
  /// keyframes (~80% of Lottie tracks), avoiding `imul` by `sizeof(Keyframe<T>)`
  /// and dependent binary-search loads.
  #[inline(always)]
  fn find_sorted_segment(&self, frame: f32) -> Option<(&Keyframe<T>, &Keyframe<T>)> {
    let rest = self.rest.as_slice();
    let len = rest.len();
    if len == 1 {
      return Some((&self.first, rest.first()?));
    }
    if len <= 10 {
      let mut k0 = &self.first;
      for k1 in rest {
        if !(k1.t <= frame) {
          return Some((k0, k1));
        }
        k0 = k1;
      }
      return None;
    }
    // Branchless binary search (lowers to `cmov` on x86_64 / `csel` on aarch64),
    // eliminating branch mispredictions on long keyframe tracks (>10 keyframes).
    let mut base = 0usize;
    let mut size = len;
    while size > 1 {
      let half = size >> 1;
      let mid = base + half;
      if let Some(k) = rest.get(mid) {
        base = if k.t <= frame { mid } else { base };
      }
      size -= half;
    }
    let idx = if rest.get(base).is_some_and(|k| k.t <= frame) {
      base + 1
    } else {
      base
    };
    let k1 = rest.get(idx)?;
    let k0 = if idx == 0 { &self.first } else { rest.get(idx - 1)? };
    Some((k0, k1))
  }

  #[inline]
  fn eval(&self, frame: f32) -> T {
    if frame <= self.first.t {
      return self.first.value.clone();
    }
    let Some(last) = self.rest.last() else {
      return self.first.value.clone();
    };
    if frame >= last.t {
      return last.value.clone();
    }
    if !self.sorted {
      return self.eval_file_order(frame, last);
    }
    let Some((k0, k1)) = self.find_sorted_segment(frame) else {
      return last.value.clone();
    };
    Self::segment(k0, k1, frame)
  }

  /// rlottie semantics for non-monotonic keyframe lists: linear scan in
  /// FILE order, first segment with k0.t <= frame < k1.t wins. (With the
  /// front/back checks above this is what LOTAnimInfo::value computes;
  /// descending prefixes make their segments empty, so e.g. palindromic
  /// lists resolve to constants exactly like the reference.)
  #[cold]
  fn eval_file_order(&self, frame: f32, last: &Keyframe<T>) -> T {
    let mut prev = &self.first;
    for k in &self.rest {
      if prev.t <= frame && frame < k.t {
        return Self::segment(prev, k, frame);
      }
      prev = k;
    }
    last.value.clone()
  }

  #[inline(always)]
  fn segment(k0: &Keyframe<T>, k1: &Keyframe<T>, frame: f32) -> T {
    let span = k1.t - k0.t;
    if span <= 0.0 || !span.is_finite() {
      return k1.value.clone();
    }
    if k0.easing.hold {
      return k0.value.clone();
    }
    let t = (frame - k0.t) / span;
    let eased = k0.easing.ease(t);
    if eased == 0.0 {
      return k0.value.clone();
    }
    let end = k0.end.as_ref().unwrap_or(&k1.value);
    k0.value.lerp_spatial(end, eased, &k0.spatial)
  }

  #[inline]
  fn eval_ref<'a, F>(&'a self, frame: f32, scratch: &'a mut T, lerp_into: F) -> &'a T
  where
    F: FnOnce(&T, &T, f32, &mut T),
  {
    if frame <= self.first.t {
      return &self.first.value;
    }
    let Some(last) = self.rest.last() else {
      return &self.first.value;
    };
    if frame >= last.t {
      return &last.value;
    }
    if !self.sorted {
      let mut prev = &self.first;
      for k in &self.rest {
        if prev.t <= frame && frame < k.t {
          return Self::segment_ref(prev, k, frame, scratch, lerp_into);
        }
        prev = k;
      }
      return &last.value;
    }
    let Some((k0, k1)) = self.find_sorted_segment(frame) else {
      return &last.value;
    };
    Self::segment_ref(k0, k1, frame, scratch, lerp_into)
  }

  #[inline(always)]
  fn segment_ref<'a, F>(k0: &'a Keyframe<T>, k1: &'a Keyframe<T>, frame: f32, scratch: &'a mut T, lerp_into: F) -> &'a T
  where
    F: FnOnce(&T, &T, f32, &mut T),
  {
    let span = k1.t - k0.t;
    if span <= 0.0 || !span.is_finite() {
      return &k1.value;
    }
    if k0.easing.hold {
      return &k0.value;
    }
    let t = (frame - k0.t) / span;
    let eased = k0.easing.ease(t);
    if eased == 0.0 {
      return &k0.value;
    }
    let end = k0.end.as_ref().unwrap_or(&k1.value);
    lerp_into(&k0.value, end, eased, scratch);
    scratch
  }
}

#[cfg(test)]
#[path = "tests/property.rs"]
mod tests;
