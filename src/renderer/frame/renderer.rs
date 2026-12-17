//! Renderer-neutral types and backend operations for an evaluated frame.

#![allow(missing_docs)]

use crate::geometry::Contour;

pub(crate) const GRADIENT_LUT_SIZE: usize = 1024;

#[derive(Debug)]
struct GradientLutData {
  pixels: [u32; GRADIENT_LUT_SIZE],
  uniform_alpha: Option<u8>,
  first_vary: u16,
  last_vary: u16,
  /// Maximum per-channel absolute difference across LUT strides `[1, 2, 4, 8]`.
  max_delta_1_2_4_8: [u8; 4],
}

#[inline(always)]
fn lut_px_max_diff(p0: u32, p1: u32) -> u8 {
  let dr = (p0 & 0xff).abs_diff(p1 & 0xff);
  let dg = ((p0 >> 8) & 0xff).abs_diff((p1 >> 8) & 0xff);
  let db = ((p0 >> 16) & 0xff).abs_diff((p1 >> 16) & 0xff);
  let da = (p0 >> 24).abs_diff(p1 >> 24);
  dr.max(dg).max(db).max(da) as u8
}

#[cfg(all(target_arch = "x86_64", feature = "cpu"))]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
/// # Safety
///
/// The running CPU must support AVX2 (callers check `crate::simd::use_avx2()`). Loads are bounded by `i +
/// 8 <= min(scan_hi, 1016)` (so `i + 16 <= 1024`); no memory precondition for any `scan_lo`/`scan_hi`.
unsafe fn lut_max_deltas_avx2(pixels: &[u32; GRADIENT_LUT_SIZE], scan_lo: usize, scan_hi: usize) -> [u8; 4] {
  use core::arch::x86_64::*;
  let base = pixels.as_ptr().cast::<u8>();
  let vec_end = scan_hi.min(GRADIENT_LUT_SIZE - 8);
  let mut acc1 = _mm256_setzero_si256();
  let mut acc2 = _mm256_setzero_si256();
  let mut acc4 = _mm256_setzero_si256();
  let mut acc8 = _mm256_setzero_si256();
  let mut i = scan_lo;
  // SAFETY: `i + 8 <= vec_end <= 1016`, so `(i + 8 + 8) * 4 <= 4096` bytes; every
  // 32-byte unaligned load stays strictly inside `pixels`.
  unsafe {
    while i + 8 <= vec_end {
      let a = _mm256_loadu_si256(base.add(i * 4).cast());
      let b1 = _mm256_loadu_si256(base.add((i + 1) * 4).cast());
      let b2 = _mm256_loadu_si256(base.add((i + 2) * 4).cast());
      let b4 = _mm256_loadu_si256(base.add((i + 4) * 4).cast());
      let b8 = _mm256_loadu_si256(base.add((i + 8) * 4).cast());
      acc1 = _mm256_max_epu8(acc1, _mm256_or_si256(_mm256_subs_epu8(a, b1), _mm256_subs_epu8(b1, a)));
      acc2 = _mm256_max_epu8(acc2, _mm256_or_si256(_mm256_subs_epu8(a, b2), _mm256_subs_epu8(b2, a)));
      acc4 = _mm256_max_epu8(acc4, _mm256_or_si256(_mm256_subs_epu8(a, b4), _mm256_subs_epu8(b4, a)));
      acc8 = _mm256_max_epu8(acc8, _mm256_or_si256(_mm256_subs_epu8(a, b8), _mm256_subs_epu8(b8, a)));
      i += 8;
    }
    let hmax = |v: __m256i| -> u8 {
      let mut m = _mm_max_epu8(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
      m = _mm_max_epu8(m, _mm_srli_si128::<8>(m));
      m = _mm_max_epu8(m, _mm_srli_si128::<4>(m));
      m = _mm_max_epu8(m, _mm_srli_si128::<2>(m));
      m = _mm_max_epu8(m, _mm_srli_si128::<1>(m));
      (_mm_cvtsi128_si32(m) & 0xff) as u8
    };
    let mut out = [hmax(acc1), hmax(acc2), hmax(acc4), hmax(acc8)];
    for j in i..scan_hi.min(GRADIENT_LUT_SIZE - 1) {
      let p0 = *pixels.get_unchecked(j);
      out[0] = out[0].max(lut_px_max_diff(p0, *pixels.get_unchecked(j + 1)));
      if j + 2 < GRADIENT_LUT_SIZE {
        out[1] = out[1].max(lut_px_max_diff(p0, *pixels.get_unchecked(j + 2)));
      }
      if j + 4 < GRADIENT_LUT_SIZE {
        out[2] = out[2].max(lut_px_max_diff(p0, *pixels.get_unchecked(j + 4)));
      }
      if j + 8 < GRADIENT_LUT_SIZE {
        out[3] = out[3].max(lut_px_max_diff(p0, *pixels.get_unchecked(j + 8)));
      }
    }
    out
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "sse2")]
#[allow(unsafe_code)]
/// # Safety
///
/// SSE2 must be available (statically guaranteed by the `target_feature = "sse2"` cfg gate on this item).
/// Loads are bounded by `i + 4 <= min(scan_hi, 1016)` (so `i + 12 <= 1024`); no memory precondition for any `scan_lo`/`scan_hi`.
unsafe fn lut_max_deltas_sse2(pixels: &[u32; GRADIENT_LUT_SIZE], scan_lo: usize, scan_hi: usize) -> [u8; 4] {
  use core::arch::x86_64::*;
  let base = pixels.as_ptr().cast::<u8>();
  let vec_end = scan_hi.min(GRADIENT_LUT_SIZE - 8);
  let mut acc1 = _mm_setzero_si128();
  let mut acc2 = _mm_setzero_si128();
  let mut acc4 = _mm_setzero_si128();
  let mut acc8 = _mm_setzero_si128();
  let mut i = scan_lo;
  // SAFETY: `i + 4 <= vec_end <= 1016`, so `(i + 8 + 4) * 4 <= 4096` bytes; every
  // 16-byte unaligned load stays strictly inside `pixels`.
  unsafe {
    while i + 4 <= vec_end {
      let a = _mm_loadu_si128(base.add(i * 4).cast());
      let b1 = _mm_loadu_si128(base.add((i + 1) * 4).cast());
      let b2 = _mm_loadu_si128(base.add((i + 2) * 4).cast());
      let b4 = _mm_loadu_si128(base.add((i + 4) * 4).cast());
      let b8 = _mm_loadu_si128(base.add((i + 8) * 4).cast());
      acc1 = _mm_max_epu8(acc1, _mm_or_si128(_mm_subs_epu8(a, b1), _mm_subs_epu8(b1, a)));
      acc2 = _mm_max_epu8(acc2, _mm_or_si128(_mm_subs_epu8(a, b2), _mm_subs_epu8(b2, a)));
      acc4 = _mm_max_epu8(acc4, _mm_or_si128(_mm_subs_epu8(a, b4), _mm_subs_epu8(b4, a)));
      acc8 = _mm_max_epu8(acc8, _mm_or_si128(_mm_subs_epu8(a, b8), _mm_subs_epu8(b8, a)));
      i += 4;
    }
    let hmax = |mut m: __m128i| -> u8 {
      m = _mm_max_epu8(m, _mm_srli_si128::<8>(m));
      m = _mm_max_epu8(m, _mm_srli_si128::<4>(m));
      m = _mm_max_epu8(m, _mm_srli_si128::<2>(m));
      m = _mm_max_epu8(m, _mm_srli_si128::<1>(m));
      (_mm_cvtsi128_si32(m) & 0xff) as u8
    };
    let mut out = [hmax(acc1), hmax(acc2), hmax(acc4), hmax(acc8)];
    for j in i..scan_hi.min(GRADIENT_LUT_SIZE - 1) {
      let p0 = *pixels.get_unchecked(j);
      out[0] = out[0].max(lut_px_max_diff(p0, *pixels.get_unchecked(j + 1)));
      if j + 2 < GRADIENT_LUT_SIZE {
        out[1] = out[1].max(lut_px_max_diff(p0, *pixels.get_unchecked(j + 2)));
      }
      if j + 4 < GRADIENT_LUT_SIZE {
        out[2] = out[2].max(lut_px_max_diff(p0, *pixels.get_unchecked(j + 4)));
      }
      if j + 8 < GRADIENT_LUT_SIZE {
        out[3] = out[3].max(lut_px_max_diff(p0, *pixels.get_unchecked(j + 8)));
      }
    }
    out
  }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
/// # Safety
///
/// NEON must be available (architecturally mandatory on aarch64). Loads are bounded by `i + 4 <=
/// min(scan_hi, 1016)` (so `i + 12 <= 1024`); no memory precondition for any `scan_lo`/`scan_hi`.
unsafe fn lut_max_deltas_neon(pixels: &[u32; GRADIENT_LUT_SIZE], scan_lo: usize, scan_hi: usize) -> [u8; 4] {
  use core::arch::aarch64::{vabdq_u8, vdupq_n_u8, vld1q_u8, vmaxq_u8, vmaxvq_u8};
  let base = pixels.as_ptr().cast::<u8>();
  let vec_end = scan_hi.min(GRADIENT_LUT_SIZE - 8);
  let mut acc1 = vdupq_n_u8(0);
  let mut acc2 = vdupq_n_u8(0);
  let mut acc4 = vdupq_n_u8(0);
  let mut acc8 = vdupq_n_u8(0);
  let mut i = scan_lo;
  // SAFETY: `i + 4 <= vec_end <= 1016`, so `(i + 8 + 4) * 4 <= 4096` bytes; every
  // 16-byte load stays strictly inside `pixels`.
  unsafe {
    while i + 4 <= vec_end {
      let a = vld1q_u8(base.add(i * 4));
      let b1 = vld1q_u8(base.add((i + 1) * 4));
      let b2 = vld1q_u8(base.add((i + 2) * 4));
      let b4 = vld1q_u8(base.add((i + 4) * 4));
      let b8 = vld1q_u8(base.add((i + 8) * 4));
      acc1 = vmaxq_u8(acc1, vabdq_u8(a, b1));
      acc2 = vmaxq_u8(acc2, vabdq_u8(a, b2));
      acc4 = vmaxq_u8(acc4, vabdq_u8(a, b4));
      acc8 = vmaxq_u8(acc8, vabdq_u8(a, b8));
      i += 4;
    }
    let mut out = [vmaxvq_u8(acc1), vmaxvq_u8(acc2), vmaxvq_u8(acc4), vmaxvq_u8(acc8)];
    for j in i..scan_hi.min(GRADIENT_LUT_SIZE - 1) {
      let p0 = *pixels.get_unchecked(j);
      out[0] = out[0].max(lut_px_max_diff(p0, *pixels.get_unchecked(j + 1)));
      if j + 2 < GRADIENT_LUT_SIZE {
        out[1] = out[1].max(lut_px_max_diff(p0, *pixels.get_unchecked(j + 2)));
      }
      if j + 4 < GRADIENT_LUT_SIZE {
        out[2] = out[2].max(lut_px_max_diff(p0, *pixels.get_unchecked(j + 4)));
      }
      if j + 8 < GRADIENT_LUT_SIZE {
        out[3] = out[3].max(lut_px_max_diff(p0, *pixels.get_unchecked(j + 8)));
      }
    }
    out
  }
}

pub(crate) fn compute_lut_metadata(pixels: &[u32; GRADIENT_LUT_SIZE]) -> (u16, u16, [u8; 4]) {
  let inner = pixels[0];
  let mut first_vary = 1usize;
  while first_vary < GRADIENT_LUT_SIZE && pixels[first_vary] == inner {
    first_vary += 1;
  }
  if first_vary == GRADIENT_LUT_SIZE {
    return (GRADIENT_LUT_SIZE as u16, 0, [0, 0, 0, 0]);
  }
  let outer = pixels[GRADIENT_LUT_SIZE - 1];
  let mut last_vary = GRADIENT_LUT_SIZE - 2;
  while last_vary > 0 && pixels[last_vary] == outer {
    last_vary -= 1;
  }
  let scan_lo = first_vary.saturating_sub(8);
  let scan_hi = (last_vary + 1).min(GRADIENT_LUT_SIZE);
  #[cfg(target_arch = "aarch64")]
  let max_deltas = {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      lut_max_deltas_neon(pixels, scan_lo, scan_hi)
    }
  };
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  let max_deltas = {
    #[cfg(feature = "cpu")]
    {
      if crate::simd::use_avx2() {
        // SAFETY: `use_avx2()` verified runtime AVX2 support.
        #[allow(unsafe_code)]
        unsafe {
          lut_max_deltas_avx2(pixels, scan_lo, scan_hi)
        }
      } else {
        // SAFETY: SSE2 is part of the x86_64 baseline.
        #[allow(unsafe_code)]
        unsafe {
          lut_max_deltas_sse2(pixels, scan_lo, scan_hi)
        }
      }
    }
    #[cfg(not(feature = "cpu"))]
    {
      // SAFETY: SSE2 is part of the x86_64 baseline.
      #[allow(unsafe_code)]
      unsafe {
        lut_max_deltas_sse2(pixels, scan_lo, scan_hi)
      }
    }
  };
  #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "sse2"))))]
  let max_deltas = {
    let mut out = [0u8; 4];
    for j in scan_lo..scan_hi.min(GRADIENT_LUT_SIZE - 1) {
      let p0 = pixels[j];
      out[0] = out[0].max(lut_px_max_diff(p0, pixels[j + 1]));
      if j + 2 < GRADIENT_LUT_SIZE {
        out[1] = out[1].max(lut_px_max_diff(p0, pixels[j + 2]));
      }
      if j + 4 < GRADIENT_LUT_SIZE {
        out[2] = out[2].max(lut_px_max_diff(p0, pixels[j + 4]));
      }
      if j + 8 < GRADIENT_LUT_SIZE {
        out[3] = out[3].max(lut_px_max_diff(p0, pixels[j + 8]));
      }
    }
    out
  };
  (first_vary as u16, last_vary as u16, max_deltas)
}

/// Shared premultiplied gradient lookup table and its build-time metadata.
#[derive(Clone, Debug)]
pub struct GradientLut(alloc::sync::Arc<GradientLutData>);

impl GradientLut {
  #[inline(never)]
  pub(crate) fn new(pixels: [u32; GRADIENT_LUT_SIZE], uniform_alpha: Option<u8>) -> Self {
    let (first_vary, last_vary, max_delta_1_2_4_8) = compute_lut_metadata(&pixels);
    Self::with_metadata(pixels, uniform_alpha, first_vary, last_vary, max_delta_1_2_4_8)
  }

  #[inline(never)]
  pub(crate) fn with_metadata(
    pixels: [u32; GRADIENT_LUT_SIZE],
    uniform_alpha: Option<u8>,
    first_vary: u16,
    last_vary: u16,
    max_delta_1_2_4_8: [u8; 4],
  ) -> Self {
    Self(alloc::sync::Arc::new(GradientLutData {
      pixels,
      uniform_alpha,
      first_vary,
      last_vary,
      max_delta_1_2_4_8,
    }))
  }

  pub(crate) fn uniform_alpha(&self) -> Option<u8> {
    self.0.uniform_alpha
  }

  pub(crate) fn is_opaque(&self) -> bool {
    self.uniform_alpha() == Some(255)
  }

  #[allow(dead_code)]
  pub(crate) fn first_vary(&self) -> u16 {
    self.0.first_vary
  }

  #[allow(dead_code)]
  pub(crate) fn last_vary(&self) -> u16 {
    self.0.last_vary
  }

  #[allow(dead_code)]
  pub(crate) fn max_delta_1_2_4_8(&self) -> [u8; 4] {
    self.0.max_delta_1_2_4_8
  }

  #[allow(dead_code)]
  pub(crate) fn is_constant(&self) -> bool {
    self.0.first_vary as usize >= GRADIENT_LUT_SIZE
  }

  pub(crate) fn as_ptr(&self) -> *const [u32; GRADIENT_LUT_SIZE] {
    core::ptr::from_ref(&self.0.pixels)
  }
}

impl core::ops::Deref for GradientLut {
  type Target = [u32; GRADIENT_LUT_SIZE];

  fn deref(&self) -> &Self::Target {
    &self.0.pixels
  }
}

impl AsRef<[u32; GRADIENT_LUT_SIZE]> for GradientLut {
  fn as_ref(&self) -> &[u32; GRADIENT_LUT_SIZE] {
    &self.0.pixels
  }
}

/// Device-space point.
#[derive(Clone, Copy, Debug, Default)]
pub struct Point {
  /// X coordinate in target pixels.
  pub x: f32,
  /// Y coordinate in target pixels.
  pub y: f32,
}

/// Fill rule for a vector paint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
  /// Non-zero winding rule.
  NonZero,
  /// Even-odd winding rule.
  EvenOdd,
}

/// Premultiplied solid color paint metadata.
#[derive(Clone, Copy, Debug)]
pub struct SolidPaint {
  /// Fill rule used by this paint.
  pub rule: Rule,
  /// Premultiplied RGBA8 color packed as `0xAABBGGRR`.
  pub rgba: u32,
  pub(crate) color: crate::math::Color,
  pub(crate) opacity: f32,
}

/// Device-to-gradient-local affine transform.
#[derive(Clone, Copy, Debug)]
pub struct GradientTransform {
  pub a: f32,
  pub b: f32,
  pub c: f32,
  pub d: f32,
  pub tx: f32,
  pub ty: f32,
}

/// Evaluated gradient coordinate parameters.
#[derive(Clone, Copy, Debug)]
pub enum GradientKind {
  Linear { sx: f32, sy: f32, dx: f32, dy: f32, inv_len_sq: f32 },
  Radial { sx: f32, sy: f32, inv_r: f32 },
  Focal { fx: f32, fy: f32, dx: f32, dy: f32, a: f32, r: f32 },
}

/// Premultiplied gradient LUT and evaluated coordinate map.
#[derive(Clone, Debug)]
pub struct GradientPaint {
  pub rule: Rule,
  pub lut: GradientLut,
  pub transform: GradientTransform,
  pub kind: GradientKind,
  pub(crate) source_key: u128,
  /// Extra whole-paint alpha applied at the final source-over (e.g. an
  /// animated layer opacity deferred out of the frozen LUT). 255 = no-op and
  /// keeps the legacy bit-exact paths untouched.
  pub(crate) alpha: u8,
}

/// Borrowed device-space geometry for one draw operation.
#[derive(Clone, Copy)]
pub struct Geometry<'a> {
  contours: &'a [Contour],
  pub(crate) cache_key: u128,
  translation: Point,
  pub(crate) raster_mode: Option<bool>,
}

impl<'a> Geometry<'a> {
  pub(super) fn new(contours: &'a [Contour], cache_key: u128) -> Self {
    Self {
      contours,
      cache_key,
      translation: Point::default(),
      raster_mode: None,
    }
  }

  pub(crate) fn translated(contours: &'a [Contour], cache_key: u128, x: f32, y: f32) -> Self {
    Self {
      contours,
      cache_key,
      translation: Point { x, y },
      raster_mode: None,
    }
  }

  /// Number of contours participating in this draw.
  pub fn len(self) -> usize {
    self.contours.len()
  }

  /// Whether this draw has no contours.
  pub fn is_empty(self) -> bool {
    self.contours.is_empty()
  }

  /// Iterates contours without copying their point storage.
  pub fn contours(self) -> impl ExactSizeIterator<Item = ContourRef<'a>> {
    self.contours.iter().map(move |contour| ContourRef {
      contour,
      translation: self.translation,
    })
  }

  pub(crate) fn raw_contours(self) -> &'a [Contour] {
    self.contours
  }

  pub(crate) fn raw_translation(self) -> Point {
    self.translation
  }
}

/// Borrowed contour supplied to a frame renderer.
#[derive(Clone, Copy)]
pub struct ContourRef<'a> {
  contour: &'a Contour,
  translation: Point,
}

impl<'a> ContourRef<'a> {
  /// Iterates device-space points without copying them.
  pub fn points(self) -> impl ExactSizeIterator<Item = Point> + 'a {
    self.contour.points.iter().map(move |point| Point {
      x: point.x + self.translation.x,
      y: point.y + self.translation.y,
    })
  }

  /// Expanded fills and strokes currently always produce closed contours.
  pub fn closed(self) -> bool {
    true
  }
}

/// Borrowed paint data for a draw operation.
#[derive(Clone, Copy)]
pub enum Paint<'a> {
  /// Premultiplied solid paint.
  Solid(SolidPaint),
  /// Premultiplied evaluated gradient paint.
  Gradient(&'a GradientPaint),
}

/// Operation performed when ending one or more saved layers.
#[derive(Clone, Copy, Debug)]
pub enum Composite {
  /// Source-over composite of one saved layer.
  Over { opacity: u8 },
  /// Applies a saved matte source to a saved target and composites it.
  /// This consumes the two most recently saved layers.
  Matte { kind: u8, opacity: u8, source_opacity: u8 },
}

/// Backend operations called synchronously while evaluating a frame.
pub trait FrameRenderer {
  /// Reports a failed backend operation. Evaluation stops at the next command.
  fn status(&self) -> crate::Result<()> {
    Ok(())
  }

  /// Starts a transparent isolated surface.
  fn save_layer(&mut self);

  /// Starts a transparent isolated alpha-only surface (used for `Alpha` /
  /// `AlphaInverted` track-matte sources that do not contain nested luma
  /// mattes). Backends without an alpha-only surface path fall back to
  /// [`Self::save_layer`].
  fn save_alpha_layer(&mut self) {
    self.save_layer();
  }

  /// Draws evaluated device-space geometry.
  fn draw(&mut self, geometry: Geometry<'_>, paint: Paint<'_>);

  /// Applies one entry of the current layer's mask stack.
  #[allow(clippy::too_many_arguments)]
  fn apply_mask(&mut self, geometry: Geometry<'_>, mode: u8, inverted: bool, opacity: u8, first: bool, last: bool);

  /// Ends saved surface state with the requested composite operation.
  fn end_layer(&mut self, composite: Composite);

  /// Reports whether geometry for `cache_key` is retained after acceptance.
  /// The walker may omit its contour payload on later frames when true.
  fn retains_geometry(&self, _cache_key: u128) -> bool {
    false
  }

  /// Monotonic non-zero `(instance_id, eviction_epoch, mode)` token when the
  /// renderer guarantees previously retained keys stay retained until the token
  /// changes (`0` disables fast token replay validation).
  #[doc(hidden)]
  fn retention_token(&self) -> u64 {
    0
  }
}
