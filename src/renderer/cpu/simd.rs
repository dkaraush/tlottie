//! Vector span kernels with tightly scoped unsafe implementations:
//! blits — NEON on aarch64, simd128 on wasm32 — each with a scalar
//! implementation that is the bit-exact oracle. Tests compare the two on
//! randomized inputs, and every other build (x86_64 emulators, 32-bit arm
//! without the feature, wasm without `-Ctarget-feature=+simd128`) uses the
//! scalar path unconditionally.
//!
//! Pixel format everywhere: premultiplied RGBA8 words (0xAABBGGRR), which
//! in little-endian memory is byte order [R, G, B, A] — exactly what
//! `vld4_u8` de-interleaves into planes. The wasm kernels skip the
//! de-interleave: the blend math is per-channel independent, so they widen
//! the interleaved bytes to u16 lanes in place and swizzle per-pixel
//! factors (coverage, alpha) across each pixel's four channel lanes.
//!
//! Source/coverage scaling uses rounded `/255`. Destination attenuation
//! follows the byte blend used by the reference renderers:
//! `dst * (256 - src_alpha) >> 8`.
//!
//! Spans shorter than [`SIMD_MIN_SPAN`] stay scalar: measured lesson from
//! the bench project — tiny emoji spans lose to vector setup cost.

/// Exact `(c * f + 127) / 255` on two 8-bit channels packed in bits `0..8` and
/// `16..24` of `pair`, with `f <= 255`. Max per 16-bit lane is `255*255+127 =
/// 65152`, and `t + (t>>8) + 1 <= 65407 < 65536`, so lanes never carry into
/// each other. Exhaustively verified bit-exact over all 65,536 `(c, f)` pairs.
#[inline(always)]
pub(crate) fn div255_round_pair(pair: u32, factor: u32) -> u32 {
  let t = pair.wrapping_mul(factor).wrapping_add(0x007f_007f);
  let u = t.wrapping_add((t >> 8) & 0x00ff_00ff).wrapping_add(0x0001_0001);
  (u >> 8) & 0x00ff_00ff
}

/// Like [`div255_round_pair`], returning the two 8-bit results already shifted
/// into bits `8..16` and `24..32` (`0xff00_ff00`).
#[inline(always)]
pub(crate) fn div255_round_pair_hi(pair: u32, factor: u32) -> u32 {
  let t = pair.wrapping_mul(factor).wrapping_add(0x007f_007f);
  let u = t.wrapping_add((t >> 8) & 0x00ff_00ff).wrapping_add(0x0001_0001);
  u & 0xff00_ff00
}

/// SWAR premultiplied source-over for one pixel when `s_r, s_g, s_b <= s_a <= 255`.
/// `s_rb = s_r | (s_b << 16)`, `s_ga_hi = (s_g << 8) | (s_a << 24)`, `inv = 256 - s_a`.
/// Because `s_c <= s_a` and `((d_c * (256 - s_a)) >> 8) <= 255 - s_a` for all
/// `d_c, s_a in 0..=255`, no channel sum can exceed 255, so neither lane can
/// overflow or require clamping.
#[inline(always)]
pub(crate) fn blend_over_premult_swar(dst: u32, s_rb: u32, s_ga_hi: u32, inv: u32) -> u32 {
  let o_rb = s_rb.wrapping_add((((dst & 0x00ff_00ff).wrapping_mul(inv)) >> 8) & 0x00ff_00ff);
  let o_ga = s_ga_hi.wrapping_add((((dst >> 8) & 0x00ff_00ff).wrapping_mul(inv)) & 0xff00_ff00);
  o_rb | o_ga
}

#[inline(always)]
fn clamp_0_1(v: f32) -> f32 {
  let v = if v > 0.0 { v } else { 0.0 };
  if v < 1.0 { v } else { 1.0 }
}

/// Exact `(c * factor + 127) / 255` for a single 8-bit channel `c <= 255`,
/// `factor <= 255`.
#[inline(always)]
pub(crate) fn div255_round_u8(c: u32, factor: u32) -> u32 {
  let t = c.wrapping_mul(factor).wrapping_add(127);
  (t.wrapping_add(t >> 8).wrapping_add(1)) >> 8
}

/// Fills `dst` with a constant `u32` pixel using overlapping SIMD stores
/// (eliminating predicated/scalar tail loops).
#[inline(always)]
pub(crate) fn fill_u32_fast(dst: &mut [u32], color: u32) {
  match dst {
    [] => return,
    [a] => {
      *a = color;
      return;
    }
    [a, b] => {
      *a = color;
      *b = color;
      return;
    }
    [a, b, c] => {
      *a = color;
      *b = color;
      *c = color;
      return;
    }
    _ => {}
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    let len = dst.len();
    if len >= 32 {
      if use_avx512() {
        // SAFETY: `use_avx512()` gates on avx2/avx512f/avx512bw/avx512dq/avx512vl,
        // and `len >= 32 >= 16`.
        #[allow(unsafe_code)]
        unsafe {
          avx512::fill_u32_avx512(dst, color);
        }
        return;
      }
      if use_avx2() {
        // SAFETY: `use_avx2()` gates on avx2, and `len >= 32 >= 8`.
        #[allow(unsafe_code)]
        unsafe {
          avx2::fill_u32_avx2(dst, color);
        }
        return;
      }
    }
    use core::arch::x86_64::{_mm_set1_epi32, _mm_storeu_si128};
    let ptr = dst.as_mut_ptr();
    // SAFETY: SSE2 is guaranteed by `target_feature = "sse2"`, and `len >= 4`
    // (lengths 0..=3 returned above). Each store writes 4 u32s (16 bytes)
    // within `0..len` via overlapping tail store.
    #[allow(unsafe_code)]
    unsafe {
      let v = _mm_set1_epi32(color as i32);
      if len <= 8 {
        _mm_storeu_si128(ptr.cast(), v);
        _mm_storeu_si128(ptr.add(len - 4).cast(), v);
      } else {
        let mut i = 0usize;
        while i + 4 <= len {
          _mm_storeu_si128(ptr.add(i).cast(), v);
          i += 4;
        }
        if i < len {
          _mm_storeu_si128(ptr.add(len - 4).cast(), v);
        }
      }
    }
    return;
  }
  #[cfg(target_arch = "arm")]
  {
    let done = arm32::fill_u32(dst, color);
    for px in &mut dst[done..] {
      *px = color;
    }
    return;
  }
  #[cfg(target_arch = "aarch64")]
  {
    use core::arch::aarch64::{vdupq_n_u32, vst1q_u32};
    let len = dst.len();
    let ptr = dst.as_mut_ptr();
    // SAFETY: NEON is mandatory on aarch64, and `len >= 4` (0..=3 returned above).
    // Every overlapping 16-byte store writes strictly within `0..len`.
    #[allow(unsafe_code)]
    unsafe {
      let v = vdupq_n_u32(color);
      if len <= 8 {
        vst1q_u32(ptr, v);
        vst1q_u32(ptr.add(len - 4), v);
      } else if len <= 16 {
        vst1q_u32(ptr, v);
        vst1q_u32(ptr.add(4), v);
        vst1q_u32(ptr.add(len - 8), v);
        vst1q_u32(ptr.add(len - 4), v);
      } else if len <= 32 {
        vst1q_u32(ptr, v);
        vst1q_u32(ptr.add(4), v);
        vst1q_u32(ptr.add(8), v);
        vst1q_u32(ptr.add(12), v);
        let tail = ptr.add(len - 16);
        vst1q_u32(tail, v);
        vst1q_u32(tail.add(4), v);
        vst1q_u32(tail.add(8), v);
        vst1q_u32(tail.add(12), v);
      } else {
        // SAFETY: `len > 32`, so `end32 = ptr.add(len - 32)` and `end16 = ptr.add(len - 16)`
        // are both strictly in-bounds; each 32-u32 iteration writes 128 bytes (`4 × stp q, q`).
        let end = ptr.add(len);
        let end32 = ptr.add(len - 32);
        let mut p = ptr;
        while p <= end32 {
          vst1q_u32(p, v);
          vst1q_u32(p.add(4), v);
          vst1q_u32(p.add(8), v);
          vst1q_u32(p.add(12), v);
          vst1q_u32(p.add(16), v);
          vst1q_u32(p.add(20), v);
          vst1q_u32(p.add(24), v);
          vst1q_u32(p.add(28), v);
          p = p.add(32);
        }
        let end16 = ptr.add(len - 16);
        if p <= end16 {
          vst1q_u32(p, v);
          vst1q_u32(p.add(4), v);
          vst1q_u32(p.add(8), v);
          vst1q_u32(p.add(12), v);
          p = p.add(16);
        }
        if p < end {
          vst1q_u32(end16, v);
          vst1q_u32(end16.add(4), v);
          vst1q_u32(end16.add(8), v);
          vst1q_u32(end16.add(12), v);
        }
      }
    }
    return;
  }
  #[cfg(not(any(all(target_arch = "x86_64", target_feature = "sse2"), target_arch = "aarch64")))]
  dst.fill(color);
}

/// Minimum span length for the vector path.
const SIMD_MIN_SPAN: usize = 16;

/// Cached (once per process) runtime AVX2 availability. CPUs without AVX2
/// fall back to the SSE2 kernels; every x86_64 core has at least SSE2.
///
/// Soundness contract: `true` only if the CPU (and OS) support EVERY feature
/// that rustc enables for `#[target_feature(enable = "avx2")]`, i.e. `avx2`
/// plus its implied `avx`, `sse4.2`, `sse4.1`, `ssse3`, `sse3` (verified with
/// `rustc --print cfg -C target-feature=+avx2`). Real AVX2 parts always have
/// the implied set; checking it anyway closes the hypervisor-masking corner.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
pub(crate) fn use_avx2() -> bool {
  static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
  *CACHE.get_or_init(|| {
    std::is_x86_feature_detected!("avx2")
      && std::is_x86_feature_detected!("avx")
      && std::is_x86_feature_detected!("sse4.2")
      && std::is_x86_feature_detected!("sse4.1")
      && std::is_x86_feature_detected!("ssse3")
      && std::is_x86_feature_detected!("sse3")
  })
}

/// `is_x86_feature_detected!` is a `std` macro, so `no_std` reads CPUID
/// directly. See [`cpuid`] — a `std` test pins the two to the same answer.
#[cfg(all(target_arch = "x86_64", not(feature = "std")))]
pub(crate) fn use_avx2() -> bool {
  cpuid::avx2()
}

/// Cached (once per process) runtime AVX-512 availability. Must cover the full
/// `#[target_feature(enable = ...)]` set the AVX-512 kernels declare — `avx2`,
/// `avx512f`, `avx512bw`, `avx512dq`, `avx512vl` — PLUS everything rustc
/// implies from it (`fma`, `f16c` from `avx512f`; the [`use_avx2`] set from
/// `avx2`), so every dispatched function is sound on the running CPU;
/// otherwise the AVX2 kernels run. `true` here implies [`use_avx2`] is `true`.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
pub(crate) fn use_avx512() -> bool {
  static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
  *CACHE.get_or_init(|| {
    use_avx2()
      && std::is_x86_feature_detected!("fma")
      && std::is_x86_feature_detected!("f16c")
      && std::is_x86_feature_detected!("avx512f")
      && std::is_x86_feature_detected!("avx512bw")
      && std::is_x86_feature_detected!("avx512dq")
      && std::is_x86_feature_detected!("avx512vl")
  })
}

/// See [`use_avx2`]: CPUID directly when there is no `std` to ask.
#[cfg(all(target_arch = "x86_64", not(feature = "std")))]
pub(crate) fn use_avx512() -> bool {
  cpuid::avx512()
}
/// Replays all cached coverage rows for a solid paint (both opaque `OPAQUE=true`
/// and translucent `OPAQUE=false`), hoisting color setup once per shape on ARM64 NEON
/// or x86_64 AVX-512/AVX2.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")), allow(unused_mut))]
pub(crate) fn fill_cov_rows_solid<const OPAQUE: bool, const TRACK_ROWS: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  rows: &[(u32, u32, u32)],
  data: &[u8],
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  mut on_row: impl FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    return wasm128::fill_cov_rows_solid_wasm::<OPAQUE>(pixels, w, h, rows, data, sr, sg, sb, sa, TRACK_ROWS, &mut on_row);
  }
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::fill_cov_rows_solid_neon::<OPAQUE>(pixels, w, h, rows, data, sr, sg, sb, sa, TRACK_ROWS, &mut on_row)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      return unsafe { avx512::fill_cov_rows_solid_avx512::<OPAQUE>(pixels, w, h, rows, data, sr, sg, sb, sa, TRACK_ROWS, &mut on_row) };
    }
    if use_avx2() {
      // SAFETY: `use_avx2()` verified AVX2 support.
      #[allow(unsafe_code)]
      return unsafe { avx2::fill_cov_rows_solid_avx2::<OPAQUE>(pixels, w, h, rows, data, sr, sg, sb, sa, TRACK_ROWS, &mut on_row) };
    }
    let mut off = 0usize;
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;
    let use_wide = w > 128;
    for &(y, x0, len) in rows {
      let (y, x0, len) = (y as usize, x0 as usize, len as usize);
      if y >= h || x0.saturating_add(len) > w {
        break;
      }
      // Saturating (L7): a wrapped `y * w` must miss the checked `get_mut`, not alias a row.
      let lo = y.saturating_mul(w).saturating_add(x0);
      let hi = lo.saturating_add(len);
      let (Some(dst_row), Some(cov_row)) = (pixels.get_mut(lo..hi), data.get(off..off.saturating_add(len))) else {
        break;
      };
      if len > 0 {
        min_x = min_x.min(x0);
        max_x = max_x.max(x0 + len);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        if TRACK_ROWS {
          on_row(y, x0, x0 + len);
        }
      }
      fill_span_solid(dst_row, cov_row, sr, sg, sb, sa, use_wide);
      off += len;
    }
    (min_x, max_x, min_y, max_y)
  }
}

/// Replays all cached uniform spans (`PlaneData::Spans`) for a solid paint on
/// ARM64 NEON or x86_64 AVX-512/AVX2 with hoisted color setup.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")), allow(unused_mut))]
pub(crate) fn fill_spans_solid<const OPAQUE: bool, const TRACK_ROWS: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  spans: &[u64],
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  mut on_row: impl FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    return wasm128::fill_spans_solid_wasm::<OPAQUE>(pixels, w, h, spans, sr, sg, sb, sa, TRACK_ROWS, &mut on_row);
  }
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::fill_spans_solid_neon::<OPAQUE>(pixels, w, h, spans, sr, sg, sb, sa, TRACK_ROWS, &mut on_row)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      return unsafe { avx512::fill_spans_solid_avx512::<OPAQUE>(pixels, w, h, spans, sr, sg, sb, sa, TRACK_ROWS, &mut on_row) };
    }
    if use_avx2() {
      // SAFETY: `use_avx2()` verified AVX2 support.
      #[allow(unsafe_code)]
      return unsafe { avx2::fill_spans_solid_avx2::<OPAQUE>(pixels, w, h, spans, sr, sg, sb, sa, TRACK_ROWS, &mut on_row) };
    }
    let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
    let mut cur_y = usize::MAX;
    let mut cur_x0 = usize::MAX;
    let mut cur_x1 = 0usize;
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;
    for &s in spans {
      let (y, x0, len, cov) = super::executor::unpack_span(s);
      if y != cur_y {
        if TRACK_ROWS && cur_y != usize::MAX {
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
      // Saturating (L7): a wrapped `y * w` must miss the checked `get_mut`, not alias a row.
      let lo = y.saturating_mul(w).saturating_add(x0);
      let Some(dst_row) = pixels.get_mut(lo..lo.saturating_add(len)) else {
        break;
      };
      if OPAQUE && cov == 255 {
        fill_u32_fast(dst_row, solid);
      } else {
        fill_span_uniform(dst_row, cov, sr, sg, sb, sa);
      }
    }
    if TRACK_ROWS && cur_y != usize::MAX {
      on_row(cur_y, cur_x0, cur_x1);
    }
    (min_x, max_x, min_y, max_y)
  }
}

/// 32-bit ARM replay of a cached opaque (`sa == 255`) span list: same semantics as the generic
/// `PlaneData::Spans` loop in `Canvas::replay_solid_entry` (row bounds reported through
/// `on_row` when `TRACK_ROWS`, early exit on out-of-range rows/spans), but outlined with hoisted
/// colour constants so the span loop keeps its state in registers. Safe Rust only.
#[cfg(target_arch = "arm")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_spans_opaque_arm32<const TRACK_ROWS: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  spans: &[u64],
  sr: u32,
  sg: u32,
  sb: u32,
  mut on_row: impl FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let mut cur_y = usize::MAX;
  let mut row_base = 0usize;
  let mut cur_x0 = usize::MAX;
  let mut cur_x1 = 0usize;
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  for &s in spans {
    let (y, x0, len, cov) = super::executor::unpack_span(s);
    if y != cur_y {
      if TRACK_ROWS && cur_y != usize::MAX {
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
    if len > 0 {
      max_x = max_x.max(x0 + len);
    }
    if x0.saturating_add(len) > w {
      break;
    }
    let lo = row_base + x0;
    let Some(dst_row) = pixels.get_mut(lo..lo + len) else {
      break;
    };
    fill_span_uniform_opaque_packed(dst_row, cov, solid, rb_src, ga_src);
  }
  if TRACK_ROWS && cur_y != usize::MAX {
    on_row(cur_y, cur_x0, cur_x1);
  }
  (min_x, max_x, min_y, max_y)
}

/// Replays all cached coverage rows for a radial gradient paint on ARM64 NEON
/// or x86_64 AVX2 with hoisted affine/radial setup and smooth-step skipping.
/// Returns `None` on non-finite/degenerate inputs (or missing AVX2 on x86_64).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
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
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::fill_cov_rows_radial_hoisted_neon(pixels, w, h, rows, data, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      return unsafe { avx512::fill_cov_rows_radial_avx512(pixels, w, h, rows, data, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row) };
    }
    // SAFETY: `ctx: &RadialHoisted` exists, so `RadialHoisted::from_parts` passed its x86_64
    // `use_avx2()` gate (the private `HoistedProof` field makes that the only way to
    // build one): AVX2 is available. The callee takes only safe references.
    #[allow(unsafe_code)]
    unsafe {
      avx2::fill_cov_rows_radial_hoisted_avx2(pixels, w, h, rows, data, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
    }
  }
}

/// Coverage-modulated solid source-over: for each pixel,
/// `ca = (cov*sa+127)/255`, source channels scaled by `ca`, then
/// premultiplied source-over into `dst`. `sr/sg/sb/sa` are 0..=255.
/// Mirrors (and on NEON must match bit-for-bit) the scalar loop.
pub(crate) fn fill_span_solid(dst: &mut [u32], cov: &[u8], sr: u32, sg: u32, sb: u32, sa: u32, _large_canvas: bool) {
  // Opaque source: full-coverage pixels are EXACTLY the source color
  // (ca=255 -> s_x=x, inv=0 -> o=s), so interior runs become plain stores
  // — large fills are memory-bound and interiors dominate at 320/720px.
  if sa == 255 {
    let color = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
    #[cfg(target_arch = "aarch64")]
    {
      let n = dst.len().min(cov.len());
      if n >= 8 {
        let full = n - n % 8;
        let (dst_v, dst_tail) = dst.split_at_mut(full);
        let (cov_v, cov_tail) = cov.split_at(full);
        // SAFETY: NEON is mandatory on aarch64.
        #[allow(unsafe_code)]
        unsafe {
          neon::fill_span_opaque_neon(dst_v, cov_v, color, sr, sg, sb)
        };
        if !dst_tail.is_empty() {
          let rb_src = sr | (sb << 16);
          let ga_src = sg | (255 << 16);
          fill_span_opaque_edge_swar(dst_tail, cov_tail, color, rb_src, ga_src);
        }
        return;
      }
      if n >= 4 {
        use core::arch::aarch64::{vdupq_n_u32, vst1q_u32};
        let rb_src = sr | (sb << 16);
        let ga_src = sg | (255 << 16);
        let (d4, dst_tail) = dst.split_at_mut(4);
        let (c4, cov_tail) = cov.split_at(4);
        let bits = u32::from_ne_bytes(c4.try_into().unwrap_or([0; 4]));
        if bits == u32::MAX {
          // SAFETY: NEON is mandatory on aarch64 and `d4` has 4 writable u32s.
          #[allow(unsafe_code)]
          unsafe {
            vst1q_u32(d4.as_mut_ptr(), vdupq_n_u32(color));
          }
        } else if bits != 0 {
          fill_span_opaque_edge_swar(d4, c4, color, rb_src, ga_src);
        }
        fill_span_opaque_edge_swar(dst_tail, cov_tail, color, rb_src, ga_src);
        return;
      }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if _large_canvas && dst.len() >= SIMD_MIN_SPAN {
      let n = dst.len().min(cov.len());
      let full = n - n % 16;
      let (dst_v, dst_tail) = dst.split_at_mut(full);
      let (cov_v, cov_tail) = cov.split_at(full);
      if use_avx512() {
        // SAFETY: `use_avx512()` gates on avx2/avx512f/avx512bw/avx512dq/avx512vl.
        #[allow(unsafe_code)]
        unsafe {
          avx512::fill_span_opaque_avx512(dst_v, cov_v, color)
        }
      } else if use_avx2() {
        // SAFETY: `use_avx2()` gates on `is_x86_feature_detected!("avx2")`.
        #[allow(unsafe_code)]
        unsafe {
          avx2::fill_span_opaque_avx2(dst_v, cov_v, color)
        }
      } else {
        // SAFETY: SSE2 is guaranteed by `target_feature = "sse2"`.
        #[allow(unsafe_code)]
        unsafe {
          sse2::fill_span_opaque_sse2(dst_v, cov_v, color)
        }
      }
      fill_span_solid_scalar(dst_tail, cov_tail, sr, sg, sb, sa);
      return;
    }
    let n = dst.len().min(cov.len());
    let rb_src = sr | (sb << 16);
    let ga_src = sg | (255 << 16);
    #[cfg(target_arch = "arm")]
    {
      fill_span_opaque_words_arm32(&mut dst[..n], &cov[..n], color, rb_src, ga_src);
      return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if n >= 4 {
      use core::arch::x86_64::{_mm_set1_epi32, _mm_storeu_si128};
      let full = n - n % 4;
      let (dst_v, dst_tail) = dst.split_at_mut(full);
      let (cov_v, cov_tail) = cov.split_at(full);
      // SAFETY: SSE2 is guaranteed by `target_feature = "sse2"`; `chunks_exact_mut(4)`
      // yields 16 writable bytes per chunk.
      #[allow(unsafe_code)]
      unsafe {
        let colorv = _mm_set1_epi32(color as i32);
        for (d4, c4) in dst_v.chunks_exact_mut(4).zip(cov_v.chunks_exact(4)) {
          let bits = u32::from_le_bytes(c4.try_into().unwrap_or([0; 4]));
          if bits == u32::MAX {
            _mm_storeu_si128(d4.as_mut_ptr().cast(), colorv);
          } else if bits != 0 {
            fill_span_opaque_edge_swar(d4, c4, color, rb_src, ga_src);
          }
        }
      }
      fill_span_opaque_edge_swar(dst_tail, cov_tail, color, rb_src, ga_src);
      return;
    }
    #[cfg(not(target_arch = "arm"))]
    {
    let mut i = 0usize;
    while i < n {
      let c = cov.get(i).copied().unwrap_or(0);
      if c == 255 {
        let mut j = i + 1;
        while j < n && cov.get(j).copied() == Some(255) {
          j += 1;
        }
        if let Some(run) = dst.get_mut(i..j) {
          fill_u32_fast(run, color);
        }
        i = j;
      } else {
        if c != 0 {
          if let Some(d) = dst.get_mut(i) {
            let ca = u32::from(c);
            let s_rb = div255_round_pair(rb_src, ca);
            let s_ga_hi = div255_round_pair_hi(ga_src, ca);
            *d = blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - ca);
          }
        }
        i += 1;
      }
    }
    return;
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    let n = dst.len().min(cov.len());
    if n >= 8 {
      let full = n - n % 8;
      let (dst_v, dst_tail) = dst.split_at_mut(full);
      let (cov_v, cov_tail) = cov.split_at(full);
      // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64
      // (ARMv8.0 baseline); the feature is always present.
      #[allow(unsafe_code)]
      unsafe {
        neon::fill_span_solid_neon(dst_v, cov_v, sr, sg, sb, sa)
      };
      fill_span_solid_scalar(dst_tail, cov_tail, sr, sg, sb, sa);
      return;
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    if dst.len() >= SIMD_MIN_SPAN {
      let n = dst.len().min(cov.len());
      let full = n - n % 4;
      let (dst_v, dst_tail) = dst.split_at_mut(full);
      let (cov_v, cov_tail) = cov.split_at(full.min(cov.len()));
      wasm128::fill_span_solid_wasm(dst_v, cov_v, sr, sg, sb, sa);
      fill_span_solid_scalar(dst_tail, cov_tail, sr, sg, sb, sa);
      return;
    }
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    if dst.len() >= SIMD_MIN_SPAN {
      let n = dst.len().min(cov.len());
      let use_avx2 = use_avx2();
      let use_avx512 = use_avx512();
      let full = n
        - n
          % if use_avx512 {
            16
          } else if use_avx2 {
            8
          } else {
            4
          };
      let (dst_v, dst_tail) = dst.split_at_mut(full);
      let (cov_v, cov_tail) = cov.split_at(full.min(cov.len()));
      if use_avx512 {
        // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
        #[allow(unsafe_code)]
        unsafe {
          avx512::fill_span_solid_avx512(dst_v, cov_v, sr, sg, sb, sa)
        };
      } else if use_avx2 {
        // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
        #[allow(unsafe_code)]
        unsafe {
          avx2::fill_span_solid_avx2(dst_v, cov_v, sr, sg, sb, sa)
        };
      } else {
        // SAFETY: SSE2 is part of the x86_64 baseline and the cfg above
        // additionally requires it to be statically enabled.
        #[allow(unsafe_code)]
        unsafe {
          sse2::fill_span_solid_sse2(dst_v, cov_v, sr, sg, sb, sa)
        };
      }
      fill_span_solid_scalar(dst_tail, cov_tail, sr, sg, sb, sa);
      return;
    }
  }
  #[cfg(target_arch = "arm")]
  {
    // Skip all-zero coverage words (common in replayed masks) before the per-pixel loop.
    let n = dst.len().min(cov.len());
    let mut dc = dst[..n].chunks_exact_mut(8);
    let mut cc = cov[..n].chunks_exact(8);
    for (d8, c8) in (&mut dc).zip(&mut cc) {
      if u64::from_ne_bytes([c8[0], c8[1], c8[2], c8[3], c8[4], c8[5], c8[6], c8[7]]) != 0 {
        fill_span_solid_scalar(d8, c8, sr, sg, sb, sa);
      }
    }
    fill_span_solid_scalar(dc.into_remainder(), cc.remainder(), sr, sg, sb, sa);
    return;
  }
  #[cfg(not(target_arch = "arm"))]
  fill_span_solid_scalar(dst, cov, sr, sg, sb, sa);
}

fn fill_span_solid_scalar(dst: &mut [u32], cov: &[u8], sr: u32, sg: u32, sb: u32, sa: u32) {
  let rb_src = sr | (sb << 16);
  if sa == 255 {
    let full_color = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
    for (dst, &cov) in dst.iter_mut().zip(cov.iter()) {
      if cov == 0 {
        continue;
      }
      if cov == 255 {
        *dst = full_color;
        continue;
      }
      let ca = u32::from(cov);
      let s_rb = div255_round_pair(rb_src, ca);
      let s_g = div255_round_u8(sg, ca);
      let s_ga_hi = (s_g << 8) | (ca << 24);
      *dst = blend_over_premult_swar(*dst, s_rb, s_ga_hi, 256 - ca);
    }
    return;
  }
  let ga_src = sg | (255 << 16);
  for (dst, &cov) in dst.iter_mut().zip(cov.iter()) {
    if cov == 0 {
      continue;
    }
    let ca = div255_round_u8(u32::from(cov), sa);
    if ca == 0 {
      continue;
    }
    let s_rb = div255_round_pair(rb_src, ca);
    let s_ga_hi = div255_round_pair_hi(ga_src, ca);
    *dst = blend_over_premult_swar(*dst, s_rb, s_ga_hi, 256 - ca);
  }
}

/// 32-bit ARM opaque coverage fill: scans coverage 16/4 bytes at a time as `u32` words so long
/// zero (skip) and full (plain store) runs avoid the per-byte compare chain; mixed 4-pixel words
/// use the NEON `blend_aa_4_arm32_neon::<true>` kernel (per-pixel SWAR without NEON). Bit-identical to the scalar `sa == 255` run loop
/// (`cov == 0` keeps `dst`, `cov == 255` stores `color`, otherwise the same SWAR blend).
/// Safe Rust only; `dst.len() == cov.len()` is the caller's slicing.
#[cfg(target_arch = "arm")]
#[inline(never)]
fn fill_span_opaque_words_arm32(dst: &mut [u32], cov: &[u8], color: u32, rb_src: u32, ga_src: u32) {
  #[inline(always)]
  fn word(c: &[u8]) -> u32 {
    u32::from_ne_bytes([c[0], c[1], c[2], c[3]])
  }
  #[inline(always)]
  fn px(d: &mut u32, c: u8, color: u32, rb_src: u32, ga_src: u32) {
    if c == 0 {
      return;
    }
    if c == 255 {
      *d = color;
      return;
    }
    let ca = u32::from(c);
    let s_rb = div255_round_pair(rb_src, ca);
    let s_ga_hi = div255_round_pair_hi(ga_src, ca);
    *d = blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - ca);
  }
  #[inline(always)]
  fn quad(d4: &mut [u32], c4: &[u8], w: u32, color: u32, rb_src: u32, ga_src: u32, neon: bool) {
    if w == 0 {
      return;
    }
    if w == u32::MAX {
      d4.fill(color);
      return;
    }
    if neon && d4.len() >= 4 {
      // SAFETY: NEON verified by the caller (`neon == arm32_has_neon()`); `d4` is an exclusive
      // slice of `>= 4` pixels (checked just above), i.e. the 16 readable+writable bytes the
      // kernel touches. `color` is the opaque `pack_premultiplied_rgba(r, g, b, 255)` matching
      // `rb_src`/`ga_src`, so the kernel is bit-identical to `px` (`cov == 0` keeps the pixel,
      // `cov == 255` stores `color`; see `blend_aa_4_arm32_neon_matches_swar`).
      #[allow(unsafe_code)]
      unsafe {
        crate::raster::blend_aa_4_arm32_neon::<true>(d4.as_mut_ptr(), w, color, 255);
      }
      return;
    }
    for (d, &c) in d4.iter_mut().zip(c4.iter()) {
      px(d, c, color, rb_src, ga_src);
    }
  }
  let neon = crate::raster::arm32_has_neon();
  let mut dc = dst.chunks_exact_mut(16);
  let mut cc = cov.chunks_exact(16);
  for (d16, c16) in (&mut dc).zip(&mut cc) {
    let w0 = word(&c16[0..4]);
    let w1 = word(&c16[4..8]);
    let w2 = word(&c16[8..12]);
    let w3 = word(&c16[12..16]);
    if (w0 | w1 | w2 | w3) == 0 {
      continue;
    }
    if (w0 & w1 & w2 & w3) == u32::MAX {
      d16.fill(color);
      continue;
    }
    let (da, db) = d16.split_at_mut(8);
    let (d0, d1) = da.split_at_mut(4);
    let (d2, d3) = db.split_at_mut(4);
    quad(d0, &c16[0..4], w0, color, rb_src, ga_src, neon);
    quad(d1, &c16[4..8], w1, color, rb_src, ga_src, neon);
    quad(d2, &c16[8..12], w2, color, rb_src, ga_src, neon);
    quad(d3, &c16[12..16], w3, color, rb_src, ga_src, neon);
  }
  let dr = dc.into_remainder();
  let cr = cc.remainder();
  let mut d4s = dr.chunks_exact_mut(4);
  let mut c4s = cr.chunks_exact(4);
  for (d4, c4) in (&mut d4s).zip(&mut c4s) {
    quad(d4, c4, word(c4), color, rb_src, ga_src, neon);
  }
  for (d, &c) in d4s.into_remainder().iter_mut().zip(c4s.remainder().iter()) {
    px(d, c, color, rb_src, ga_src);
  }
}

/// Inline SWAR edge loop for mixed chunks inside `fill_span_opaque_*`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn fill_span_opaque_edge_swar(dst: &mut [u32], cov: &[u8], _full_color: u32, rb_src: u32, ga_src: u32) {
  #[cfg(target_arch = "aarch64")]
  {
    // Branchless SWAR: `ca == 0` leaves `*d` unchanged (`inv = 256`, `s = 0`),
    // and `ca == 255` produces `full_color` (`inv = 1`, `(d*1)>>8 == 0`), avoiding
    // unpredictable per-pixel AA-edge branch mispredictions on ARM64.
    for (d, &c) in dst.iter_mut().zip(cov.iter()) {
      let ca = u32::from(c);
      let s_rb = div255_round_pair(rb_src, ca);
      let s_ga_hi = div255_round_pair_hi(ga_src, ca);
      *d = blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - ca);
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    for (d, &c) in dst.iter_mut().zip(cov.iter()) {
      if c == 0 {
        continue;
      }
      if c == 255 {
        *d = _full_color;
        continue;
      }
      let ca = u32::from(c);
      let s_rb = div255_round_pair(rb_src, ca);
      let s_ga_hi = div255_round_pair_hi(ga_src, ca);
      *d = blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - ca);
    }
  }
}

/// Solid source-over of a UNIFORM-coverage opaque span using precomputed
/// packed color words (`solid`, `rb_src = sr | (sb << 16)`, `ga_src = sg | (255 << 16)`).
#[inline(always)]
pub(crate) fn fill_span_uniform_opaque_packed(dst: &mut [u32], cov: u8, solid: u32, rb_src: u32, ga_src: u32) {
  if cov == 255 {
    fill_u32_fast(dst, solid);
    return;
  }
  if cov == 0 {
    return;
  }
  let ca = u32::from(cov);
  let s_rb = div255_round_pair(rb_src, ca);
  let s_ga_hi = div255_round_pair_hi(ga_src, ca);
  if let [dst] = dst {
    *dst = blend_over_premult_swar(*dst, s_rb, s_ga_hi, 256 - ca);
    return;
  }
  fill_span_uniform_dispatch_cold(dst, ca, s_rb & 0xff, (s_ga_hi >> 8) & 0xff, s_rb >> 16, s_rb, s_ga_hi);
}

#[inline(never)]
fn fill_span_uniform_dispatch_cold(dst: &mut [u32], ca: u32, s_r: u32, s_g: u32, s_b: u32, s_rb: u32, s_ga_hi: u32) {
  #[cfg(target_arch = "arm")]
  if fill_span_uniform_premul_arm32(dst, ca, s_rb, s_ga_hi) {
    return;
  }
  fill_span_uniform_dispatch(dst, ca, s_r, s_g, s_b, s_rb, s_ga_hi);
}

/// 32-bit ARM NEON uniform SrcOver for sources computed as `rnd(c * ca / 255)` with alpha `ca`
/// (so every channel is `<= ca`): `blend_over_premult_swar` then never carries between lanes,
/// so the saturating `vqadd.u8` of `blend_uniform_4_arm32_neon` is bit-identical. Returns `false`
/// (caller falls back) when NEON is unavailable or the span is shorter than 4 pixels.
#[cfg(target_arch = "arm")]
#[inline]
fn fill_span_uniform_premul_arm32(dst: &mut [u32], ca: u32, s_rb: u32, s_ga_hi: u32) -> bool {
  let count4 = dst.len() / 4;
  if count4 == 0 || ca == 0 || ca > 255 || !crate::raster::arm32_has_neon() {
    return false;
  }
  // SAFETY: NEON verified above; `count4 > 0`; `dst` (exclusive) holds `>= 4 * count4` pixels;
  // `256 - ca ∈ 1..=255` fits the `u8` multiplier.
  #[allow(unsafe_code)]
  unsafe {
    crate::raster::blend_uniform_4_arm32_neon(dst.as_mut_ptr(), count4, s_rb | s_ga_hi, 256 - ca);
  }
  fill_span_uniform_scalar_swar(&mut dst[4 * count4..], ca, s_rb, s_ga_hi);
  true
}

pub(crate) fn fill_span_uniform(dst: &mut [u32], cov: u8, sr: u32, sg: u32, sb: u32, sa: u32) {
  if cov == 0 {
    return;
  }
  let ca = div255_round_u8(u32::from(cov), sa);
  if ca == 0 {
    return;
  }
  if ca == 255 {
    // Fully opaque source: over() degenerates to the source itself.
    fill_u32_fast(dst, crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255));
    return;
  }
  let s_rb = div255_round_pair(sr | (sb << 16), ca);
  let s_g = div255_round_u8(sg, ca);
  let s_ga_hi = (s_g << 8) | (ca << 24);
  if let [dst] = dst {
    *dst = blend_over_premult_swar(*dst, s_rb, s_ga_hi, 256 - ca);
    return;
  }
  #[cfg(target_arch = "arm")]
  if fill_span_uniform_premul_arm32(dst, ca, s_rb, s_ga_hi) {
    return;
  }
  fill_span_uniform_dispatch(dst, ca, s_rb & 0xff, s_g, s_rb >> 16, s_rb, s_ga_hi);
}

#[inline]
#[allow(unused_variables)]
fn fill_span_uniform_dispatch(dst: &mut [u32], ca: u32, s_r: u32, s_g: u32, s_b: u32, s_rb: u32, s_ga_hi: u32) {
  #[cfg(target_arch = "aarch64")]
  {
    if dst.len() >= 2 {
      let full = dst.len() & !1;
      let (dst_v, dst_tail) = dst.split_at_mut(full);
      // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        neon::fill_span_uniform_neon(dst_v, ca, s_r, s_g, s_b)
      };
      if let [px] = dst_tail {
        *px = blend_over_premult_swar(*px, s_rb, s_ga_hi, 256 - ca);
      }
      return;
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    if dst.len() >= SIMD_MIN_SPAN {
      let full = dst.len() - dst.len() % 4;
      let (dst_v, dst_tail) = dst.split_at_mut(full);
      wasm128::fill_span_uniform_wasm(dst_v, ca, s_r, s_g, s_b);
      fill_span_uniform_scalar_swar(dst_tail, ca, s_rb, s_ga_hi);
      return;
    }
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    if dst.len() >= SIMD_MIN_SPAN {
      let use_avx2 = use_avx2();
      let use_avx512 = use_avx512();
      let full = dst.len()
        - dst.len()
          % if use_avx512 {
            16
          } else if use_avx2 {
            8
          } else {
            4
          };
      let (dst_v, dst_tail) = dst.split_at_mut(full);
      if use_avx512 {
        // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
        #[allow(unsafe_code)]
        unsafe {
          avx512::fill_span_uniform_avx512(dst_v, ca, s_r, s_g, s_b)
        };
      } else if use_avx2 {
        // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
        #[allow(unsafe_code)]
        unsafe {
          avx2::fill_span_uniform_avx2(dst_v, ca, s_r, s_g, s_b)
        };
      } else {
        // SAFETY: SSE2 is part of the x86_64 baseline.
        #[allow(unsafe_code)]
        unsafe {
          sse2::fill_span_uniform_sse2(dst_v, ca, s_r, s_g, s_b)
        };
      }
      fill_span_uniform_scalar_swar(dst_tail, ca, s_rb, s_ga_hi);
      return;
    }
  }
  fill_span_uniform_scalar_swar(dst, ca, s_rb, s_ga_hi);
}

fn fill_span_uniform_scalar_swar(dst: &mut [u32], ca: u32, s_rb: u32, s_ga_hi: u32) {
  let inv = 256 - ca;
  for dst in dst.iter_mut() {
    *dst = blend_over_premult_swar(*dst, s_rb, s_ga_hi, inv);
  }
}

#[inline(always)]
fn lut_index_clamped(t: f32, scale: f32) -> usize {
  let c = clamp_0_1(t);
  let s = if scale >= 0.0 && scale <= (1 << 22) as f32 { scale } else { 0.0 };
  // SAFETY: `c ∈ [0.0, 1.0]` (finite) and `s ∈ [0.0, 4_194_304.0]` (finite), so
  // `c * s + 0.5 ∈ [0.5, 4_194_304.5] ⊂ (i32::MIN, i32::MAX)`.
  #[allow(unsafe_code)]
  let idx = unsafe { (c * s + 0.5).to_int_unchecked::<i32>() };
  idx as usize
}

#[inline]
fn linear_uniform_lut_color(lut: &[u32], row_base: f32, dt: f32, x_start: f32, len: usize, scale: f32) -> Option<u32> {
  if len < 4 || lut.is_empty() || lut.len() > (1 << 22) || len > (1 << 22) {
    return None;
  }
  let last_x = x_start + ((len - 1) as i32) as f32;
  let first_t = row_base + x_start * dt;
  let last_t = row_base + last_x * dt;
  if !first_t.is_finite() || !last_t.is_finite() {
    return None;
  }
  let first_idx = lut_index_clamped(first_t, scale);
  let last_idx = lut_index_clamped(last_t, scale);
  if first_idx != last_idx {
    return None;
  }
  lut.get(first_idx).copied()
}

/// Fills `out` with LUT colors for a FULL-COVERAGE linear gradient run,
/// sampled like `lut_sample`. Positions are SEGMENTATION-INVARIANT: each
/// pixel evaluates `t(X) = row_base + X·dt` as one rounded expression from
/// the absolute device column `X` (`x_start` is the absolute column of
/// `out[0]`), so the same pixel yields identical bits regardless of the
/// span/row/sub-run it is reached through. Same `base + X·step` exactness
/// protocol as the radial/focal kernels.
/// Splits an in-bounds linear gradient span `[0..n)` (`t(k) = t0 + k * dt`,
/// where `t0 = row_base + x_start * dt`) into `(pre_end, post_start)` where
/// `[0..pre_end)` is guaranteed clamped to `pre_color` and `[post_start..n)` is
/// guaranteed clamped to `post_color`. Returns `None` if no clamped prefix or
/// suffix of length `>= 8` exists.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn linear_clamped_splits(n: usize, lut: &[u32], row_base: f32, dt: f32, x_start: f32) -> Option<(usize, usize, u32, u32)> {
  if n < 16 || n > (1 << 22) || lut.len() != 1024 || !row_base.is_finite() || !dt.is_finite() || dt == 0.0 || !x_start.is_finite() {
    return None;
  }
  let t0 = row_base + x_start * dt;
  let t1 = row_base + (x_start + ((n - 1) as i32) as f32) * dt;
  if !t0.is_finite() || !t1.is_finite() {
    return None;
  }
  // If both endpoints are inside `[0.0, 1.0]`, no clamped prefix/suffix exists.
  if (0.0..=1.0).contains(&t0) && (0.0..=1.0).contains(&t1) {
    return None;
  }
  let inv_dt = 1.0 / dt;
  if !inv_dt.is_finite() {
    return None;
  }
  let (mut pre_end, mut post_start, pre_color, post_color) = if dt > 0.0 {
    let pe = if t0 < 0.0 {
      let k = (-t0 * inv_dt).floor();
      if k > 1.0 { (k - 1.0).min(n as f32) as usize } else { 0 }
    } else {
      0
    };
    let ps = if t1 > 1.0 {
      let k = ((1.0 - t0) * inv_dt).ceil();
      if k < (n as f32) - 1.0 { (k + 1.0).max(pe as f32).min(n as f32) as usize } else { n }
    } else {
      n
    };
    (pe, ps, lut[0], lut[1023])
  } else {
    let pe = if t0 > 1.0 {
      let k = ((1.0 - t0) * inv_dt).floor();
      if k > 1.0 { (k - 1.0).min(n as f32) as usize } else { 0 }
    } else {
      0
    };
    let ps = if t1 < 0.0 {
      let k = (-t0 * inv_dt).ceil();
      if k < (n as f32) - 1.0 { (k + 1.0).max(pe as f32).min(n as f32) as usize } else { n }
    } else {
      n
    };
    (pe, ps, lut[1023], lut[0])
  };
  // Exact endpoint check guarantees monotonicity-verified clamping even under extreme cancellation.
  if dt > 0.0 {
    if pre_end > 0 && row_base + (x_start + ((pre_end - 1) as i32) as f32) * dt > 0.0 {
      pre_end = 0;
    }
    if post_start < n && row_base + (x_start + (post_start as i32) as f32) * dt < 1.0 {
      post_start = n;
    }
  } else {
    if pre_end > 0 && row_base + (x_start + ((pre_end - 1) as i32) as f32) * dt < 1.0 {
      pre_end = 0;
    }
    if post_start < n && row_base + (x_start + (post_start as i32) as f32) * dt > 0.0 {
      post_start = n;
    }
  }
  if pre_end >= 8 || n.saturating_sub(post_start) >= 8 {
    Some((pre_end, post_start, pre_color, post_color))
  } else {
    None
  }
}

pub(crate) fn linear_lut_fill(out: &mut [u32], lut: &[u32], row_base: f32, dt: f32, x_start: f32) {
  let scale = (lut.len().saturating_sub(1)) as f32;
  if let Some(color) = linear_uniform_lut_color(lut, row_base, dt, x_start, out.len(), scale) {
    fill_u32_fast(out, color);
    return;
  }
  #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
  let (out, x_start) = if let Some((pre_end, post_start, pre_c, post_c)) = linear_clamped_splits(out.len(), lut, row_base, dt, x_start) {
    let (pre, rest) = out.split_at_mut(pre_end);
    let (mid, post) = rest.split_at_mut(post_start - pre_end);
    if !pre.is_empty() {
      fill_u32_fast(pre, pre_c);
    }
    if !post.is_empty() {
      fill_u32_fast(post, post_c);
    }
    if mid.is_empty() {
      return;
    }
    (mid, x_start + pre_end as f32)
  } else {
    (out, x_start)
  };
  #[cfg(target_arch = "arm")]
  {
    let done = arm32::linear_lut::<false>(out, lut, row_base, dt, x_start, scale);
    if done > 0 {
      linear_lut_fill_scalar(&mut out[done..], lut, row_base, dt, x_start + done as f32, scale);
      return;
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    if out.len() >= 4 {
      let full = out.len() & !3;
      let (head, tail) = out.split_at_mut(full);
      // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        neon::linear_lut_fill_neon(head, lut, row_base, dt, x_start, scale)
      };
      linear_lut_fill_scalar(tail, lut, row_base, dt, x_start + full as f32, scale);
      return;
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    if out.len() >= SIMD_MIN_SPAN {
      let full = out.len() - out.len() % 4;
      let (head, tail) = out.split_at_mut(full);
      wasm128::linear_lut_fill_wasm(head, lut, row_base, dt, x_start, scale);
      linear_lut_fill_scalar(tail, lut, row_base, dt, x_start + full as f32, scale);
      return;
    }
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    if out.len() >= 4 {
      let use_avx2 = use_avx2();
      let use_avx512 = use_avx512();
      if use_avx512 && out.len() >= 16 {
        let full = out.len() & !15;
        let (head, tail) = out.split_at_mut(full);
        // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
        #[allow(unsafe_code)]
        unsafe {
          avx512::linear_lut_fill_avx512(head, lut, row_base, dt, x_start, scale)
        };
        if tail.len() >= 8 {
          let (h8, t_rem) = tail.split_at_mut(8);
          // SAFETY: inside the `use_avx512()` branch; `use_avx512()` checks `use_avx2()` first,
          // so AVX2 (and its implied features) is available.
          #[allow(unsafe_code)]
          unsafe {
            avx2::linear_lut_fill_avx2(h8, lut, row_base, dt, x_start + full as f32, scale)
          };
          linear_lut_fill_scalar(t_rem, lut, row_base, dt, x_start + (full + 8) as f32, scale);
        } else {
          linear_lut_fill_scalar(tail, lut, row_base, dt, x_start + full as f32, scale);
        }
        return;
      } else if use_avx2 && out.len() >= 8 {
        let full = out.len() & !7;
        let (head, tail) = out.split_at_mut(full);
        // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
        #[allow(unsafe_code)]
        unsafe {
          avx2::linear_lut_fill_avx2(head, lut, row_base, dt, x_start, scale)
        };
        linear_lut_fill_scalar(tail, lut, row_base, dt, x_start + full as f32, scale);
        return;
      } else {
        let full = out.len() & !3;
        let (head, tail) = out.split_at_mut(full);
        // SAFETY: SSE2 is part of the x86_64 baseline.
        #[allow(unsafe_code)]
        unsafe {
          sse2::linear_lut_fill_sse2(head, lut, row_base, dt, x_start, scale)
        };
        linear_lut_fill_scalar(tail, lut, row_base, dt, x_start + full as f32, scale);
        return;
      }
    }
  }
  linear_lut_fill_scalar(out, lut, row_base, dt, x_start, scale);
}

fn linear_lut_fill_scalar(out: &mut [u32], lut: &[u32], row_base: f32, dt: f32, x_start: f32, scale: f32) {
  for (k, s) in out.iter_mut().enumerate() {
    let t = row_base + (x_start + (k as i32) as f32) * dt;
    *s = if t.is_finite() {
      let idx = lut_index_clamped(t, scale);
      lut.get(idx).copied().unwrap_or(0)
    } else {
      0
    };
  }
}

/// Fills `out` with LUT colors for a FULL-COVERAGE radial gradient run:
/// `t(X) = sqrt((dd0x + X·da)² + (dd0y + X·db)²) · inv_r`, sampled at
/// `lut[(clamp(t,0,1)·(len−1) + 0.5) as usize]`; non-finite t → 0
/// (transparent), matching `lut_sample`.
///
/// Positions are SEGMENTATION-INVARIANT: `dd0x`/`dd0y` are the row-origin
/// (device column 0) deltas and `X = x_start + lane` is the absolute device
/// column of each pixel (`x_start` = absolute column of `out[0]`), so each
/// pixel's `dd0 + X·d` is one rounded expression independent of which
/// span/row the run came from. NOT bit-exact with the historical
/// sequential-accumulation loop (float association differs), same protocol
/// as the round-2 gradient restructure: corpus-gated, not byte-gated. The
/// scalar path here uses the SAME `dd0 + X·d` form so NEON and scalar
/// builds of this function agree with each other lane-for-lane.
/// For a radial gradient scanline `k ∈ 0..len` with `X = x_start + k`, returns
/// `Some((in_lo, in_hi))` (with `0 <= in_lo <= in_hi <= len`) when it is
/// mathematically and IEEE-754 guaranteed that EVERY pixel outside
/// `in_lo..in_hi` evaluates to a finite `t >= 1.0` (clamped to the last LUT
/// entry `lut[lut.len() - 1]`). Returns `None` if no outer clamping applies or
/// inputs are degenerate/near-overflow.
/// Finds `(first_vary, last_vary)` of a 1024-entry gradient LUT:
/// - `lut[0..first_vary]` are all equal to `lut[0]` (`first_vary == 1024` iff constant).
/// - `lut[last_vary + 1..1024]` are all equal to `lut[1023]`.
/// Runs in 1–2 comparisons when endpoints vary immediately, or at most 1024 u32
/// comparisons (~100 ns) once per shape when flat inner/outer bands exist.
#[inline]
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn radial_lut_flat_bounds(lut: &[u32]) -> (usize, usize) {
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

/// Returns a mathematically-bounded horizontal sampling stride (`4`, `2`, or `1`)
/// for a 1024-entry radial LUT whose radial coordinate changes by at most
/// `a_per_px` LUT indices per horizontal pixel (`sqrt(sda^2 + sdb^2)`).
/// A stride `K > 1` is selected ONLY when every pixel in each `K`-pixel block is
/// guaranteed to stay within `<= 2` LSB (max 3 on non-monotonic stops) of the
/// block-midpoint sample in every RGBA channel — preserving sharp color-stop
/// transitions at exact `1x` while cutting `fsqrt` + LUT gather work 2x–4x on
/// smooth gradients.
#[allow(dead_code)]
pub(crate) fn radial_lut_smooth_step(lut: &[u32], a_per_px: f32) -> u8 {
  // Fast O(1) early-out: if `a_per_px > 16.0` (radius < 64 px), even `step2 = ceil(0.5 * a)`
  // exceeds 8 LUT slots, so `smooth_step` is always 1 with zero LUT scan cost.
  if lut.len() != 1024 || !a_per_px.is_finite() || a_per_px < 0.0 || a_per_px > 16.0 {
    return 1;
  }
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON is mandatory on aarch64 and `lut.len() == 1024`.
    #[allow(unsafe_code)]
    return unsafe { neon::radial_lut_smooth_step_neon(lut, a_per_px) };
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx2() {
      // SAFETY: `use_avx2()` verified AVX2 support and `lut.len() == 1024`.
      #[allow(unsafe_code)]
      return unsafe { avx2::radial_lut_smooth_step_avx2(lut, a_per_px) };
    }
  }
  #[cfg(not(target_arch = "aarch64"))]
  {
    #[inline(always)]
    fn px_max_diff(p0: u32, p1: u32) -> u32 {
      let dr = (p0 & 0xff).abs_diff(p1 & 0xff);
      let dg = ((p0 >> 8) & 0xff).abs_diff((p1 >> 8) & 0xff);
      let db = ((p0 >> 16) & 0xff).abs_diff((p1 >> 16) & 0xff);
      let da = (p0 >> 24).abs_diff(p1 >> 24);
      dr.max(dg).max(db).max(da)
    }
    let mut max_step1 = 0u32;
    for i in 0..1023 {
      let d = px_max_diff(lut[i], lut[i + 1]);
      if d > max_step1 {
        max_step1 = d;
        if max_step1 > 2 {
          return 1;
        }
      }
    }
    let within = |step: usize, max_lsb: u32| -> bool {
      if step == 0 {
        return true;
      }
      if step > 8 {
        return false;
      }
      let half = step >> 1;
      for i in 0..(1024 - step) {
        let p0 = lut[i];
        if px_max_diff(p0, lut[i + step]) > max_lsb {
          return false;
        }
        if half > 0 && px_max_diff(p0, lut[i + half]) > max_lsb {
          return false;
        }
      }
      true
    };
    let step4 = (1.5 * a_per_px).ceil() as usize;
    if max_step1 <= 1 && within(step4, 2) {
      return 4;
    }
    let step2 = (0.5 * a_per_px).ceil() as usize;
    if within(step2, 2) {
      return 2;
    }
    1
  }
}

/// For a radial gradient scanline `k ∈ 0..len` with `X = x_start + k`, computes:
/// - `outer_range = (in_lo, in_hi)`: every pixel outside `in_lo..in_hi` is
///   mathematically guaranteed to hit `lut[last_vary + 1..]` (`== lut[1023]`).
/// - `inner_flat = (flat_lo, flat_hi)`: every pixel inside `flat_lo..flat_hi`
///   (relative to `0..len`, contained in `in_lo..in_hi`) is mathematically
///   guaranteed to hit `lut[0..first_vary]` (`== lut[0]`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn radial_flat_splits(
  len: usize,
  dd0x: f32,
  dd0y: f32,
  da: f32,
  db: f32,
  inv_r: f32,
  x_start: f32,
  scale: f32,
  first_vary: usize,
  last_vary: usize,
) -> Option<((usize, usize), (usize, usize))> {
  if len < 12 || !(inv_r > 1e-18 && inv_r < 1e18) || !x_start.is_finite() || !(scale > 0.0) {
    return None;
  }
  let max_x = x_start.abs() + (len as f32);
  if !(max_x < 8_388_608.0) {
    return None;
  }
  let bound_x = dd0x.abs() + max_x * da.abs();
  let bound_y = dd0y.abs() + max_x * db.abs();
  if !(bound_x < 1e18 && bound_y < 1e18) {
    return None;
  }
  let outer_t = ((last_vary as f32) + 1.5) / scale;
  let has_inner = first_vary >= 16;
  // Convexity fast-reject in f32 when no inner flat disk exists and both endpoints
  // lie strictly inside `outer_t`.
  if !has_inner {
    let inv_r_sq = inv_r * inv_r;
    let thresh = (outer_t * 0.998) * (outer_t * 0.998);
    let ddx_lo = dd0x + x_start * da;
    let ddy_lo = dd0y + x_start * db;
    if (ddx_lo * ddx_lo + ddy_lo * ddy_lo) * inv_r_sq < thresh {
      let x_end = x_start + ((len - 1) as f32);
      let ddx_hi = dd0x + x_end * da;
      let ddy_hi = dd0y + x_end * db;
      if (ddx_hi * ddx_hi + ddy_hi * ddy_hi) * inv_r_sq < thresh {
        return None;
      }
    }
  }
  let r = 1.0f64 / (inv_r as f64);
  let err = 1e-5f64 * ((bound_x as f64) + (bound_y as f64));
  let r_outer = r * (((last_vary as f64) + 1.5) / (scale as f64)) + err;
  let r_outer_sq = r_outer * r_outer;
  let dd0x = dd0x as f64;
  let dd0y = dd0y as f64;
  let da = da as f64;
  let db = db as f64;
  let a = da * da + db * db;
  if a == 0.0 {
    let g0 = dd0x * dd0x + dd0y * dd0y;
    if g0 >= r_outer_sq {
      return Some(((0, 0), (0, 0)));
    }
    if has_inner {
      let r_in = r * (((first_vary as f64) - 1.5) / (scale as f64)) - err;
      if r_in > 0.0 && g0 <= r_in * r_in {
        return Some(((0, len), (0, len)));
      }
    }
    return None;
  }
  let cross = dd0x * db - dd0y * da;
  let g_min = (cross * cross) / a;
  if g_min >= r_outer_sq {
    return Some(((0, 0), (0, 0)));
  }
  let b = dd0x * da + dd0y * db;
  let x_star = -b / a;
  let half_w = ((r_outer_sq - g_min) / a).sqrt();
  let x0 = x_start as f64;
  let len_f = len as f64;
  let rel_lo = (x_star - half_w) - x0;
  let rel_hi = (x_star + half_w) - x0;
  if rel_hi < -1.0 || rel_lo > len_f {
    return Some(((0, 0), (0, 0)));
  }
  let in_lo = if rel_lo > 1.0 { (rel_lo.floor() - 1.0).min(len_f) as usize } else { 0 };
  let in_hi = if rel_hi < len_f - 1.0 { (rel_hi.ceil() + 1.0).max(0.0).min(len_f) as usize } else { len };
  if in_lo >= in_hi {
    return Some(((0, 0), (0, 0)));
  }
  let mut flat_lo = 0usize;
  let mut flat_hi = 0usize;
  if has_inner {
    let r_in = r * (((first_vary as f64) - 1.5) / (scale as f64)) - err;
    if r_in > 0.0 {
      let r_in_sq = r_in * r_in;
      if g_min < r_in_sq {
        let half_in = ((r_in_sq - g_min) / a).sqrt();
        let f_lo = (x_star - half_in) - x0;
        let f_hi = (x_star + half_in) - x0;
        if f_hi > f_lo + 8.0 {
          let ilo = (f_lo.ceil() + 1.0).max(in_lo as f64).min(in_hi as f64) as usize;
          let ihi = (f_hi.floor() - 1.0).max(in_lo as f64).min(in_hi as f64) as usize;
          if ihi >= ilo + 8 {
            flat_lo = ilo;
            flat_hi = ihi;
          }
        }
      }
    }
  }
  if in_lo == 0 && in_hi == len && flat_lo == flat_hi {
    None
  } else {
    Some(((in_lo, in_hi), (flat_lo, flat_hi)))
  }
}

#[allow(clippy::too_many_arguments)]
fn radial_lut_fill_core(out: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32, scale: f32) {
  #[cfg(target_arch = "arm")]
  {
    let done = arm32::radial_lut::<false>(out, lut, dd0x, dd0y, da, db, inv_r, x_start, scale);
    if done > 0 {
      radial_lut_fill_scalar(&mut out[done..], lut, dd0x, dd0y, da, db, inv_r, x_start + done as f32, scale);
      return;
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    if out.len() >= 4 {
      let full = out.len() & !3;
      let (head, tail) = out.split_at_mut(full);
      // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        neon::radial_lut_fill_neon(head, lut, dd0x, dd0y, da, db, inv_r, x_start, scale)
      };
      radial_lut_fill_scalar(tail, lut, dd0x, dd0y, da, db, inv_r, x_start + full as f32, scale);
      return;
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    if out.len() >= SIMD_MIN_SPAN {
      let full = out.len() - out.len() % 4;
      let (head, tail) = out.split_at_mut(full);
      wasm128::radial_lut_fill_wasm(head, lut, dd0x, dd0y, da, db, inv_r, x_start, scale);
      radial_lut_fill_scalar(tail, lut, dd0x, dd0y, da, db, inv_r, x_start + full as f32, scale);
      return;
    }
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    if out.len() >= 4 {
      let use_avx2 = use_avx2();
      let use_avx512 = use_avx512();
      if use_avx512 && out.len() >= 16 {
        let full = out.len() & !15;
        let (head, tail) = out.split_at_mut(full);
        // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
        #[allow(unsafe_code)]
        unsafe {
          avx512::radial_lut_fill_avx512(head, lut, dd0x, dd0y, da, db, inv_r, x_start, scale)
        };
        if tail.len() >= 8 {
          let (h8, t_rem) = tail.split_at_mut(8);
          // SAFETY: inside the `use_avx512()` branch; `use_avx512()` checks `use_avx2()` first,
          // so AVX2 (and its implied features) is available.
          #[allow(unsafe_code)]
          unsafe {
            avx2::radial_lut_fill_avx2(h8, lut, dd0x, dd0y, da, db, inv_r, x_start + full as f32, scale)
          };
          radial_lut_fill_scalar(t_rem, lut, dd0x, dd0y, da, db, inv_r, x_start + (full + 8) as f32, scale);
        } else {
          radial_lut_fill_scalar(tail, lut, dd0x, dd0y, da, db, inv_r, x_start + full as f32, scale);
        }
        return;
      } else if use_avx2 && out.len() >= 8 {
        let full = out.len() & !7;
        let (head, tail) = out.split_at_mut(full);
        // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
        #[allow(unsafe_code)]
        unsafe {
          avx2::radial_lut_fill_avx2(head, lut, dd0x, dd0y, da, db, inv_r, x_start, scale)
        };
        radial_lut_fill_scalar(tail, lut, dd0x, dd0y, da, db, inv_r, x_start + full as f32, scale);
        return;
      } else {
        let full = out.len() & !3;
        let (head, tail) = out.split_at_mut(full);
        // SAFETY: SSE2 is part of the x86_64 baseline.
        #[allow(unsafe_code)]
        unsafe {
          sse2::radial_lut_fill_sse2(head, lut, dd0x, dd0y, da, db, inv_r, x_start, scale)
        };
        radial_lut_fill_scalar(tail, lut, dd0x, dd0y, da, db, inv_r, x_start + full as f32, scale);
        return;
      }
    }
  }
  radial_lut_fill_scalar(out, lut, dd0x, dd0y, da, db, inv_r, x_start, scale);
}

/// Unforgeable construction token carried by [`RadialHoisted`],
/// [`LinearHoisted`] and [`FocalHoisted`]. Its field is private to this module,
/// so outside `simd` (and its `avx2`/`avx512`/`neon` children) none of the three
/// contexts can be built with a struct literal or functional-update syntax: every
/// value originates from that type's `from_parts`, which on x86_64 returns `None`
/// unless `use_avx2()` holds. Holding a context therefore proves AVX2 is present,
/// which is what lets the safe hoisted dispatchers call the AVX2 kernels without
/// re-checking. (Copies of an existing context are fine — the proof is about the
/// CPU, not the value.) None of the kernels' memory safety depends on any other
/// context field: every LUT index is masked `& 1023` or clamped, and every split
/// point is re-clamped to the span it applies to.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub(crate) struct HoistedProof(());

/// Precomputed per-shape radial gradient constants in pre-scaled `[0, 1023]`
/// space so Mode-S `cells.sweep_rows`, `PlaneData::Spans`, `PlaneData::Cov`,
/// and fused dense radial fills pay ZERO per-scanline `f64` setup.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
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
  #[allow(dead_code)]
  pub(crate) db_zero: bool,
  pub(crate) outer_zero: bool,
  pub(crate) has_inner: bool,
  pub(crate) is_constant: bool,
  #[cfg(target_arch = "x86_64")]
  pub(crate) can_vpermd_16: bool,
  #[cfg(target_arch = "x86_64")]
  pub(crate) can_vpermi2d_16: bool,
  pub(crate) smooth_step: u8,
  pub(crate) tail_smooth_step: u8,
  /// See [`HoistedProof`].
  _proof: HoistedProof,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn radial_lut_smooth_step_range(lut: &[u32], start: usize, a_per_px: f32) -> u8 {
  if lut.len() != 1024 || start >= 1016 || !a_per_px.is_finite() || a_per_px < 0.0 || a_per_px > 16.0 {
    return 1;
  }
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON is mandatory on aarch64 and `lut.len() == 1024`.
    #[allow(unsafe_code)]
    return unsafe { neon::radial_lut_smooth_step_range_neon(lut, start, a_per_px) };
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx2() {
      // SAFETY: `use_avx2()` verified AVX2 support and `lut.len() == 1024`.
      #[allow(unsafe_code)]
      return unsafe { avx2::radial_lut_smooth_step_range_avx2(lut, start, a_per_px) };
    }
    1
  }
}

/// O(1) smoothness decision using precomputed `GradientLut::max_delta_1_2_4_8`
/// (`[stride1, stride2, stride4, stride8]`), falling back to SIMD LUT scan only
/// when a stride > 8 (or tight intermediate stride) could still pass `<= max_lsb`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
pub(crate) fn lut_smooth_step_from_meta(lut: &[u32], max_delta_1_2_4_8: [u8; 4], a_per_px: f32, max_lsb: u8) -> u8 {
  let max_a = if max_lsb <= 2 { 32.0 } else { 16.0 };
  if lut.len() != 1024 || !a_per_px.is_finite() || a_per_px < 0.0 || a_per_px > max_a || max_delta_1_2_4_8[0] > max_lsb {
    return 1;
  }
  let fallback = || {
    if max_lsb <= 2 {
      linear_lut_smooth_step(lut, a_per_px)
    } else {
      radial_lut_smooth_step(lut, a_per_px)
    }
  };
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
      if max_lsb > 2 && d <= 2 {
        let step32 = (15.5 * a_per_px).ceil() as usize;
        if step32 < 96 {
          return match bound_for(step32, 2) {
            Some(d32) if d32 <= 2 => 32,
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

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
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
  ) -> Option<Self> {
    // Soundness gate (see `HoistedProof`): on x86_64 a context may only exist when the
    // AVX2 kernels it unlocks can run. Cached, once per shape — outside every hot loop.
    #[cfg(target_arch = "x86_64")]
    if !use_avx2() {
      return None;
    }
    if lut.len() != 1024 || !(inv_r > 1e-15 && inv_r < 1e15) || w == 0 || h == 0 || w > (1 << 22) || h > (1 << 22) {
      return None;
    }
    // A `RadialHoisted` is the proof token that the safe hoisted dispatchers may
    // call the AVX2 kernels unconditionally on x86_64.
    #[cfg(target_arch = "x86_64")]
    if !use_avx2() {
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
    let smooth_step = if first_vary == 1024 || w < 128 {
      1
    } else if let Some(deltas) = max_delta_1_2_4_8 {
      lut_smooth_step_from_meta(lut, deltas, a_per_px, 4)
    } else {
      radial_lut_smooth_step(lut, a_per_px)
    };
    // Two-zone radial smooth_step: if a sharp core (`t < 0.5` or `< 0.625`) forces
    // global `smooth_step == 1`, check whether the outer halo (`75%` of disk area)
    // supports a strict `<= 2` LSB `tail_smooth_step` (`2x/4x/8x/16x`).
    let mut tail_smooth_step = smooth_step;
    let mut r_core_sq = 0.0f32;
    if smooth_step == 1 && first_vary < 512 && last_vary > 528 && w >= 128 && inv_a_sq > 0.0 && a_per_px <= 16.0 {
      let ts = radial_lut_smooth_step_range(lut, 512, a_per_px);
      if ts > 1 {
        tail_smooth_step = ts;
        let rc = 513.5f32;
        r_core_sq = rc * rc;
      } else if last_vary > 656 {
        let ts2 = radial_lut_smooth_step_range(lut, 640, a_per_px);
        if ts2 > 1 {
          tail_smooth_step = ts2;
          let rc = 641.5f32;
          r_core_sq = rc * rc;
        }
      }
    }
    #[cfg(target_arch = "x86_64")]
    let safe_vperm = bx < 1e7 && by < 1e7;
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
      #[cfg(target_arch = "x86_64")]
      can_vpermd_16: safe_vperm && 15.0 * a_per_px <= 13.5,
      #[cfg(target_arch = "x86_64")]
      can_vpermi2d_16: safe_vperm && 15.0 * a_per_px <= 29.5,
      smooth_step,
      tail_smooth_step,
      _proof: HoistedProof(()),
    })
  }

  #[allow(clippy::too_many_arguments)]
  pub(crate) fn new(lut: &[u32], w: usize, h: usize, inv_a: f32, inv_b: f32, inv_c: f32, inv_d: f32, inv_tx: f32, inv_ty: f32, sx: f32, sy: f32, inv_r: f32) -> Option<Self> {
    if lut.len() != 1024 {
      return None;
    }
    let (first_vary, last_vary) = radial_lut_flat_bounds(lut);
    Self::from_parts(lut, w, h, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, sx, sy, inv_r, first_vary, last_vary, None)
  }

  /// Constructs [`RadialHoisted`] in O(1) using precomputed metadata from [`crate::renderer::frame::GradientLut`].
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
    )
  }

  /// Conservative `(core_lo, core_hi)` chord bounds for two-zone radial smooth-step.
  /// Every pixel outside `core_lo..core_hi` is guaranteed `sq >= r_core` (`tail_smooth_step`).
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
    let clo = if c_lo > lo_f + 1.0 && c_lo < hi_f {
      {
        // SAFETY: the enclosing `if` has `lo < c_lo < hi` where both bounds are
        // `(n as i32) as f32` (or that minus 1), i.e. in `[-2^31, 2^31]`; comparisons are false
        // for NaN, so `c_lo` is finite and `trunc(c_lo) ∈ (-2^31, 2^31)` fits `i32`.
        // (`lo_f + 1.0 < c_lo < hi_f <= 2^22`, so `c_lo` is finite positive and truncating equals `floor(c_lo)`.)
        #[allow(unsafe_code)]
        let t = unsafe { c_lo.to_int_unchecked::<i32>() } as usize;
        t - 1
      }
    } else if c_lo >= hi_f {
      row_hi
    } else {
      row_lo
    };
    let chi = if c_hi > lo_f && c_hi < hi_f - 1.0 {
      {
        // SAFETY: the enclosing `if` has `lo < c_hi < hi` where both bounds are
        // `(n as i32) as f32` (or that minus 1), i.e. in `[-2^31, 2^31]`; comparisons are false
        // for NaN, so `c_hi` is finite and `trunc(c_hi) ∈ (-2^31, 2^31)` fits `i32`.
        // (`0 <= lo_f < c_hi < hi_f - 1.0 < 2^22`, so `floor(c_hi) + 2 >= ceil(c_hi) + 1`.)
        #[allow(unsafe_code)]
        let t = unsafe { c_hi.to_int_unchecked::<i32>() } as usize;
        (t + 2).min(row_hi)
      }
    } else if c_hi <= lo_f {
      row_lo
    } else {
      row_hi
    };
    if chi > clo { (clo, chi) } else { (row_lo, row_lo) }
  }

  /// Computes `(row_lo, row_hi, flat_lo, flat_hi)` for scanline `y` (`row_sx0`, `row_sy0`).
  /// Returns `None` if the entire row is guaranteed outer-zero (skip the whole row).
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
        let lo = if r_lo > 1.0 && r_lo < w_f {
          {
            // SAFETY: the enclosing `if` has `lo < r_lo < hi` where both bounds are
            // `(n as i32) as f32` (or that minus 1), i.e. in `[-2^31, 2^31]`; comparisons are false
            // for NaN, so `r_lo` is finite and `trunc(r_lo) ∈ (-2^31, 2^31)` fits `i32`.
            // (`1.0 < r_lo < w_f <= 2^22`, so `r_lo` is finite positive and truncating equals `floor(r_lo)`.)
            #[allow(unsafe_code)]
            let t = unsafe { r_lo.to_int_unchecked::<i32>() } as usize;
            t - 1
          }
        } else if r_lo >= w_f {
          w
        } else {
          0
        };
        let hi = if r_hi > 0.0 && r_hi < w_f - 1.0 {
          {
            // SAFETY: the enclosing `if` has `lo < r_hi < hi` where both bounds are
            // `(n as i32) as f32` (or that minus 1), i.e. in `[-2^31, 2^31]`; comparisons are false
            // for NaN, so `r_hi` is finite and `trunc(r_hi) ∈ (-2^31, 2^31)` fits `i32`.
            // (`0.0 < r_hi < w_f - 1.0 < 2^22`, so `floor(r_hi) + 2 >= ceil(r_hi) + 1`.)
            #[allow(unsafe_code)]
            let t = unsafe { r_hi.to_int_unchecked::<i32>() } as usize;
            (t + 2).min(w)
          }
        } else if r_hi <= 0.0 {
          0
        } else {
          w
        };
        (lo, hi)
      };
      let (flo, fhi) = if self.has_inner && g_min < self.r_inner_sq {
        let half_in = ((self.r_inner_sq - g_min) * self.inv_a_sq).sqrt();
        let f_lo = x_star - half_in;
        let f_hi = x_star + half_in;
        if f_hi > f_lo + 8.0 {
          let ilo_f = (ilo as i32) as f32;
          let ihi_f = (ihi as i32) as f32;
          let fl = if f_lo >= ihi_f - 1.0 {
            ihi
          } else if f_lo > ilo_f {
            {
              // SAFETY: the enclosing `if` has `lo < f_lo < hi` where both bounds are
              // `(n as i32) as f32` (or that minus 1), i.e. in `[-2^31, 2^31]`; comparisons are false
              // for NaN, so `f_lo` is finite and `trunc(f_lo) ∈ (-2^31, 2^31)` fits `i32`.
              // (`0 <= ilo_f < f_lo < ihi_f - 1.0 < 2^22`; `floor(f_lo) + 2 >= ceil(f_lo) + 1` stays strictly inside.)
              #[allow(unsafe_code)]
              let t = unsafe { f_lo.to_int_unchecked::<i32>() } as usize;
              (t + 2).min(ihi)
            }
          } else {
            ilo
          };
          let fh = if f_hi <= ilo_f + 1.0 {
            ilo
          } else if f_hi < ihi_f {
            {
              // SAFETY: the enclosing `if` has `lo < f_hi < hi` where both bounds are
              // `(n as i32) as f32` (or that minus 1), i.e. in `[-2^31, 2^31]`; comparisons are false
              // for NaN, so `f_hi` is finite and `trunc(f_hi) ∈ (-2^31, 2^31)` fits `i32`.
              // (`1.0 < f_hi < ihi_f <= 2^22`; `floor(f_hi) - 1` stays strictly inside.)
              #[allow(unsafe_code)]
              let t = unsafe { f_hi.to_int_unchecked::<i32>() } as usize;
              (t - 1).max(ilo)
            }
          } else {
            ihi
          };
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

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn radial_row_spans_hoisted<const OPAQUE_LUT: bool>(
  row_px: &mut [u32],
  row_spans: &[crate::cells::RowSpan],
  y: usize,
  lut: &[u32; 1024],
  ctx: &RadialHoisted,
) {
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::radial_row_spans_neon::<OPAQUE_LUT>(row_px, row_spans, y, lut, ctx)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      unsafe {
        avx512::radial_row_spans_avx512::<OPAQUE_LUT>(row_px, row_spans, y, lut, ctx)
      }
      return;
    }
    // SAFETY: `ctx: &RadialHoisted` exists, so `RadialHoisted::from_parts` passed its x86_64
    // `use_avx2()` gate (the private `HoistedProof` field makes that the only way to
    // build one): AVX2 is available. The callee takes only safe references.
    #[allow(unsafe_code)]
    unsafe {
      avx2::radial_row_spans_avx2::<OPAQUE_LUT>(row_px, row_spans, y, lut, ctx)
    }
  }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_spans_radial<const OPAQUE_LUT: bool, const TRACK_ROWS: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  spans: &[u64],
  lut: &[u32; 1024],
  ctx: &RadialHoisted,
  mut on_row: impl FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::fill_spans_radial_neon(pixels, w, h, spans, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      return unsafe { avx512::fill_spans_radial_avx512(pixels, w, h, spans, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row) };
    }
    // SAFETY: `ctx: &RadialHoisted` exists, so `RadialHoisted::from_parts` passed its x86_64
    // `use_avx2()` gate (the private `HoistedProof` field makes that the only way to
    // build one): AVX2 is available. The callee takes only safe references.
    #[allow(unsafe_code)]
    unsafe {
      avx2::fill_spans_radial_avx2(pixels, w, h, spans, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
    }
  }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn src_px_premult(cov: u8, src: u32) -> u32 {
  if (src >> 24) == 0 {
    return 0;
  }
  let covu = u32::from(cov);
  div255_round_pair(src & 0x00ff_00ff, covu) | div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu)
}

/// Returns a mathematically-bounded horizontal sampling stride (`16`, `8`, `4`, `2`, or `1`)
/// for a 1024-entry linear gradient LUT whose horizontal LUT coordinate changes by
/// `a_per_px` (`|dt_x * 1023|`) per pixel. Uses a strict `<= 2` LSB channel-delta bound so
/// every pixel in every `K`-pixel block stays within `<= 2` LSB of exact in all RGBA channels.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn linear_lut_smooth_step(lut: &[u32], a_per_px: f32) -> u8 {
  if lut.len() != 1024 || !a_per_px.is_finite() || a_per_px < 0.0 || a_per_px > 32.0 {
    return 1;
  }
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON is mandatory on aarch64 and `lut.len() == 1024`.
    #[allow(unsafe_code)]
    return unsafe { neon::linear_lut_smooth_step_neon(lut, a_per_px) };
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx2() {
      // SAFETY: `use_avx2()` verified AVX2 support and `lut.len() == 1024`.
      #[allow(unsafe_code)]
      return unsafe { avx2::linear_lut_smooth_step_avx2(lut, a_per_px) };
    }
    1
  }
}

/// Per-scanline classification for a hoisted linear gradient.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub(crate) enum LinearRowPlan {
  /// Entire scanline evaluates to transparent `0` and can be skipped.
  Skip,
  /// Entire scanline evaluates to a single constant premultiplied pixel.
  Uniform(u32),
  /// Pixels `< vary_lo` equal `ctx.pre_px`, pixels `>= vary_hi` equal `ctx.post_px`,
  /// and pixels in `vary_lo..vary_hi` vary along the LUT.
  Vary { vary_lo: usize, vary_hi: usize },
}

/// Precomputed per-shape linear gradient constants in pre-scaled `[0, 1023]`
/// LUT-index space, hoisting affine math, flat-band clipping, `vpermd`/`vpermi2d`
/// eligibility, and `smooth_step` detection once per shape.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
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
  #[cfg(target_arch = "x86_64")]
  pub(crate) can_vpermd_16: bool,
  #[cfg(target_arch = "x86_64")]
  pub(crate) can_vpermi2d_16: bool,
  #[cfg(target_arch = "x86_64")]
  pub(crate) can_vpermd_8: bool,
  #[cfg(target_arch = "aarch64")]
  pub(crate) can_vqtbl4_8: bool,
  #[cfg(target_arch = "aarch64")]
  pub(crate) can_vqtbl4_4: bool,
  pub(crate) smooth_step: u8,
  /// See [`HoistedProof`].
  _proof: HoistedProof,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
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
  ) -> Option<Self> {
    // Soundness gate (see `HoistedProof`): on x86_64 a context may only exist when the
    // AVX2 kernels it unlocks can run. Cached, once per shape — outside every hot loop.
    #[cfg(target_arch = "x86_64")]
    if !use_avx2() {
      return None;
    }
    if lut.len() != 1024 || w == 0 || h == 0 || w > (1 << 22) || h > (1 << 22) || !inv_len_sq.is_finite() {
      return None;
    }
    // Proof token for the unconditional AVX2 calls in the hoisted dispatchers.
    #[cfg(target_arch = "x86_64")]
    if !use_avx2() {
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
    let safe_vperm = max_abs_t < 1e4;
    let smooth_step = if is_constant || abs_sdx == 0.0 || w < 64 {
      1
    } else if let Some(deltas) = max_delta_1_2_4_8 {
      lut_smooth_step_from_meta(lut, deltas, abs_sdx, 2)
    } else {
      linear_lut_smooth_step(lut, abs_sdx)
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
      #[cfg(target_arch = "x86_64")]
      can_vpermd_16: safe_vperm && 15.0 * abs_sdx <= 13.5,
      #[cfg(target_arch = "x86_64")]
      can_vpermi2d_16: safe_vperm && 15.0 * abs_sdx <= 29.5,
      #[cfg(target_arch = "x86_64")]
      can_vpermd_8: safe_vperm && 7.0 * abs_sdx <= 5.5,
      #[cfg(target_arch = "aarch64")]
      can_vqtbl4_8: safe_vperm && 7.0 * abs_sdx <= 13.5,
      #[cfg(target_arch = "aarch64")]
      can_vqtbl4_4: safe_vperm && 3.0 * abs_sdx <= 13.5,
      smooth_step,
      _proof: HoistedProof(()),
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
    let (first_vary, last_vary) = radial_lut_flat_bounds(lut);
    Self::from_parts(lut, w, h, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, sx, sy, dx, dy, inv_len_sq, first_vary, last_vary, None)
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
    )
  }

  /// Classifies scanline `y` (`row_s0 = s_base0 + (y + 0.5) * s_dy`) in O(1).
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
      {
        // SAFETY: the enclosing `if` has `lo < x_lo < hi` where both bounds are
        // `(n as i32) as f32` (or that minus 1), i.e. in `[-2^31, 2^31]`; comparisons are false
        // for NaN, so `x_lo` is finite and `trunc(x_lo) ∈ (-2^31, 2^31)` fits `i32`.
        // (`1.0 < x_lo < w_f <= 2^22`, so `x_lo` is finite (non-NaN) and positive,)
        #[allow(unsafe_code)]
        let t = unsafe { x_lo.to_int_unchecked::<i32>() } as usize;
        t - 1
      }
    } else if x_lo >= w_f {
      w
    } else {
      0
    };
    let vary_hi = if x_hi > 0.0 && x_hi < w_f - 1.0 {
      {
        // SAFETY: the enclosing `if` has `lo < x_hi < hi` where both bounds are
        // `(n as i32) as f32` (or that minus 1), i.e. in `[-2^31, 2^31]`; comparisons are false
        // for NaN, so `x_hi` is finite and `trunc(x_hi) ∈ (-2^31, 2^31)` fits `i32`.
        // (`0.0 < x_hi < w_f - 1.0 < 2^22`, so `x_hi` is finite (non-NaN) and positive;)
        #[allow(unsafe_code)]
        let t = unsafe { x_hi.to_int_unchecked::<i32>() } as usize;
        (t + 2).min(w)
      }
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

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_row_spans_hoisted<const OPAQUE_LUT: bool>(
  row_px: &mut [u32],
  row_spans: &[crate::cells::RowSpan],
  y: usize,
  lut: &[u32; 1024],
  ctx: &LinearHoisted,
) {
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::linear_row_spans_neon::<OPAQUE_LUT>(row_px, row_spans, y, lut, ctx)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      unsafe {
        avx512::linear_row_spans_avx512::<OPAQUE_LUT>(row_px, row_spans, y, lut, ctx)
      }
      return;
    }
    // SAFETY: `ctx: &LinearHoisted` exists, so `LinearHoisted::from_parts` passed its x86_64
    // `use_avx2()` gate (the private `HoistedProof` field makes that the only way to
    // build one): AVX2 is available. The callee takes only safe references.
    #[allow(unsafe_code)]
    unsafe {
      avx2::linear_row_spans_avx2::<OPAQUE_LUT>(row_px, row_spans, y, lut, ctx)
    }
  }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_spans_linear<const OPAQUE_LUT: bool, const TRACK_ROWS: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  spans: &[u64],
  lut: &[u32; 1024],
  ctx: &LinearHoisted,
  mut on_row: impl FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::fill_spans_linear_neon(pixels, w, h, spans, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      return unsafe { avx512::fill_spans_linear_avx512(pixels, w, h, spans, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row) };
    }
    // SAFETY: `ctx: &LinearHoisted` exists, so `LinearHoisted::from_parts` passed its x86_64
    // `use_avx2()` gate (the private `HoistedProof` field makes that the only way to
    // build one): AVX2 is available. The callee takes only safe references.
    #[allow(unsafe_code)]
    unsafe {
      avx2::fill_spans_linear_avx2(pixels, w, h, spans, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
    }
  }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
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
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::fill_cov_rows_linear_neon(pixels, w, h, rows, data, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      return unsafe { avx512::fill_cov_rows_linear_avx512(pixels, w, h, rows, data, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row) };
    }
    // SAFETY: `ctx: &LinearHoisted` exists, so `LinearHoisted::from_parts` passed its x86_64
    // `use_avx2()` gate (the private `HoistedProof` field makes that the only way to
    // build one): AVX2 is available. The callee takes only safe references.
    #[allow(unsafe_code)]
    unsafe {
      avx2::fill_cov_rows_linear_avx2(pixels, w, h, rows, data, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
    }
  }
}

/// x86_64 dispatcher for one full-coverage radial span (AVX-512 if available, else AVX2).
/// AVX2 is proven by the existence of `ctx` (see [`HoistedProof`]).
///
/// # Safety
/// `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the `as_ptr()` of a
/// live `&[u32; 1024]`), and those entries must not overlap `dst_span` for the
/// duration of the call. Every other argument may hold any value.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments, unsafe_code)]
#[inline(always)]
pub(crate) unsafe fn radial_span_full_with_splits_avx2<const OPAQUE_LUT: bool>(
  dst_span: &mut [u32],
  lut_ptr: *const u32,
  ctx: &RadialHoisted,
  row_sx0: f32,
  row_sy0: f32,
  x0: usize,
  row_lo: usize,
  row_hi: usize,
  flat_lo: usize,
  flat_hi: usize,
) {
  if use_avx512() {
    // SAFETY: `use_avx512()` verified the full AVX-512 feature set; the LUT contract is
    // forwarded from this fn's `# Safety`.
    unsafe {
      avx512::radial_span_full_with_splits_avx512::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_sx0, row_sy0, x0, row_lo, row_hi, flat_lo, flat_hi);
    }
    return;
  }
  // SAFETY: `ctx: &RadialHoisted` exists, so `RadialHoisted::from_parts` passed its x86_64
  // `use_avx2()` gate (`HoistedProof`): AVX2 is available. The LUT contract is forwarded
  // from this fn's `# Safety`.
  unsafe {
    avx2::radial_span_full_with_splits_avx2::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_sx0, row_sy0, x0, row_lo, row_hi, flat_lo, flat_hi);
  }
}

/// Precomputed per-shape focal (two-point radial) gradient constants for `a > 0 && r > 0`
/// (focal point strictly inside outer circle — 99.9%+ of Lottie focal gradients).
///
/// Algebraically scales `g` and `b = g·d` directly into LUT-index space `[0, 1023]`:
///   `s(X) = sqrt(b(X)^2 + gx(X)^2 + gy(X)^2) - b(X) >= 0`
/// eliminating `inv2a`, `scale`, `max_ps_rust`, and all 3 validity masks, while
/// using exact analytic nested-circle chord clipping for outer (`t >= T_out`) and
/// inner (`t <= T_in`) flat bands and strict `<= 2` LSB horizontal `smooth_step`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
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
  #[allow(dead_code)]
  pub(crate) db_zero: bool,
  pub(crate) outer_zero: bool,
  pub(crate) has_inner: bool,
  pub(crate) is_constant: bool,
  #[cfg(target_arch = "x86_64")]
  pub(crate) can_vpermd_16: bool,
  #[cfg(target_arch = "x86_64")]
  pub(crate) can_vpermi2d_16: bool,
  pub(crate) smooth_step: u8,
  /// See [`HoistedProof`].
  _proof: HoistedProof,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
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
  ) -> Option<Self> {
    // Soundness gate (see `HoistedProof`): on x86_64 a context may only exist when the
    // AVX2 kernels it unlocks can run. Cached, once per shape — outside every hot loop.
    #[cfg(target_arch = "x86_64")]
    if !use_avx2() {
      return None;
    }
    if lut.len() != 1024 || w == 0 || h == 0 || w > (1 << 22) || h > (1 << 22) {
      return None;
    }
    // Proof token for the unconditional AVX2 calls in the hoisted dispatchers.
    #[cfg(target_arch = "x86_64")]
    if !use_avx2() {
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
    let d_hat_x = (dx as f64) * inv_r64;
    let d_hat_y = (dy as f64) * inv_r64;
    let d_len = (dx as f64).hypot(dy as f64);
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

    // Because `|d_hat| < 1`, focal level-set circles `{P : |g/r - T*d_hat| <= T}` are
    // strictly nested with `T`. Adding `+1e-3` strictly encloses `t <= t_out`, and
    // subtracting `-1e-3` stays strictly inside `t <= t_in`.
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

    // Exact global Lipschitz bound in LUT indices per horizontal pixel:
    //   max |dt/dX| <= sqrt(inv_a^2 + inv_b^2) / (r - |d|) = sqrt(...) * (r + |d|) / a.
    let s_len = ia.hypot(ib);
    let lip_per_px = (1023.0 * s_len * (r64 + d_len) / a64) as f32;
    let is_constant = first_vary == 1024;
    let mut smooth_step = if is_constant || w < 64 || !lip_per_px.is_finite() {
      1
    } else if let Some(deltas) = max_delta_1_2_4_8 {
      lut_smooth_step_from_meta(lut, deltas, lip_per_px, 2)
    } else {
      linear_lut_smooth_step(lut, lip_per_px)
    };
    if smooth_step == 16 && w >= 256 {
      let step32 = (15.5 * lip_per_px).ceil() as usize;
      if step32 < 96 {
        let ok32 = if let Some(deltas) = max_delta_1_2_4_8 {
          match step32 {
            0 => true,
            1 => deltas[0] <= 2,
            2 => deltas[1] <= 2,
            3 => deltas[1].saturating_add(deltas[0]) <= 2,
            4 => deltas[2] <= 2,
            5 => deltas[2].saturating_add(deltas[0]) <= 2,
            6 => deltas[2].saturating_add(deltas[1]) <= 2,
            7 => deltas[2].saturating_add(deltas[1]).saturating_add(deltas[0]) <= 2,
            8 => deltas[3] <= 2,
            9..=16 => deltas[3].saturating_add(deltas[3]) <= 2,
            _ => radial_lut_smooth_step_range(lut, 0, lip_per_px) == 32,
          }
        } else {
          radial_lut_smooth_step_range(lut, 0, lip_per_px) == 32
        };
        if ok32 {
          smooth_step = 32;
        }
      }
    }
    #[cfg(target_arch = "x86_64")]
    let safe_vperm = max_b < 1e7 && max_gx < 1e7 && max_gy < 1e7 && lip_per_px.is_finite();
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
      #[cfg(target_arch = "x86_64")]
      can_vpermd_16: safe_vperm && 15.0 * lip_per_px <= 13.5,
      #[cfg(target_arch = "x86_64")]
      can_vpermi2d_16: safe_vperm && 15.0 * lip_per_px <= 29.5,
      smooth_step,
      _proof: HoistedProof(()),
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
    let (first_vary, last_vary) = radial_lut_flat_bounds(lut);
    Self::from_parts(lut, w, h, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, fx, fy, dx, dy, a, r, first_vary, last_vary, None)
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
    )
  }

  /// Computes `(row_lo, row_hi, flat_lo, flat_hi)` for scanline `yf = y + 0.5`.
  /// Returns `None` if the entire row is guaranteed outer-zero (`lut[1023] == 0`).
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
        let lo = if r_lo > 1.0 && r_lo < w_f {
          {
            // SAFETY: the enclosing `if` has `lo < r_lo < hi` where both bounds are
            // `(n as i32) as f32` (or that minus 1), i.e. in `[-2^31, 2^31]`; comparisons are false
            // for NaN, so `r_lo` is finite and `trunc(r_lo) ∈ (-2^31, 2^31)` fits `i32`.
            // (`1.0 < r_lo < w_f <= 2^22`, so `r_lo` is finite positive and truncating equals `floor(r_lo)`.)
            #[allow(unsafe_code)]
            let t = unsafe { r_lo.to_int_unchecked::<i32>() } as usize;
            t - 1
          }
        } else if r_lo >= w_f {
          w
        } else {
          0
        };
        let hi = if r_hi > 0.0 && r_hi < w_f - 1.0 {
          {
            // SAFETY: the enclosing `if` has `lo < r_hi < hi` where both bounds are
            // `(n as i32) as f32` (or that minus 1), i.e. in `[-2^31, 2^31]`; comparisons are false
            // for NaN, so `r_hi` is finite and `trunc(r_hi) ∈ (-2^31, 2^31)` fits `i32`.
            // (`0.0 < r_hi < w_f - 1.0 < 2^22`, so `floor(r_hi) + 2 >= ceil(r_hi) + 1`.)
            #[allow(unsafe_code)]
            let t = unsafe { r_hi.to_int_unchecked::<i32>() } as usize;
            (t + 2).min(w)
          }
        } else if r_hi <= 0.0 {
          0
        } else {
          w
        };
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
            let ilo_f = (ilo as i32) as f32;
            let ihi_f = (ihi as i32) as f32;
            let fl = if f_lo >= ihi_f - 1.0 {
              ihi
            } else if f_lo > ilo_f {
              {
                // SAFETY: the enclosing `if` has `lo < f_lo < hi` where both bounds are
                // `(n as i32) as f32` (or that minus 1), i.e. in `[-2^31, 2^31]`; comparisons are false
                // for NaN, so `f_lo` is finite and `trunc(f_lo) ∈ (-2^31, 2^31)` fits `i32`.
                // (`0 <= ilo_f < f_lo < ihi_f - 1.0 < 2^22`; `floor(f_lo) + 2 >= ceil(f_lo) + 1` stays strictly inside.)
                #[allow(unsafe_code)]
                let t = unsafe { f_lo.to_int_unchecked::<i32>() } as usize;
                (t + 2).min(ihi)
              }
            } else {
              ilo
            };
            let fh = if f_hi <= ilo_f + 1.0 {
              ilo
            } else if f_hi < ihi_f {
              {
                // SAFETY: the enclosing `if` has `lo < f_hi < hi` where both bounds are
                // `(n as i32) as f32` (or that minus 1), i.e. in `[-2^31, 2^31]`; comparisons are false
                // for NaN, so `f_hi` is finite and `trunc(f_hi) ∈ (-2^31, 2^31)` fits `i32`.
                // (`1.0 < f_hi < ihi_f <= 2^22`; `floor(f_hi) - 1` stays strictly inside.)
                #[allow(unsafe_code)]
                let t = unsafe { f_hi.to_int_unchecked::<i32>() } as usize;
                (t - 1).max(ilo)
              }
            } else {
              ihi
            };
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

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn focal_row_spans_hoisted<const OPAQUE_LUT: bool>(
  row_px: &mut [u32],
  row_spans: &[crate::cells::RowSpan],
  y: usize,
  lut: &[u32; 1024],
  ctx: &FocalHoisted,
) {
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::focal_row_spans_neon::<OPAQUE_LUT>(row_px, row_spans, y, lut, ctx)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      unsafe {
        avx512::focal_row_spans_avx512::<OPAQUE_LUT>(row_px, row_spans, y, lut, ctx)
      }
      return;
    }
    // SAFETY: `ctx: &FocalHoisted` exists, so `FocalHoisted::from_parts` passed its x86_64
    // `use_avx2()` gate (the private `HoistedProof` field makes that the only way to
    // build one): AVX2 is available. The callee takes only safe references.
    #[allow(unsafe_code)]
    unsafe {
      avx2::focal_row_spans_avx2::<OPAQUE_LUT>(row_px, row_spans, y, lut, ctx)
    }
  }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_spans_focal<const OPAQUE_LUT: bool, const TRACK_ROWS: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  spans: &[u64],
  lut: &[u32; 1024],
  ctx: &FocalHoisted,
  mut on_row: impl FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::fill_spans_focal_neon(pixels, w, h, spans, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      return unsafe { avx512::fill_spans_focal_avx512(pixels, w, h, spans, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row) };
    }
    // SAFETY: `ctx: &FocalHoisted` exists, so `FocalHoisted::from_parts` passed its x86_64
    // `use_avx2()` gate (the private `HoistedProof` field makes that the only way to
    // build one): AVX2 is available. The callee takes only safe references.
    #[allow(unsafe_code)]
    unsafe {
      avx2::fill_spans_focal_avx2(pixels, w, h, spans, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
    }
  }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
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
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::fill_cov_rows_focal_neon(pixels, w, h, rows, data, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      return unsafe { avx512::fill_cov_rows_focal_avx512(pixels, w, h, rows, data, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row) };
    }
    // SAFETY: `ctx: &FocalHoisted` exists, so `FocalHoisted::from_parts` passed its x86_64
    // `use_avx2()` gate (the private `HoistedProof` field makes that the only way to
    // build one): AVX2 is available. The callee takes only safe references.
    #[allow(unsafe_code)]
    unsafe {
      avx2::fill_cov_rows_focal_avx2(pixels, w, h, rows, data, lut, ctx, OPAQUE_LUT, TRACK_ROWS, &mut on_row)
    }
  }
}

/// Evaluates one dense coverage row `[x0, x0 + dst_row.len())` of a hoisted focal gradient.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn focal_cov_row_hoisted<const OPAQUE_LUT: bool>(
  dst_row: &mut [u32],
  cov_row: &[u8],
  w: usize,
  y: usize,
  x0: usize,
  lut: &[u32; 1024],
  ctx: &FocalHoisted,
) {
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::focal_cov_row_neon::<OPAQUE_LUT>(dst_row, cov_row, w, y, x0, lut, ctx)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      unsafe {
        avx512::focal_cov_row_avx512::<OPAQUE_LUT>(dst_row, cov_row, w, y, x0, lut, ctx)
      }
      return;
    }
    // SAFETY: `ctx: &FocalHoisted` exists, so `FocalHoisted::from_parts` passed its x86_64
    // `use_avx2()` gate (the private `HoistedProof` field makes that the only way to
    // build one): AVX2 is available. The callee takes only safe references.
    #[allow(unsafe_code)]
    unsafe {
      avx2::focal_cov_row_avx2::<OPAQUE_LUT>(dst_row, cov_row, w, y, x0, lut, ctx)
    }
  }
}

pub(crate) fn radial_lut_fill(out: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32) {
  let Some(&outer) = lut.last() else {
    out.fill(0);
    return;
  };
  let scale = (lut.len().saturating_sub(1)) as f32;
  if out.len() >= 12 && lut.len() == 1024 {
    if let Some(((in_lo, in_hi), _)) = radial_flat_splits(out.len(), dd0x, dd0y, da, db, inv_r, x_start, scale, 1, 1022) {
      if in_lo >= in_hi {
        fill_u32_fast(out, outer);
        return;
      }
      let (left, rest) = out.split_at_mut(in_lo);
      let (mid, right) = rest.split_at_mut(in_hi - in_lo);
      if !left.is_empty() {
        fill_u32_fast(left, outer);
      }
      if !right.is_empty() {
        fill_u32_fast(right, outer);
      }
      radial_lut_fill_core(mid, lut, dd0x, dd0y, da, db, inv_r, x_start + in_lo as f32, scale);
      return;
    }
  }
  radial_lut_fill_core(out, lut, dd0x, dd0y, da, db, inv_r, x_start, scale);
}

#[allow(clippy::too_many_arguments)]
fn radial_lut_fill_scalar(out: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32, scale: f32) {
  for (k, s) in out.iter_mut().enumerate() {
    let xf = x_start + (k as i32) as f32;
    let ddx = dd0x + xf * da;
    let ddy = dd0y + xf * db;
    let t = (ddx * ddx + ddy * ddy).sqrt() * inv_r;
    *s = if t.is_finite() {
      let idx = lut_index_clamped(t, scale);
      lut.get(idx).copied().unwrap_or(0)
    } else {
      0
    };
  }
}

/// Fills `out` with LUT colors for a FULL-COVERAGE focal (highlight)
/// radial run — rlottie's fetch_radial_gradient quadratic: solve
/// `a·s² + b·s − |g|² = 0` with `b = 2(g·d)`, take the larger root; no
/// real root, `r·s < 0`, or non-finite → transparent. Positions are
/// SEGMENTATION-INVARIANT: `g0x`/`g0y` are the row-origin (column 0)
/// deltas and each pixel uses `g0 + X·step` at its absolute device column
/// `X = x_start + lane` (see radial_lut_fill's note).
#[allow(clippy::too_many_arguments)]
fn focal_lut_fill_core(out: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32, scale: f32) {
  #[cfg(target_arch = "aarch64")]
  {
    if out.len() >= 4 {
      let full = out.len() & !3;
      let (head, tail) = out.split_at_mut(full);
      // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        neon::focal_lut_fill_neon(head, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale)
      };
      focal_lut_fill_scalar(tail, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + full as f32, scale);
      return;
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    if out.len() >= SIMD_MIN_SPAN {
      let full = out.len() - out.len() % 4;
      let (head, tail) = out.split_at_mut(full);
      wasm128::focal_lut_fill_wasm(head, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale);
      focal_lut_fill_scalar(tail, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + full as f32, scale);
      return;
    }
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    if out.len() >= 4 {
      let use_avx2 = use_avx2();
      let use_avx512 = use_avx512();
      if use_avx512 && out.len() >= 16 {
        let full = out.len() & !15;
        let (head, tail) = out.split_at_mut(full);
        // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
        #[allow(unsafe_code)]
        unsafe {
          avx512::focal_lut_fill_avx512(head, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale)
        };
        if tail.len() >= 8 {
          let (h8, t_rem) = tail.split_at_mut(8);
          // SAFETY: inside the `use_avx512()` branch; `use_avx512()` checks `use_avx2()` first,
          // so AVX2 (and its implied features) is available.
          #[allow(unsafe_code)]
          unsafe {
            avx2::focal_lut_fill_avx2(h8, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + full as f32, scale)
          };
          focal_lut_fill_scalar(t_rem, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + (full + 8) as f32, scale);
        } else {
          focal_lut_fill_scalar(tail, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + full as f32, scale);
        }
        return;
      } else if use_avx2 && out.len() >= 8 {
        let full = out.len() & !7;
        let (head, tail) = out.split_at_mut(full);
        // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
        #[allow(unsafe_code)]
        unsafe {
          avx2::focal_lut_fill_avx2(head, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale)
        };
        focal_lut_fill_scalar(tail, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + full as f32, scale);
        return;
      } else {
        let full = out.len() & !3;
        let (head, tail) = out.split_at_mut(full);
        // SAFETY: SSE2 is part of the x86_64 baseline.
        #[allow(unsafe_code)]
        unsafe {
          sse2::focal_lut_fill_sse2(head, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale)
        };
        focal_lut_fill_scalar(tail, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + full as f32, scale);
        return;
      }
    }
  }
  focal_lut_fill_scalar(out, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn focal_lut_fill(out: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32) {
  let Some(&outer) = lut.last() else {
    out.fill(0);
    return;
  };
  let scale = (lut.len().saturating_sub(1)) as f32;
  // Exact analytic outer-circle chord clipping: for geometrically valid focal
  // gradients (`a == r^2 - |d|^2 > 0`, `r > 0`), `t >= 1.0` iff `|(g0 - d) + X*s| >= r`.
  if out.len() >= 12 && lut.len() == 1024 && a > 1e-9 && r > 1e-9 && r.is_finite() {
    let r_sq = r * r;
    let geom_a = r_sq - (dx * dx + dy * dy);
    if (a - geom_a).abs() <= 1e-4 * r_sq.max(a.abs()) {
      if let Some(((in_lo, in_hi), _)) = radial_flat_splits(out.len(), g0x - dx, g0y - dy, sa, sb, 1.0 / r, x_start, scale, 1, 1022) {
        if in_lo >= in_hi {
          fill_u32_fast(out, outer);
          return;
        }
        let (left, rest) = out.split_at_mut(in_lo);
        let (mid, right) = rest.split_at_mut(in_hi - in_lo);
        if !left.is_empty() {
          fill_u32_fast(left, outer);
        }
        if !right.is_empty() {
          fill_u32_fast(right, outer);
        }
        focal_lut_fill_core(mid, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + in_lo as f32, scale);
        return;
      }
    }
  }
  focal_lut_fill_core(out, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale);
}

/// Absolute-column quadratic coefficients for a focal gradient row.
///
/// With `g(X) = g0 + X*s`, the quadratic solver uses
/// `B(X) = 2*g(X).d` and `D(X) = B(X)^2 + 4*a*|g(X)|^2`. Both are
/// polynomials in the absolute device column `X`:
///
/// `B(X) = b0 + X*db`, `D(X) = d0 + X*(d1 + X*d2)`.
///
/// Keeping the evaluation anchored to absolute X makes results independent
/// of how a coverage row is split into spans. Deliberately use separate
/// multiply/add expressions throughout; changing these to `mul_add` changes
/// the rounding protocol shared by the scalar and SIMD implementations.
#[inline]
#[allow(clippy::too_many_arguments)]
fn focal_row_coefficients(g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32) -> (f32, f32, f32, f32, f32) {
  let b0 = 2.0 * (g0x * dx + g0y * dy);
  let db = 2.0 * (sa * dx + sb * dy);
  let four_a = 4.0 * a;
  let d0 = b0 * b0 + four_a * (g0x * g0x + g0y * g0y);
  let d1 = 2.0 * b0 * db + (8.0 * a) * (g0x * sa + g0y * sb);
  let d2 = db * db + four_a * (sa * sa + sb * sb);
  (b0, db, d0, d1, d2)
}

#[allow(clippy::too_many_arguments)]
fn focal_lut_fill_scalar(out: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32, scale: f32) {
  let (b0, db, d0, d1, d2) = focal_row_coefficients(g0x, g0y, sa, sb, dx, dy, a);
  for (k, s) in out.iter_mut().enumerate() {
    let xf = x_start + k as f32;
    let b = b0 + xf * db;
    let det = d0 + xf * (d1 + xf * d2);
    *s = 0;
    if det >= 0.0 {
      let sq = det.sqrt();
      let root = ((-b - sq) * inv2a).max((-b + sq) * inv2a);
      if r * root >= 0.0 && root.is_finite() {
        let idx = (root.clamp(0.0, 1.0) * scale + 0.5) as usize;
        *s = lut.get(idx).copied().unwrap_or(0);
      }
    }
  }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn composite_over_rows_hoisted<const CLEAR: bool>(
  destination: &mut [u32],
  source: &mut [u32],
  width: usize,
  rows: &[crate::renderer::cpu::executor::RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
) {
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::composite_over_rows_neon::<CLEAR>(destination, source, width, rows, comp_y0, comp_y1, opacity)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL support.
      #[allow(unsafe_code)]
      unsafe {
        avx512::composite_over_rows_avx512::<CLEAR>(destination, source, width, rows, comp_y0, comp_y1, opacity)
      }
      return;
    }
    if !use_avx2() {
      composite_over_rows_fallback::<CLEAR>(destination, source, width, rows, comp_y0, comp_y1, opacity);
      return;
    }
    // SAFETY: `use_avx2()` verified AVX2 support just above.
    #[allow(unsafe_code)]
    unsafe {
      avx2::composite_over_rows_avx2::<CLEAR>(destination, source, width, rows, comp_y0, comp_y1, opacity)
    }
  }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn composite_over_rows_ro_hoisted(
  destination: &mut [u32],
  source: &[u32],
  width: usize,
  rows: &[crate::renderer::cpu::executor::RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
) {
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::composite_over_rows_ro_neon(destination, source, width, rows, comp_y0, comp_y1, opacity)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL support.
      #[allow(unsafe_code)]
      unsafe {
        avx512::composite_over_rows_ro_avx512(destination, source, width, rows, comp_y0, comp_y1, opacity)
      }
      return;
    }
    if !use_avx2() {
      composite_over_rows_ro_fallback(destination, source, width, rows, comp_y0, comp_y1, opacity);
      return;
    }
    // SAFETY: `use_avx2()` verified AVX2 support just above.
    #[allow(unsafe_code)]
    unsafe {
      avx2::composite_over_rows_ro_avx2(destination, source, width, rows, comp_y0, comp_y1, opacity)
    }
  }
}

/// Scalar/SSE2 fallback for [`composite_over_rows_ro_hoisted`] on x86_64 CPUs
/// without AVX2 (mirrors `composite_over_rows_impl_avx2::<false>`).
#[cfg(target_arch = "x86_64")]
#[cold]
fn composite_over_rows_ro_fallback(destination: &mut [u32], source: &[u32], width: usize, rows: &[crate::renderer::cpu::executor::RowBounds], comp_y0: usize, comp_y1: usize, opacity: u8) {
  if width == 0 || opacity == 0 {
    return;
  }
  let max_rows = (source.len() / width).min(rows.len());
  for y in comp_y0.min(max_rows)..comp_y1.min(max_rows) {
    let rb = rows[y];
    if rb.is_empty() {
      continue;
    }
    let (x0, x1) = (rb.x0.min(width), rb.x1.saturating_add(1).min(width));
    let (lo, hi) = (y * width + x0, y * width + x1);
    if let (true, Some(d), Some(s)) = (x0 < x1, destination.get_mut(lo..hi), source.get(lo..hi)) {
      composite_over_span(d, s, u32::from(opacity));
    }
  }
}

/// Scalar/SSE2 fallback for [`composite_over_rows_hoisted`] on x86_64 CPUs
/// without AVX2 (mirrors `composite_over_rows_impl_avx2::<CLEAR>`).
#[cfg(target_arch = "x86_64")]
#[cold]
fn composite_over_rows_fallback<const CLEAR: bool>(destination: &mut [u32], source: &mut [u32], width: usize, rows: &[crate::renderer::cpu::executor::RowBounds], comp_y0: usize, comp_y1: usize, opacity: u8) {
  if width == 0 {
    return;
  }
  let max_rows = (source.len() / width).min(rows.len());
  let (ys, ye) = if CLEAR { (0, max_rows) } else { (comp_y0.min(max_rows), comp_y1.min(max_rows)) };
  for y in ys..ye {
    let rb = rows[y];
    if rb.is_empty() {
      continue;
    }
    let (x0, x1) = (rb.x0.min(width), rb.x1.saturating_add(1).min(width));
    if x0 >= x1 {
      continue;
    }
    let (lo, hi) = (y * width + x0, y * width + x1);
    let Some(s) = source.get_mut(lo..hi) else { continue };
    if opacity != 0 && y >= comp_y0 && y < comp_y1 {
      if let Some(d) = destination.get_mut(lo..hi) {
        composite_over_span(d, s, u32::from(opacity));
      }
    }
    if CLEAR {
      s.fill(0);
    }
  }
}

/// Per-pixel bit-exact alpha / inverted-alpha matte multiplication followed by
/// layer-opacity scaling and premultiplied source-over into `d`.
#[inline(always)]
pub(crate) fn matte_alpha_over_px(d: &mut u32, t: u32, s: u32, opacity: u32, source_opacity: u32, inverted: bool) {
  if t == 0 {
    return;
  }
  let src_a = (s >> 24) & 0xff;
  let scaled_a = if source_opacity == 255 { src_a } else { div255_round_u8(src_a, source_opacity) };
  let factor = if inverted { 255 - scaled_a } else { scaled_a };
  if factor == 0 {
    return;
  }
  let mut m = if factor == 255 {
    t
  } else {
    div255_round_pair(t & 0x00ff_00ff, factor) | div255_round_pair_hi((t >> 8) & 0x00ff_00ff, factor)
  };
  if opacity != 255 {
    m = div255_round_pair(m & 0x00ff_00ff, opacity) | div255_round_pair_hi((m >> 8) & 0x00ff_00ff, opacity);
  }
  if m != 0 {
    over_px_k255(d, m);
  }
}

/// Fused Alpha / AlphaInverted track-matte + source-over composite + optional
/// L1-hot clearing of BOTH `target` and `source` dirty rows in a single pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn composite_matte_alpha_over_rows_hoisted<const CLEAR: bool>(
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
) {
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::composite_matte_alpha_over_rows_neon(
        destination,
        target,
        source,
        width,
        target_rows,
        source_rows,
        comp_y0,
        comp_y1,
        opacity,
        source_opacity,
        inverted,
        dst_clear,
        CLEAR,
      );
    }
    return;
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      unsafe {
        avx512::composite_matte_alpha_over_rows_avx512(
          destination,
          target,
          source,
          width,
          target_rows,
          source_rows,
          comp_y0,
          comp_y1,
          opacity,
          source_opacity,
          inverted,
          dst_clear,
          CLEAR,
        );
      }
      return;
    }
    if use_avx2() {
      // SAFETY: `use_avx2()` verified AVX2 support.
      #[allow(unsafe_code)]
      unsafe {
        avx2::composite_matte_alpha_over_rows_avx2(
          destination,
          target,
          source,
          width,
          target_rows,
          source_rows,
          comp_y0,
          comp_y1,
          opacity,
          source_opacity,
          inverted,
          dst_clear,
          CLEAR,
        );
      }
      return;
    }
  }
  #[cfg(not(target_arch = "aarch64"))]
  {
    let _ = dst_clear;
    composite_matte_alpha_over_rows_scalar_rt(
      destination,
      target,
      source,
      width,
      target_rows,
      source_rows,
      comp_y0,
      comp_y1,
      opacity,
      source_opacity,
      inverted,
      CLEAR,
    );
  }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn composite_matte_alpha_over_rows_scalar<const CLEAR: bool>(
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
) {
  composite_matte_alpha_over_rows_scalar_rt(destination, target, source, width, target_rows, source_rows, comp_y0, comp_y1, opacity, source_opacity, inverted, CLEAR);
}

#[cfg(any(not(target_arch = "aarch64"), test))]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn composite_matte_alpha_over_rows_scalar_rt(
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
  let op = u32::from(opacity);
  let src_op = u32::from(source_opacity);

  for y in 0..max_rows {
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
          fill_u32_fast(&mut target[row + tx0..row + tx1], 0);
        }
        if sx0 < sx1 {
          fill_u32_fast(&mut source[row + sx0..row + sx1], 0);
        }
      }
      continue;
    }
    let ix0 = tx0.max(sx0);
    let ix1 = tx1.min(sx1);
    if !inverted {
      if ix0 >= ix1 {
        if clear {
          fill_u32_fast(&mut target[row + tx0..row + tx1], 0);
          if sx0 < sx1 {
            fill_u32_fast(&mut source[row + sx0..row + sx1], 0);
          }
        }
        continue;
      }
      if clear {
        if tx0 < ix0 {
          fill_u32_fast(&mut target[row + tx0..row + ix0], 0);
        }
        if sx0 < ix0 {
          fill_u32_fast(&mut source[row + sx0..row + ix0], 0);
        }
      }
    } else if source_opacity == 0 || ix0 >= ix1 {
      composite_over_span(&mut destination[row + tx0..row + tx1], &target[row + tx0..row + tx1], op);
      if clear {
        fill_u32_fast(&mut target[row + tx0..row + tx1], 0);
        if sx0 < sx1 {
          fill_u32_fast(&mut source[row + sx0..row + sx1], 0);
        }
      }
      continue;
    } else {
      if tx0 < ix0 {
        composite_over_span(&mut destination[row + tx0..row + ix0], &target[row + tx0..row + ix0], op);
        if clear {
          fill_u32_fast(&mut target[row + tx0..row + ix0], 0);
        }
      }
      if clear && sx0 < ix0 {
        fill_u32_fast(&mut source[row + sx0..row + ix0], 0);
      }
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    fn px_cold(d: &mut u32, t: &mut u32, s: &mut u32, op: u32, src_op: u32, inverted: bool, clear: bool) {
      let tv = *t;
      let sv = *s;
      if clear {
        if tv != 0 {
          *t = 0;
        }
        if sv != 0 {
          *s = 0;
        }
      }
      matte_alpha_over_px(d, tv, sv, op, src_op, inverted);
    }

    for x in ix0..ix1 {
      let idx = row + x;
      #[cfg(target_arch = "x86_64")]
      px_cold(&mut destination[idx], &mut target[idx], &mut source[idx], op, src_op, inverted, clear);
      #[cfg(not(target_arch = "x86_64"))]
      {
        let t = target[idx];
        let s = source[idx];
        if clear {
          if t != 0 {
            target[idx] = 0;
          }
          if s != 0 {
            source[idx] = 0;
          }
        }
        matte_alpha_over_px(&mut destination[idx], t, s, op, src_op, inverted);
      }
    }

    if !inverted {
      if clear {
        if ix1 < tx1 {
          fill_u32_fast(&mut target[row + ix1..row + tx1], 0);
        }
        if ix1 < sx1 {
          fill_u32_fast(&mut source[row + ix1..row + sx1], 0);
        }
      }
    } else {
      if ix1 < tx1 {
        composite_over_span(&mut destination[row + ix1..row + tx1], &target[row + ix1..row + tx1], op);
        if clear {
          fill_u32_fast(&mut target[row + ix1..row + tx1], 0);
        }
      }
      if clear && ix1 < sx1 {
        fill_u32_fast(&mut source[row + ix1..row + sx1], 0);
      }
    }
  }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(target_arch = "aarch64", allow(unused_mut))]
pub(crate) fn composite_over_src_rows_hoisted<const TRACK_ROWS: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  rows: &[(u32, u32, u32)],
  src_data: &[u32],
  opacity: u8,
  dst_clear: bool,
  mut on_row: impl FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    #[allow(unsafe_code)]
    unsafe {
      neon::composite_over_src_rows_neon(pixels, w, h, rows, src_data, opacity, dst_clear, TRACK_ROWS, &mut on_row)
    }
  }
  #[cfg(target_arch = "x86_64")]
  {
    if use_avx512() {
      // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL + AVX2 support.
      #[allow(unsafe_code)]
      return unsafe { avx512::composite_over_src_rows_avx512(pixels, w, h, rows, src_data, opacity, dst_clear, TRACK_ROWS, &mut on_row) };
    }
    if use_avx2() {
      // SAFETY: `use_avx2()` verified AVX2 support.
      #[allow(unsafe_code)]
      return unsafe { avx2::composite_over_src_rows_avx2(pixels, w, h, rows, src_data, opacity, dst_clear, TRACK_ROWS, &mut on_row) };
    }
    if opacity == 0 || w == 0 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let k = u32::from(opacity);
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
      // Saturating (L7): a wrapped `y * w` must miss the checked `get_mut`, not alias a row.
      let lo = y.saturating_mul(w).saturating_add(x0);
      let hi = lo.saturating_add(len);
      let (Some(dst_row), Some(src_row)) = (pixels.get_mut(lo..hi), src_data.get(off..off.saturating_add(len))) else {
        break;
      };
      if len > 0 {
        min_x = min_x.min(x0);
        max_x = max_x.max(x0 + len);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        if TRACK_ROWS {
          on_row(y, x0, x0 + len);
        }
        if opacity == 255 && dst_clear {
          dst_row.copy_from_slice(src_row);
        } else {
          composite_over_span(dst_row, src_row, k);
        }
      }
      off += len;
    }
    (min_x, max_x, min_y, max_y)
  }
}

/// Composites a premultiplied `src` plane over `dst`, with `src` alpha and
/// color additionally scaled by `k` (0..=255). Used for offscreen layer
/// composition (`composite_over`).
pub(crate) fn composite_over_span(dst: &mut [u32], src: &[u32], k: u32) {
  #[cfg(target_arch = "arm")]
  {
    let done = arm32::composite_over(dst, src, k);
    if done > 0 {
      composite_over_scalar(&mut dst[done..], &src[done..], k);
      return;
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    let n = dst.len().min(src.len());
    if n >= 8 {
      let full = n - n % 8;
      let (dst_v, dst_tail) = dst.split_at_mut(full);
      let (src_v, src_tail) = src.split_at(full);
      // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        neon::composite_over_neon(dst_v, src_v, k)
      };
      if k == 255 && dst_tail.len() >= 4 && src_tail.len() >= 4 {
        let (d4, d_rem) = dst_tail.split_at_mut(4);
        let (s4, s_rem) = src_tail.split_at(4);
        // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64 (the only target
        // this cfg compiles for); the callee takes only safe slices and bounds itself.
        #[allow(unsafe_code)]
        unsafe {
          neon::composite_over_k255_neon_4(d4, s4);
        }
        composite_over_scalar(d_rem, s_rem, k);
      } else {
        composite_over_scalar(dst_tail, src_tail, k);
      }
      return;
    }
    if k == 255 && n >= 4 {
      let (d4, d_rem) = dst.split_at_mut(4);
      let (s4, s_rem) = src.split_at(4);
      // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        neon::composite_over_k255_neon_4(d4, s4);
      }
      composite_over_scalar(d_rem, s_rem, k);
      return;
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    if dst.len() >= SIMD_MIN_SPAN {
      let n = dst.len().min(src.len());
      let full = n - n % 4;
      let (dst_v, dst_tail) = dst.split_at_mut(full);
      let (src_v, src_tail) = src.split_at(full);
      wasm128::composite_over_wasm(dst_v, src_v, k);
      composite_over_scalar(dst_tail, src_tail, k);
      return;
    }
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    let n = dst.len().min(src.len());
    if n >= SIMD_MIN_SPAN {
      let use_avx2 = use_avx2();
      let use_avx512 = use_avx512();
      let full = n
        - n
          % if use_avx512 {
            16
          } else if use_avx2 {
            8
          } else {
            4
          };
      let (dst_v, dst_tail) = dst.split_at_mut(full);
      let (src_v, src_tail) = src.split_at(full);
      if use_avx512 {
        // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
        #[allow(unsafe_code)]
        unsafe {
          avx512::composite_over_avx512(dst_v, src_v, k)
        };
      } else if use_avx2 {
        // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
        #[allow(unsafe_code)]
        unsafe {
          avx2::composite_over_avx2(dst_v, src_v, k)
        };
      } else {
        // SAFETY: SSE2 is part of the x86_64 baseline.
        #[allow(unsafe_code)]
        unsafe {
          sse2::composite_over_sse2(dst_v, src_v, k)
        };
      }
      composite_over_scalar(dst_tail, src_tail, k);
      return;
    }
    if n >= 4 {
      let full = n - n % 4;
      let (dst_v, dst_tail) = dst.split_at_mut(full);
      let (src_v, src_tail) = src.split_at(full);
      // SAFETY: SSE2 is part of the x86_64 baseline.
      #[allow(unsafe_code)]
      unsafe {
        sse2::composite_over_sse2(dst_v, src_v, k);
      }
      composite_over_scalar(dst_tail, src_tail, k);
      return;
    }
  }
  composite_over_scalar(dst, src, k);
}

fn composite_over_scalar(dst: &mut [u32], src: &[u32], k: u32) {
  if k == 255 {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
      over_px_k255(d, s);
    }
    return;
  }
  for (d, &s) in dst.iter_mut().zip(src.iter()) {
    if s == 0 {
      continue;
    }
    let s_rb = div255_round_pair(s & 0x00ff_00ff, k);
    let s_ga_hi = div255_round_pair_hi((s >> 8) & 0x00ff_00ff, k);
    let scaled = s_rb | s_ga_hi;
    let sa = scaled >> 24;
    if sa == 0 && (scaled & 0x00ff_ffff) == 0 {
      continue;
    }
    over_px_k255(d, scaled);
  }
}

/// Source-over of ONE premultiplied `src` word over `dst`, k=255 — the
/// per-pixel body of [`composite_over_scalar`] with `k = 255` (which is
/// exactly identity on the source channels, since `(x*255+127)/255 == x`).
/// The fused `*_lut_over` scalar paths use this so their output is
/// bit-for-bit the two-pass `*_lut_fill` + `composite_over_span(255)`.
#[inline(always)]
pub(crate) fn over_px_k255(d: &mut u32, s: u32) {
  if s == 0 {
    return;
  }
  let sa = s >> 24;
  if sa == 255 {
    *d = s;
    return;
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    use core::arch::x86_64::{_mm_add_epi16, _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_mullo_epi16, _mm_packus_epi16, _mm_set1_epi16, _mm_setzero_si128, _mm_srli_epi16, _mm_unpacklo_epi8};
    // SAFETY: SSE2 is guaranteed by `target_feature = "sse2"`; hardware
    // `packuswb` saturates every channel to 255 identically even if `s` has
    // unpremultiplied channels > `sa`.
    #[allow(unsafe_code)]
    unsafe {
      let zero = _mm_setzero_si128();
      let dv = _mm_unpacklo_epi8(_mm_cvtsi32_si128(*d as i32), zero);
      let sv = _mm_unpacklo_epi8(_mm_cvtsi32_si128(s as i32), zero);
      let inv = _mm_set1_epi16((256 - sa) as i16);
      let atten = _mm_srli_epi16::<8>(_mm_mullo_epi16(dv, inv));
      let sum = _mm_add_epi16(sv, atten);
      *d = _mm_cvtsi128_si32(_mm_packus_epi16(sum, sum)) as u32;
    }
    return;
  }
  #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
  {
    let sr = (s >> 16) & 0xff;
    let sg = (s >> 8) & 0xff;
    let sb = s & 0xff;
    let p = *d;
    let inv = 256 - sa;
    let a = sa + (((p >> 24) & 0xff) * inv >> 8);
    let r = sr + (((p >> 16) & 0xff) * inv >> 8);
    let g = sg + (((p >> 8) & 0xff) * inv >> 8);
    let b = sb + ((p & 0xff) * inv >> 8);
    *d = (a.min(255) << 24) | (r.min(255) << 16) | (g.min(255) << 8) | b.min(255);
  }
}

/// Source-over a single premultiplied color over a whole span. Linear
/// gradients use this when both span endpoints quantize to the same LUT
/// entry, including fully clamped regions before/after the gradient ramp.
pub(crate) fn over_uniform_premultiplied(dst: &mut [u32], src: u32) {
  if src == 0 {
    return;
  }
  let sa = (src >> 24) & 0xff;
  if sa == 255 {
    fill_u32_fast(dst, src);
    return;
  }
  let s_r = src & 0xff;
  let s_g = (src >> 8) & 0xff;
  let s_b = (src >> 16) & 0xff;
  #[cfg(target_arch = "aarch64")]
  let min_simd = 2;
  #[cfg(not(target_arch = "aarch64"))]
  let min_simd = SIMD_MIN_SPAN;
  if dst.len() >= min_simd {
    let s_rb = src & 0x00ff_00ff;
    let s_ga_hi = src & 0xff00_ff00;
    fill_span_uniform_dispatch(dst, sa, s_r, s_g, s_b, s_rb, s_ga_hi);
    return;
  }
  for pixel in dst {
    over_px_k255(pixel, src);
  }
}

/// FUSED linear gradient generate+blend: for each pixel computes the LUT
/// color exactly like [`linear_lut_fill`] and immediately source-overs it
/// into `dst` (k=255), in a single pass with no materialized src plane.
/// Bit-for-bit identical to `linear_lut_fill(buf, ..)` followed by
/// `composite_over_span(dst, buf, 255)` — both stages are per-pixel
/// deterministic on the same inputs, so fusing them preserves every byte.
pub(crate) fn linear_lut_over(dst: &mut [u32], lut: &[u32], row_base: f32, dt: f32, x_start: f32) {
  let scale = (lut.len().saturating_sub(1)) as f32;
  if let Some(color) = linear_uniform_lut_color(lut, row_base, dt, x_start, dst.len(), scale) {
    over_uniform_premultiplied(dst, color);
    return;
  }
  #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
  let (dst, x_start) = if let Some((pre_end, post_start, pre_c, post_c)) = linear_clamped_splits(dst.len(), lut, row_base, dt, x_start) {
    let (pre, rest) = dst.split_at_mut(pre_end);
    let (mid, post) = rest.split_at_mut(post_start - pre_end);
    if !pre.is_empty() {
      over_uniform_premultiplied(pre, pre_c);
    }
    if !post.is_empty() {
      over_uniform_premultiplied(post, post_c);
    }
    if mid.is_empty() {
      return;
    }
    (mid, x_start + pre_end as f32)
  } else {
    (dst, x_start)
  };
  #[cfg(target_arch = "arm")]
  {
    let done = arm32::linear_lut::<true>(dst, lut, row_base, dt, x_start, scale);
    if done > 0 {
      linear_lut_over_scalar(&mut dst[done..], lut, row_base, dt, x_start + done as f32, scale);
      return;
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    if dst.len() >= 4 {
      let full = dst.len() & !3;
      let (head, tail) = dst.split_at_mut(full);
      // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        neon::linear_lut_over_neon(head, lut, row_base, dt, x_start, scale)
      };
      linear_lut_over_scalar(tail, lut, row_base, dt, x_start + full as f32, scale);
      return;
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    if dst.len() >= SIMD_MIN_SPAN {
      let full = dst.len() - dst.len() % 4;
      let (head, tail) = dst.split_at_mut(full);
      wasm128::linear_lut_over_wasm(head, lut, row_base, dt, x_start, scale);
      linear_lut_over_scalar(tail, lut, row_base, dt, x_start + full as f32, scale);
      return;
    }
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    if dst.len() >= 4 {
      let use_avx2 = use_avx2();
      let use_avx512 = use_avx512();
      if use_avx512 && dst.len() >= 16 {
        let full = dst.len() & !15;
        let (head, tail) = dst.split_at_mut(full);
        // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
        #[allow(unsafe_code)]
        unsafe {
          avx512::linear_lut_over_avx512(head, lut, row_base, dt, x_start, scale)
        };
        if tail.len() >= 8 {
          let (h8, t_rem) = tail.split_at_mut(8);
          // SAFETY: inside the `use_avx512()` branch; `use_avx512()` checks `use_avx2()` first,
          // so AVX2 (and its implied features) is available.
          #[allow(unsafe_code)]
          unsafe {
            avx2::linear_lut_over_avx2(h8, lut, row_base, dt, x_start + full as f32, scale)
          };
          linear_lut_over_scalar(t_rem, lut, row_base, dt, x_start + (full + 8) as f32, scale);
        } else {
          linear_lut_over_scalar(tail, lut, row_base, dt, x_start + full as f32, scale);
        }
        return;
      } else if use_avx2 && dst.len() >= 8 {
        let full = dst.len() & !7;
        let (head, tail) = dst.split_at_mut(full);
        // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
        #[allow(unsafe_code)]
        unsafe {
          avx2::linear_lut_over_avx2(head, lut, row_base, dt, x_start, scale)
        };
        linear_lut_over_scalar(tail, lut, row_base, dt, x_start + full as f32, scale);
        return;
      } else {
        let full = dst.len() & !3;
        let (head, tail) = dst.split_at_mut(full);
        // SAFETY: SSE2 is part of the x86_64 baseline.
        #[allow(unsafe_code)]
        unsafe {
          sse2::linear_lut_over_sse2(head, lut, row_base, dt, x_start, scale)
        };
        linear_lut_over_scalar(tail, lut, row_base, dt, x_start + full as f32, scale);
        return;
      }
    }
  }
  linear_lut_over_scalar(dst, lut, row_base, dt, x_start, scale);
}

fn linear_lut_over_scalar(dst: &mut [u32], lut: &[u32], row_base: f32, dt: f32, x_start: f32, scale: f32) {
  for (k, d) in dst.iter_mut().enumerate() {
    let t = row_base + (x_start + (k as i32) as f32) * dt;
    let s = if t.is_finite() {
      let idx = lut_index_clamped(t, scale);
      lut.get(idx).copied().unwrap_or(0)
    } else {
      0
    };
    over_px_k255(d, s);
  }
}

#[allow(clippy::too_many_arguments)]
fn radial_lut_over_core(dst: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32, scale: f32) {
  #[cfg(target_arch = "arm")]
  {
    let done = arm32::radial_lut::<true>(dst, lut, dd0x, dd0y, da, db, inv_r, x_start, scale);
    if done > 0 {
      radial_lut_over_scalar(&mut dst[done..], lut, dd0x, dd0y, da, db, inv_r, x_start + done as f32, scale);
      return;
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    if dst.len() >= 4 {
      let full = dst.len() & !3;
      let (head, tail) = dst.split_at_mut(full);
      // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        neon::radial_lut_over_neon(head, lut, dd0x, dd0y, da, db, inv_r, x_start, scale)
      };
      radial_lut_over_scalar(tail, lut, dd0x, dd0y, da, db, inv_r, x_start + full as f32, scale);
      return;
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    if dst.len() >= SIMD_MIN_SPAN {
      let full = dst.len() - dst.len() % 4;
      let (head, tail) = dst.split_at_mut(full);
      wasm128::radial_lut_over_wasm(head, lut, dd0x, dd0y, da, db, inv_r, x_start, scale);
      radial_lut_over_scalar(tail, lut, dd0x, dd0y, da, db, inv_r, x_start + full as f32, scale);
      return;
    }
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    if dst.len() >= 4 {
      let use_avx2 = use_avx2();
      let use_avx512 = use_avx512();
      if use_avx512 && dst.len() >= 16 {
        let full = dst.len() & !15;
        let (head, tail) = dst.split_at_mut(full);
        // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
        #[allow(unsafe_code)]
        unsafe {
          avx512::radial_lut_over_avx512(head, lut, dd0x, dd0y, da, db, inv_r, x_start, scale)
        };
        if tail.len() >= 8 {
          let (h8, t_rem) = tail.split_at_mut(8);
          // SAFETY: inside the `use_avx512()` branch; `use_avx512()` checks `use_avx2()` first,
          // so AVX2 (and its implied features) is available.
          #[allow(unsafe_code)]
          unsafe {
            avx2::radial_lut_over_avx2(h8, lut, dd0x, dd0y, da, db, inv_r, x_start + full as f32, scale)
          };
          radial_lut_over_scalar(t_rem, lut, dd0x, dd0y, da, db, inv_r, x_start + (full + 8) as f32, scale);
        } else {
          radial_lut_over_scalar(tail, lut, dd0x, dd0y, da, db, inv_r, x_start + full as f32, scale);
        }
        return;
      } else if use_avx2 && dst.len() >= 8 {
        let full = dst.len() & !7;
        let (head, tail) = dst.split_at_mut(full);
        // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
        #[allow(unsafe_code)]
        unsafe {
          avx2::radial_lut_over_avx2(head, lut, dd0x, dd0y, da, db, inv_r, x_start, scale)
        };
        radial_lut_over_scalar(tail, lut, dd0x, dd0y, da, db, inv_r, x_start + full as f32, scale);
        return;
      } else {
        let full = dst.len() & !3;
        let (head, tail) = dst.split_at_mut(full);
        // SAFETY: SSE2 is part of the x86_64 baseline.
        #[allow(unsafe_code)]
        unsafe {
          sse2::radial_lut_over_sse2(head, lut, dd0x, dd0y, da, db, inv_r, x_start, scale)
        };
        radial_lut_over_scalar(tail, lut, dd0x, dd0y, da, db, inv_r, x_start + full as f32, scale);
        return;
      }
    }
  }
  radial_lut_over_scalar(dst, lut, dd0x, dd0y, da, db, inv_r, x_start, scale);
}

/// FUSED radial gradient generate+blend; see [`linear_lut_over`]. LUT
/// sampling mirrors [`radial_lut_fill`] exactly, blend is k=255 source-over.
#[allow(clippy::too_many_arguments)]
pub(crate) fn radial_lut_over(dst: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32) {
  let Some(&outer) = lut.last() else {
    return;
  };
  let scale = (lut.len().saturating_sub(1)) as f32;
  if dst.len() >= 12 && lut.len() == 1024 {
    if let Some(((in_lo, in_hi), _)) = radial_flat_splits(dst.len(), dd0x, dd0y, da, db, inv_r, x_start, scale, 1, 1022) {
      if in_lo >= in_hi {
        over_uniform_premultiplied(dst, outer);
        return;
      }
      let (left, rest) = dst.split_at_mut(in_lo);
      let (mid, right) = rest.split_at_mut(in_hi - in_lo);
      if !left.is_empty() {
        over_uniform_premultiplied(left, outer);
      }
      if !right.is_empty() {
        over_uniform_premultiplied(right, outer);
      }
      radial_lut_over_core(mid, lut, dd0x, dd0y, da, db, inv_r, x_start + in_lo as f32, scale);
      return;
    }
  }
  radial_lut_over_core(dst, lut, dd0x, dd0y, da, db, inv_r, x_start, scale);
}

#[allow(clippy::too_many_arguments)]
fn radial_lut_over_scalar(dst: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32, scale: f32) {
  for (k, d) in dst.iter_mut().enumerate() {
    let xf = x_start + (k as i32) as f32;
    let ddx = dd0x + xf * da;
    let ddy = dd0y + xf * db;
    let t = (ddx * ddx + ddy * ddy).sqrt() * inv_r;
    let s = if t.is_finite() {
      let idx = lut_index_clamped(t, scale);
      lut.get(idx).copied().unwrap_or(0)
    } else {
      0
    };
    over_px_k255(d, s);
  }
}

#[allow(clippy::too_many_arguments)]
fn focal_lut_over_core(dst: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32, scale: f32) {
  #[cfg(target_arch = "aarch64")]
  {
    if dst.len() >= 8 {
      let full = dst.len() & !7;
      let (head, tail) = dst.split_at_mut(full);
      // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        neon::focal_lut_over_neon(head, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale)
      };
      focal_lut_over_scalar(tail, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + full as f32, scale);
      return;
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    if dst.len() >= SIMD_MIN_SPAN {
      let full = dst.len() - dst.len() % 4;
      let (head, tail) = dst.split_at_mut(full);
      wasm128::focal_lut_over_wasm(head, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale);
      focal_lut_over_scalar(tail, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + full as f32, scale);
      return;
    }
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    if dst.len() >= 4 {
      let use_avx2 = use_avx2();
      let use_avx512 = use_avx512();
      if use_avx512 && dst.len() >= 16 {
        let full = dst.len() & !15;
        let (head, tail) = dst.split_at_mut(full);
        // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
        #[allow(unsafe_code)]
        unsafe {
          avx512::focal_lut_over_avx512(head, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale)
        };
        if tail.len() >= 8 {
          let (h8, t_rem) = tail.split_at_mut(8);
          // SAFETY: inside the `use_avx512()` branch; `use_avx512()` checks `use_avx2()` first,
          // so AVX2 (and its implied features) is available.
          #[allow(unsafe_code)]
          unsafe {
            avx2::focal_lut_over_avx2(h8, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + full as f32, scale)
          };
          focal_lut_over_scalar(t_rem, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + (full + 8) as f32, scale);
        } else {
          focal_lut_over_scalar(tail, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + full as f32, scale);
        }
        return;
      } else if use_avx2 && dst.len() >= 8 {
        let full = dst.len() & !7;
        let (head, tail) = dst.split_at_mut(full);
        // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
        #[allow(unsafe_code)]
        unsafe {
          avx2::focal_lut_over_avx2(head, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale)
        };
        focal_lut_over_scalar(tail, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + full as f32, scale);
        return;
      } else {
        let full = dst.len() & !3;
        let (head, tail) = dst.split_at_mut(full);
        // SAFETY: SSE2 is part of the x86_64 baseline.
        #[allow(unsafe_code)]
        unsafe {
          sse2::focal_lut_over_sse2(head, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale)
        };
        focal_lut_over_scalar(tail, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + full as f32, scale);
        return;
      }
    }
  }
  focal_lut_over_scalar(dst, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale);
}

/// FUSED focal (highlight) radial gradient generate+blend; see
/// [`linear_lut_over`]. LUT sampling mirrors [`focal_lut_fill`] exactly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn focal_lut_over(dst: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32) {
  let Some(&outer) = lut.last() else {
    return;
  };
  let scale = (lut.len().saturating_sub(1)) as f32;
  // Exact analytic outer-circle chord clipping for geometrically valid focal gradients (`a == r^2 - |d|^2 > 0`).
  if dst.len() >= 12 && lut.len() == 1024 && a > 1e-9 && r > 1e-9 && r.is_finite() {
    let r_sq = r * r;
    let geom_a = r_sq - (dx * dx + dy * dy);
    if (a - geom_a).abs() <= 1e-4 * r_sq.max(a.abs()) {
      if let Some(((in_lo, in_hi), _)) = radial_flat_splits(dst.len(), g0x - dx, g0y - dy, sa, sb, 1.0 / r, x_start, scale, 1, 1022) {
        if in_lo >= in_hi {
          over_uniform_premultiplied(dst, outer);
          return;
        }
        let (left, rest) = dst.split_at_mut(in_lo);
        let (mid, right) = rest.split_at_mut(in_hi - in_lo);
        if !left.is_empty() {
          over_uniform_premultiplied(left, outer);
        }
        if !right.is_empty() {
          over_uniform_premultiplied(right, outer);
        }
        focal_lut_over_core(mid, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start + in_lo as f32, scale);
        return;
      }
    }
  }
  focal_lut_over_core(dst, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale);
}

#[allow(clippy::too_many_arguments)]
fn focal_lut_over_scalar(dst: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32, scale: f32) {
  let (b0, db, d0, d1, d2) = focal_row_coefficients(g0x, g0y, sa, sb, dx, dy, a);
  for (k, d) in dst.iter_mut().enumerate() {
    let xf = x_start + (k as i32) as f32;
    let b = b0 + xf * db;
    let det = d0 + xf * (d1 + xf * d2);
    let mut s = 0u32;
    if det >= 0.0 {
      let sq = det.sqrt();
      let root = ((-b - sq) * inv2a).max((-b + sq) * inv2a);
      if r * root >= 0.0 && root.is_finite() {
        let idx = lut_index_clamped(root, scale);
        s = lut.get(idx).copied().unwrap_or(0);
      }
    }
    over_px_k255(d, s);
  }
}

// Alpha8 span kernels. These intentionally use the same rounding protocol as
// the scalar backend: source scaling is rounded /255, while source-over uses
// dst * (256 - source) >> 8. Long spans process 16 pixels per iteration on
// both NEON and wasm simd128; short spans retain the cheaper scalar loops.

#[inline]
fn alpha_over(dst: u8, source: u32) -> u8 {
  (source + ((u32::from(dst) * (256 - source)) >> 8)).min(255) as u8
}

pub(crate) fn alpha_blend_solid(dst: &mut [u8], coverage: &[u8], alpha: u8) {
  if alpha == 0 {
    return;
  }
  let n = dst.len().min(coverage.len());
  #[cfg(target_arch = "aarch64")]
  if n >= SIMD_MIN_SPAN {
    let full = n - n % 16;
    let (head, tail) = dst[..n].split_at_mut(full);
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64 (the only target
    // this cfg compiles for); the callee takes only safe slices and bounds itself.
    #[allow(unsafe_code)]
    unsafe {
      neon::alpha_blend_solid_neon(head, &coverage[..full], alpha)
    };
    alpha_blend_solid_scalar(tail, &coverage[full..n], alpha);
    return;
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  if n >= SIMD_MIN_SPAN {
    let full = n - n % 16;
    let (head, tail) = dst[..n].split_at_mut(full);
    wasm128::alpha_blend_solid_wasm(head, &coverage[..full], alpha);
    alpha_blend_solid_scalar(tail, &coverage[full..n], alpha);
    return;
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if n >= SIMD_MIN_SPAN {
    let use_avx2 = use_avx2();
    let use_avx512 = use_avx512();
    let full = n
      - n
        % if use_avx512 {
          64
        } else if use_avx2 {
          32
        } else {
          16
        };
    let (head, tail) = dst[..n].split_at_mut(full);
    if use_avx512 {
      // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
      #[allow(unsafe_code)]
      unsafe {
        avx512::alpha_blend_solid_avx512(head, &coverage[..full], alpha)
      };
    } else if use_avx2 {
      // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
      #[allow(unsafe_code)]
      unsafe {
        avx2::alpha_blend_solid_avx2(head, &coverage[..full], alpha)
      };
    } else {
      // SAFETY: SSE2 is part of the x86_64 baseline.
      #[allow(unsafe_code)]
      unsafe {
        sse2::alpha_blend_solid_sse2(head, &coverage[..full], alpha)
      };
    }
    alpha_blend_solid_scalar(tail, &coverage[full..n], alpha);
    return;
  }
  alpha_blend_solid_scalar(&mut dst[..n], &coverage[..n], alpha);
}

fn alpha_blend_solid_scalar(dst: &mut [u8], coverage: &[u8], alpha: u8) {
  for (dst, &coverage) in dst.iter_mut().zip(coverage) {
    let source = (u32::from(alpha) * u32::from(coverage) + 127) / 255;
    *dst = alpha_over(*dst, source);
  }
}

pub(crate) fn alpha_blend_product(dst: &mut [u8], lhs: &[u8], rhs: &[u8]) {
  let n = dst.len().min(lhs.len()).min(rhs.len());
  #[cfg(target_arch = "aarch64")]
  if n >= SIMD_MIN_SPAN {
    let full = n - n % 16;
    let (head, tail) = dst[..n].split_at_mut(full);
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64 (the only target
    // this cfg compiles for); the callee takes only safe slices and bounds itself.
    #[allow(unsafe_code)]
    unsafe {
      neon::alpha_blend_product_neon(head, &lhs[..full], &rhs[..full])
    };
    alpha_blend_product_scalar(tail, &lhs[full..n], &rhs[full..n]);
    return;
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  if n >= SIMD_MIN_SPAN {
    let full = n - n % 16;
    let (head, tail) = dst[..n].split_at_mut(full);
    wasm128::alpha_blend_product_wasm(head, &lhs[..full], &rhs[..full]);
    alpha_blend_product_scalar(tail, &lhs[full..n], &rhs[full..n]);
    return;
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if n >= SIMD_MIN_SPAN {
    let use_avx2 = use_avx2();
    let use_avx512 = use_avx512();
    let full = n
      - n
        % if use_avx512 {
          64
        } else if use_avx2 {
          32
        } else {
          16
        };
    let (head, tail) = dst[..n].split_at_mut(full);
    if use_avx512 {
      // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
      #[allow(unsafe_code)]
      unsafe {
        avx512::alpha_blend_product_avx512(head, &lhs[..full], &rhs[..full])
      };
    } else if use_avx2 {
      // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
      #[allow(unsafe_code)]
      unsafe {
        avx2::alpha_blend_product_avx2(head, &lhs[..full], &rhs[..full])
      };
    } else {
      // SAFETY: SSE2 is part of the x86_64 baseline.
      #[allow(unsafe_code)]
      unsafe {
        sse2::alpha_blend_product_sse2(head, &lhs[..full], &rhs[..full])
      };
    }
    alpha_blend_product_scalar(tail, &lhs[full..n], &rhs[full..n]);
    return;
  }
  alpha_blend_product_scalar(&mut dst[..n], &lhs[..n], &rhs[..n]);
}

fn alpha_blend_product_scalar(dst: &mut [u8], lhs: &[u8], rhs: &[u8]) {
  for ((dst, &lhs), &rhs) in dst.iter_mut().zip(lhs).zip(rhs) {
    let source = (u32::from(lhs) * u32::from(rhs) + 127) / 255;
    *dst = alpha_over(*dst, source);
  }
}

pub(crate) fn alpha_blend_uniform(dst: &mut [u8], coverage: u8, alpha: u8) {
  let source = (u32::from(alpha) * u32::from(coverage) + 127) / 255;
  if source == 0 {
    return;
  }
  if source == 255 {
    dst.fill(255);
    return;
  }
  #[cfg(target_arch = "aarch64")]
  if dst.len() >= SIMD_MIN_SPAN {
    let full = dst.len() - dst.len() % 16;
    let (head, tail) = dst.split_at_mut(full);
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64 (the only target
    // this cfg compiles for); the callee takes only safe slices and bounds itself.
    #[allow(unsafe_code)]
    unsafe {
      neon::alpha_blend_uniform_neon(head, source as u8)
    };
    alpha_blend_uniform_scalar(tail, source);
    return;
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  if dst.len() >= SIMD_MIN_SPAN {
    let full = dst.len() - dst.len() % 16;
    let (head, tail) = dst.split_at_mut(full);
    wasm128::alpha_blend_uniform_wasm(head, source as u8);
    alpha_blend_uniform_scalar(tail, source);
    return;
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if dst.len() >= SIMD_MIN_SPAN {
    let use_avx2 = use_avx2();
    let use_avx512 = use_avx512();
    let full = dst.len()
      - dst.len()
        % if use_avx512 {
          64
        } else if use_avx2 {
          32
        } else {
          16
        };
    let (head, tail) = dst.split_at_mut(full);
    if use_avx512 {
      // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
      #[allow(unsafe_code)]
      unsafe {
        avx512::alpha_blend_uniform_avx512(head, source as u8)
      };
    } else if use_avx2 {
      // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
      #[allow(unsafe_code)]
      unsafe {
        avx2::alpha_blend_uniform_avx2(head, source as u8)
      };
    } else {
      // SAFETY: SSE2 is part of the x86_64 baseline.
      #[allow(unsafe_code)]
      unsafe {
        sse2::alpha_blend_uniform_sse2(head, source as u8)
      };
    }
    alpha_blend_uniform_scalar(tail, source);
    return;
  }
  alpha_blend_uniform_scalar(dst, source);
}

fn alpha_blend_uniform_scalar(dst: &mut [u8], source: u32) {
  for dst in dst {
    *dst = alpha_over(*dst, source);
  }
}

pub(crate) fn alpha_composite_over(dst: &mut [u8], src: &[u8], opacity: u8) {
  if opacity == 0 {
    return;
  }
  let n = dst.len().min(src.len());
  #[cfg(target_arch = "aarch64")]
  if n >= SIMD_MIN_SPAN {
    let full = n - n % 16;
    let (head, tail) = dst[..n].split_at_mut(full);
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64 (the only target
    // this cfg compiles for); the callee takes only safe slices and bounds itself.
    #[allow(unsafe_code)]
    unsafe {
      neon::alpha_composite_over_neon(head, &src[..full], opacity)
    };
    alpha_composite_over_scalar(tail, &src[full..n], opacity);
    return;
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  if n >= SIMD_MIN_SPAN {
    let full = n - n % 16;
    let (head, tail) = dst[..n].split_at_mut(full);
    wasm128::alpha_composite_over_wasm(head, &src[..full], opacity);
    alpha_composite_over_scalar(tail, &src[full..n], opacity);
    return;
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if n >= SIMD_MIN_SPAN {
    let use_avx2 = use_avx2();
    let use_avx512 = use_avx512();
    let full = n
      - n
        % if use_avx512 {
          64
        } else if use_avx2 {
          32
        } else {
          16
        };
    let (head, tail) = dst[..n].split_at_mut(full);
    if use_avx512 {
      // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
      #[allow(unsafe_code)]
      unsafe {
        avx512::alpha_composite_over_avx512(head, &src[..full], opacity)
      };
    } else if use_avx2 {
      // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
      #[allow(unsafe_code)]
      unsafe {
        avx2::alpha_composite_over_avx2(head, &src[..full], opacity)
      };
    } else {
      // SAFETY: SSE2 is part of the x86_64 baseline.
      #[allow(unsafe_code)]
      unsafe {
        sse2::alpha_composite_over_sse2(head, &src[..full], opacity)
      };
    }
    alpha_composite_over_scalar(tail, &src[full..n], opacity);
    return;
  }
  alpha_composite_over_scalar(&mut dst[..n], &src[..n], opacity);
}

fn alpha_composite_over_scalar(dst: &mut [u8], src: &[u8], opacity: u8) {
  for (dst, &src) in dst.iter_mut().zip(src) {
    let source = (u32::from(src) * u32::from(opacity) + 127) / 255;
    *dst = alpha_over(*dst, source);
  }
}

pub(crate) fn alpha_multiply(dst: &mut [u8], factors: &[u8]) {
  let n = dst.len().min(factors.len());
  #[cfg(target_arch = "aarch64")]
  if n >= SIMD_MIN_SPAN {
    let full = n - n % 16;
    let (head, tail) = dst[..n].split_at_mut(full);
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64 (the only target
    // this cfg compiles for); the callee takes only safe slices and bounds itself.
    #[allow(unsafe_code)]
    unsafe {
      neon::alpha_multiply_neon(head, &factors[..full])
    };
    alpha_multiply_scalar(tail, &factors[full..n]);
    return;
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  if n >= SIMD_MIN_SPAN {
    let full = n - n % 16;
    let (head, tail) = dst[..n].split_at_mut(full);
    wasm128::alpha_multiply_wasm(head, &factors[..full]);
    alpha_multiply_scalar(tail, &factors[full..n]);
    return;
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if n >= SIMD_MIN_SPAN {
    let use_avx2 = use_avx2();
    let use_avx512 = use_avx512();
    let full = n
      - n
        % if use_avx512 {
          64
        } else if use_avx2 {
          32
        } else {
          16
        };
    let (head, tail) = dst[..n].split_at_mut(full);
    if use_avx512 {
      // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
      #[allow(unsafe_code)]
      unsafe {
        avx512::alpha_multiply_avx512(head, &factors[..full])
      };
    } else if use_avx2 {
      // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
      #[allow(unsafe_code)]
      unsafe {
        avx2::alpha_multiply_avx2(head, &factors[..full])
      };
    } else {
      // SAFETY: SSE2 is part of the x86_64 baseline.
      #[allow(unsafe_code)]
      unsafe {
        sse2::alpha_multiply_sse2(head, &factors[..full])
      };
    }
    alpha_multiply_scalar(tail, &factors[full..n]);
    return;
  }
  alpha_multiply_scalar(&mut dst[..n], &factors[..n]);
}

fn alpha_multiply_scalar(dst: &mut [u8], factors: &[u8]) {
  for (dst, &factor) in dst.iter_mut().zip(factors) {
    *dst = ((u32::from(*dst) * u32::from(factor) + 127) / 255) as u8;
  }
}

pub(crate) fn alpha_matte(dst: &mut [u8], src: &[u8], opacity: u8, inverted: bool) {
  let n = dst.len().min(src.len());
  #[cfg(target_arch = "aarch64")]
  if n >= SIMD_MIN_SPAN {
    let full = n - n % 16;
    let (head, tail) = dst[..n].split_at_mut(full);
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64 (the only target
    // this cfg compiles for); the callee takes only safe slices and bounds itself.
    #[allow(unsafe_code)]
    unsafe {
      neon::alpha_matte_neon(head, &src[..full], opacity, inverted)
    };
    alpha_matte_scalar(tail, &src[full..n], opacity, inverted);
    return;
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  if n >= SIMD_MIN_SPAN {
    let full = n - n % 16;
    let (head, tail) = dst[..n].split_at_mut(full);
    wasm128::alpha_matte_wasm(head, &src[..full], opacity, inverted);
    alpha_matte_scalar(tail, &src[full..n], opacity, inverted);
    return;
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if n >= SIMD_MIN_SPAN {
    let use_avx2 = use_avx2();
    let use_avx512 = use_avx512();
    let full = n
      - n
        % if use_avx512 {
          64
        } else if use_avx2 {
          32
        } else {
          16
        };
    let (head, tail) = dst[..n].split_at_mut(full);
    if use_avx512 {
      // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
      #[allow(unsafe_code)]
      unsafe {
        avx512::alpha_matte_avx512(head, &src[..full], opacity, inverted)
      };
    } else if use_avx2 {
      // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
      #[allow(unsafe_code)]
      unsafe {
        avx2::alpha_matte_avx2(head, &src[..full], opacity, inverted)
      };
    } else {
      // SAFETY: SSE2 is part of the x86_64 baseline.
      #[allow(unsafe_code)]
      unsafe {
        sse2::alpha_matte_sse2(head, &src[..full], opacity, inverted)
      };
    }
    alpha_matte_scalar(tail, &src[full..n], opacity, inverted);
    return;
  }
  alpha_matte_scalar(&mut dst[..n], &src[..n], opacity, inverted);
}

fn alpha_matte_scalar(dst: &mut [u8], src: &[u8], opacity: u8, inverted: bool) {
  for (dst, &src) in dst.iter_mut().zip(src) {
    let scaled = (u32::from(src) * u32::from(opacity) + 127) / 255;
    let factor = if inverted { 255 - scaled } else { scaled };
    *dst = ((u32::from(*dst) * factor + 127) / 255) as u8;
  }
}

pub(crate) fn alpha_mask_combine(dst: &mut [u8], src: &[u8], mode: u8, inverted: bool, opacity: u8) {
  let n = dst.len().min(src.len());
  #[cfg(target_arch = "aarch64")]
  if n >= SIMD_MIN_SPAN {
    let full = n - n % 16;
    let (head, tail) = dst[..n].split_at_mut(full);
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64 (the only target
    // this cfg compiles for); the callee takes only safe slices and bounds itself.
    #[allow(unsafe_code)]
    unsafe {
      neon::alpha_mask_combine_neon(head, &src[..full], mode, inverted, opacity)
    };
    alpha_mask_combine_scalar(tail, &src[full..n], mode, inverted, opacity);
    return;
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  if n >= SIMD_MIN_SPAN {
    let full = n - n % 16;
    let (head, tail) = dst[..n].split_at_mut(full);
    wasm128::alpha_mask_combine_wasm(head, &src[..full], mode, inverted, opacity);
    alpha_mask_combine_scalar(tail, &src[full..n], mode, inverted, opacity);
    return;
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if n >= SIMD_MIN_SPAN {
    let use_avx2 = use_avx2();
    let use_avx512 = use_avx512();
    let full = n
      - n
        % if use_avx512 {
          64
        } else if use_avx2 {
          32
        } else {
          16
        };
    let (head, tail) = dst[..n].split_at_mut(full);
    if use_avx512 {
      // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
      #[allow(unsafe_code)]
      unsafe {
        avx512::alpha_mask_combine_avx512(head, &src[..full], mode, inverted, opacity)
      };
    } else if use_avx2 {
      // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
      #[allow(unsafe_code)]
      unsafe {
        avx2::alpha_mask_combine_avx2(head, &src[..full], mode, inverted, opacity)
      };
    } else {
      // SAFETY: SSE2 is part of the x86_64 baseline.
      #[allow(unsafe_code)]
      unsafe {
        sse2::alpha_mask_combine_sse2(head, &src[..full], mode, inverted, opacity)
      };
    }
    alpha_mask_combine_scalar(tail, &src[full..n], mode, inverted, opacity);
    return;
  }
  alpha_mask_combine_scalar(&mut dst[..n], &src[..n], mode, inverted, opacity);
}

fn alpha_mask_combine_scalar(dst: &mut [u8], src: &[u8], mode: u8, inverted: bool, opacity: u8) {
  for (dst, &src) in dst.iter_mut().zip(src) {
    let sample = if inverted { 255 - u32::from(src) } else { u32::from(src) };
    let contribution = (sample * u32::from(opacity) + 127) / 255;
    let old = u32::from(*dst);
    *dst = match mode {
      b's' => ((old * (255 - contribution) + 127) / 255) as u8,
      b'i' => ((old * contribution + 127) / 255) as u8,
      b'f' => old.abs_diff(contribution) as u8,
      _ => (contribution + ((255 - contribution) * old + 127) / 255) as u8,
    };
  }
}

/// Alpha matting of a `u32` RGBA surface: every channel of `dst` is scaled by
/// `(alpha * opacity + 127) / 255` (or its inverse when `inverted`), where
/// `alpha` is the source pixel's alpha. Matches `executor::apply_matte` kinds
/// 1/2 exactly: the scalar's `factor == 255` (no-op) and `factor == 0`
/// (zero) short-circuits are reproduced by the general `(ch * factor + 127) / 255`
/// rounding, so the SIMD path runs the general formula with no branches and stays
/// bit-for-bit identical. Channel-order independent (all channels share one factor).
pub(crate) fn apply_matte_alpha(dst: &mut [u32], src: &[u32], source_opacity: u8, inverted: bool) {
  let n = dst.len().min(src.len());
  #[cfg(target_arch = "aarch64")]
  if n >= SIMD_MIN_SPAN {
    let full = n - n % 8;
    let (head, tail) = dst[..n].split_at_mut(full);
    // SAFETY: NEON is mandatory on aarch64; the kernel processes whole 8-pixel chunks.
    #[allow(unsafe_code)]
    unsafe {
      neon::apply_matte_alpha_neon(head, &src[..full], source_opacity, inverted)
    };
    apply_matte_alpha_scalar(tail, &src[full..n], source_opacity, inverted);
    return;
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  if n >= SIMD_MIN_SPAN {
    let full = n - n % 4;
    let (head, tail) = dst[..n].split_at_mut(full);
    wasm128::apply_matte_alpha_wasm(head, &src[..full], source_opacity, inverted);
    apply_matte_alpha_scalar(tail, &src[full..n], source_opacity, inverted);
    return;
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if n >= SIMD_MIN_SPAN {
    let use_avx2 = use_avx2();
    let use_avx512 = use_avx512();
    let full = n
      - n
        % if use_avx512 {
          16
        } else if use_avx2 {
          8
        } else {
          4
        };
    let (head, tail) = dst[..n].split_at_mut(full);
    if use_avx512 {
      // SAFETY: `use_avx512()` verified avx2+avx512f/bw/dq/vl and every feature they imply.
      #[allow(unsafe_code)]
      unsafe {
        avx512::apply_matte_alpha_avx512(head, &src[..full], source_opacity, inverted)
      };
    } else if use_avx2 {
      // SAFETY: `use_avx2()` verified AVX2 and every feature it implies.
      #[allow(unsafe_code)]
      unsafe {
        avx2::apply_matte_alpha_avx2(head, &src[..full], source_opacity, inverted)
      };
    } else {
      // SAFETY: SSE2 is part of the x86_64 baseline.
      #[allow(unsafe_code)]
      unsafe {
        sse2::apply_matte_alpha_sse2(head, &src[..full], source_opacity, inverted)
      };
    }
    apply_matte_alpha_scalar(tail, &src[full..n], source_opacity, inverted);
    return;
  }
  apply_matte_alpha_scalar(&mut dst[..n], &src[..n], source_opacity, inverted);
}

fn apply_matte_alpha_scalar(dst: &mut [u32], src: &[u32], source_opacity: u8, inverted: bool) {
  for (d, &s) in dst.iter_mut().zip(src) {
    let alpha = (s >> 24) & 0xff;
    let scaled = (alpha * u32::from(source_opacity) + 127) / 255;
    let factor = if inverted { 255 - scaled } else { scaled };
    let p = *d;
    let a = (((p >> 24) & 0xff) * factor + 127) / 255;
    let r = (((p >> 16) & 0xff) * factor + 127) / 255;
    let g = (((p >> 8) & 0xff) * factor + 127) / 255;
    let b = ((p & 0xff) * factor + 127) / 255;
    *d = (a << 24) | (r << 16) | (g << 8) | b;
  }
}

#[cfg(target_arch = "aarch64")]
#[path = "simd/neon.rs"]
pub(crate) mod neon;

#[cfg(target_arch = "arm")]
#[path = "simd/arm32.rs"]
mod arm32;

#[cfg(target_arch = "arm")]
pub(crate) use arm32::raster_metrics as arm32_raster_metrics;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[path = "simd/wasm.rs"]
mod wasm128;

#[cfg(target_arch = "x86_64")]
#[path = "simd/cpuid.rs"]
mod cpuid;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[path = "simd/sse2.rs"]
mod sse2;

#[cfg(target_arch = "x86_64")]
#[path = "simd/avx2.rs"]
pub(crate) mod avx2;

#[cfg(target_arch = "x86_64")]
#[path = "simd/avx512.rs"]
pub(crate) mod avx512;

#[cfg(test)]
#[path = "tests/simd.rs"]
mod tests;

#[cfg(not(feature = "std"))]
use crate::compat::FloatExt as _;
#[cfg(test)]
#[path = "tests/alpha_simd.rs"]
mod alpha_tests;
