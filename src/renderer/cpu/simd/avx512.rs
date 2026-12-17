//! AVX-512 kernels, 16 pixels (u32) / 64 pixels (Alpha8) per iteration.
//!
//! Runtime-dispatched on top of the AVX2/SSE2 baseline: compiled
//! unconditionally on x86_64, every kernel carries
//! `#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]`
//! and is only reachable through the `avx512f`+`avx512bw` detection gate in
//! [`super`]. Bit-for-bit equals the scalar oracle and the 128/256-bit kernels
//! (same rounding protocol: rounded `/255` source scaling,
//! `dst * (256 - src) >> 8` attenuation).
//!
//! Layout: one `__m512i` = 16 pixels of interleaved [R,G,B,A] (64 bytes) or
//! 64 Alpha8 bytes. The wide vector is split into two 32-byte halves, each
//! widened to 32 u16 lanes with `vpmovzxbw`, computed independently, then
//! narrowed back with `vpmovuswb` and reassembled by [`pack`].
//!
//! Gradient LUT kernels use `vpgatherdd` via `_mm512_mask_i32gather_epi32`,
//! fetching 16 LUT colors with one load; lanes failing the finite check keep the
//! u32::MAX sentinel with their gather mask cleared, so they read nothing and land on
//! the zero source = transparent, exactly like the scalar `lut.get(idx).unwrap_or(0)`.

#[cfg(not(feature = "std"))]
use crate::compat::FloatExt as _;
use core::arch::x86_64::{
  __m128i, __m256i, __m512, __m512i, _mm256_add_epi16, _mm256_add_ps, _mm256_and_si256, _mm256_castsi256_si128, _mm256_cmpeq_epi32, _mm256_cvtepu8_epi16, _mm256_cvttps_epi32,
  _mm256_extracti128_si256, _mm256_i32gather_epi32, _mm256_loadu_si256, _mm256_mask_cmplt_epu32_mask, _mm256_mask_storeu_epi32, _mm256_mask_test_epi32_mask, _mm256_maskz_loadu_epi32,
  _mm256_max_ps, _mm256_min_epi32, _mm256_min_ps, _mm256_movemask_epi8, _mm256_mul_ps, _mm256_mullo_epi16, _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_permutevar8x32_epi32,
  _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setr_epi16, _mm256_setr_ps, _mm256_setzero_ps, _mm256_shufflehi_epi16, _mm256_shufflelo_epi16, _mm256_sqrt_ps, _mm256_srli_epi16,
  _mm256_storeu_si256, _mm256_sub_epi16, _mm256_sub_epi32, _mm256_sub_ps, _mm256_testz_si256, _mm512_add_epi16, _mm512_add_ps, _mm512_adds_epu8, _mm512_alignr_epi32, _mm512_and_ps, _mm512_and_si512, _mm512_castsi128_si512,
  _mm512_castsi256_si512, _mm512_castsi512_ps, _mm512_castsi512_si128, _mm512_castsi512_si256, _mm512_cmp_ps_mask, _mm512_cmpeq_epi16_mask, _mm512_cmpeq_epi32_mask, _mm512_cmpge_epi32_mask,
  _mm512_cvtepu8_epi16, _mm512_cvtepu8_epi32, _mm512_cvtepu8_epi64, _mm512_cvttps_epi32, _mm512_cvtusepi16_epi8, _mm512_extracti32x4_epi32, _mm512_extracti64x4_epi64, _mm512_fmadd_ps, _mm512_i32gather_epi32,
  _mm512_inserti64x4, _mm512_loadu_si512, _mm512_mask_i32gather_epi32, _mm512_mask_mov_epi32, _mm512_mask_storeu_epi32, _mm512_maskz_loadu_epi32, _mm512_max_epi16, _mm512_max_ps,
  _mm512_min_epi16, _mm512_min_epi32, _mm512_min_ps, _mm512_mul_ps, _mm512_mulhi_epu16, _mm512_mullo_epi16, _mm512_packus_epi16, _mm512_permutex2var_epi32, _mm512_permutexvar_epi32, _mm512_set1_epi16, _mm512_set1_epi32,
  _mm512_set1_ps, _mm512_setr_epi32, _mm512_setr_ps, _mm512_setzero_ps, _mm512_setzero_si512, _mm512_shufflehi_epi16, _mm512_shufflelo_epi16, _mm512_sqrt_ps, _mm512_srli_epi16,
  _mm512_storeu_si512, _mm512_sub_epi16, _mm512_sub_epi32, _mm512_sub_ps, _mm512_test_epi32_mask, _mm512_unpackhi_epi32, _mm512_unpackhi_epi8, _mm512_unpacklo_epi32, _mm512_unpacklo_epi8, _mm_add_epi16, _mm_add_ps, _mm_add_ss, _mm_cmpeq_epi8_mask, _mm_cvtepu8_epi16, _mm_cvtsi128_si32,
  _mm_cvtsi128_si64, _mm_cvtsi32_si128, _mm_cvtsi64_si128, _mm_cvttps_epi32, _mm_cvttss_si32, _mm_extract_epi32, _mm_extract_epi64, _mm_maskz_loadu_epi8, _mm_max_ps, _mm_max_ss, _mm_min_epi32, _mm_min_ps, _mm_min_ss, _mm_mul_ps,
  _mm_mulhi_epu16, _mm_mullo_epi16, _mm_packus_epi16, _mm_set1_epi16, _mm_set1_epi32, _mm_set1_epi8, _mm_set1_ps, _mm_set_ss, _mm_setr_epi32, _mm_setr_ps, _mm_setzero_ps, _mm_shuffle_epi32,
  _mm_shufflelo_epi16, _mm_sqrt_ps, _mm_srli_epi16, _mm_storeu_si128, _mm_sub_epi16, _mm_sub_ps, _mm_test_epi8_mask, _CMP_GE_OQ, _CMP_LT_OQ,
};

/// Widens the low 32 bytes of `v` (8 RGBA pixels / 32 Alpha8) to 32 u16 lanes.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn lo(v: __m512i) -> __m512i {
  _mm512_cvtepu8_epi16(_mm512_castsi512_si256(v))
}

/// Widens the high 32 bytes of `v` (pixels 8..16 / Alpha8 32..64).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn hi(v: __m512i) -> __m512i {
  _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(v))
}

/// Narrows two 32-u16 halves back to 64 bytes in the original byte order.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn pack(a: __m512i, b: __m512i) -> __m512i {
  _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm512_cvtusepi16_epi8(a)), _mm512_cvtusepi16_epi8(b))
}

/// Zero-cross-lane 16-pixel premultiplied source-over using in-lane
/// `vpunpcklbw`/`vpunpckhbw` + `vpackuswb` + `vpaddusb` when both low and high
/// halves of each 128-bit lane share the same `inv1` (`256 - sa`) and `s_u8` holds
/// the premultiplied RGBA bytes directly. Since `srli_epi16::<8>` guarantees top
/// 8 bits are zero (`0..=255`), `vpackuswb` emits zero redundant clamp insns, and
/// `vpaddusb` saturates `s_u8 + att` in 1 instruction (saving 5 insns per 16px).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn over_16_inlane_u8(d: __m512i, s_u8: __m512i, inv1: __m512i, zero: __m512i) -> __m512i {
  let att_lo = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpacklo_epi8(d, zero), inv1));
  let att_hi = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpackhi_epi8(d, zero), inv1));
  _mm512_adds_epu8(s_u8, _mm512_packus_epi16(att_lo, att_hi))
}

/// Zero-cross-lane 16-pixel premultiplied source-over for arbitrary per-pixel `s`
/// using in-lane `vpunpcklbw`/`vpunpckhbw` + `vpackuswb` + `vpaddusb` (bit-exact pixel order).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn over_16_inlane_full(d: __m512i, s: __m512i, c256: __m512i, zero: __m512i) -> __m512i {
  let inv_lo = _mm512_sub_epi16(c256, splat_alpha(_mm512_unpacklo_epi8(s, zero)));
  let inv_hi = _mm512_sub_epi16(c256, splat_alpha(_mm512_unpackhi_epi8(s, zero)));
  let att_lo = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpacklo_epi8(d, zero), inv_lo));
  let att_hi = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpackhi_epi8(d, zero), inv_hi));
  _mm512_adds_epu8(s, _mm512_packus_epi16(att_lo, att_hi))
}

/// Exact `(n + 127) / 255` on u16 lanes (`0 <= n <= 65025`, exhaustively verified 0/65536 mismatches):
/// `mulhi_epu16(n + 127, 0x8081) >> 7` saves 2 instructions per call vs shift-add.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn div255_round(n: __m512i) -> __m512i {
  let t = _mm512_add_epi16(n, _mm512_set1_epi16(127));
  _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(t, _mm512_set1_epi16(0x8081u16 as i16)))
}

/// Bit-exact `(n + 127) / 255` for all `n = a * b` (`0 <= a, b <= 255`, verified 0/65536 mismatches)
/// ending with `srli_epi16::<8>` so LLVM proves top 8 bits are zero and emits ZERO `vpminuw`
/// clamps before `vpackuswb`.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn div255_round_u8(n: __m512i) -> __m512i {
  let t = _mm512_add_epi16(n, _mm512_set1_epi16(128));
  _mm512_srli_epi16::<8>(_mm512_add_epi16(t, _mm512_srli_epi16::<8>(t)))
}

/// Premultiplied source-over on u16 channel lanes.
/// Every caller passes the result directly to [`pack`], whose `vpmovuswb`
/// instruction already saturates u16 lanes > 255 to 255 in hardware (and max
/// lane sum is 255 + 255 = 510 < 65536), so no explicit `min_epi16` is needed.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn over(d: __m512i, s: __m512i, inv: __m512i) -> __m512i {
  _mm512_add_epi16(s, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d, _mm512_add_epi16(inv, _mm512_set1_epi16(1)))))
}

/// Premultiplied source-over with pre-incremented `inv1 = 256 - sa`.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn over_inv1(d: __m512i, s: __m512i, inv1: __m512i) -> __m512i {
  _mm512_add_epi16(s, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d, inv1)))
}

/// Local AVX-512 constant-color fill (no runtime `use_avx512()` dispatch check),
/// handling `<= 32` inline with overlapping 64B/32B/16B stores and calling shared
/// `fill_u32_avx512` for long spans so callers stay compact in I-cache.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn fill_u32_local_avx512(dst: &mut [u32], color: u32) {
  let len = dst.len();
  let ptr = dst.as_mut_ptr();
  // SAFETY: Every branch proves its exact byte-width fits strictly within `0..len`.
  #[allow(unsafe_code)]
  unsafe {
    if len > 32 {
      fill_u32_avx512(dst, color);
    } else if len >= 16 {
      let v = _mm512_set1_epi32(color as i32);
      store_ptr(ptr.cast(), v);
      store_ptr(ptr.add(len - 16).cast(), v);
    } else if len >= 8 {
      let v = _mm256_set1_epi32(color as i32);
      _mm256_storeu_si256(ptr.cast(), v);
      _mm256_storeu_si256(ptr.add(len - 8).cast(), v);
    } else if len >= 4 {
      let v = _mm_set1_epi32(color as i32);
      _mm_storeu_si128(ptr.cast(), v);
      _mm_storeu_si128(ptr.add(len - 4).cast(), v);
    } else {
      for px in dst {
        *px = color;
      }
    }
  }
}

/// Local AVX-512 uniform premultiplied source-over (no runtime CPUID dispatch check).
#[inline(never)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn over_uniform_local_avx512(dst: &mut [u32], src: u32) {
  let sa = src >> 24;
  if sa == 0 {
    return;
  }
  if sa == 255 {
    fill_u32_local_avx512(dst, src);
    return;
  }
  let mut dp = dst.as_mut_ptr();
  let mut rem = dst.len();
  // SAFETY: Each step advances `dp` and reduces `rem` strictly within `dst`.
  #[allow(unsafe_code)]
  unsafe {
    if rem >= 16 {
      let zero = _mm512_setzero_si512();
      let sv = _mm512_set1_epi32(src as i32);
      let inv1 = _mm512_set1_epi16((256 - sa) as i16);
      while rem >= 32 {
        let d0 = load_ptr(dp.cast());
        let d1 = load_ptr(dp.add(16).cast());
        store_ptr(dp.cast(), over_16_inlane_u8(d0, sv, inv1, zero));
        store_ptr(dp.add(16).cast(), over_16_inlane_u8(d1, sv, inv1, zero));
        dp = dp.add(32);
        rem -= 32;
      }
      if rem >= 16 {
        let d = load_ptr(dp.cast());
        store_ptr(dp.cast(), over_16_inlane_u8(d, sv, inv1, zero));
        dp = dp.add(16);
        rem -= 16;
      }
    }
    if rem >= 8 {
      super::avx2::blend_uniform_8_ptr_avx2(dp, src);
      dp = dp.add(8);
      rem -= 8;
    }
    if rem >= 4 {
      super::avx2::blend_uniform_4_ptr_sse2(dp, src);
      dp = dp.add(4);
      rem -= 4;
    }
    if rem != 0 {
      let s_rb = src & 0x00ff_00ff;
      let s_ga_hi = src & 0xff00_ff00;
      let inv = 256 - sa;
      while rem != 0 {
        *dp = super::blend_over_premult_swar(*dp, s_rb, s_ga_hi, inv);
        dp = dp.add(1);
        rem -= 1;
      }
    }
  }
}

/// Fills a slice of `u32` pixels (`len >= 16`) with a constant color using
/// 64-byte stores and one overlapping tail store (eliminating any scalar tail
/// loop at call sites).
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn fill_u32_avx512(dst: &mut [u32], color: u32) {
  let len = dst.len();
  if len < 16 {
    return;
  }
  let v = _mm512_set1_epi32(color as i32);
  let ptr = dst.as_mut_ptr();
  // SAFETY: `len >= 16` guarantees all 64-byte stores stay strictly within `0..len`.
  #[allow(unsafe_code)]
  unsafe {
    let end = ptr.add(len);
    let mut p = ptr;
    if len >= 32 {
      let end32 = ptr.add(len - 32);
      while p <= end32 {
        store_ptr(p.cast(), v);
        store_ptr(p.add(16).cast(), v);
        p = p.add(32);
      }
    }
    let end16 = ptr.add(len - 16);
    if p <= end16 {
      store_ptr(p.cast(), v);
      p = p.add(16);
    }
    if p < end {
      store_ptr(end16.cast(), v);
    }
  }
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn alpha_over8(dst: __m512i, source: __m512i) -> __m512i {
  over(dst, source, _mm512_sub_epi16(_mm512_set1_epi16(255), source))
}

/// Replicates each pixel's alpha across its four channel lanes via per-lane word
/// shuffles.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn splat_alpha(half: __m512i) -> __m512i {
  _mm512_shufflehi_epi16::<0xFF>(_mm512_shufflelo_epi16::<0xFF>(half))
}

/// Unaligned 64-byte load from a raw pointer.
///
/// # Safety
/// `bytes` must be valid for reading 64 bytes (no alignment requirement).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn load_ptr(bytes: *const u8) -> __m512i {
  // SAFETY: forwarded from this function's contract (64 readable bytes).
  unsafe { _mm512_loadu_si512(bytes.cast()) }
}

/// Unaligned 64-byte store to a raw pointer.
///
/// # Safety
/// `bytes` must be valid for writing 64 bytes (no alignment requirement).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn store_ptr(bytes: *mut u8, value: __m512i) {
  // SAFETY: forwarded from this function's contract (64 writable bytes).
  unsafe { _mm512_storeu_si512(bytes.cast(), value) }
}

/// Unaligned 64-byte load of a `&[u8; 64]` window: the bound is a type
/// invariant, so this is sound for every argument.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn load(bytes: &[u8; 64]) -> __m512i {
  // SAFETY: a live `&[u8; 64]` is exactly 64 readable bytes.
  #[allow(unsafe_code)]
  unsafe {
    load_ptr(bytes.as_ptr())
  }
}

/// Unaligned 64-byte store into a `&mut [u8; 64]` window (see [`load`]).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn store(bytes: &mut [u8; 64], value: __m512i) {
  // SAFETY: a live `&mut [u8; 64]` is exactly 64 writable bytes.
  #[allow(unsafe_code)]
  unsafe {
    store_ptr(bytes.as_mut_ptr(), value)
  }
}

/// [`load`] for 16 RGBA pixels (`[u32; 16]` = 64 bytes).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn load_px(px: &[u32; 16]) -> __m512i {
  // SAFETY: a live `&[u32; 16]` is exactly 64 readable bytes.
  #[allow(unsafe_code)]
  unsafe {
    load_ptr(px.as_ptr().cast())
  }
}

/// [`store`] for 16 RGBA pixels (`[u32; 16]` = 64 bytes).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn store_px(px: &mut [u32; 16], value: __m512i) {
  // SAFETY: a live `&mut [u32; 16]` is exactly 64 writable bytes.
  #[allow(unsafe_code)]
  unsafe {
    store_ptr(px.as_mut_ptr().cast(), value)
  }
}

// ---------------------------------------------------------------------------
// Alpha8 kernels — 64 pixels per iteration.
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn alpha_blend_solid_avx512(dst: &mut [u8], coverage: &[u8], alpha: u8) {
  let alpha = _mm512_set1_epi16(i16::from(alpha));
  for (dst, coverage) in dst.as_chunks_mut::<64>().0.iter_mut().zip(coverage.as_chunks::<64>().0) {
    let d = load(dst);
    let c = load(coverage);
    let sl = div255_round(_mm512_mullo_epi16(lo(c), alpha));
    let sh = div255_round(_mm512_mullo_epi16(hi(c), alpha));
    store(dst, pack(alpha_over8(lo(d), sl), alpha_over8(hi(d), sh)));
  }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn alpha_blend_product_avx512(dst: &mut [u8], lhs: &[u8], rhs: &[u8]) {
  for ((dst, lhs), rhs) in dst.as_chunks_mut::<64>().0.iter_mut().zip(lhs.as_chunks::<64>().0).zip(rhs.as_chunks::<64>().0) {
    let d = load(dst);
    let l = load(lhs);
    let r = load(rhs);
    let sl = div255_round(_mm512_mullo_epi16(lo(l), lo(r)));
    let sh = div255_round(_mm512_mullo_epi16(hi(l), hi(r)));
    store(dst, pack(alpha_over8(lo(d), sl), alpha_over8(hi(d), sh)));
  }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn alpha_blend_uniform_avx512(dst: &mut [u8], source: u8) {
  let source = _mm512_set1_epi16(i16::from(source));
  for dst in dst.as_chunks_mut::<64>().0 {
    let d = load(dst);
    store(dst, pack(alpha_over8(lo(d), source), alpha_over8(hi(d), source)));
  }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn alpha_composite_over_avx512(dst: &mut [u8], src: &[u8], opacity: u8) {
  let opacity = _mm512_set1_epi16(i16::from(opacity));
  for (dst, src) in dst.as_chunks_mut::<64>().0.iter_mut().zip(src.as_chunks::<64>().0) {
    let d = load(dst);
    let s = load(src);
    let sl = div255_round(_mm512_mullo_epi16(lo(s), opacity));
    let sh = div255_round(_mm512_mullo_epi16(hi(s), opacity));
    store(dst, pack(alpha_over8(lo(d), sl), alpha_over8(hi(d), sh)));
  }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn alpha_multiply_avx512(dst: &mut [u8], factors: &[u8]) {
  for (dst, factors) in dst.as_chunks_mut::<64>().0.iter_mut().zip(factors.as_chunks::<64>().0) {
    let d = load(dst);
    let f = load(factors);
    let l = div255_round(_mm512_mullo_epi16(lo(d), lo(f)));
    let h = div255_round(_mm512_mullo_epi16(hi(d), hi(f)));
    store(dst, pack(l, h));
  }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn alpha_matte_avx512(dst: &mut [u8], src: &[u8], opacity: u8, inverted: bool) {
  let opacity = _mm512_set1_epi16(i16::from(opacity));
  let full = _mm512_set1_epi16(255);
  for (dst, src) in dst.as_chunks_mut::<64>().0.iter_mut().zip(src.as_chunks::<64>().0) {
    let d = load(dst);
    let s = load(src);
    let mut fl = div255_round(_mm512_mullo_epi16(lo(s), opacity));
    let mut fh = div255_round(_mm512_mullo_epi16(hi(s), opacity));
    if inverted {
      fl = _mm512_sub_epi16(full, fl);
      fh = _mm512_sub_epi16(full, fh);
    }
    let l = div255_round(_mm512_mullo_epi16(lo(d), fl));
    let h = div255_round(_mm512_mullo_epi16(hi(d), fh));
    store(dst, pack(l, h));
  }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn alpha_mask_combine_avx512(dst: &mut [u8], src: &[u8], mode: u8, inverted: bool, opacity: u8) {
  let opacity = _mm512_set1_epi16(i16::from(opacity));
  let full = _mm512_set1_epi16(255);
  for (dst, src) in dst.as_chunks_mut::<64>().0.iter_mut().zip(src.as_chunks::<64>().0) {
    let d = load(dst);
    let s = load(src);
    let (dl, dh) = (lo(d), hi(d));
    let (mut sl, mut sh) = (lo(s), hi(s));
    if inverted {
      sl = _mm512_sub_epi16(full, sl);
      sh = _mm512_sub_epi16(full, sh);
    }
    let (cl, ch) = (div255_round(_mm512_mullo_epi16(sl, opacity)), div255_round(_mm512_mullo_epi16(sh, opacity)));
    let combine = |old: __m512i, contribution: __m512i| -> __m512i {
      match mode {
        b's' => div255_round(_mm512_mullo_epi16(old, _mm512_sub_epi16(full, contribution))),
        b'i' => div255_round(_mm512_mullo_epi16(old, contribution)),
        b'f' => _mm512_sub_epi16(_mm512_max_epi16(old, contribution), _mm512_min_epi16(old, contribution)),
        _ => _mm512_add_epi16(contribution, div255_round(_mm512_mullo_epi16(_mm512_sub_epi16(full, contribution), old))),
      }
    };
    store(dst, pack(combine(dl, cl), combine(dh, ch)));
  }
}

// ---------------------------------------------------------------------------
// RGBA kernels — 16 pixels per iteration.
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn apply_matte_alpha_avx512(dst: &mut [u32], src: &[u32], source_opacity: u8, inverted: bool) {
  let opacity = _mm512_set1_epi16(i16::from(source_opacity));
  let full = _mm512_set1_epi16(255);
  for (dpx, spx) in dst.as_chunks_mut::<16>().0.iter_mut().zip(src.as_chunks::<16>().0) {
    let s = load_px(spx);
    let mut fl = div255_round(_mm512_mullo_epi16(splat_alpha(lo(s)), opacity));
    let mut fh = div255_round(_mm512_mullo_epi16(splat_alpha(hi(s)), opacity));
    if inverted {
      fl = _mm512_sub_epi16(full, fl);
      fh = _mm512_sub_epi16(full, fh);
    }
    if _mm512_cmpeq_epi16_mask(fl, full) == 0xFFFFFFFF && _mm512_cmpeq_epi16_mask(fh, full) == 0xFFFFFFFF {
      continue;
    }
    let d = load_px(dpx);
    let l = div255_round(_mm512_mullo_epi16(lo(d), fl));
    let h = div255_round(_mm512_mullo_epi16(hi(d), fh));
    store_px(dpx, pack(l, h));
  }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn fill_span_solid_avx512(dst: &mut [u32], cov: &[u8], sr: u32, sg: u32, sb: u32, sa: u32) {
  // Source pattern per pixel is [R,G,B,255]: the 255 alpha lane makes
  // `div255(255*ca+127) == ca` hold exactly, so one multiply yields
  // s_r/s_g/s_b AND s_a = ca in their lanes.
  let src_pat = pat4(sr as i16, sg as i16, sb as i16, 255);
  let sa_w = _mm512_set1_epi16(sa as i16);
  let full = _mm512_set1_epi16(255);
  let s_r_full = ((sr * sa + 127) / 255) as i16;
  let s_g_full = ((sg * sa + 127) / 255) as i16;
  let s_b_full = ((sb * sa + 127) / 255) as i16;
  let s_full = pat4(s_r_full, s_g_full, s_b_full, sa as i16);
  let inv1_full = _mm512_set1_epi16(256 - sa as i16);
  for (dpx, cpx) in dst.as_chunks_mut::<16>().0.iter_mut().zip(cov.as_chunks::<16>().0) {
    let bits = u128::from_le_bytes(*cpx);
    if bits == 0 {
      continue;
    }
    if bits == u128::MAX {
      let d = load_px(dpx);
      store_px(dpx, pack(over_inv1(lo(d), s_full, inv1_full), over_inv1(hi(d), s_full, inv1_full)));
      continue;
    }
    // Widen 8 coverage bytes to 8 × u64 lanes ([c_k, 0, 0, 0] as u16×4) then
    // broadcast lane 0 across all 4 u16 channels per pixel in 3 instructions.
    let c_l_raw = _mm512_cvtepu8_epi64(_mm_cvtsi64_si128(bits as u64 as i64));
    let c_l = _mm512_shufflehi_epi16::<0x00>(_mm512_shufflelo_epi16::<0x00>(c_l_raw));
    let c_h_raw = _mm512_cvtepu8_epi64(_mm_cvtsi64_si128((bits >> 64) as u64 as i64));
    let c_h = _mm512_shufflehi_epi16::<0x00>(_mm512_shufflelo_epi16::<0x00>(c_h_raw));
    let cl_l = div255_round(_mm512_mullo_epi16(c_l, sa_w));
    let cl_h = div255_round(_mm512_mullo_epi16(c_h, sa_w));
    let s_l = div255_round(_mm512_mullo_epi16(src_pat, cl_l));
    let s_h = div255_round(_mm512_mullo_epi16(src_pat, cl_h));
    let inv_l = _mm512_sub_epi16(full, cl_l);
    let inv_h = _mm512_sub_epi16(full, cl_h);
    let d = load_px(dpx);
    store_px(dpx, pack(over(lo(d), s_l, inv_l), over(hi(d), s_h, inv_h)));
  }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn fill_span_uniform_avx512(dst: &mut [u32], ca: u32, s_r: u32, s_g: u32, s_b: u32) {
  let s = pat4(s_r as i16, s_g as i16, s_b as i16, ca as i16);
  let inv1 = _mm512_set1_epi16(256 - ca as i16);
  for dpx in dst.as_chunks_mut::<16>().0 {
    let d = load_px(dpx);
    store_px(dpx, pack(over_inv1(lo(d), s, inv1), over_inv1(hi(d), s, inv1)));
  }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn composite_over_avx512(dst: &mut [u32], src: &[u32], k: u32) {
  let full = _mm512_set1_epi16(255);
  let zero = _mm512_setzero_si512();
  if k == 255 {
    let alpha_mask = _mm512_set1_epi32(0xff00_0000u32 as i32);
    for (dpx, spx) in dst.as_chunks_mut::<16>().0.iter_mut().zip(src.as_chunks::<16>().0) {
      let s = load_px(spx);
      if _mm512_cmpeq_epi32_mask(s, zero) == 0xFFFF {
        continue;
      }
      if _mm512_cmpeq_epi32_mask(_mm512_and_si512(s, alpha_mask), alpha_mask) == 0xFFFF {
        store_px(dpx, s);
        continue;
      }
      let d = load_px(dpx);
      let (s_lo, s_hi) = (lo(s), hi(s));
      let inv_l = _mm512_sub_epi16(full, splat_alpha(s_lo));
      let inv_h = _mm512_sub_epi16(full, splat_alpha(s_hi));
      store_px(dpx, pack(over(lo(d), s_lo, inv_l), over(hi(d), s_hi, inv_h)));
    }
    return;
  }
  let kq = _mm512_set1_epi16(k as i16);
  for (dpx, spx) in dst.as_chunks_mut::<16>().0.iter_mut().zip(src.as_chunks::<16>().0) {
    let s = load_px(spx);
    // All 16 source pixels fully transparent: skip the round trip (matches the
    // scalar `if s == 0`). `_mm512_cmpeq_epi32_mask` gives a 16-bit mask.
    if _mm512_cmpeq_epi32_mask(s, zero) == 0xFFFF {
      continue;
    }
    let d = load_px(dpx);
    let (s_lo, s_hi) = (lo(s), hi(s));
    let sl = div255_round(_mm512_mullo_epi16(s_lo, kq));
    let sh = div255_round(_mm512_mullo_epi16(s_hi, kq));
    let inv_l = _mm512_sub_epi16(full, splat_alpha(sl));
    let inv_h = _mm512_sub_epi16(full, splat_alpha(sh));
    store_px(dpx, pack(over(lo(d), sl, inv_l), over(hi(d), sh, inv_h)));
  }
}

/// `|v|` — mask off the sign bit, matching `f32::abs`.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn abs_ps(v: __m512) -> __m512 {
  _mm512_and_ps(v, _mm512_castsi512_ps(_mm512_set1_epi32(0x7fff_ffff)))
}

/// 32-u16 pattern `[a,b,c,d]` repeated 8x, as used for uniform solid fills.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn pat4(a: i16, b: i16, c: i16, d: i16) -> __m512i {
  let p = _mm256_setr_epi16(a, b, c, d, a, b, c, d, a, b, c, d, a, b, c, d);
  _mm512_inserti64x4::<1>(_mm512_castsi256_si512(p), p)
}

/// Absolute device columns for one 16-lane chunk.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn lane_columns(x_start: f32) -> __m512 {
  _mm512_add_ps(
    _mm512_set1_ps(x_start),
    _mm512_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0),
  )
}

/// Clamp + LUT index conversion shared by the gradient kernels:
/// `idx = trunc(clamp(t,0,1)*scale + 0.5)`; lanes failing `valid` keep the
/// u32::MAX sentinel (via masked move), so the gather mask clears them. Matches the
/// scalar `is_finite` gate + `as usize` truncation.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn lut_indices(t: __m512, valid: u16, scale: __m512) -> __m512i {
  let tc = _mm512_min_ps(_mm512_max_ps(t, _mm512_setzero_ps()), _mm512_set1_ps(1.0));
  let idx = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc, scale), _mm512_set1_ps(0.5)));
  // `valid` is an AVX-512 compare mask (all-ones for finite lanes); complement
  // selects invalid lanes -> overwrite with the u32::MAX sentinel.
  _mm512_mask_mov_epi32(idx, valid ^ 0xFFFF, _mm512_set1_epi32(-1))
}

/// 16-lane LUT gather: `vpgatherdd`. Sentinel lanes (u32::MAX = -1i32) have
/// their gather mask cleared, so they read nothing and land on `src` = zero.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn lut_gather(lut: &[u32], idx: __m512i) -> __m512i {
  if lut.is_empty() {
    return _mm512_setzero_si512();
  }
  let max_idx = _mm512_set1_epi32((lut.len() - 1).min(i32::MAX as usize) as i32);
  let clamped = _mm512_min_epi32(idx, max_idx);
  let guard = _mm512_cmpge_epi32_mask(clamped, _mm512_setzero_si512());
  // SAFETY: `lut` is non-empty, `guard` clears every negative/sentinel lane,
  // and `clamped <= lut.len() - 1`, so all unmasked lanes are in bounds.
  #[allow(unsafe_code)]
  unsafe {
    _mm512_mask_i32gather_epi32::<4>(_mm512_setzero_si512(), guard, clamped, lut.as_ptr().cast())
  }
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn lut_store(chunk: &mut [u32; 16], lut: &[u32], idx: __m512i) {
  store_px(chunk, lut_gather(lut, idx));
}

/// Unchecked 16-lane LUT gather when caller proves `lut.len() == 1024` and
/// every lane of `idx` is in `0..1024`.
///
/// # Safety
/// The CPU must support the AVX-512 set (see `use_avx512`); `lut_ptr` must be
/// valid for reads of 1024 `i32`, and every lane of `idx` must be in `0..1024`.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn lut_gather_1024(lut_ptr: *const i32, idx: __m512i) -> __m512i {
  // SAFETY: by this fn's contract each lane reads `lut_ptr[i]` with `0 <= i < 1024`.
  unsafe { _mm512_i32gather_epi32::<4>(idx, lut_ptr) }
}

/// Unconditional 16-pixel premultiplied source-over without all-zero/all-opaque
/// ZMM tests (caller already screened in scalar GPRs).
///
/// # Safety
/// The CPU must support the AVX-512 set, and `dp` must be valid for reads and
/// writes of 16 `u32` with no other live reference to them.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn blend_src_over_k255_raw(dp: *mut u32, s: __m512i) {
  let c256 = _mm512_set1_epi16(256);
  let zero = _mm512_setzero_si512();
  // SAFETY: the caller guarantees `dp` points to 16 readable/writable `u32` pixels (64 bytes).
  unsafe {
    let d = load_ptr(dp.cast());
    store_ptr(dp.cast(), over_16_inlane_full(d, s, c256, zero));
  }
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn blend_src_over_k255(dpx: &mut [u32; 16], s: __m512i) {
  if _mm512_cmpeq_epi32_mask(s, _mm512_setzero_si512()) == 0xFFFF {
    return;
  }
  let alpha_mask = _mm512_set1_epi32(0xff00_0000u32 as i32);
  if _mm512_cmpeq_epi32_mask(_mm512_and_si512(s, alpha_mask), alpha_mask) == 0xFFFF {
    store_px(dpx, s);
    return;
  }
  // SAFETY: `dpx: &mut [u32; 16]` gives 16 readable/writable, unaliased `u32`; the
  // AVX-512 set is enabled on this fn.
  #[allow(unsafe_code)]
  unsafe {
    blend_src_over_k255_raw(dpx.as_mut_ptr(), s);
  }
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn lut_blend_over_k255(dpx: &mut [u32; 16], lut: &[u32], idx: __m512i) {
  // Source and destination are premultiplied RGBA bytes. k=255 means source
  // channels pass through unchanged.
  blend_src_over_k255(dpx, lut_gather(lut, idx));
}

/// Bit-exact 16-lane monotonic LUT lookup via single-ZMM `vpermd` (`_mm512_permutexvar_epi32`).
/// Caller guarantees `lut_ptr` points to 1024 valid `u32` entries, every lane of `idx` is
/// in `0..1024`, `idx` is monotonic (`INCREASING` => lane 0 is min, `!INCREASING` => lane 15 is min),
/// and `max_idx - min_idx <= 15`.
///
/// # Safety
/// The CPU must support the AVX-512 set, and `lut_ptr` must be valid for reads
/// of 1024 `u32`. That is the ONLY memory-safety requirement: the window base is
/// clamped inside, and the permute uses only the low 4 bits of each lane, so any
/// `idx` value stays in bounds (the other conditions above are for correctness).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn lut_vpermd_16<const INCREASING: bool>(lut_ptr: *const i32, idx: __m512i) -> __m512i {
  let min_i = if INCREASING {
    _mm_cvtsi128_si32(_mm512_castsi512_si128(idx))
  } else {
    _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(idx))
  };
  let base = (min_i as u32).min(1008) as i32;
  let rel = _mm512_sub_epi32(idx, _mm512_set1_epi32(base));
  // SAFETY: `0 <= base <= 1008` and `lut_ptr` has 1024 valid entries, so `base..base+16` is in bounds.
  let table = unsafe { _mm512_loadu_si512(lut_ptr.add(base as usize).cast()) };
  _mm512_permutexvar_epi32(rel, table)
}

/// Bit-exact 16-lane monotonic LUT lookup via two-ZMM `vpermi2d` (`_mm512_permutex2var_epi32`).
/// Caller guarantees `lut_ptr` points to 1024 valid `u32` entries, every lane of `idx` is
/// in `0..1024`, `idx` is monotonic, and `max_idx - min_idx <= 31`.
///
/// # Safety
/// The CPU must support the AVX-512 set, and `lut_ptr` must be valid for reads
/// of 1024 `u32`. That is the ONLY memory-safety requirement: the window base is
/// clamped inside, and the permute uses only the low 5 bits of each lane, so any
/// `idx` value stays in bounds (the other conditions above are for correctness).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn lut_vpermi2d_16<const INCREASING: bool>(lut_ptr: *const i32, idx: __m512i) -> __m512i {
  let min_i = if INCREASING {
    _mm_cvtsi128_si32(_mm512_castsi512_si128(idx))
  } else {
    _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(idx))
  };
  let base = (min_i as u32).min(992) as i32;
  let rel = _mm512_sub_epi32(idx, _mm512_set1_epi32(base));
  // SAFETY: `0 <= base <= 992` and `lut_ptr` has 1024 valid entries, so `base..base+32` is in bounds.
  let (t0, t1) = unsafe {
    (
      _mm512_loadu_si512(lut_ptr.add(base as usize).cast()),
      _mm512_loadu_si512(lut_ptr.add(base as usize + 16).cast()),
    )
  };
  _mm512_permutex2var_epi32(t0, rel, t1)
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn linear_lut_core_avx512<const OVER: bool>(dst: &mut [u32], lut: &[u32], row_base: f32, dt: f32, x_start: f32, scale: f32) {
  let mut kf = lane_columns(x_start);
  let t0v = _mm512_set1_ps(row_base);
  let dtv = _mm512_set1_ps(dt);
  let sixteen = _mm512_set1_ps(16.0);
  let scalev = _mm512_set1_ps(scale);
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
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0);
    let half = _mm512_set1_ps(0.5);
    let span16 = 15.0 * dt.abs() * scale;
    let safe_span = (row_base.abs() + max_x * dt.abs()) < 1e4;
    if safe_span && span16 <= 13.5 {
      let thirty_two = _mm512_set1_ps(32.0);
      let mut kf1 = _mm512_add_ps(kf, sixteen);
      if dt >= 0.0 {
        let (chunks32, rem) = dst.as_chunks_mut::<32>();
        for chunk in chunks32 {
          let t0 = _mm512_add_ps(t0v, _mm512_mul_ps(kf, dtv));
          let t1 = _mm512_add_ps(t0v, _mm512_mul_ps(kf1, dtv));
          let tc0 = _mm512_min_ps(_mm512_max_ps(t0, zero), one);
          let tc1 = _mm512_min_ps(_mm512_max_ps(t1, zero), one);
          let idx0 = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc0, scalev), half));
          let idx1 = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc1, scalev), half));
          // (Correctness: `safe_span` and `span16 <= 13.5` give `max_idx - min_idx <= 15`.)
          // SAFETY: `all_finite` checked `lut.len() == 1024`: the only memory precondition of
          // `lut_vpermd_16`/`lut_vpermi2d_16` (window base is clamped inside; any `idx` is in bounds).
          #[allow(unsafe_code)]
          let (s0, s1) = unsafe { (lut_vpermd_16::<true>(lut_ptr, idx0), lut_vpermd_16::<true>(lut_ptr, idx1)) };
          let [c0, c1] = chunk.as_chunks_mut::<16>().0 else { continue };
          if OVER {
            blend_src_over_k255(c0, s0);
            blend_src_over_k255(c1, s1);
          } else {
            store_px(c0, s0);
            store_px(c1, s1);
          }
          kf = _mm512_add_ps(kf, thirty_two);
          kf1 = _mm512_add_ps(kf1, thirty_two);
        }
        if let Some(rem) = rem.first_chunk_mut::<16>() {
          let t = _mm512_add_ps(t0v, _mm512_mul_ps(kf, dtv));
          let tc = _mm512_min_ps(_mm512_max_ps(t, zero), one);
          let idx = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc, scalev), half));
          // SAFETY: `all_finite` checked `lut.len() == 1024`: the only memory precondition of
          // `lut_vpermd_16`/`lut_vpermi2d_16` (window base is clamped inside; any `idx` is in bounds).
          #[allow(unsafe_code)]
          let s = unsafe { lut_vpermd_16::<true>(lut_ptr, idx) };
          if OVER {
            blend_src_over_k255(rem, s);
          } else {
            store_px(rem, s);
          }
        }
      } else {
        let (chunks32, rem) = dst.as_chunks_mut::<32>();
        for chunk in chunks32 {
          let t0 = _mm512_add_ps(t0v, _mm512_mul_ps(kf, dtv));
          let t1 = _mm512_add_ps(t0v, _mm512_mul_ps(kf1, dtv));
          let tc0 = _mm512_min_ps(_mm512_max_ps(t0, zero), one);
          let tc1 = _mm512_min_ps(_mm512_max_ps(t1, zero), one);
          let idx0 = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc0, scalev), half));
          let idx1 = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc1, scalev), half));
          // SAFETY: `all_finite` checked `lut.len() == 1024`: the only memory precondition of
          // `lut_vpermd_16`/`lut_vpermi2d_16` (window base is clamped inside; any `idx` is in bounds).
          #[allow(unsafe_code)]
          let (s0, s1) = unsafe { (lut_vpermd_16::<false>(lut_ptr, idx0), lut_vpermd_16::<false>(lut_ptr, idx1)) };
          let [c0, c1] = chunk.as_chunks_mut::<16>().0 else { continue };
          if OVER {
            blend_src_over_k255(c0, s0);
            blend_src_over_k255(c1, s1);
          } else {
            store_px(c0, s0);
            store_px(c1, s1);
          }
          kf = _mm512_add_ps(kf, thirty_two);
          kf1 = _mm512_add_ps(kf1, thirty_two);
        }
        if let Some(rem) = rem.first_chunk_mut::<16>() {
          let t = _mm512_add_ps(t0v, _mm512_mul_ps(kf, dtv));
          let tc = _mm512_min_ps(_mm512_max_ps(t, zero), one);
          let idx = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc, scalev), half));
          // SAFETY: `all_finite` checked `lut.len() == 1024`: the only memory precondition of
          // `lut_vpermd_16`/`lut_vpermi2d_16` (window base is clamped inside; any `idx` is in bounds).
          #[allow(unsafe_code)]
          let s = unsafe { lut_vpermd_16::<false>(lut_ptr, idx) };
          if OVER {
            blend_src_over_k255(rem, s);
          } else {
            store_px(rem, s);
          }
        }
      }
      return;
    }
    if safe_span && span16 <= 29.5 {
      if dt >= 0.0 {
        for chunk in dst.as_chunks_mut::<16>().0 {
          let t = _mm512_add_ps(t0v, _mm512_mul_ps(kf, dtv));
          let tc = _mm512_min_ps(_mm512_max_ps(t, zero), one);
          let idx = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc, scalev), half));
          // SAFETY: `all_finite` checked `lut.len() == 1024`: the only memory precondition of
          // `lut_vpermi2d_16` (window base clamped inside; any `idx` is in bounds). `safe_span`
          // and `span16 <= 29.5` give `max_idx - min_idx <= 31` (correctness only).
          #[allow(unsafe_code)]
          let s = unsafe { lut_vpermi2d_16::<true>(lut_ptr, idx) };
          if OVER {
            blend_src_over_k255(chunk, s);
          } else {
            store_px(chunk, s);
          }
          kf = _mm512_add_ps(kf, sixteen);
        }
      } else {
        for chunk in dst.as_chunks_mut::<16>().0 {
          let t = _mm512_add_ps(t0v, _mm512_mul_ps(kf, dtv));
          let tc = _mm512_min_ps(_mm512_max_ps(t, zero), one);
          let idx = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc, scalev), half));
          // SAFETY: `all_finite` checked `lut.len() == 1024`: the only memory precondition of
          // `lut_vpermd_16`/`lut_vpermi2d_16` (window base is clamped inside; any `idx` is in bounds).
          #[allow(unsafe_code)]
          let s = unsafe { lut_vpermi2d_16::<false>(lut_ptr, idx) };
          if OVER {
            blend_src_over_k255(chunk, s);
          } else {
            store_px(chunk, s);
          }
          kf = _mm512_add_ps(kf, sixteen);
        }
      }
      return;
    }
    for chunk in dst.as_chunks_mut::<16>().0 {
      let t = _mm512_add_ps(t0v, _mm512_mul_ps(kf, dtv));
      let tc = _mm512_min_ps(_mm512_max_ps(t, zero), one);
      let idx = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc, scalev), half));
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
      kf = _mm512_add_ps(kf, sixteen);
    }
    return;
  }
  let inf = _mm512_set1_ps(f32::INFINITY);
  for chunk in dst.as_chunks_mut::<16>().0 {
    let t = _mm512_add_ps(t0v, _mm512_mul_ps(kf, dtv));
    let finite = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(abs_ps(t), inf);
    let idx = lut_indices(t, finite, scalev);
    if OVER {
      lut_blend_over_k255(chunk, lut, idx);
    } else {
      lut_store(chunk, lut, idx);
    }
    kf = _mm512_add_ps(kf, sixteen);
  }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn linear_lut_fill_avx512(out: &mut [u32], lut: &[u32], row_base: f32, dt: f32, x_start: f32, scale: f32) {
  linear_lut_core_avx512::<false>(out, lut, row_base, dt, x_start, scale);
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn linear_lut_over_avx512(dst: &mut [u32], lut: &[u32], row_base: f32, dt: f32, x_start: f32, scale: f32) {
  linear_lut_core_avx512::<true>(dst, lut, row_base, dt, x_start, scale);
}

/// 16-lane radial gradient LUT fill; mul + add (NOT fma) mirrors the scalar.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn radial_lut_fill_avx512(out: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32, scale: f32) {
  let mut kf = lane_columns(x_start);
  let (dav, dbv) = (_mm512_set1_ps(da), _mm512_set1_ps(db));
  let (ddx0v, ddy0v) = (_mm512_set1_ps(dd0x), _mm512_set1_ps(dd0y));
  let inv_rv = _mm512_set1_ps(inv_r);
  let sixteen = _mm512_set1_ps(16.0);
  let scalev = _mm512_set1_ps(scale);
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
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0);
    let half = _mm512_set1_ps(0.5);
    if db == 0.0 {
      let ddy_sq = _mm512_mul_ps(ddy0v, ddy0v);
      for chunk in out.as_chunks_mut::<16>().0 {
        let ddx = _mm512_add_ps(ddx0v, _mm512_mul_ps(kf, dav));
        let gg = _mm512_add_ps(_mm512_mul_ps(ddx, ddx), ddy_sq);
        let t = _mm512_mul_ps(_mm512_sqrt_ps(gg), inv_rv);
        let tc = _mm512_min_ps(_mm512_max_ps(t, zero), one);
        let idx = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc, scalev), half));
        // SAFETY: `all_finite` checked `lut.len() == 1024` and `0 <= scale <= 1023`; `tc` is
        // clamped to `[0, 1]` (`max_ps(NaN, 0) = 0`), so `tc*scale + 0.5 ∈ [0.5, 1023.5]` and
        // `cvtt` gives every lane in `0..=1023`.
        #[allow(unsafe_code)]
        let s = unsafe { lut_gather_1024(lut_ptr, idx) };
        store_px(chunk, s);
        kf = _mm512_add_ps(kf, sixteen);
      }
      return;
    }
    for chunk in out.as_chunks_mut::<16>().0 {
      let ddx = _mm512_add_ps(ddx0v, _mm512_mul_ps(kf, dav));
      let ddy = _mm512_add_ps(ddy0v, _mm512_mul_ps(kf, dbv));
      let gg = _mm512_add_ps(_mm512_mul_ps(ddx, ddx), _mm512_mul_ps(ddy, ddy));
      let t = _mm512_mul_ps(_mm512_sqrt_ps(gg), inv_rv);
      let tc = _mm512_min_ps(_mm512_max_ps(t, zero), one);
      let idx = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc, scalev), half));
      // SAFETY: `all_finite` checked `lut.len() == 1024` and `0 <= scale <= 1023`; `tc` is
      // clamped to `[0, 1]` (`max_ps(NaN, 0) = 0`), so `tc*scale + 0.5 ∈ [0.5, 1023.5]` and
      // `cvtt` gives every lane in `0..=1023`.
      #[allow(unsafe_code)]
      let s = unsafe { lut_gather_1024(lut_ptr, idx) };
      store_px(chunk, s);
      kf = _mm512_add_ps(kf, sixteen);
    }
    return;
  }
  let inf = _mm512_set1_ps(f32::INFINITY);
  for chunk in out.as_chunks_mut::<16>().0 {
    let ddx = _mm512_add_ps(ddx0v, _mm512_mul_ps(kf, dav));
    let ddy = _mm512_add_ps(ddy0v, _mm512_mul_ps(kf, dbv));
    let gg = _mm512_add_ps(_mm512_mul_ps(ddx, ddx), _mm512_mul_ps(ddy, ddy));
    let t = _mm512_mul_ps(_mm512_sqrt_ps(gg), inv_rv);
    let finite = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(abs_ps(t), inf);
    lut_store(chunk, lut, lut_indices(t, finite, scalev));
    kf = _mm512_add_ps(kf, sixteen);
  }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn radial_lut_over_avx512(dst: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32, scale: f32) {
  let mut kf = lane_columns(x_start);
  let (dav, dbv) = (_mm512_set1_ps(da), _mm512_set1_ps(db));
  let (ddx0v, ddy0v) = (_mm512_set1_ps(dd0x), _mm512_set1_ps(dd0y));
  let inv_rv = _mm512_set1_ps(inv_r);
  let sixteen = _mm512_set1_ps(16.0);
  let scalev = _mm512_set1_ps(scale);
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
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0);
    let half = _mm512_set1_ps(0.5);
    if db == 0.0 {
      let ddy_sq = _mm512_mul_ps(ddy0v, ddy0v);
      for chunk in dst.as_chunks_mut::<16>().0 {
        let ddx = _mm512_add_ps(ddx0v, _mm512_mul_ps(kf, dav));
        let gg = _mm512_add_ps(_mm512_mul_ps(ddx, ddx), ddy_sq);
        let t = _mm512_mul_ps(_mm512_sqrt_ps(gg), inv_rv);
        let tc = _mm512_min_ps(_mm512_max_ps(t, zero), one);
        let idx = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc, scalev), half));
        // SAFETY: `all_finite` checked `lut.len() == 1024` and `0 <= scale <= 1023`; `tc` is
        // clamped to `[0, 1]` (`max_ps(NaN, 0) = 0`), so `tc*scale + 0.5 ∈ [0.5, 1023.5]` and
        // `cvtt` gives every lane in `0..=1023`.
        #[allow(unsafe_code)]
        let s = unsafe { lut_gather_1024(lut_ptr, idx) };
        blend_src_over_k255(chunk, s);
        kf = _mm512_add_ps(kf, sixteen);
      }
      return;
    }
    for chunk in dst.as_chunks_mut::<16>().0 {
      let ddx = _mm512_add_ps(ddx0v, _mm512_mul_ps(kf, dav));
      let ddy = _mm512_add_ps(ddy0v, _mm512_mul_ps(kf, dbv));
      let gg = _mm512_add_ps(_mm512_mul_ps(ddx, ddx), _mm512_mul_ps(ddy, ddy));
      let t = _mm512_mul_ps(_mm512_sqrt_ps(gg), inv_rv);
      let tc = _mm512_min_ps(_mm512_max_ps(t, zero), one);
      let idx = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc, scalev), half));
      // SAFETY: `all_finite` checked `lut.len() == 1024` and `0 <= scale <= 1023`; `tc` is
      // clamped to `[0, 1]` (`max_ps(NaN, 0) = 0`), so `tc*scale + 0.5 ∈ [0.5, 1023.5]` and
      // `cvtt` gives every lane in `0..=1023`.
      #[allow(unsafe_code)]
      let s = unsafe { lut_gather_1024(lut_ptr, idx) };
      blend_src_over_k255(chunk, s);
      kf = _mm512_add_ps(kf, sixteen);
    }
    return;
  }
  let inf = _mm512_set1_ps(f32::INFINITY);
  for chunk in dst.as_chunks_mut::<16>().0 {
    let ddx = _mm512_add_ps(ddx0v, _mm512_mul_ps(kf, dav));
    let ddy = _mm512_add_ps(ddy0v, _mm512_mul_ps(kf, dbv));
    let gg = _mm512_add_ps(_mm512_mul_ps(ddx, ddx), _mm512_mul_ps(ddy, ddy));
    let t = _mm512_mul_ps(_mm512_sqrt_ps(gg), inv_rv);
    let finite = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(abs_ps(t), inf);
    lut_blend_over_k255(chunk, lut, lut_indices(t, finite, scalev));
    kf = _mm512_add_ps(kf, sixteen);
  }
}

/// Horizontal minimum across 16 `i32` lanes.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn min_epi32_512(v: __m512i) -> i32 {
  let lo256 = _mm512_castsi512_si256(v);
  let hi256 = _mm512_extracti64x4_epi64::<1>(v);
  let m256 = _mm256_min_epi32(lo256, hi256);
  let m128 = _mm_min_epi32(_mm256_castsi256_si128(m256), _mm256_extracti128_si256::<1>(m256));
  let m64 = _mm_min_epi32(m128, _mm_shuffle_epi32::<0b01_00_11_10>(m128));
  let m32 = _mm_min_epi32(m64, _mm_shuffle_epi32::<0b10_11_00_01>(m64));
  _mm_cvtsi128_si32(m32)
}

/// Bit-exact 16-lane non-monotonic LUT lookup via single-ZMM `vpermd`.
/// Caller guarantees `lut_ptr` has 1024 valid entries, every lane of `idx` is
/// in `0..1024`, and `max(idx) - min(idx) <= 15`.
///
/// # Safety
/// The CPU must support the AVX-512 set, and `lut_ptr` must be valid for reads
/// of 1024 `u32`. That is the ONLY memory-safety requirement: the window base is
/// clamped inside, and the permute uses only the low 4 bits of each lane, so any
/// `idx` value stays in bounds (the other conditions above are for correctness).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn lut_vpermd_16_any(lut_ptr: *const i32, idx: __m512i) -> __m512i {
  let min_i = min_epi32_512(idx);
  let base = (min_i as u32).min(1008) as i32;
  let rel = _mm512_sub_epi32(idx, _mm512_set1_epi32(base));
  // SAFETY: `0 <= base <= 1008` and `lut_ptr` has 1024 valid entries, so `base..base+16` is in bounds.
  let table = unsafe { _mm512_loadu_si512(lut_ptr.add(base as usize).cast()) };
  _mm512_permutexvar_epi32(rel, table)
}

/// Bit-exact 16-lane non-monotonic LUT lookup via two-ZMM `vpermi2d`.
/// Caller guarantees `lut_ptr` has 1024 valid entries, every lane of `idx` is
/// in `0..1024`, and `max(idx) - min(idx) <= 31`.
///
/// # Safety
/// The CPU must support the AVX-512 set, and `lut_ptr` must be valid for reads
/// of 1024 `u32`. That is the ONLY memory-safety requirement: the window base is
/// clamped inside, and the permute uses only the low 5 bits of each lane, so any
/// `idx` value stays in bounds (the other conditions above are for correctness).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn lut_vpermi2d_16_any(lut_ptr: *const i32, idx: __m512i) -> __m512i {
  let min_i = min_epi32_512(idx);
  let base = (min_i as u32).min(992) as i32;
  let rel = _mm512_sub_epi32(idx, _mm512_set1_epi32(base));
  // SAFETY: `0 <= base <= 992` and `lut_ptr` has 1024 valid entries, so `base..base+32` is in bounds.
  let (t0, t1) = unsafe {
    (
      _mm512_loadu_si512(lut_ptr.add(base as usize).cast()),
      _mm512_loadu_si512(lut_ptr.add(base as usize + 16).cast()),
    )
  };
  _mm512_permutex2var_epi32(t0, rel, t1)
}

/// 16-lane LUT lookup via scalar L1 loads using direct 64-bit register extractions
/// (avoids microcoded `vpgatherdd` and 64B->4B stack store-to-load forwarding stalls on Zen 5).
/// Caller guarantees `lut_ptr` points to 1024 valid `u32` entries.
///
/// # Safety
/// The CPU must support the AVX-512 set, and `lut_ptr` must be valid for reads
/// of 1024 `u32`. Any `idx` is fine: every lane is masked `& 1023` first.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn lut_load_16_scalar(lut_ptr: *const u32, idx: __m512i) -> __m512i {
  let idx_m = _mm512_and_si512(idx, _mm512_set1_epi32(1023));
  // SAFETY: Every lane in `idx_m` is masked to `0..1024`, and caller guarantees `lut_ptr` has 1024 entries.
  unsafe {
    let load4 = |q: __m128i| -> __m128i {
      let a = _mm_cvtsi128_si64(q) as u64;
      let b = _mm_extract_epi64::<1>(q) as u64;
      let p0 = *lut_ptr.add((a as u32) as usize);
      let p1 = *lut_ptr.add((a >> 32) as usize);
      let p2 = *lut_ptr.add((b as u32) as usize);
      let p3 = *lut_ptr.add((b >> 32) as usize);
      let lo = _mm_cvtsi64_si128((u64::from(p0) | (u64::from(p1) << 32)) as i64);
      let hi = _mm_cvtsi64_si128((u64::from(p2) | (u64::from(p3) << 32)) as i64);
      core::arch::x86_64::_mm_unpacklo_epi64(lo, hi)
    };
    let v0 = load4(_mm512_castsi512_si128(idx_m));
    let v1 = load4(_mm512_extracti32x4_epi32::<1>(idx_m));
    let v2 = load4(_mm512_extracti32x4_epi32::<2>(idx_m));
    let v3 = load4(_mm512_extracti32x4_epi32::<3>(idx_m));
    let lo256 = core::arch::x86_64::_mm256_inserti128_si256::<1>(core::arch::x86_64::_mm256_castsi128_si256(v0), v1);
    let hi256 = core::arch::x86_64::_mm256_inserti128_si256::<1>(core::arch::x86_64::_mm256_castsi128_si256(v2), v3);
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo256), hi256)
  }
}

/// 16-lane focal (highlight) radial LUT fill/over core (bit-exact with scalar Horner).
#[inline]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn focal_lut_core_avx512<const OVER: bool>(dst: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32, scale: f32) {
  let mut kf = lane_columns(x_start);
  let (b0, db, d0, d1, d2) = super::focal_row_coefficients(g0x, g0y, sa, sb, dx, dy, a);
  let (b0v, dbv) = (_mm512_set1_ps(b0), _mm512_set1_ps(db));
  let (d0v, d1v, d2v) = (_mm512_set1_ps(d0), _mm512_set1_ps(d1), _mm512_set1_ps(d2));
  let inv2av = _mm512_set1_ps(inv2a);
  let sixteen = _mm512_set1_ps(16.0);
  let zero = _mm512_setzero_ps();
  let scalev = _mm512_set1_ps(scale);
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
    // Every lane has finite `det > 0` and `root = (-b + sqrt(det)) * inv2a >= 0` (`r * root >= 0`),
    // using the identical Horner mul+add protocol as `focal_lut_fill_scalar` and scalar LUT loads
    // (zero validity masks, zero `max_ps_rust`, zero microcoded `vpgatherdd`).
    let lut_u32 = lut.as_ptr();
    let one = _mm512_set1_ps(1.0);
    let half = _mm512_set1_ps(0.5);
    for chunk in dst.as_chunks_mut::<16>().0 {
      let b = _mm512_add_ps(b0v, _mm512_mul_ps(kf, dbv));
      let det = _mm512_add_ps(d0v, _mm512_mul_ps(kf, _mm512_add_ps(d1v, _mm512_mul_ps(kf, d2v))));
      let sq = _mm512_sqrt_ps(det);
      let nb = _mm512_sub_ps(zero, b);
      let root = _mm512_mul_ps(_mm512_add_ps(nb, sq), inv2av);
      let tc = _mm512_min_ps(_mm512_max_ps(root, zero), one);
      let idx = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc, scalev), half));
      // SAFETY: `lut.len() == 1024` and `lut_load_16_scalar` masks every index with `& 1023`.
      #[allow(unsafe_code)]
      let s = unsafe { lut_load_16_scalar(lut_u32, idx) };
      if OVER {
        blend_src_over_k255(chunk, s);
      } else {
        store_px(chunk, s);
      }
      kf = _mm512_add_ps(kf, sixteen);
    }
    return;
  }
  let rv = _mm512_set1_ps(r);
  let inf = _mm512_set1_ps(f32::INFINITY);
  let inv2a_pos = inv2a >= 0.0;
  for chunk in dst.as_chunks_mut::<16>().0 {
    let b = _mm512_add_ps(b0v, _mm512_mul_ps(kf, dbv));
    let det = _mm512_add_ps(d0v, _mm512_mul_ps(kf, _mm512_add_ps(d1v, _mm512_mul_ps(kf, d2v))));
    let sq = _mm512_sqrt_ps(det);
    let nb = _mm512_sub_ps(zero, b);
    let num = if inv2a_pos { _mm512_add_ps(nb, sq) } else { _mm512_sub_ps(nb, sq) };
    let root = _mm512_mul_ps(num, inv2av);
    let valid = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(det, zero) & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(_mm512_mul_ps(rv, root), zero) & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(abs_ps(root), inf);
    let idx = lut_indices(root, valid, scalev);
    if OVER {
      lut_blend_over_k255(chunk, lut, idx);
    } else {
      lut_store(chunk, lut, idx);
    }
    kf = _mm512_add_ps(kf, sixteen);
  }
}

/// 16-lane focal (highlight) radial LUT fill.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn focal_lut_fill_avx512(out: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32, scale: f32) {
  focal_lut_core_avx512::<false>(out, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale);
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn focal_lut_over_avx512(dst: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32, scale: f32) {
  focal_lut_core_avx512::<true>(dst, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale);
}

/// Opaque-source solid fill run detector, 16 pixels/iteration.
///
/// `sa == 255` makes full-coverage pixels exactly the source color; a 64-byte
/// chunk whose bytes are all 0xFF becomes a plain 16-pixel store (`vpmovuswb`
/// layout is [R,G,B,A]*16 == 64 bytes, so the all-255 coverage test exactly
/// matches the stored pattern). Chunks with any AA edge fall back to the exact
/// general kernel, identical to the AVX2/NEON opaque paths.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn fill_span_opaque_avx512(dst: &mut [u32], cov: &[u8], color: u32) {
  let colorv = _mm512_set1_epi32(color as i32);
  let rb_src = (color & 0xff) | ((color >> 16) & 0xff) << 16;
  let ga_src = ((color >> 8) & 0xff) | (255 << 16);
  for (dpx, cpx) in dst.as_chunks_mut::<16>().0.iter_mut().zip(cov.as_chunks::<16>().0) {
    let bits = u128::from_le_bytes(*cpx);
    if bits == u128::MAX {
      store_px(dpx, colorv);
    } else if bits != 0 {
      super::fill_span_opaque_edge_swar(dpx, cpx, color, rb_src, ga_src);
    }
  }
}

/// Uniform premultiplied source-over of one pixel `px` across 16 destination pixels
/// using a single 512-bit AVX-512 store/blend. Caller guarantees `dp` points to
/// 16 writable `u32` pixels.
///
/// # Safety
/// The CPU must support the AVX-512 set (`use_avx512()`), and `dp` must be valid
/// for reads and writes of 16 `u32` with no other live reference to them.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
pub(super) unsafe fn blend_uniform_16_ptr_avx512(dp: *mut u32, px: u32) {
  let sa = px >> 24;
  if sa == 0 {
    return;
  }
  let sv = _mm512_set1_epi32(px as i32);
  let zero = _mm512_setzero_si512();
  let inv1 = _mm512_set1_epi16((256 - sa) as i16);
  // SAFETY: the caller guarantees `dp` points to 16 readable/writable `u32` pixels (64 bytes).
  unsafe {
    if sa == 255 {
      store_ptr(dp.cast(), sv);
      return;
    }
    let d = load_ptr(dp.cast());
    store_ptr(dp.cast(), over_16_inlane_u8(d, sv, inv1, zero));
  }
}

/// 16-pixel-wide AVX-512 exact-1x radial gradient inner loop for pre-scaled
/// `RadialHoisted` spans. Caller guarantees `dp` points to `count16 * 16`
/// writable `u32` pixels and `lut_ptr` points to 1024 valid `u32` entries.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - `dp` must be valid for reads and writes of `count16 * 16` `u32`, with no
///   other live reference to them.
/// - `lut_ptr` must be valid for reads of 1024 `u32` not overlapping `dp`'s range.
///
/// `ctx`/float arguments may hold any value: indices are masked `& 1023`.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
pub(super) unsafe fn radial_span_1x_avx512<const OPAQUE_LUT: bool>(
  mut dp: *mut u32,
  mut count16: usize,
  lut_ptr: *const u32,
  ctx: &super::RadialHoisted,
  row_sx0: f32,
  row_sy0: f32,
  cur_x0: usize,
) {
  let start_col_f = (cur_x0 as i32) as f32;
  let lanes = _mm512_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0);
  let sdav = _mm512_set1_ps(ctx.sda);
  let sdbv = _mm512_set1_ps(ctx.sdb);
  let mut sx_k = _mm512_add_ps(_mm512_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm512_mul_ps(lanes, sdav));
  let step_x = _mm512_set1_ps(16.0 * ctx.sda);
  let mut sy_k = _mm512_add_ps(_mm512_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm512_mul_ps(lanes, sdbv));
  let step_y = _mm512_set1_ps(16.0 * ctx.sdb);
  let sy_sq = _mm512_set1_ps(row_sy0 * row_sy0);
  let max_sv = _mm512_set1_ps(1023.0);
  let half = _mm512_set1_ps(0.5);
  let mask1023 = _mm512_set1_epi32(1023);
  let lut_i32 = lut_ptr.cast::<i32>();
  // SAFETY: invariant `dp + 16*count16 == end of the caller's range`: each iteration
  // touches `[dp, dp+16)` only while `count16 > 0`, then `dp += 16`, `count16 -= 1`.
  // LUT helpers only need the 1024-entry LUT (contract); `idx` is also masked `& 1023`.
  // The temporary `&mut [u32; 16]` is unique: `dp` is the only pointer in use.
  unsafe {
    if ctx.db_zero {
      while count16 > 0 {
        let gg = _mm512_add_ps(_mm512_mul_ps(sx_k, sx_k), sy_sq);
        let sq = _mm512_min_ps(_mm512_sqrt_ps(gg), max_sv);
        let idx = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_add_ps(sq, half)), mask1023);
        sx_k = _mm512_add_ps(sx_k, step_x);
        let sv = if ctx.can_vpermd_16 {
          lut_vpermd_16_any(lut_i32, idx)
        } else if ctx.can_vpermi2d_16 {
          lut_vpermi2d_16_any(lut_i32, idx)
        } else {
          lut_load_16_scalar(lut_ptr, idx)
        };
        if OPAQUE_LUT {
          store_ptr(dp.cast(), sv);
        } else {
          blend_src_over_k255(&mut *dp.cast::<[u32; 16]>(), sv);
        }
        dp = dp.add(16);
        count16 -= 1;
      }
    } else {
      while count16 > 0 {
        let gg = _mm512_add_ps(_mm512_mul_ps(sx_k, sx_k), _mm512_mul_ps(sy_k, sy_k));
        let sq = _mm512_min_ps(_mm512_sqrt_ps(gg), max_sv);
        let idx = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_add_ps(sq, half)), mask1023);
        sx_k = _mm512_add_ps(sx_k, step_x);
        sy_k = _mm512_add_ps(sy_k, step_y);
        let sv = if ctx.can_vpermd_16 {
          lut_vpermd_16_any(lut_i32, idx)
        } else if ctx.can_vpermi2d_16 {
          lut_vpermi2d_16_any(lut_i32, idx)
        } else {
          lut_load_16_scalar(lut_ptr, idx)
        };
        if OPAQUE_LUT {
          store_ptr(dp.cast(), sv);
        } else {
          blend_src_over_k255(&mut *dp.cast::<[u32; 16]>(), sv);
        }
        dp = dp.add(16);
        count16 -= 1;
      }
    }
  }
}

/// Branchless clamp+round of finite pre-scaled LUT coordinate `s` into `0..1024`.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn linear_idx_clamped_512(s: f32) -> usize {
  let sv = _mm_min_ss(_mm_max_ss(_mm_set_ss(s), _mm_setzero_ps()), _mm_set_ss(1023.0));
  (_mm_cvttss_si32(_mm_add_ss(sv, _mm_set_ss(0.5))) as usize) & 1023
}

/// Bit-exact 8-lane monotonic LUT lookup via YMM `vpermd` inside AVX-512 functions.
///
/// # Safety
/// The CPU must support the AVX-512 set, and `lut_ptr` must be valid for reads
/// of 1024 `u32`. That is the ONLY memory-safety requirement: the window base is
/// clamped inside, and the permute uses only the low 3 bits of each lane, so any
/// `idx` value stays in bounds (the other conditions above are for correctness).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn lut_vpermd_8_512<const INCREASING: bool>(lut_ptr: *const i32, idx: __m256i) -> __m256i {
  let min_i = if INCREASING {
    _mm_cvtsi128_si32(_mm256_castsi256_si128(idx))
  } else {
    _mm_extract_epi32::<3>(_mm256_extracti128_si256::<1>(idx))
  };
  let base = (min_i as u32).min(1016) as i32;
  let rel = _mm256_sub_epi32(idx, _mm256_set1_epi32(base));
  // SAFETY: `0 <= base <= 1016` and `lut_ptr` has 1024 valid entries, so `base..base+8` is in bounds.
  let table = unsafe { _mm256_loadu_si256(lut_ptr.add(base as usize).cast()) };
  _mm256_permutevar8x32_epi32(table, rel)
}

/// Evaluates a full-coverage (`cov == 255`) linear gradient span `[x0, x0 + dst.len())`
/// on scanline `y` using precomputed `ctx`, with vectorized AVX-512 smooth-step (`16/8/4/2`)
/// and bit-exact `vpermd`/`vpermi2d` 1x.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`avx2,avx512f,avx512bw,avx512dq,avx512vl` plus
///   implied features; see `use_avx512`).
/// - `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the
///   `as_ptr()` of a live `&[u32; 1024]`), and those entries must not overlap
///   `dst` for the duration of the call.
///
/// Nothing else is required for memory safety: every LUT offset is masked
/// `& 1023` / clamped to `0..=1023` (or goes through a permute helper whose window
/// base is clamped), and every store is bounded by `dst.len()`; `ctx`, the float
/// arguments and the split points may hold any value (NaN/inf included).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn linear_span_full_precomputed_avx512<const OPAQUE_LUT: bool>(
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
  // Exact per-span constant check: only needed when total span delta < 1.5 LUT slots
  // (clamped regions were already split out by `vary_lo..vary_hi`).
  if n >= 4 && ((n as i32) as f32) * ctx.s_dx.abs() < 1.5 {
    let idx0 = linear_idx_clamped_512(row_s0 + (x0 as i32) as f32 * ctx.s_dx);
    let idx1 = linear_idx_clamped_512(row_s0 + ((x0 + n - 1) as i32) as f32 * ctx.s_dx);
    if idx0 == idx1 {
      // SAFETY: `linear_idx_clamped_512` returns a value `& 1023`, inside the 1024-entry LUT.
      let px = unsafe { *lut_ptr.add(idx0) };
      if OPAQUE_LUT {
        fill_u32_local_avx512(dst, px);
      } else {
        over_uniform_local_avx512(dst, px);
      }
      return;
    }
  }
  let mut dp = dst.as_mut_ptr();
  let mut rem = n;
  let mut cur_x0 = x0;
  let mut idx_arr = [0i32; 8];
  // SAFETY: (whole block) with `dp = dst.as_mut_ptr()` the only pointer into `dst`:
  // - Invariant `dp + rem == dst.as_ptr() + n`: each block touches `[dp, dp + B)` only when
  //   `rem >= B` (sub-writes `dp + k*W .. + W` with `k*W + W <= B`, helpers' pixel counts
  //   equal their B), then advances `dp` by B and subtracts B from `rem`.
  // - LUT reads: `*lut_ptr.add(i & 1023)` / `linear_idx_clamped_512` (`& 1023`); permute
  //   helpers only need the 1024-entry LUT; `lut_gather_1024` and `_mm256_i32gather_epi32`
  //   get `idx & 1023`. `idx_arr`/`idx4`/`ps` are local arrays sized for their store/load.
  // - `avx2::*` helpers need AVX2, a subset of this fn's features.
  // - `&mut *dp.cast::<[u32; N]>()`: `rem >= N` there and `dp` is the only live pointer.
  unsafe {
    if ctx.smooth_step == 16 && rem >= 16 {
      if rem >= 128 {
        let mid16 = _mm256_setr_ps(7.5, 23.5, 39.5, 55.5, 71.5, 87.5, 103.5, 119.5);
        let row_s0v = _mm256_set1_ps(row_s0);
        let sdxv = _mm256_set1_ps(ctx.s_dx);
        let mut xf_v = _mm256_add_ps(_mm256_set1_ps((cur_x0 as i32) as f32), mid16);
        let step128 = _mm256_set1_ps(128.0);
        let zero = _mm256_setzero_ps();
        let max_sv = _mm256_set1_ps(1023.0);
        let half = _mm256_set1_ps(0.5);
        while rem >= 128 {
          let s = _mm256_add_ps(row_s0v, _mm256_mul_ps(xf_v, sdxv));
          let sc = _mm256_min_ps(_mm256_max_ps(s, zero), max_sv);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half));
          _mm256_storeu_si256(idx_arr.as_mut_ptr().cast(), idx);
          for (bi, &ki) in idx_arr.iter().enumerate() {
            let px = *lut_ptr.add((ki as usize) & 1023);
            let dst16 = dp.add(bi * 16);
            if OPAQUE_LUT {
              _mm512_storeu_si512(dst16.cast(), _mm512_set1_epi32(px as i32));
            } else {
              blend_uniform_16_ptr_avx512(dst16, px);
            }
          }
          dp = dp.add(128);
          xf_v = _mm256_add_ps(xf_v, step128);
          rem -= 128;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      if rem >= 64 {
        let mid16_4 = _mm_setr_ps(7.5, 23.5, 39.5, 55.5);
        let xf_v = _mm_add_ps(_mm_set1_ps((cur_x0 as i32) as f32), mid16_4);
        let s = _mm_add_ps(_mm_set1_ps(row_s0), _mm_mul_ps(xf_v, _mm_set1_ps(ctx.s_dx)));
        let sc = _mm_min_ps(_mm_max_ps(s, _mm_setzero_ps()), _mm_set1_ps(1023.0));
        let idx = _mm_cvttps_epi32(_mm_add_ps(sc, _mm_set1_ps(0.5)));
        let mut idx4 = [0i32; 4];
        _mm_storeu_si128(idx4.as_mut_ptr().cast(), idx);
        for (bi, &ki) in idx4.iter().enumerate() {
          let px = *lut_ptr.add((ki as usize) & 1023);
          let dst16 = dp.add(bi * 16);
          if OPAQUE_LUT {
            _mm512_storeu_si512(dst16.cast(), _mm512_set1_epi32(px as i32));
          } else {
            blend_uniform_16_ptr_avx512(dst16, px);
          }
        }
        dp = dp.add(64);
        rem -= 64;
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      let mut s = row_s0 + ((cur_x0 as i32) as f32 + 7.5) * ctx.s_dx;
      let s_step = 16.0 * ctx.s_dx;
      while rem >= 16 {
        let px = *lut_ptr.add(linear_idx_clamped_512(s));
        if OPAQUE_LUT {
          _mm512_storeu_si512(dp.cast(), _mm512_set1_epi32(px as i32));
        } else {
          blend_uniform_16_ptr_avx512(dp, px);
        }
        dp = dp.add(16);
        s += s_step;
        rem -= 16;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    if ctx.smooth_step >= 8 && rem >= 8 {
      if rem >= 64 {
        let mid8 = _mm256_setr_ps(3.5, 11.5, 19.5, 27.5, 35.5, 43.5, 51.5, 59.5);
        let row_s0v = _mm256_set1_ps(row_s0);
        let sdxv = _mm256_set1_ps(ctx.s_dx);
        let mut xf_v = _mm256_add_ps(_mm256_set1_ps((cur_x0 as i32) as f32), mid8);
        let step64 = _mm256_set1_ps(64.0);
        let zero = _mm256_setzero_ps();
        let max_sv = _mm256_set1_ps(1023.0);
        let half = _mm256_set1_ps(0.5);
        while rem >= 64 {
          let s = _mm256_add_ps(row_s0v, _mm256_mul_ps(xf_v, sdxv));
          let sc = _mm256_min_ps(_mm256_max_ps(s, zero), max_sv);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half));
          emit_8x_8_avx512::<OPAQUE_LUT>(dp, lut_ptr, idx);
          dp = dp.add(64);
          xf_v = _mm256_add_ps(xf_v, step64);
          rem -= 64;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      let mut s = row_s0 + ((cur_x0 as i32) as f32 + 3.5) * ctx.s_dx;
      let s_step8 = 8.0 * ctx.s_dx;
      let s_step16 = 16.0 * ctx.s_dx;
      while rem >= 16 {
        let p0 = *lut_ptr.add(linear_idx_clamped_512(s));
        let p1 = *lut_ptr.add(linear_idx_clamped_512(s + s_step8));
        emit_8x_pair_avx512::<OPAQUE_LUT>(dp, p0, p1);
        dp = dp.add(16);
        s += s_step16;
        rem -= 16;
      }
      if rem >= 8 {
        let px = *lut_ptr.add(linear_idx_clamped_512(s));
        if OPAQUE_LUT {
          _mm256_storeu_si256(dp.cast(), _mm256_set1_epi32(px as i32));
        } else {
          super::avx2::blend_uniform_8_ptr_avx2(dp, px);
        }
        dp = dp.add(8);
        rem -= 8;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    if ctx.smooth_step >= 4 && rem >= 4 {
      if rem >= 32 {
        let dup4 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        let mid4 = _mm256_setr_ps(1.5, 5.5, 9.5, 13.5, 17.5, 21.5, 25.5, 29.5);
        let row_s0v = _mm256_set1_ps(row_s0);
        let sdxv = _mm256_set1_ps(ctx.s_dx);
        let mut xf_v = _mm256_add_ps(_mm256_set1_ps((cur_x0 as i32) as f32), mid4);
        let step32 = _mm256_set1_ps(32.0);
        let zero = _mm256_setzero_ps();
        let max_sv = _mm256_set1_ps(1023.0);
        let half = _mm256_set1_ps(0.5);
        while rem >= 32 {
          let s = _mm256_add_ps(row_s0v, _mm256_mul_ps(xf_v, sdxv));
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
          emit_4x_quad_avx512::<OPAQUE_LUT>(dp, p0, p1, p2, p3, dup4);
          emit_4x_quad_avx512::<OPAQUE_LUT>(dp.add(16), p4, p5, p6, p7, dup4);
          dp = dp.add(32);
          xf_v = _mm256_add_ps(xf_v, step32);
          rem -= 32;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      if rem >= 16 {
        let dup4 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        let mid4_4 = _mm_setr_ps(1.5, 5.5, 9.5, 13.5);
        let xf_v = _mm_add_ps(_mm_set1_ps((cur_x0 as i32) as f32), mid4_4);
        let s = _mm_add_ps(_mm_set1_ps(row_s0), _mm_mul_ps(xf_v, _mm_set1_ps(ctx.s_dx)));
        let sc = _mm_min_ps(_mm_max_ps(s, _mm_setzero_ps()), _mm_set1_ps(1023.0));
        let idx = _mm_cvttps_epi32(_mm_add_ps(sc, _mm_set1_ps(0.5)));
        let mut idx4 = [0i32; 4];
        _mm_storeu_si128(idx4.as_mut_ptr().cast(), idx);
        let p0 = *lut_ptr.add((idx4[0] as usize) & 1023);
        let p1 = *lut_ptr.add((idx4[1] as usize) & 1023);
        let p2 = *lut_ptr.add((idx4[2] as usize) & 1023);
        let p3 = *lut_ptr.add((idx4[3] as usize) & 1023);
        emit_4x_quad_avx512::<OPAQUE_LUT>(dp, p0, p1, p2, p3, dup4);
        dp = dp.add(16);
        rem -= 16;
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      let mut s = row_s0 + ((cur_x0 as i32) as f32 + 1.5) * ctx.s_dx;
      let s_step4 = 4.0 * ctx.s_dx;
      while rem >= 4 {
        let px = *lut_ptr.add(linear_idx_clamped_512(s));
        if OPAQUE_LUT {
          _mm_storeu_si128(dp.cast(), _mm_set1_epi32(px as i32));
        } else {
          super::avx2::blend_uniform_4_ptr_sse2(dp, px);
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
    if ctx.smooth_step >= 2 && rem >= 4 {
      if rem >= 16 {
        let dup2 = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
        let mid2 = _mm256_setr_ps(0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5);
        let row_s0v = _mm256_set1_ps(row_s0);
        let sdxv = _mm256_set1_ps(ctx.s_dx);
        let mut xf_v = _mm256_add_ps(_mm256_set1_ps((cur_x0 as i32) as f32), mid2);
        let step16 = _mm256_set1_ps(16.0);
        let zero = _mm256_setzero_ps();
        let max_sv = _mm256_set1_ps(1023.0);
        let half = _mm256_set1_ps(0.5);
        let lut_i32 = lut_ptr.cast::<i32>();
        let can_vperm2 = ctx.can_vpermd_16;
        while rem >= 16 {
          let s = _mm256_add_ps(row_s0v, _mm256_mul_ps(xf_v, sdxv));
          let sc = _mm256_min_ps(_mm256_max_ps(s, zero), max_sv);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half));
          let s8 = if can_vperm2 && 14.0 * ctx.s_dx.abs() <= 5.5 {
            if ctx.s_dx >= 0.0 {
              lut_vpermd_8_512::<true>(lut_i32, idx)
            } else {
              lut_vpermd_8_512::<false>(lut_i32, idx)
            }
          } else {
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
          let sv = _mm512_permutexvar_epi32(dup2, _mm512_castsi256_si512(s8));
          if OPAQUE_LUT {
            store_ptr(dp.cast(), sv);
          } else {
            blend_src_over_k255(&mut *dp.cast::<[u32; 16]>(), sv);
          }
          dp = dp.add(16);
          xf_v = _mm256_add_ps(xf_v, step16);
          rem -= 16;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      if OPAQUE_LUT {
        let mut xf_mid = (cur_x0 as i32) as f32 + 0.5;
        while rem >= 4 {
          let p0 = *lut_ptr.add(linear_idx_clamped_512(row_s0 + xf_mid * ctx.s_dx)) as i32;
          let p1 = *lut_ptr.add(linear_idx_clamped_512(row_s0 + (xf_mid + 2.0) * ctx.s_dx)) as i32;
          _mm_storeu_si128(dp.cast(), _mm_setr_epi32(p0, p0, p1, p1));
          dp = dp.add(4);
          xf_mid += 4.0;
          rem -= 4;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
    }
    // Exact 1x 16-wide AVX-512 with `vpermd` / `vpermi2d` / `lut_gather_1024`.
    if rem >= 16 {
      let mut kf = lane_columns((cur_x0 as i32) as f32);
      let row_s0v = _mm512_set1_ps(row_s0);
      let sdxv = _mm512_set1_ps(ctx.s_dx);
      let sixteen = _mm512_set1_ps(16.0);
      let zero = _mm512_setzero_ps();
      let max_sv = _mm512_set1_ps(1023.0);
      let half = _mm512_set1_ps(0.5);
      let lut_i32 = lut_ptr.cast::<i32>();
      if ctx.can_vpermd_16 {
        let thirty_two = _mm512_set1_ps(32.0);
        let mut kf1 = _mm512_add_ps(kf, sixteen);
        if ctx.s_dx >= 0.0 {
          while rem >= 32 {
            let s0 = _mm512_add_ps(row_s0v, _mm512_mul_ps(kf, sdxv));
            let s1 = _mm512_add_ps(row_s0v, _mm512_mul_ps(kf1, sdxv));
            let sc0 = _mm512_min_ps(_mm512_max_ps(s0, zero), max_sv);
            let sc1 = _mm512_min_ps(_mm512_max_ps(s1, zero), max_sv);
            let idx0 = _mm512_cvttps_epi32(_mm512_add_ps(sc0, half));
            let idx1 = _mm512_cvttps_epi32(_mm512_add_ps(sc1, half));
            let sv0 = lut_vpermd_16::<true>(lut_i32, idx0);
            let sv1 = lut_vpermd_16::<true>(lut_i32, idx1);
            if OPAQUE_LUT {
              store_ptr(dp.cast(), sv0);
              store_ptr(dp.add(16).cast(), sv1);
            } else {
              blend_src_over_k255(&mut *dp.cast::<[u32; 16]>(), sv0);
              blend_src_over_k255(&mut *dp.add(16).cast::<[u32; 16]>(), sv1);
            }
            dp = dp.add(32);
            kf = _mm512_add_ps(kf, thirty_two);
            kf1 = _mm512_add_ps(kf1, thirty_two);
            rem -= 32;
          }
          if rem >= 16 {
            let s = _mm512_add_ps(row_s0v, _mm512_mul_ps(kf, sdxv));
            let sc = _mm512_min_ps(_mm512_max_ps(s, zero), max_sv);
            let idx = _mm512_cvttps_epi32(_mm512_add_ps(sc, half));
            let sv = lut_vpermd_16::<true>(lut_i32, idx);
            if OPAQUE_LUT {
              store_ptr(dp.cast(), sv);
            } else {
              blend_src_over_k255(&mut *dp.cast::<[u32; 16]>(), sv);
            }
            dp = dp.add(16);
            rem -= 16;
          }
        } else {
          while rem >= 32 {
            let s0 = _mm512_add_ps(row_s0v, _mm512_mul_ps(kf, sdxv));
            let s1 = _mm512_add_ps(row_s0v, _mm512_mul_ps(kf1, sdxv));
            let sc0 = _mm512_min_ps(_mm512_max_ps(s0, zero), max_sv);
            let sc1 = _mm512_min_ps(_mm512_max_ps(s1, zero), max_sv);
            let idx0 = _mm512_cvttps_epi32(_mm512_add_ps(sc0, half));
            let idx1 = _mm512_cvttps_epi32(_mm512_add_ps(sc1, half));
            let sv0 = lut_vpermd_16::<false>(lut_i32, idx0);
            let sv1 = lut_vpermd_16::<false>(lut_i32, idx1);
            if OPAQUE_LUT {
              store_ptr(dp.cast(), sv0);
              store_ptr(dp.add(16).cast(), sv1);
            } else {
              blend_src_over_k255(&mut *dp.cast::<[u32; 16]>(), sv0);
              blend_src_over_k255(&mut *dp.add(16).cast::<[u32; 16]>(), sv1);
            }
            dp = dp.add(32);
            kf = _mm512_add_ps(kf, thirty_two);
            kf1 = _mm512_add_ps(kf1, thirty_two);
            rem -= 32;
          }
          if rem >= 16 {
            let s = _mm512_add_ps(row_s0v, _mm512_mul_ps(kf, sdxv));
            let sc = _mm512_min_ps(_mm512_max_ps(s, zero), max_sv);
            let idx = _mm512_cvttps_epi32(_mm512_add_ps(sc, half));
            let sv = lut_vpermd_16::<false>(lut_i32, idx);
            if OPAQUE_LUT {
              store_ptr(dp.cast(), sv);
            } else {
              blend_src_over_k255(&mut *dp.cast::<[u32; 16]>(), sv);
            }
            dp = dp.add(16);
            rem -= 16;
          }
        }
      } else if ctx.can_vpermi2d_16 {
        if ctx.s_dx >= 0.0 {
          while rem >= 16 {
            let s = _mm512_add_ps(row_s0v, _mm512_mul_ps(kf, sdxv));
            let sc = _mm512_min_ps(_mm512_max_ps(s, zero), max_sv);
            let idx = _mm512_cvttps_epi32(_mm512_add_ps(sc, half));
            let sv = lut_vpermi2d_16::<true>(lut_i32, idx);
            if OPAQUE_LUT {
              store_ptr(dp.cast(), sv);
            } else {
              blend_src_over_k255(&mut *dp.cast::<[u32; 16]>(), sv);
            }
            dp = dp.add(16);
            kf = _mm512_add_ps(kf, sixteen);
            rem -= 16;
          }
        } else {
          while rem >= 16 {
            let s = _mm512_add_ps(row_s0v, _mm512_mul_ps(kf, sdxv));
            let sc = _mm512_min_ps(_mm512_max_ps(s, zero), max_sv);
            let idx = _mm512_cvttps_epi32(_mm512_add_ps(sc, half));
            let sv = lut_vpermi2d_16::<false>(lut_i32, idx);
            if OPAQUE_LUT {
              store_ptr(dp.cast(), sv);
            } else {
              blend_src_over_k255(&mut *dp.cast::<[u32; 16]>(), sv);
            }
            dp = dp.add(16);
            kf = _mm512_add_ps(kf, sixteen);
            rem -= 16;
          }
        }
      } else {
        let mask1023 = _mm512_set1_epi32(1023);
        while rem >= 16 {
          let s = _mm512_add_ps(row_s0v, _mm512_mul_ps(kf, sdxv));
          let sc = _mm512_min_ps(_mm512_max_ps(s, zero), max_sv);
          let idx = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_add_ps(sc, half)), mask1023);
          let sv = lut_gather_1024(lut_i32, idx);
          if OPAQUE_LUT {
            store_ptr(dp.cast(), sv);
          } else {
            blend_src_over_k255(&mut *dp.cast::<[u32; 16]>(), sv);
          }
          dp = dp.add(16);
          kf = _mm512_add_ps(kf, sixteen);
          rem -= 16;
        }
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    // 8-wide exact-1x AVX2 tail (critical for 8..15px gradient strokes!).
    if rem >= 8 {
      let lanes8 = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
      let kf = _mm256_add_ps(_mm256_set1_ps((cur_x0 as i32) as f32), lanes8);
      let s = _mm256_add_ps(_mm256_set1_ps(row_s0), _mm256_mul_ps(kf, _mm256_set1_ps(ctx.s_dx)));
      let sc = _mm256_min_ps(_mm256_max_ps(s, _mm256_setzero_ps()), _mm256_set1_ps(1023.0));
      let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, _mm256_set1_ps(0.5)));
      let lut_i32 = lut_ptr.cast::<i32>();
      let sv = if ctx.can_vpermd_8 {
        if ctx.s_dx >= 0.0 {
          lut_vpermd_8_512::<true>(lut_i32, idx)
        } else {
          lut_vpermd_8_512::<false>(lut_i32, idx)
        }
      } else {
        _mm256_i32gather_epi32::<4>(lut_i32, _mm256_and_si256(idx, _mm256_set1_epi32(1023)))
      };
      if OPAQUE_LUT {
        _mm256_storeu_si256(dp.cast(), sv);
      } else {
        blend_src_over_k255_8_512(&mut *dp.cast::<[u32; 8]>(), sv);
      }
      dp = dp.add(8);
      rem -= 8;
      cur_x0 += 8;
    }
    let mut col = cur_x0;
    while rem > 0 {
      let src = *lut_ptr.add(linear_idx_clamped_512(row_s0 + (col as i32) as f32 * ctx.s_dx));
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

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn blend_src_over_k255_8_512(dpx: &mut [u32; 8], s: __m256i) {
  if _mm256_testz_si256(s, s) != 0 {
    return;
  }
  let alpha_mask = _mm256_set1_epi32(0xff00_0000u32 as i32);
  if _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(s, alpha_mask), alpha_mask)) == -1 {
    // SAFETY: `dpx` has 8 writable `u32`s.
    #[allow(unsafe_code)]
    unsafe {
      _mm256_storeu_si256(dpx.as_mut_ptr().cast(), s);
    }
    return;
  }
  // SAFETY: `dpx` has 8 readable/writable `u32`s.
  #[allow(unsafe_code)]
  unsafe {
    let full = _mm256_set1_epi16(255);
    let d = _mm256_loadu_si256(dpx.as_ptr().cast());
    let d_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(d));
    let d_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(d));
    let s_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s));
    let s_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(s));
    let sa_lo = _mm256_shufflehi_epi16::<0xff>(_mm256_shufflelo_epi16::<0xff>(s_lo));
    let sa_hi = _mm256_shufflehi_epi16::<0xff>(_mm256_shufflelo_epi16::<0xff>(s_hi));
    let inv_lo = _mm256_add_epi16(_mm256_sub_epi16(full, sa_lo), _mm256_set1_epi16(1));
    let inv_hi = _mm256_add_epi16(_mm256_sub_epi16(full, sa_hi), _mm256_set1_epi16(1));
    let o_lo = _mm256_add_epi16(s_lo, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_lo, inv_lo)));
    let o_hi = _mm256_add_epi16(s_hi, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_hi, inv_hi)));
    let packed = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(o_lo, o_hi));
    _mm256_storeu_si256(dpx.as_mut_ptr().cast(), packed);
  }
}

/// Full-coverage linear span with an explicit `[vary_lo, vary_hi)` window.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`avx2,avx512f,avx512bw,avx512dq,avx512vl` plus
///   implied features; see `use_avx512`).
/// - `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the
///   `as_ptr()` of a live `&[u32; 1024]`), and those entries must not overlap
///   `dst_span` for the duration of the call.
///
/// Nothing else is required for memory safety: every LUT offset is masked
/// `& 1023` / clamped to `0..=1023` (or goes through a permute helper whose window
/// base is clamped), and every store is bounded by `dst_span.len()`; `ctx`, the float
/// arguments and the split points may hold any value (NaN/inf included).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
pub(crate) unsafe fn linear_span_full_vary_avx512<const OPAQUE_LUT: bool>(
  dst_span: &mut [u32],
  lut_ptr: *const u32,
  ctx: &super::LinearHoisted,
  row_s0: f32,
  x0: usize,
  vary_lo: usize,
  vary_hi: usize,
) {
  let len = dst_span.len();
  let x1 = x0 + len;
  let in_lo = vary_lo.max(x0).min(x1) - x0;
  let in_hi = vary_hi.max(x0).min(x1) - x0;
  if in_lo == len {
    if OPAQUE_LUT {
      fill_u32_local_avx512(dst_span, ctx.pre_px);
    } else {
      over_uniform_local_avx512(dst_span, ctx.pre_px);
    }
    return;
  }
  if in_hi == 0 {
    if OPAQUE_LUT {
      fill_u32_local_avx512(dst_span, ctx.post_px);
    } else {
      over_uniform_local_avx512(dst_span, ctx.post_px);
    }
    return;
  }
  let (left, rest) = dst_span.split_at_mut(in_lo);
  let (mid, right) = rest.split_at_mut(in_hi - in_lo);
  if !left.is_empty() {
    if OPAQUE_LUT {
      fill_u32_local_avx512(left, ctx.pre_px);
    } else {
      over_uniform_local_avx512(left, ctx.pre_px);
    }
  }
  if !right.is_empty() {
    if OPAQUE_LUT {
      fill_u32_local_avx512(right, ctx.post_px);
    } else {
      over_uniform_local_avx512(right, ctx.post_px);
    }
  }
  if !mid.is_empty() {
    // SAFETY: `mid` is a checked sub-slice of `dst_span`; LUT + CPU features from this fn's contract.
    unsafe {
      linear_span_full_precomputed_avx512::<OPAQUE_LUT>(mid, lut_ptr, ctx, row_s0, x0 + in_lo);
    }
  }
}

/// Single-pixel partial-coverage premultiplied source-over in 128-bit XMM (11 insns
/// vs 34 scalar SWAR insns, 100% bit-exact, branchless on `*d == 0`).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn blend_partial_px_xmm_512(d: &mut u32, src: u32, cov: u8) {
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
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn blend_linear_partial_px_s_512(d: &mut u32, cov: u8, s: f32, lut: &[u32; 1024]) {
  let src = lut[linear_idx_clamped_512(s)];
  blend_partial_px_xmm_512(d, src, cov);
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn blend_linear_partial_px_512<const OPAQUE_LUT: bool>(d: &mut u32, covu: u32, col: usize, row_s0: f32, ctx: &super::LinearHoisted, lut: &[u32; 1024]) {
  blend_linear_partial_px_s_512(d, covu as u8, row_s0 + (col as i32) as f32 * ctx.s_dx, lut);
}

/// Out-of-line cold helper for wide (`len >= 16`) partial-coverage linear spans so the
/// hot 1–15px AA-edge path never allocates a 1 KB stack buffer.
/// Safe for every argument (AVX-512 `target_feature` only): the LUT is a `&[u32; 1024]`.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
fn blend_linear_partial_wide_avx512(
  dst_span: &mut [u32],
  cov: u8,
  x0: usize,
  row_s0: f32,
  vary_lo: usize,
  vary_hi: usize,
  ctx: &super::LinearHoisted,
  lut: &[u32; 1024],
) {
  let mut tmp = [0u32; 256];
  let lut_ptr = lut.as_ptr();
  let len = dst_span.len();
  let mut off = 0usize;
  while off < len {
    let chunk = (len - off).min(tmp.len());
    // SAFETY: the AVX-512 set is enabled on this fn; `lut_ptr = lut.as_ptr()` of a
    // `&[u32; 1024]`; the destination is the local `tmp`, disjoint from `lut`.
    unsafe {
      linear_span_full_vary_avx512::<true>(&mut tmp[..chunk], lut_ptr, ctx, row_s0, x0 + off, vary_lo, vary_hi);
    }
    super::composite_over_span(&mut dst_span[off..off + chunk], &tmp[..chunk], u32::from(cov));
    off += chunk;
  }
}

/// Partial-coverage linear span. Safe for every argument (AVX-512 `target_feature` only).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
fn blend_linear_partial_vary_avx512<const OPAQUE_LUT: bool>(
  dst_span: &mut [u32],
  cov: u8,
  x0: usize,
  row_s0: f32,
  vary_lo: usize,
  vary_hi: usize,
  ctx: &super::LinearHoisted,
  lut: &[u32; 1024],
) {
  let len = dst_span.len();
  if len == 1 {
    let src = if x0 < vary_lo {
      ctx.pre_px
    } else if x0 >= vary_hi {
      ctx.post_px
    } else {
      lut[linear_idx_clamped_512(row_s0 + (x0 as i32) as f32 * ctx.s_dx)]
    };
    blend_partial_px_xmm_512(&mut dst_span[0], src, cov);
    return;
  }
  let x1 = x0 + len;
  if x1 <= vary_lo {
    let scaled = super::src_px_premult(cov, ctx.pre_px);
    if scaled != 0 {
      over_uniform_local_avx512(dst_span, scaled);
    }
    return;
  }
  if x0 >= vary_hi {
    let scaled = super::src_px_premult(cov, ctx.post_px);
    if scaled != 0 {
      over_uniform_local_avx512(dst_span, scaled);
    }
    return;
  }
  if len >= 4 && ((len as i32) as f32) * ctx.s_dx.abs() < 1.5 {
    let idx0 = linear_idx_clamped_512(row_s0 + (x0 as i32) as f32 * ctx.s_dx);
    let idx1 = linear_idx_clamped_512(row_s0 + ((x0 + len - 1) as i32) as f32 * ctx.s_dx);
    if idx0 == idx1 {
      let scaled = super::src_px_premult(cov, lut[idx0]);
      if scaled != 0 {
        over_uniform_local_avx512(dst_span, scaled);
      }
      return;
    }
  }
  if len >= 16 {
    blend_linear_partial_wide_avx512(dst_span, cov, x0, row_s0, vary_lo, vary_hi, ctx, lut);
  } else {
    let mut s = row_s0 + (x0 as i32) as f32 * ctx.s_dx;
    let s_dx = ctx.s_dx;
    for d in dst_span.iter_mut() {
      blend_linear_partial_px_s_512(d, cov, s, lut);
      s += s_dx;
    }
  }
}

/// Evaluates one scanline's Mode-S linear gradient spans on x86_64 AVX-512 using precomputed `ctx`.
/// Hoists `LinearRowPlan` dispatch outside the per-span loop so uniform/vertical rows run
/// with zero floating-point work.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_row_spans_avx512<const OPAQUE_LUT: bool>(
  row_px: &mut [u32],
  row_spans: &[crate::cells::RowSpan],
  y: usize,
  lut: &[u32; 1024],
  ctx: &super::LinearHoisted,
) {
  let w = row_px.len();
  let yf = (y as i32) as f32 + 0.5;
  let row_s0 = ctx.s_base0 + ctx.s_dy * yf;
  match ctx.row_plan(w, row_s0, lut) {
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
            fill_u32_local_avx512(dst_span, px);
          } else {
            over_uniform_local_avx512(dst_span, px);
          }
        } else {
          let scaled = super::src_px_premult(cov, px);
          if scaled != 0 {
            if len == 1 {
              super::over_px_k255(&mut dst_span[0], scaled);
            } else {
              over_uniform_local_avx512(dst_span, scaled);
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
            lut[linear_idx_clamped_512(row_s0 + (x0 as i32) as f32 * s_dx)]
          };
          if cov == 255 {
            if OPAQUE_LUT {
              *d = src;
            } else {
              super::over_px_k255(d, src);
            }
          } else {
            blend_partial_px_xmm_512(d, src, cov);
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
              let src = lut[linear_idx_clamped_512(s)];
              if OPAQUE_LUT {
                *d = src;
              } else {
                super::over_px_k255(d, src);
              }
              s += s_dx;
            }
          } else {
            // SAFETY: the AVX-512 set is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`
            // (1024 readable entries); the destination is a checked sub-slice of a distinct `&mut`
            // buffer, so it cannot overlap `lut`.
            // SAFETY: the AVX-512 set is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`
            // (1024 readable entries); the destination is a checked sub-slice of a distinct `&mut`
            // buffer, so it cannot overlap `lut`.
            #[allow(unsafe_code)]
            unsafe {
              linear_span_full_vary_avx512::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi);
            }
          }
        } else {
          blend_linear_partial_vary_avx512::<OPAQUE_LUT>(dst_span, cov, x0, row_s0, vary_lo, vary_hi, ctx, lut);
        }
      }
    }
  }
}

/// Hoisted per-shape `PlaneData::Spans` linear gradient replay on x86_64 AVX-512.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_spans_linear_avx512(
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
    match plan {
      super::LinearRowPlan::Skip => {}
      super::LinearRowPlan::Uniform(px) => {
        if cov == 255 {
          if opaque_lut {
            fill_u32_local_avx512(dst_span, px);
          } else {
            over_uniform_local_avx512(dst_span, px);
          }
        } else {
          let scaled = super::src_px_premult(cov, px);
          if scaled != 0 {
            if len == 1 {
              super::over_px_k255(&mut dst_span[0], scaled);
            } else {
              over_uniform_local_avx512(dst_span, scaled);
            }
          }
        }
      }
      super::LinearRowPlan::Vary { vary_lo, vary_hi } => {
        if len == 1 {
          let src = if x0 < vary_lo {
            ctx.pre_px
          } else if x0 >= vary_hi {
            ctx.post_px
          } else {
            lut[linear_idx_clamped_512(row_s0 + (x0 as i32) as f32 * ctx.s_dx)]
          };
          let d = &mut dst_span[0];
          if cov == 255 {
            if opaque_lut {
              *d = src;
            } else {
              super::over_px_k255(d, src);
            }
          } else {
            blend_partial_px_xmm_512(d, src, cov);
          }
        } else if cov == 255 {
          if len <= 4 {
            let mut s = row_s0 + (x0 as i32) as f32 * ctx.s_dx;
            let s_dx = ctx.s_dx;
            for d in dst_span.iter_mut() {
              let src = lut[linear_idx_clamped_512(s)];
              if opaque_lut {
                *d = src;
              } else {
                super::over_px_k255(d, src);
              }
              s += s_dx;
            }
          } else {
            // SAFETY: the AVX-512 set is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`
            // (1024 readable entries); the destination is a checked sub-slice of a distinct `&mut`
            // buffer, so it cannot overlap `lut`.
            #[allow(unsafe_code)]
            unsafe {
              if opaque_lut { linear_span_full_vary_avx512::<true>(dst_span, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi); } else { linear_span_full_vary_avx512::<false>(dst_span, lut_ptr, ctx, row_s0, x0, vary_lo, vary_hi); }
            }
          }
        } else {
          if opaque_lut { blend_linear_partial_vary_avx512::<true>(dst_span, cov, x0, row_s0, vary_lo, vary_hi, ctx, lut); } else { blend_linear_partial_vary_avx512::<false>(dst_span, cov, x0, row_s0, vary_lo, vary_hi, ctx, lut); }
        }
      }
    }
  }
  (min_x, max_x_out, min_y, max_y_out)
}

/// Replays all cached coverage rows (`PlaneData::Cov`) for a linear gradient on x86_64 AVX-512.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_cov_rows_linear_avx512(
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
        match plan {
          super::LinearRowPlan::Skip => {}
          super::LinearRowPlan::Uniform(px) => {
            if opaque_lut {
              super::fill_u32_fast(&mut dst_row[start..i], px);
            } else {
              super::over_uniform_premultiplied(&mut dst_row[start..i], px);
            }
          }
          super::LinearRowPlan::Vary { vary_lo, vary_hi } => {
            // SAFETY: the AVX-512 set is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`
            // (1024 readable entries); the destination is a checked sub-slice of a distinct `&mut`
            // buffer, so it cannot overlap `lut`.
            #[allow(unsafe_code)]
            unsafe {
              if opaque_lut { linear_span_full_vary_avx512::<true>(&mut dst_row[start..i], lut_ptr, ctx, row_s0, x0 + start, vary_lo, vary_hi); } else { linear_span_full_vary_avx512::<false>(&mut dst_row[start..i], lut_ptr, ctx, row_s0, x0 + start, vary_lo, vary_hi); }
            }
          }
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
        _ => if opaque_lut { blend_linear_partial_px_512::<true>(&mut dst_row[i], u32::from(c), x0 + i, row_s0, ctx, lut) } else { blend_linear_partial_px_512::<false>(&mut dst_row[i], u32::from(c), x0 + i, row_s0, ctx, lut) },
      }
      i += 1;
    }
  }
  (min_x, max_x_out, min_y, max_y_out)
}

/// 16-pixel-wide AVX-512 hoisted row compositor with fused source clear (`CLEAR = true`)
/// and const-generic `FULL_OP` (`opacity == 255`), zero cross-lane shuffles, and masked tails.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - `dst_base` must be valid for reads and writes of `dst_len` `u32`.
/// - `src_base` must be valid for reads of `src_len` `u32`.
/// - If `CLEAR`, `src_clear_base` must be valid for writes of `src_len` `u32` and
///   `src_base` must be derived from it (same address and provenance) so the clears
///   do not invalidate the read pointer. If `!CLEAR` it is never used.
/// - The `dst` range must not overlap the `src` range, and no other reference to
///   either may be live during the call.
/// - `FULL_OP` must only be `true` when `opacity == 255` (correctness, not safety).
///
/// Row/column arithmetic is bounds-checked inside (see the block comment).
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn composite_over_rows_impl_avx512<const CLEAR: bool, const FULL_OP: bool>(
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
  let c256 = _mm512_set1_epi16(256);
  let kq = _mm512_set1_epi16(k as i16);
  let alpha_mask = _mm512_set1_epi32(0xff00_0000u32 as i32);
  let zero = _mm512_setzero_si512();
  let zero256 = _mm512_castsi512_si256(zero);

  // SAFETY: for each row, `y < max_rows <= src_len / width` so `row_off + width <= src_len`
  // (no overflow), `x0 < x1 <= width`, and `row_hi <= src_len` is re-checked; so
  // `[row_lo, row_hi)` is inside `src` (reads via `sp`, clears via `cp` /
  // `from_raw_parts_mut(src_clear_base + row_lo, rem)`). `dp` is only formed when `do_comp`,
  // which requires `row_hi <= dst_len`. Full-width loops touch `[p, p+16)` only while
  // `rem >= 16`, then advance every pointer by 16. Tails have `1 <= rem <= 15`: the masks
  // `(1 << rem) - 1` (and `nz ⊆` that mask) enable only lanes `< rem`, and AVX-512 masked
  // loads/stores never access disabled lanes. Disjointness/provenance is this fn's contract.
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
      let do_comp = (FULL_OP || opacity != 0) && y >= comp_y0 && y < comp_y1 && row_hi <= dst_len;
      let mut rem = x1 - x0;
      if !do_comp {
        if CLEAR {
          fill_u32_local_avx512(core::slice::from_raw_parts_mut(src_clear_base.add(row_lo), rem), 0);
        }
        continue;
      }
      let mut sp = src_base.add(row_lo);
      let mut cp = if CLEAR { src_clear_base.add(row_lo) } else { core::ptr::null_mut() };
      let mut dp = dst_base.add(row_lo);

      if FULL_OP {
        while rem >= 16 {
          let s0 = load_ptr(sp.cast());
          if _mm512_test_epi32_mask(s0, s0) != 0 {
            if CLEAR {
              store_ptr(cp.cast(), zero);
            }
            if _mm512_cmpeq_epi32_mask(_mm512_and_si512(s0, alpha_mask), alpha_mask) == 0xffff {
              store_ptr(dp.cast(), s0);
            } else {
              let d0 = load_ptr(dp.cast());
              store_ptr(dp.cast(), over_16_inlane_full(d0, s0, c256, zero));
            }
          }
          sp = sp.add(16);
          if CLEAR {
            cp = cp.add(16);
          }
          dp = dp.add(16);
          rem -= 16;
        }
        if rem > 0 {
          if rem <= 8 {
            let k8 = ((1u32 << rem) - 1) as u8;
            let s8 = _mm256_maskz_loadu_epi32(k8, sp.cast());
            let nz8 = _mm256_mask_test_epi32_mask(k8, s8, s8);
            if nz8 != 0 {
              if CLEAR {
                _mm256_mask_storeu_epi32(cp.cast(), nz8, zero256);
              }
              let alpha_mask256 = _mm512_castsi512_si256(alpha_mask);
              if _mm256_mask_cmplt_epu32_mask(nz8, s8, alpha_mask256) == 0 {
                _mm256_mask_storeu_epi32(dp.cast(), nz8, s8);
              } else {
                let d8 = _mm256_maskz_loadu_epi32(nz8, dp.cast());
                let s16 = _mm512_cvtepu8_epi16(s8);
                let inv1 = _mm512_sub_epi16(c256, splat_alpha(s16));
                let res = _mm512_cvtusepi16_epi8(over_inv1(_mm512_cvtepu8_epi16(d8), s16, inv1));
                _mm256_mask_storeu_epi32(dp.cast(), nz8, res);
              }
            }
          } else {
            let km = (1u16 << rem) - 1;
            let s0 = _mm512_maskz_loadu_epi32(km, sp.cast());
            let nz = _mm512_test_epi32_mask(s0, s0);
            if nz != 0 {
              if CLEAR {
                _mm512_mask_storeu_epi32(cp.cast(), nz, zero);
              }
              if _mm512_cmpeq_epi32_mask(_mm512_and_si512(s0, alpha_mask), alpha_mask) == nz {
                _mm512_mask_storeu_epi32(dp.cast(), nz, s0);
              } else {
                let d0 = _mm512_maskz_loadu_epi32(nz, dp.cast());
                _mm512_mask_storeu_epi32(dp.cast(), nz, over_16_inlane_full(d0, s0, c256, zero));
              }
            }
          }
        }
      } else {
        while rem >= 16 {
          let s0 = load_ptr(sp.cast());
          if _mm512_test_epi32_mask(s0, s0) != 0 {
            if CLEAR {
              store_ptr(cp.cast(), zero);
            }
            let d0 = load_ptr(dp.cast());
            let s_lo = div255_round_u8(_mm512_mullo_epi16(_mm512_unpacklo_epi8(s0, zero), kq));
            let s_hi = div255_round_u8(_mm512_mullo_epi16(_mm512_unpackhi_epi8(s0, zero), kq));
            let inv_lo = _mm512_sub_epi16(c256, splat_alpha(s_lo));
            let inv_hi = _mm512_sub_epi16(c256, splat_alpha(s_hi));
            let att_lo = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpacklo_epi8(d0, zero), inv_lo));
            let att_hi = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpackhi_epi8(d0, zero), inv_hi));
            let s_u8 = _mm512_packus_epi16(s_lo, s_hi);
            let att_u8 = _mm512_packus_epi16(att_lo, att_hi);
            store_ptr(dp.cast(), _mm512_adds_epu8(s_u8, att_u8));
          }
          sp = sp.add(16);
          if CLEAR {
            cp = cp.add(16);
          }
          dp = dp.add(16);
          rem -= 16;
        }
        if rem > 0 {
          if rem <= 8 {
            let k8 = ((1u32 << rem) - 1) as u8;
            let s8 = _mm256_maskz_loadu_epi32(k8, sp.cast());
            let nz8 = _mm256_mask_test_epi32_mask(k8, s8, s8);
            if nz8 != 0 {
              if CLEAR {
                _mm256_mask_storeu_epi32(cp.cast(), nz8, zero256);
              }
              let s16 = div255_round(_mm512_mullo_epi16(_mm512_cvtepu8_epi16(s8), kq));
              let d8 = _mm256_maskz_loadu_epi32(nz8, dp.cast());
              let inv1 = _mm512_sub_epi16(c256, splat_alpha(s16));
              let res = _mm512_cvtusepi16_epi8(over_inv1(_mm512_cvtepu8_epi16(d8), s16, inv1));
              _mm256_mask_storeu_epi32(dp.cast(), nz8, res);
            }
          } else {
            let km = (1u16 << rem) - 1;
            let s0 = _mm512_maskz_loadu_epi32(km, sp.cast());
            let nz = _mm512_test_epi32_mask(s0, s0);
            if nz != 0 {
              if CLEAR {
                _mm512_mask_storeu_epi32(cp.cast(), nz, zero);
              }
              let d0 = _mm512_maskz_loadu_epi32(nz, dp.cast());
              let s_lo = div255_round_u8(_mm512_mullo_epi16(_mm512_unpacklo_epi8(s0, zero), kq));
              let s_hi = div255_round_u8(_mm512_mullo_epi16(_mm512_unpackhi_epi8(s0, zero), kq));
              let inv_lo = _mm512_sub_epi16(c256, splat_alpha(s_lo));
              let inv_hi = _mm512_sub_epi16(c256, splat_alpha(s_hi));
              let att_lo = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpacklo_epi8(d0, zero), inv_lo));
              let att_hi = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpackhi_epi8(d0, zero), inv_hi));
              let s_u8 = _mm512_packus_epi16(s_lo, s_hi);
              let att_u8 = _mm512_packus_epi16(att_lo, att_hi);
              _mm512_mask_storeu_epi32(dp.cast(), nz, _mm512_adds_epu8(s_u8, att_u8));
            }
          }
        }
      }
    }
  }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
pub(super) fn composite_over_rows_avx512<const CLEAR: bool>(
  destination: &mut [u32],
  source: &mut [u32],
  width: usize,
  rows: &[crate::renderer::cpu::executor::RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
) {
  let src_ptr = source.as_mut_ptr();
  // SAFETY: the AVX-512 set is enabled on this fn. `destination`/`source` are two live
  // `&mut` slices, hence disjoint, valid for their `len()`s and unaliased for the call.
  // Both source pointers derive from ONE `as_mut_ptr()` so reads and clears share a tag.
  // `FULL_OP = true` only in the `opacity == 255` arm.
  #[allow(unsafe_code)]
  unsafe {
    if opacity == 255 {
      composite_over_rows_impl_avx512::<CLEAR, true>(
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
    } else {
      composite_over_rows_impl_avx512::<CLEAR, false>(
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
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
pub(super) fn composite_over_rows_ro_avx512(
  destination: &mut [u32],
  source: &[u32],
  width: usize,
  rows: &[crate::renderer::cpu::executor::RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
) {
  // SAFETY: the AVX-512 set is enabled on this fn. `destination` (`&mut`) and `source`
  // (`&`) are live borrows, hence disjoint and valid for their `len()`s; `CLEAR == false`
  // never touches `src_clear_base`, so null is fine. `FULL_OP` only when `opacity == 255`.
  #[allow(unsafe_code)]
  unsafe {
    if opacity == 255 {
      composite_over_rows_impl_avx512::<false, true>(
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
    } else {
      composite_over_rows_impl_avx512::<false, false>(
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
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn lo256(v: __m256i) -> __m256i {
  _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<0>(v))
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn hi256(v: __m256i) -> __m256i {
  _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(v))
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn pack256(a: __m256i, b: __m256i) -> __m256i {
  _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(a, b))
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn div255_round256(n: __m256i) -> __m256i {
  let t = _mm256_add_epi16(n, _mm256_set1_epi16(127));
  let u = _mm256_add_epi16(_mm256_add_epi16(t, _mm256_srli_epi16::<8>(t)), _mm256_set1_epi16(1));
  _mm256_srli_epi16::<8>(u)
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn over_inv1_256(d: __m256i, s: __m256i, inv1: __m256i) -> __m256i {
  _mm256_add_epi16(s, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d, inv1)))
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn splat_alpha256(half: __m256i) -> __m256i {
  _mm256_shufflehi_epi16::<0xFF>(_mm256_shufflelo_epi16::<0xFF>(half))
}

/// Replays all cached coverage rows for a solid paint with hoisted AVX-512 setup,
/// 16px AVX-512 main loop, and single-step AVX-512 masked short-row/tail path.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_cov_rows_solid_avx512<const OPAQUE: bool>(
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
  if w == 0 || h == 0 || (!OPAQUE && sa == 0) {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let sa = if OPAQUE { 255 } else { sa.min(255) };
  let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let solid512 = _mm512_set1_epi32(solid as i32);
  let solid256 = _mm512_castsi512_si256(solid512);
  let src_pat512 = pat4(sr as i16, sg as i16, sb as i16, 255);
  let sa_w512 = _mm512_set1_epi16(sa as i16);
  let c256_512 = _mm512_set1_epi16(256);
  let zero512 = _mm512_setzero_si512();
  let all_ff128 = _mm_set1_epi8(-1);
  let s_r_full = (sr * sa + 127) / 255;
  let s_g_full = (sg * sa + 127) / 255;
  let s_b_full = (sb * sa + 127) / 255;
  let s_full_u8 = _mm512_set1_epi32(crate::pixel::pack_premultiplied_rgba(s_r_full, s_g_full, s_b_full, sa) as i32);
  let s_full512 = pat4(s_r_full as i16, s_g_full as i16, s_b_full as i16, sa as i16);
  let inv1_full512 = _mm512_set1_epi16(256 - sa as i16);

  let h_eff = h.min(pixels.len() / w);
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
    let x1 = x0 + len;
    let cov_hi = off + len;
    if y >= h_eff || x1 > w || cov_hi > cov_len {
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
    // SAFETY: `y < h_eff <= pixels.len() / w` (`w > 0` checked above), so `y * w + w <=
    // pixels.len()` cannot wrap (L7); with `x0 + len <= w` the row range is in bounds, and
    // `off + len <= cov_len`. Loops advance `dp`/`cp` by B only while `rem >= B`.
    #[allow(unsafe_code)]
    unsafe {
      let mut dp = px_base.add(y * w + x0);
      let mut cp = cov_base.add(off);
      let mut rem = len;
      while rem >= 16 {
        let bits = cp.cast::<u128>().read_unaligned();
        if bits != 0 {
          if bits == u128::MAX {
            if OPAQUE {
              store_ptr(dp.cast(), solid512);
            } else {
              let d = load_ptr(dp.cast());
              store_ptr(dp.cast(), over_16_inlane_u8(d, s_full_u8, inv1_full512, zero512));
            }
          } else {
            let c128 = _mm_loadu_si128_from_u128(bits);
            let c32 = _mm512_cvtepu8_epi32(c128);
            let c_l = _mm512_shufflehi_epi16::<0x00>(_mm512_shufflelo_epi16::<0x00>(_mm512_unpacklo_epi32(c32, c32)));
            let c_h = _mm512_shufflehi_epi16::<0x00>(_mm512_shufflelo_epi16::<0x00>(_mm512_unpackhi_epi32(c32, c32)));
            let (cl_l, cl_h) = if OPAQUE {
              (c_l, c_h)
            } else {
              (div255_round(_mm512_mullo_epi16(c_l, sa_w512)), div255_round(_mm512_mullo_epi16(c_h, sa_w512)))
            };
            let s_l = div255_round_u8(_mm512_mullo_epi16(src_pat512, cl_l));
            let s_h = div255_round_u8(_mm512_mullo_epi16(src_pat512, cl_h));
            let inv1_l = _mm512_sub_epi16(c256_512, cl_l);
            let inv1_h = _mm512_sub_epi16(c256_512, cl_h);
            let d = load_ptr(dp.cast());
            let att_l = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpacklo_epi8(d, zero512), inv1_l));
            let att_h = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpackhi_epi8(d, zero512), inv1_h));
            let s_u8 = _mm512_packus_epi16(s_l, s_h);
            let att_u8 = _mm512_packus_epi16(att_l, att_h);
            store_ptr(dp.cast(), _mm512_adds_epu8(s_u8, att_u8));
          }
        }
        dp = dp.add(16);
        cp = cp.add(16);
        rem -= 16;
      }
      if rem > 0 {
        // SAFETY: `rem in 1..=15`, `k = (1u16 << rem) - 1` selects strictly `0..rem`,
        // and `cp..cp.add(rem)` / `dp..dp.add(rem)` are strictly within `data` / `pixels`.
        // Hardware AVX-512 masked loads/stores suppress faults on masked-off lanes;
        // `_mm_maskz_loadu_epi8` zeroes lanes `>= rem`, so `nz_mask` and `ff_mask` are
        // subsets of `k`.
        let k = (1u16 << rem) - 1;
        let c128 = _mm_maskz_loadu_epi8(k, cp.cast());
        let nz_mask = _mm_test_epi8_mask(c128, c128);
        if nz_mask != 0 {
          let ff_mask = _mm_cmpeq_epi8_mask(c128, all_ff128);
          if nz_mask <= 0xFF {
            let nz8 = nz_mask as u8;
            if ff_mask == nz_mask {
              if OPAQUE {
                _mm256_mask_storeu_epi32(dp.cast(), nz8, solid256);
              } else {
                let d8 = _mm256_maskz_loadu_epi32(nz8, dp.cast());
                let res = _mm512_cvtusepi16_epi8(over_inv1(_mm512_cvtepu8_epi16(d8), s_full512, inv1_full512));
                _mm256_mask_storeu_epi32(dp.cast(), nz8, res);
              }
            } else {
              let c_l_raw = _mm512_cvtepu8_epi64(c128);
              let c_l = _mm512_shufflehi_epi16::<0x00>(_mm512_shufflelo_epi16::<0x00>(c_l_raw));
              let cl_l = if OPAQUE { c_l } else { div255_round(_mm512_mullo_epi16(c_l, sa_w512)) };
              let s_l = div255_round(_mm512_mullo_epi16(src_pat512, cl_l));
              let inv1_l = _mm512_sub_epi16(c256_512, cl_l);
              let d8 = _mm256_maskz_loadu_epi32(nz8, dp.cast());
              let res = _mm512_cvtusepi16_epi8(over_inv1(_mm512_cvtepu8_epi16(d8), s_l, inv1_l));
              _mm256_mask_storeu_epi32(dp.cast(), nz8, res);
            }
          } else if ff_mask == nz_mask {
            if OPAQUE {
              _mm512_mask_storeu_epi32(dp.cast(), nz_mask, solid512);
            } else {
              let d = _mm512_maskz_loadu_epi32(nz_mask, dp.cast());
              _mm512_mask_storeu_epi32(dp.cast(), nz_mask, over_16_inlane_u8(d, s_full_u8, inv1_full512, zero512));
            }
          } else {
            let c32 = _mm512_cvtepu8_epi32(c128);
            let c_l = _mm512_shufflehi_epi16::<0x00>(_mm512_shufflelo_epi16::<0x00>(_mm512_unpacklo_epi32(c32, c32)));
            let c_h = _mm512_shufflehi_epi16::<0x00>(_mm512_shufflelo_epi16::<0x00>(_mm512_unpackhi_epi32(c32, c32)));
            let (cl_l, cl_h) = if OPAQUE {
              (c_l, c_h)
            } else {
              (div255_round(_mm512_mullo_epi16(c_l, sa_w512)), div255_round(_mm512_mullo_epi16(c_h, sa_w512)))
            };
            let s_l = div255_round_u8(_mm512_mullo_epi16(src_pat512, cl_l));
            let s_h = div255_round_u8(_mm512_mullo_epi16(src_pat512, cl_h));
            let inv1_l = _mm512_sub_epi16(c256_512, cl_l);
            let inv1_h = _mm512_sub_epi16(c256_512, cl_h);
            let d = _mm512_maskz_loadu_epi32(nz_mask, dp.cast());
            let att_l = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpacklo_epi8(d, zero512), inv1_l));
            let att_h = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpackhi_epi8(d, zero512), inv1_h));
            let s_u8 = _mm512_packus_epi16(s_l, s_h);
            let att_u8 = _mm512_packus_epi16(att_l, att_h);
            _mm512_mask_storeu_epi32(dp.cast(), nz_mask, _mm512_adds_epu8(s_u8, att_u8));
          }
        }
      }
    }
    off = cov_hi;
  }
  (min_x, max_x, min_y, max_y)
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn _mm_loadu_si128_from_u128(bits: u128) -> __m128i {
  let lo = _mm_cvtsi64_si128(bits as u64 as i64);
  let hi = _mm_cvtsi64_si128((bits >> 64) as u64 as i64);
  core::arch::x86_64::_mm_unpacklo_epi64(lo, hi)
}

/// Replays all cached uniform spans (`PlaneData::Spans`) for a solid paint with
/// hoisted AVX-512 setup (16px AVX-512 + AVX-512 masked short-span/tail path).
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_spans_solid_avx512<const OPAQUE: bool>(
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
  if w == 0 || h == 0 || (!OPAQUE && sa == 0) {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let sa = if OPAQUE { 255 } else { sa.min(255) };
  let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let solid512 = _mm512_set1_epi32(solid as i32);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let s_r_full = (sr * sa + 127) / 255;
  let s_g_full = (sg * sa + 127) / 255;
  let s_b_full = (sb * sa + 127) / 255;
  let s_full_u8 = _mm512_set1_epi32(crate::pixel::pack_premultiplied_rgba(s_r_full, s_g_full, s_b_full, sa) as i32);
  let s_full512 = pat4(s_r_full as i16, s_g_full as i16, s_b_full as i16, sa as i16);
  let inv1_full512 = _mm512_set1_epi16(256 - sa as i16);
  let zero512 = _mm512_setzero_si512();
  let s_rb_full = s_r_full | (s_b_full << 16);
  let s_ga_hi_full = (s_g_full << 8) | (sa << 24);
  let inv1_full_u = 256 - sa;

  let h_eff = h.min(pixels.len() / w);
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
      if y >= h_eff {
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
    // SAFETY: `y < h_eff <= pixels.len() / w` (`w > 0` checked above), so `row_base = y * w`
    // did not wrap (L7) and `row_base + w <= pixels.len()`; with `x0 + len <= w` the row range
    // is in bounds. Loops advance `dp` by B only while `rem >= B`.
    #[allow(unsafe_code)]
    unsafe {
      let mut dp = px_ptr.add(row_base + x0);
      let mut rem = len;
      if cov == 255 {
        if OPAQUE {
          if rem <= 16 {
            let k = ((1u32 << rem) - 1) as u16;
            _mm512_mask_storeu_epi32(dp.cast(), k, solid512);
          } else {
            while rem >= 16 {
              store_ptr(dp.cast(), solid512);
              dp = dp.add(16);
              rem -= 16;
            }
            if rem > 0 {
              let k = (1u16 << rem) - 1;
              _mm512_mask_storeu_epi32(dp.cast(), k, solid512);
            }
          }
        } else if rem == 1 {
          *dp = super::blend_over_premult_swar(*dp, s_rb_full, s_ga_hi_full, inv1_full_u);
        } else {
          while rem >= 16 {
            let d = load_ptr(dp.cast());
            store_ptr(dp.cast(), over_16_inlane_u8(d, s_full_u8, inv1_full512, zero512));
            dp = dp.add(16);
            rem -= 16;
          }
          if rem > 0 {
            if rem <= 8 {
              let k8 = ((1u32 << rem) - 1) as u8;
              let d8 = _mm256_maskz_loadu_epi32(k8, dp.cast());
              let res = _mm512_cvtusepi16_epi8(over_inv1(_mm512_cvtepu8_epi16(d8), s_full512, inv1_full512));
              _mm256_mask_storeu_epi32(dp.cast(), k8, res);
            } else {
              let k16 = (1u16 << rem) - 1;
              let d = _mm512_maskz_loadu_epi32(k16, dp.cast());
              _mm512_mask_storeu_epi32(dp.cast(), k16, over_16_inlane_u8(d, s_full_u8, inv1_full512, zero512));
            }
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
        if rem == 1 {
          *dp = super::blend_over_premult_swar(*dp, s_rb, s_ga_hi, inv1_u);
        } else if rem < 4 {
          while rem > 0 {
            *dp = super::blend_over_premult_swar(*dp, s_rb, s_ga_hi, inv1_u);
            dp = dp.add(1);
            rem -= 1;
          }
        } else {
          let s_r = s_rb & 0xff;
          let s_b = (s_rb >> 16) & 0xff;
          let s_g = (s_ga_hi >> 8) & 0xff;
          let sv_u8 = _mm512_set1_epi32((s_rb | s_ga_hi) as i32);
          let sv512 = pat4(s_r as i16, s_g as i16, s_b as i16, ca as i16);
          let inv512 = _mm512_set1_epi16(inv1_u as i16);
          while rem >= 16 {
            let d = load_ptr(dp.cast());
            store_ptr(dp.cast(), over_16_inlane_u8(d, sv_u8, inv512, zero512));
            dp = dp.add(16);
            rem -= 16;
          }
          if rem > 0 {
            if rem <= 8 {
              let k8 = ((1u32 << rem) - 1) as u8;
              let d8 = _mm256_maskz_loadu_epi32(k8, dp.cast());
              let res = _mm512_cvtusepi16_epi8(over_inv1(_mm512_cvtepu8_epi16(d8), sv512, inv512));
              _mm256_mask_storeu_epi32(dp.cast(), k8, res);
            } else {
              let k16 = (1u16 << rem) - 1;
              let d = _mm512_maskz_loadu_epi32(k16, dp.cast());
              _mm512_mask_storeu_epi32(dp.cast(), k16, over_16_inlane_u8(d, sv_u8, inv512, zero512));
            }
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

/// Replays cached `PlaneData::Src` rows with hoisted AVX-512 main loop and
/// single-step AVX-512 masked short-row/tail path.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn composite_over_src_rows_avx512(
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
  let k = u32::from(opacity);
  let c256_512 = _mm512_set1_epi16(256);
  let zero512 = _mm512_setzero_si512();
  let kq512 = _mm512_set1_epi16(k as i16);
  let alpha_mask512 = _mm512_set1_epi32(0xff00_0000u32 as i32);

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
    // SAFETY: `y < h_eff <= pixels.len() / w` (`w > 0` checked above), so `y * w + w <=
    // pixels.len()` cannot wrap (L7); with `x0 + len <= w` the row range is in bounds, and
    // `off + len <= src_len`. `src_data` (`&`) and `pixels` (`&mut`) are disjoint borrows, so
    // `copy_nonoverlapping` is valid. Loops advance pointers by B only while `rem >= B`.
    #[allow(unsafe_code)]
    unsafe {
      let mut dp = px_base.add(y * w + x0);
      let mut sp = src_base.add(off);
      let mut rem = len;
      if full_op {
        if dst_clear {
          core::ptr::copy_nonoverlapping(sp, dp, len);
        } else {
          while rem >= 16 {
            let s0 = load_ptr(sp.cast());
            if _mm512_test_epi32_mask(s0, s0) != 0 {
              if _mm512_cmpeq_epi32_mask(_mm512_and_si512(s0, alpha_mask512), alpha_mask512) == 0xffff {
                store_ptr(dp.cast(), s0);
              } else {
                let d0 = load_ptr(dp.cast());
                store_ptr(dp.cast(), over_16_inlane_full(d0, s0, c256_512, zero512));
              }
            }
            sp = sp.add(16);
            dp = dp.add(16);
            rem -= 16;
          }
          if rem > 0 {
            if rem <= 8 {
              let k8 = ((1u32 << rem) - 1) as u8;
              let s8 = _mm256_maskz_loadu_epi32(k8, sp.cast());
              let nz8 = _mm256_mask_test_epi32_mask(k8, s8, s8);
              if nz8 != 0 {
                let alpha_mask256 = _mm512_castsi512_si256(alpha_mask512);
                if _mm256_mask_cmplt_epu32_mask(nz8, s8, alpha_mask256) == 0 {
                  _mm256_mask_storeu_epi32(dp.cast(), nz8, s8);
                } else {
                  let d8 = _mm256_maskz_loadu_epi32(nz8, dp.cast());
                  let s16 = _mm512_cvtepu8_epi16(s8);
                  let inv1 = _mm512_sub_epi16(c256_512, splat_alpha(s16));
                  let res = _mm512_cvtusepi16_epi8(over_inv1(_mm512_cvtepu8_epi16(d8), s16, inv1));
                  _mm256_mask_storeu_epi32(dp.cast(), nz8, res);
                }
              }
            } else {
              let km = (1u16 << rem) - 1;
              let s0 = _mm512_maskz_loadu_epi32(km, sp.cast());
              let nz = _mm512_test_epi32_mask(s0, s0);
              if nz != 0 {
                if _mm512_cmpeq_epi32_mask(_mm512_and_si512(s0, alpha_mask512), alpha_mask512) == nz {
                  _mm512_mask_storeu_epi32(dp.cast(), nz, s0);
                } else {
                  let d0 = _mm512_maskz_loadu_epi32(nz, dp.cast());
                  _mm512_mask_storeu_epi32(dp.cast(), nz, over_16_inlane_full(d0, s0, c256_512, zero512));
                }
              }
            }
          }
        }
      } else {
        if dst_clear {
          while rem >= 16 {
            let s0 = load_ptr(sp.cast());
            if _mm512_test_epi32_mask(s0, s0) != 0 {
              let s_lo = div255_round_u8(_mm512_mullo_epi16(_mm512_unpacklo_epi8(s0, zero512), kq512));
              let s_hi = div255_round_u8(_mm512_mullo_epi16(_mm512_unpackhi_epi8(s0, zero512), kq512));
              store_ptr(dp.cast(), _mm512_packus_epi16(s_lo, s_hi));
            }
            sp = sp.add(16);
            dp = dp.add(16);
            rem -= 16;
          }
        } else {
          while rem >= 16 {
            let s0 = load_ptr(sp.cast());
            if _mm512_test_epi32_mask(s0, s0) != 0 {
              let s_lo = div255_round_u8(_mm512_mullo_epi16(_mm512_unpacklo_epi8(s0, zero512), kq512));
              let s_hi = div255_round_u8(_mm512_mullo_epi16(_mm512_unpackhi_epi8(s0, zero512), kq512));
              let d0 = load_ptr(dp.cast());
              let inv1_lo = _mm512_sub_epi16(c256_512, splat_alpha(s_lo));
              let inv1_hi = _mm512_sub_epi16(c256_512, splat_alpha(s_hi));
              let att_lo = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpacklo_epi8(d0, zero512), inv1_lo));
              let att_hi = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpackhi_epi8(d0, zero512), inv1_hi));
              store_ptr(dp.cast(), _mm512_adds_epu8(_mm512_packus_epi16(s_lo, s_hi), _mm512_packus_epi16(att_lo, att_hi)));
            }
            sp = sp.add(16);
            dp = dp.add(16);
            rem -= 16;
          }
        }
        if rem > 0 {
          if rem <= 8 {
            let k8 = ((1u32 << rem) - 1) as u8;
            let s8 = _mm256_maskz_loadu_epi32(k8, sp.cast());
            let nz8 = _mm256_mask_test_epi32_mask(k8, s8, s8);
            if nz8 != 0 {
              let s16 = div255_round(_mm512_mullo_epi16(_mm512_cvtepu8_epi16(s8), kq512));
              if dst_clear {
                _mm256_mask_storeu_epi32(dp.cast(), nz8, _mm512_cvtusepi16_epi8(s16));
              } else {
                let d8 = _mm256_maskz_loadu_epi32(nz8, dp.cast());
                let inv1 = _mm512_sub_epi16(c256_512, splat_alpha(s16));
                let res = _mm512_cvtusepi16_epi8(over_inv1(_mm512_cvtepu8_epi16(d8), s16, inv1));
                _mm256_mask_storeu_epi32(dp.cast(), nz8, res);
              }
            }
          } else {
            let km = (1u16 << rem) - 1;
            let s0 = _mm512_maskz_loadu_epi32(km, sp.cast());
            let nz = _mm512_test_epi32_mask(s0, s0);
            if nz != 0 {
              let s_lo = div255_round(_mm512_mullo_epi16(_mm512_unpacklo_epi8(s0, zero512), kq512));
              let s_hi = div255_round(_mm512_mullo_epi16(_mm512_unpackhi_epi8(s0, zero512), kq512));
              if dst_clear {
                _mm512_mask_storeu_epi32(dp.cast(), nz, _mm512_packus_epi16(s_lo, s_hi));
              } else {
                let d0 = _mm512_maskz_loadu_epi32(nz, dp.cast());
                let inv1_lo = _mm512_sub_epi16(c256_512, splat_alpha(s_lo));
                let inv1_hi = _mm512_sub_epi16(c256_512, splat_alpha(s_hi));
                let att_lo = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpacklo_epi8(d0, zero512), inv1_lo));
                let att_hi = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(_mm512_unpackhi_epi8(d0, zero512), inv1_hi));
                _mm512_mask_storeu_epi32(dp.cast(), nz, _mm512_adds_epu8(_mm512_packus_epi16(s_lo, s_hi), _mm512_packus_epi16(att_lo, att_hi)));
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

/// Zeroes `len` pixels at `ptr`.
///
/// # Safety
/// The CPU must support the AVX-512 set, and `ptr` must be valid for writes of
/// `len` consecutive `u32` with no other live reference to them.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn clear_span_avx512(mut ptr: *mut u32, mut len: usize, zero: __m512i) {
  let zero256 = _mm512_castsi512_si256(zero);
  // SAFETY: contract: `[ptr, ptr + len)` writable. Invariant: each store covers
  // `[ptr, ptr + B)` only while `len >= B` (B = 16, 8, 1), then `ptr += B`, `len -= B`.
  unsafe {
    while len >= 16 {
      store_ptr(ptr.cast(), zero);
      ptr = ptr.add(16);
      len -= 16;
    }
    if len >= 8 {
      _mm256_storeu_si256(ptr.cast(), zero256);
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
/// The CPU must support the AVX-512 set; `dp` must be valid for reads and writes
/// of `rem` `u32`; `tp` must be valid for reads (and, if `CLEAR`, writes) of `rem`
/// `u32`; the two ranges must not overlap and no other reference to them may be live.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn composite_over_span_inline_avx512<const CLEAR: bool>(
  mut dp: *mut u32,
  mut tp: *mut u32,
  mut rem: usize,
  opacity: u8,
  full: __m512i,
  op_q: __m512i,
  op_q256: __m256i,
  alpha_mask: __m512i,
  alpha_mask256: __m256i,
  zero: __m512i,
) {
  let zero256 = _mm512_castsi512_si256(zero);
  let c256_256 = _mm256_set1_epi16(256);
  let k = u32::from(opacity);
  // SAFETY: contract: `[dp, dp+rem)` and `[tp, tp+rem)` valid and disjoint. Invariant:
  // each access covers `[p, p + B)` only while `rem >= B` (B = 16, 8, 1), then both += B.
  unsafe {
    if opacity == 255 {
      while rem >= 16 {
        let t0 = load_ptr(tp.cast());
        if _mm512_test_epi32_mask(t0, t0) != 0 {
          if CLEAR {
            store_ptr(tp.cast(), zero);
          }
          if _mm512_cmpeq_epi32_mask(_mm512_and_si512(t0, alpha_mask), alpha_mask) == 0xffff {
            store_ptr(dp.cast(), t0);
          } else {
            let d0 = load_ptr(dp.cast());
            let (t_lo, t_hi) = (lo(t0), hi(t0));
            let inv_lo = _mm512_sub_epi16(full, splat_alpha(t_lo));
            let inv_hi = _mm512_sub_epi16(full, splat_alpha(t_hi));
            store_ptr(dp.cast(), pack(over(lo(d0), t_lo, inv_lo), over(hi(d0), t_hi, inv_hi)));
          }
        }
        tp = tp.add(16);
        dp = dp.add(16);
        rem -= 16;
      }
      if rem >= 8 {
        let t0 = _mm256_loadu_si256(tp.cast());
        if _mm256_testz_si256(t0, t0) == 0 {
          if CLEAR {
            _mm256_storeu_si256(tp.cast(), zero256);
          }
          if _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(t0, alpha_mask256), alpha_mask256)) == -1 {
            _mm256_storeu_si256(dp.cast(), t0);
          } else {
            let d0 = _mm256_loadu_si256(dp.cast());
            let (t_lo, t_hi) = (lo256(t0), hi256(t0));
            let inv1_lo = _mm256_sub_epi16(c256_256, splat_alpha256(t_lo));
            let inv1_hi = _mm256_sub_epi16(c256_256, splat_alpha256(t_hi));
            _mm256_storeu_si256(dp.cast(), pack256(over_inv1_256(lo256(d0), t_lo, inv1_lo), over_inv1_256(hi256(d0), t_hi, inv1_hi)));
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
      while rem >= 16 {
        let t0 = load_ptr(tp.cast());
        if _mm512_test_epi32_mask(t0, t0) != 0 {
          if CLEAR {
            store_ptr(tp.cast(), zero);
          }
          let d0 = load_ptr(dp.cast());
          let t_lo = div255_round(_mm512_mullo_epi16(lo(t0), op_q));
          let t_hi = div255_round(_mm512_mullo_epi16(hi(t0), op_q));
          let inv_lo = _mm512_sub_epi16(full, splat_alpha(t_lo));
          let inv_hi = _mm512_sub_epi16(full, splat_alpha(t_hi));
          store_ptr(dp.cast(), pack(over(lo(d0), t_lo, inv_lo), over(hi(d0), t_hi, inv_hi)));
        }
        tp = tp.add(16);
        dp = dp.add(16);
        rem -= 16;
      }
      if rem >= 8 {
        let t0 = _mm256_loadu_si256(tp.cast());
        if _mm256_testz_si256(t0, t0) == 0 {
          if CLEAR {
            _mm256_storeu_si256(tp.cast(), zero256);
          }
          let d0 = _mm256_loadu_si256(dp.cast());
          let t_lo = div255_round256(_mm256_mullo_epi16(lo256(t0), op_q256));
          let t_hi = div255_round256(_mm256_mullo_epi16(hi256(t0), op_q256));
          let inv1_lo = _mm256_sub_epi16(c256_256, splat_alpha256(t_lo));
          let inv1_hi = _mm256_sub_epi16(c256_256, splat_alpha256(t_hi));
          _mm256_storeu_si256(dp.cast(), pack256(over_inv1_256(lo256(d0), t_lo, inv1_lo), over_inv1_256(hi256(d0), t_hi, inv1_hi)));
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
/// (AVX-512 `target_feature` only): it takes slices and bounds every row itself.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
#[inline(never)]
pub(super) fn composite_matte_alpha_over_rows_avx512(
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
  let full = _mm512_set1_epi16(255);
  let full256 = _mm256_set1_epi16(255);
  let c256_256 = _mm256_set1_epi16(256);
  let op_q = _mm512_set1_epi16(i16::from(opacity));
  let op_q256 = _mm256_set1_epi16(i16::from(opacity));
  let src_op_q = _mm512_set1_epi16(i16::from(source_opacity));
  let src_op_q256 = _mm256_set1_epi16(i16::from(source_opacity));
  let alpha_mask = _mm512_set1_epi32(0xff00_0000u32 as i32);
  let alpha_mask256 = _mm256_set1_epi32(0xff00_0000u32 as i32);
  let zero = _mm512_setzero_si512();
  let zero256 = _mm512_castsi512_si256(zero);
  let op_u32 = u32::from(opacity);
  let src_op_u32 = u32::from(source_opacity);

  // SAFETY: Every `row + x` accessed below satisfies:
  // - `tx0 < tx1` only if `y < tgt_h` (else `(0, 0)`), and `tx1 <= width`
  //   => `y * width + tx1 <= target.len()` (no overflow: `y * width <= target.len()`);
  // - `sx0 < sx1` only if `y < src_h`, and `sx1 <= width` => `row + sx1 <= source.len()`;
  // - `dst`/intersection accesses need `do_comp`, i.e. `y < comp_end <= min(dst_h, tgt_h,
  //   src_h)`, and `ix0 >= max(tx0, sx0)`, `ix1 <= min(tx1, sx1) <= width`.
  // Each helper gets `(p, n)` with `[p, p+n)` inside those bounds; the loops below touch
  // `[p, p + B)` only while `rem >= B` (B = 16, 8, 1). The three slices are disjoint live
  // `&mut` borrows, each pointer derived from its own single `as_mut_ptr()`. The AVX-512
  // set is enabled on this fn. (Row logic is line-for-line identical to the AVX2 copy.)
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
            clear_span_avx512(tgt_base.add(row + tx0), tx1 - tx0, zero);
          }
          if sx0 < sx1 {
            clear_span_avx512(src_base.add(row + sx0), sx1 - sx0, zero);
          }
        }
        continue;
      }

      let ix0 = tx0.max(sx0);
      let ix1 = tx1.min(sx1);
      if !inverted {
        if ix0 >= ix1 {
          if clear {
            clear_span_avx512(tgt_base.add(row + tx0), tx1 - tx0, zero);
            if sx0 < sx1 {
              clear_span_avx512(src_base.add(row + sx0), sx1 - sx0, zero);
            }
          }
          continue;
        }
        if clear {
          if tx0 < ix0 {
            clear_span_avx512(tgt_base.add(row + tx0), ix0 - tx0, zero);
          }
          if sx0 < ix0 {
            clear_span_avx512(src_base.add(row + sx0), ix0 - sx0, zero);
          }
        }
      } else if source_opacity == 0 || ix0 >= ix1 {
        if clear { composite_over_span_inline_avx512::<true>(dst_base.add(row + tx0), tgt_base.add(row + tx0), tx1 - tx0, opacity, full, op_q, op_q256, alpha_mask, alpha_mask256, zero); } else { composite_over_span_inline_avx512::<false>(dst_base.add(row + tx0), tgt_base.add(row + tx0), tx1 - tx0, opacity, full, op_q, op_q256, alpha_mask, alpha_mask256, zero); }
        if clear && sx0 < sx1 {
          clear_span_avx512(src_base.add(row + sx0), sx1 - sx0, zero);
        }
        continue;
      } else {
        if tx0 < ix0 {
          if clear { composite_over_span_inline_avx512::<true>(dst_base.add(row + tx0), tgt_base.add(row + tx0), ix0 - tx0, opacity, full, op_q, op_q256, alpha_mask, alpha_mask256, zero); } else { composite_over_span_inline_avx512::<false>(dst_base.add(row + tx0), tgt_base.add(row + tx0), ix0 - tx0, opacity, full, op_q, op_q256, alpha_mask, alpha_mask256, zero); }
        }
        if clear && sx0 < ix0 {
          clear_span_avx512(src_base.add(row + sx0), ix0 - sx0, zero);
        }
      }

      // Fused matte + composite_over + clear on overlapped span `[ix0, ix1)`.
      let mut dp = dst_base.add(row + ix0);
      let mut tp = tgt_base.add(row + ix0);
      let mut sp = src_base.add(row + ix0);
      let mut rem = ix1 - ix0;

      while rem >= 16 {
        let t0 = load_ptr(tp.cast());
        let s0 = load_ptr(sp.cast());
        let t_nz = _mm512_test_epi32_mask(t0, t0);
        if clear {
          if t_nz != 0 {
            store_ptr(tp.cast(), zero);
          }
          if _mm512_test_epi32_mask(s0, s0) != 0 {
            store_ptr(sp.cast(), zero);
          }
        }
        if t_nz != 0 {
          let s_alpha = _mm512_and_si512(s0, alpha_mask);
          let skip_chunk = if !inverted {
            _mm512_test_epi32_mask(s_alpha, s_alpha) == 0
          } else {
            source_opacity == 255 && _mm512_cmpeq_epi32_mask(s_alpha, alpha_mask) == 0xffff
          };
          if !skip_chunk {
            let factor_full = if !inverted {
              source_opacity == 255 && _mm512_cmpeq_epi32_mask(s_alpha, alpha_mask) == 0xffff
            } else {
              _mm512_test_epi32_mask(s_alpha, s_alpha) == 0
            };
            if factor_full {
              if opacity == 255 {
                if dst_clear || _mm512_cmpeq_epi32_mask(_mm512_and_si512(t0, alpha_mask), alpha_mask) == 0xffff {
                  store_ptr(dp.cast(), t0);
                } else {
                  let d0 = load_ptr(dp.cast());
                  let (t_lo, t_hi) = (lo(t0), hi(t0));
                  let inv_lo = _mm512_sub_epi16(full, splat_alpha(t_lo));
                  let inv_hi = _mm512_sub_epi16(full, splat_alpha(t_hi));
                  store_ptr(dp.cast(), pack(over(lo(d0), t_lo, inv_lo), over(hi(d0), t_hi, inv_hi)));
                }
              } else {
                let sc_lo = div255_round(_mm512_mullo_epi16(lo(t0), op_q));
                let sc_hi = div255_round(_mm512_mullo_epi16(hi(t0), op_q));
                if dst_clear {
                  store_ptr(dp.cast(), pack(sc_lo, sc_hi));
                } else {
                  let d0 = load_ptr(dp.cast());
                  let inv_lo = _mm512_sub_epi16(full, splat_alpha(sc_lo));
                  let inv_hi = _mm512_sub_epi16(full, splat_alpha(sc_hi));
                  store_ptr(dp.cast(), pack(over(lo(d0), sc_lo, inv_lo), over(hi(d0), sc_hi, inv_hi)));
                }
              }
            } else {
              let mut fl = splat_alpha(lo(s0));
              let mut fh = splat_alpha(hi(s0));
              if source_opacity != 255 {
                fl = div255_round(_mm512_mullo_epi16(fl, src_op_q));
                fh = div255_round(_mm512_mullo_epi16(fh, src_op_q));
              }
              if inverted {
                fl = _mm512_sub_epi16(full, fl);
                fh = _mm512_sub_epi16(full, fh);
              }
              let mut m_lo = div255_round(_mm512_mullo_epi16(lo(t0), fl));
              let mut m_hi = div255_round(_mm512_mullo_epi16(hi(t0), fh));
              if opacity != 255 {
                m_lo = div255_round(_mm512_mullo_epi16(m_lo, op_q));
                m_hi = div255_round(_mm512_mullo_epi16(m_hi, op_q));
              }
              if dst_clear {
                store_ptr(dp.cast(), pack(m_lo, m_hi));
              } else {
                let d0 = load_ptr(dp.cast());
                let inv_lo = _mm512_sub_epi16(full, splat_alpha(m_lo));
                let inv_hi = _mm512_sub_epi16(full, splat_alpha(m_hi));
                store_ptr(dp.cast(), pack(over(lo(d0), m_lo, inv_lo), over(hi(d0), m_hi, inv_hi)));
              }
            }
          }
        }
        dp = dp.add(16);
        tp = tp.add(16);
        sp = sp.add(16);
        rem -= 16;
      }

      if rem >= 8 {
        let t0 = _mm256_loadu_si256(tp.cast());
        let s0 = _mm256_loadu_si256(sp.cast());
        let t_nz = _mm256_testz_si256(t0, t0) == 0;
        if clear {
          if t_nz {
            _mm256_storeu_si256(tp.cast(), zero256);
          }
          if _mm256_testz_si256(s0, s0) == 0 {
            _mm256_storeu_si256(sp.cast(), zero256);
          }
        }
        if t_nz {
          let s_alpha = _mm256_and_si256(s0, alpha_mask256);
          let skip_chunk = if !inverted {
            _mm256_testz_si256(s_alpha, s_alpha) != 0
          } else {
            source_opacity == 255 && _mm256_movemask_epi8(_mm256_cmpeq_epi32(s_alpha, alpha_mask256)) == -1
          };
          if !skip_chunk {
            let factor_full = if !inverted {
              source_opacity == 255 && _mm256_movemask_epi8(_mm256_cmpeq_epi32(s_alpha, alpha_mask256)) == -1
            } else {
              _mm256_testz_si256(s_alpha, s_alpha) != 0
            };
            if factor_full {
              if opacity == 255 {
                if dst_clear || _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(t0, alpha_mask256), alpha_mask256)) == -1 {
                  _mm256_storeu_si256(dp.cast(), t0);
                } else {
                  let d0 = _mm256_loadu_si256(dp.cast());
                  let (t_lo, t_hi) = (lo256(t0), hi256(t0));
                  let inv1_lo = _mm256_sub_epi16(c256_256, splat_alpha256(t_lo));
                  let inv1_hi = _mm256_sub_epi16(c256_256, splat_alpha256(t_hi));
                  _mm256_storeu_si256(dp.cast(), pack256(over_inv1_256(lo256(d0), t_lo, inv1_lo), over_inv1_256(hi256(d0), t_hi, inv1_hi)));
                }
              } else {
                let sc_lo = div255_round256(_mm256_mullo_epi16(lo256(t0), op_q256));
                let sc_hi = div255_round256(_mm256_mullo_epi16(hi256(t0), op_q256));
                if dst_clear {
                  _mm256_storeu_si256(dp.cast(), pack256(sc_lo, sc_hi));
                } else {
                  let d0 = _mm256_loadu_si256(dp.cast());
                  let inv1_lo = _mm256_sub_epi16(c256_256, splat_alpha256(sc_lo));
                  let inv1_hi = _mm256_sub_epi16(c256_256, splat_alpha256(sc_hi));
                  _mm256_storeu_si256(dp.cast(), pack256(over_inv1_256(lo256(d0), sc_lo, inv1_lo), over_inv1_256(hi256(d0), sc_hi, inv1_hi)));
                }
              }
            } else {
              let mut fl = splat_alpha256(lo256(s0));
              let mut fh = splat_alpha256(hi256(s0));
              if source_opacity != 255 {
                fl = div255_round256(_mm256_mullo_epi16(fl, src_op_q256));
                fh = div255_round256(_mm256_mullo_epi16(fh, src_op_q256));
              }
              if inverted {
                fl = _mm256_sub_epi16(full256, fl);
                fh = _mm256_sub_epi16(full256, fh);
              }
              let mut m_lo = div255_round256(_mm256_mullo_epi16(lo256(t0), fl));
              let mut m_hi = div255_round256(_mm256_mullo_epi16(hi256(t0), fh));
              if opacity != 255 {
                m_lo = div255_round256(_mm256_mullo_epi16(m_lo, op_q256));
                m_hi = div255_round256(_mm256_mullo_epi16(m_hi, op_q256));
              }
              if dst_clear {
                _mm256_storeu_si256(dp.cast(), pack256(m_lo, m_hi));
              } else {
                let d0 = _mm256_loadu_si256(dp.cast());
                let inv1_lo = _mm256_sub_epi16(c256_256, splat_alpha256(m_lo));
                let inv1_hi = _mm256_sub_epi16(c256_256, splat_alpha256(m_hi));
                _mm256_storeu_si256(dp.cast(), pack256(over_inv1_256(lo256(d0), m_lo, inv1_lo), over_inv1_256(hi256(d0), m_hi, inv1_hi)));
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
            clear_span_avx512(tgt_base.add(row + ix1), tx1 - ix1, zero);
          }
          if ix1 < sx1 {
            clear_span_avx512(src_base.add(row + ix1), sx1 - ix1, zero);
          }
        }
      } else {
        if ix1 < tx1 {
          if clear { composite_over_span_inline_avx512::<true>(dst_base.add(row + ix1), tgt_base.add(row + ix1), tx1 - ix1, opacity, full, op_q, op_q256, alpha_mask, alpha_mask256, zero); } else { composite_over_span_inline_avx512::<false>(dst_base.add(row + ix1), tgt_base.add(row + ix1), tx1 - ix1, opacity, full, op_q, op_q256, alpha_mask, alpha_mask256, zero); }
        }
        if clear && ix1 < sx1 {
          clear_span_avx512(src_base.add(row + ix1), sx1 - ix1, zero);
        }
      }
    }
  }
}


// ---------------------------------------------------------------------------
// Hoisted 16-wide AVX-512 Radial & Focal gradient kernels.
// ---------------------------------------------------------------------------

/// Uniform premultiplied source-over (or opaque store) of `px` across 32 pixels
/// (2x 512-bit ZMM vectors) with hoisted `(s16, inv1)` and zero cross-lane shuffles.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - The destination pointer must be valid for reads and writes of 32 `u32`, with no
///   other live reference to them.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn blend_uniform_32_ptr_avx512<const OPAQUE_LUT: bool>(dp: *mut u32, px: u32) {
  let sa = px >> 24;
  if !OPAQUE_LUT && sa == 0 {
    return;
  }
  let sv = _mm512_set1_epi32(px as i32);
  let zero = _mm512_setzero_si512();
  let inv1 = _mm512_set1_epi16((256 - sa) as i16);
  // SAFETY: the caller guarantees `dp` points to 32 readable/writable `u32` pixels (128 bytes),
  // so `dp..dp+16` and `dp+16..dp+32` are both in bounds.
  unsafe {
    let dp1 = dp.add(16);
    if OPAQUE_LUT || sa == 255 {
      store_ptr(dp.cast(), sv);
      store_ptr(dp1.cast(), sv);
      return;
    }
    let d0 = load_ptr(dp.cast());
    let d1 = load_ptr(dp1.cast());
    store_ptr(dp.cast(), over_16_inlane_u8(d0, sv, inv1, zero));
    store_ptr(dp1.cast(), over_16_inlane_u8(d1, sv, inv1, zero));
  }
}

/// Block-fill helper: writes 512 pixels at `dp` from LUT/pixel values.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - The destination pointer must be valid for reads and writes of 512 `u32`, with no
///   other live reference to them.
/// - `lut_ptr` must be valid for reads of 1024 `u32` not overlapping the destination.
///   Any `idx` is fine: every lane is masked `& 1023` before use.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn emit_32x_16_avx512<const OPAQUE_LUT: bool>(dp: *mut u32, lut_ptr: *const u32, idx: __m512i) {
  let mut cur = _mm512_and_si512(idx, _mm512_set1_epi32(1023));
  // SAFETY: every lane of `cur` is masked to `0..1024` (1024-entry LUT by contract); the
  // sub-blocks `dp + k*W .. dp + k*W + W` tile exactly the contract's 512 `u32` (k < 512/W).
  unsafe {
    for qi in 0..4usize {
      let base_dp = dp.add(qi * 128);
      let q = _mm512_castsi512_si128(cur);
      let a = _mm_cvtsi128_si64(q) as u64;
      let b = _mm_extract_epi64::<1>(q) as u64;
      blend_uniform_32_ptr_avx512::<OPAQUE_LUT>(base_dp, *lut_ptr.add((a as u32) as usize));
      blend_uniform_32_ptr_avx512::<OPAQUE_LUT>(base_dp.add(32), *lut_ptr.add((a >> 32) as usize));
      blend_uniform_32_ptr_avx512::<OPAQUE_LUT>(base_dp.add(64), *lut_ptr.add((b as u32) as usize));
      blend_uniform_32_ptr_avx512::<OPAQUE_LUT>(base_dp.add(96), *lut_ptr.add((b >> 32) as usize));
      cur = _mm512_alignr_epi32::<4>(cur, cur);
    }
  }
}

/// Block-fill helper: writes 256 pixels at `dp` from LUT/pixel values.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - The destination pointer must be valid for reads and writes of 256 `u32`, with no
///   other live reference to them.
/// - `lut_ptr` must be valid for reads of 1024 `u32` not overlapping the destination.
///   Any `idx` is fine: every lane is masked `& 1023` before use.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn emit_32x_8_avx512<const OPAQUE_LUT: bool>(dp: *mut u32, lut_ptr: *const u32, idx: __m256i) {
  let idx_m = _mm256_and_si256(idx, _mm256_set1_epi32(1023));
  // SAFETY: every lane of `idx_m` is masked to `0..1024` (1024-entry LUT by contract); the
  // sub-blocks `dp + k*W .. dp + k*W + W` tile exactly the contract's 256 `u32` (k < 256/W).
  unsafe {
    let emit4 = |base_dp: *mut u32, q: __m128i| {
      let a = _mm_cvtsi128_si64(q) as u64;
      let b = _mm_extract_epi64::<1>(q) as u64;
      blend_uniform_32_ptr_avx512::<OPAQUE_LUT>(base_dp, *lut_ptr.add((a as u32) as usize));
      blend_uniform_32_ptr_avx512::<OPAQUE_LUT>(base_dp.add(32), *lut_ptr.add((a >> 32) as usize));
      blend_uniform_32_ptr_avx512::<OPAQUE_LUT>(base_dp.add(64), *lut_ptr.add((b as u32) as usize));
      blend_uniform_32_ptr_avx512::<OPAQUE_LUT>(base_dp.add(96), *lut_ptr.add((b >> 32) as usize));
    };
    emit4(dp, _mm256_castsi256_si128(idx_m));
    emit4(dp.add(128), _mm256_extracti128_si256::<1>(idx_m));
  }
}

/// Block-fill helper: writes 256 pixels at `dp` from LUT/pixel values.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - The destination pointer must be valid for reads and writes of 256 `u32`, with no
///   other live reference to them.
/// - `lut_ptr` must be valid for reads of 1024 `u32` not overlapping the destination.
///   Any `idx` is fine: every lane is masked `& 1023` before use.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn emit_16x_16_avx512<const OPAQUE_LUT: bool>(dp: *mut u32, lut_ptr: *const u32, idx: __m512i) {
  let mut cur = _mm512_and_si512(idx, _mm512_set1_epi32(1023));
  // SAFETY: every lane of `cur` is masked to `0..1024` (1024-entry LUT by contract); the
  // sub-blocks `dp + k*W .. dp + k*W + W` tile exactly the contract's 256 `u32` (k < 256/W).
  unsafe {
    let emit1 = |dst16: *mut u32, px: u32| {
      if OPAQUE_LUT {
        store_ptr(dst16.cast(), _mm512_set1_epi32(px as i32));
      } else {
        blend_uniform_16_ptr_avx512(dst16, px);
      }
    };
    for qi in 0..4usize {
      let base_dp = dp.add(qi * 64);
      let q = _mm512_castsi512_si128(cur);
      let a = _mm_cvtsi128_si64(q) as u64;
      let b = _mm_extract_epi64::<1>(q) as u64;
      emit1(base_dp, *lut_ptr.add((a as u32) as usize));
      emit1(base_dp.add(16), *lut_ptr.add((a >> 32) as usize));
      emit1(base_dp.add(32), *lut_ptr.add((b as u32) as usize));
      emit1(base_dp.add(48), *lut_ptr.add((b >> 32) as usize));
      cur = _mm512_alignr_epi32::<4>(cur, cur);
    }
  }
}

/// Block-fill helper: writes 128 pixels at `dp` from LUT/pixel values.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - The destination pointer must be valid for reads and writes of 128 `u32`, with no
///   other live reference to them.
/// - `lut_ptr` must be valid for reads of 1024 `u32` not overlapping the destination.
///   Any `idx` is fine: every lane is masked `& 1023` before use.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn emit_16x_8_avx512<const OPAQUE_LUT: bool>(dp: *mut u32, lut_ptr: *const u32, idx: __m256i) {
  let idx_m = _mm256_and_si256(idx, _mm256_set1_epi32(1023));
  // SAFETY: every lane of `idx_m` is masked to `0..1024` (1024-entry LUT by contract); the
  // sub-blocks `dp + k*W .. dp + k*W + W` tile exactly the contract's 128 `u32` (k < 128/W).
  unsafe {
    let emit1 = |dst16: *mut u32, px: u32| {
      if OPAQUE_LUT {
        store_ptr(dst16.cast(), _mm512_set1_epi32(px as i32));
      } else {
        blend_uniform_16_ptr_avx512(dst16, px);
      }
    };
    let emit4 = |base_dp: *mut u32, q: __m128i| {
      let a = _mm_cvtsi128_si64(q) as u64;
      let b = _mm_extract_epi64::<1>(q) as u64;
      emit1(base_dp, *lut_ptr.add((a as u32) as usize));
      emit1(base_dp.add(16), *lut_ptr.add((a >> 32) as usize));
      emit1(base_dp.add(32), *lut_ptr.add((b as u32) as usize));
      emit1(base_dp.add(48), *lut_ptr.add((b >> 32) as usize));
    };
    emit4(dp, _mm256_castsi256_si128(idx_m));
    emit4(dp.add(64), _mm256_extracti128_si256::<1>(idx_m));
  }
}

/// Block-fill helper: writes 16 pixels at `dp` from LUT/pixel values.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - The destination pointer must be valid for reads and writes of 16 `u32`, with no
///   other live reference to them.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn emit_8x_pair_avx512<const OPAQUE_LUT: bool>(dst16: *mut u32, p0: u32, p1: u32) {
  if !OPAQUE_LUT && (p0 | p1) == 0 {
    return;
  }
  let v = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_set1_epi32(p0 as i32)), _mm256_set1_epi32(p1 as i32));
  if OPAQUE_LUT || (p0 & p1) >= 0xff00_0000 {
    // SAFETY: the caller guarantees `dst16` points to 16 writable `u32`s (64 bytes).
    unsafe { store_ptr(dst16.cast(), v) };
    return;
  }
  // Pure in-lane `inv1` directly from `v` (zero scalar shifts, zero `vinserti32x4`, zero `vpermw`),
  // plus `vpackuswb` + `vpaddusb` (zero `vpminuw`/`vpmaxsw` clamps).
  let zero = _mm512_setzero_si512();
  let inv1 = _mm512_sub_epi16(_mm512_set1_epi16(256), splat_alpha(_mm512_unpacklo_epi8(v, zero)));
  // SAFETY: the caller guarantees `dst16` points to 16 readable/writable `u32`s (64 bytes).
  unsafe {
    let d = load_ptr(dst16.cast());
    store_ptr(dst16.cast(), over_16_inlane_u8(d, v, inv1, zero));
  }
}

/// Block-fill helper: writes 128 pixels at `dp` from LUT/pixel values.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - The destination pointer must be valid for reads and writes of 128 `u32`, with no
///   other live reference to them.
/// - `lut_ptr` must be valid for reads of 1024 `u32` not overlapping the destination.
///   Any `idx` is fine: every lane is masked `& 1023` before use.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn emit_8x_16_avx512<const OPAQUE_LUT: bool>(dp: *mut u32, lut_ptr: *const u32, idx: __m512i) {
  let mut cur = _mm512_and_si512(idx, _mm512_set1_epi32(1023));
  // SAFETY: every lane of `cur` is masked to `0..1024` (1024-entry LUT by contract); the
  // sub-blocks `dp + k*W .. dp + k*W + W` tile exactly the contract's 128 `u32` (k < 128/W).
  unsafe {
    for qi in 0..4usize {
      let base_dp = dp.add(qi * 32);
      let q = _mm512_castsi512_si128(cur);
      let a = _mm_cvtsi128_si64(q) as u64;
      let b = _mm_extract_epi64::<1>(q) as u64;
      emit_8x_pair_avx512::<OPAQUE_LUT>(base_dp, *lut_ptr.add((a as u32) as usize), *lut_ptr.add((a >> 32) as usize));
      emit_8x_pair_avx512::<OPAQUE_LUT>(base_dp.add(16), *lut_ptr.add((b as u32) as usize), *lut_ptr.add((b >> 32) as usize));
      cur = _mm512_alignr_epi32::<4>(cur, cur);
    }
  }
}

/// Block-fill helper: writes 64 pixels at `dp` from LUT/pixel values.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - The destination pointer must be valid for reads and writes of 64 `u32`, with no
///   other live reference to them.
/// - `lut_ptr` must be valid for reads of 1024 `u32` not overlapping the destination.
///   Any `idx` is fine: every lane is masked `& 1023` before use.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn emit_8x_8_avx512<const OPAQUE_LUT: bool>(dp: *mut u32, lut_ptr: *const u32, idx: __m256i) {
  let idx_m = _mm256_and_si256(idx, _mm256_set1_epi32(1023));
  // SAFETY: every lane of `idx_m` is masked to `0..1024` (1024-entry LUT by contract); the
  // sub-blocks `dp + k*W .. dp + k*W + W` tile exactly the contract's 64 `u32` (k < 64/W).
  unsafe {
    let emit_q = |base_dp: *mut u32, q: __m128i| {
      let a = _mm_cvtsi128_si64(q) as u64;
      let b = _mm_extract_epi64::<1>(q) as u64;
      emit_8x_pair_avx512::<OPAQUE_LUT>(base_dp, *lut_ptr.add((a as u32) as usize), *lut_ptr.add((a >> 32) as usize));
      emit_8x_pair_avx512::<OPAQUE_LUT>(base_dp.add(16), *lut_ptr.add((b as u32) as usize), *lut_ptr.add((b >> 32) as usize));
    };
    emit_q(dp, _mm256_castsi256_si128(idx_m));
    emit_q(dp.add(32), _mm256_extracti128_si256::<1>(idx_m));
  }
}

/// Block-fill helper: writes 16 pixels at `dp` from LUT/pixel values.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - The destination pointer must be valid for reads and writes of 16 `u32`, with no
///   other live reference to them.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn emit_4x_quad_avx512<const OPAQUE_LUT: bool>(dst16: *mut u32, p0: u32, p1: u32, p2: u32, p3: u32, dup4: __m512i) {
  if !OPAQUE_LUT && (p0 | p1 | p2 | p3) == 0 {
    return;
  }
  let lo = _mm_cvtsi64_si128((u64::from(p0) | (u64::from(p1) << 32)) as i64);
  let hi = _mm_cvtsi64_si128((u64::from(p2) | (u64::from(p3) << 32)) as i64);
  let s4 = core::arch::x86_64::_mm_unpacklo_epi64(lo, hi);
  let v = _mm512_permutexvar_epi32(dup4, _mm512_castsi128_si512(s4));
  if OPAQUE_LUT || (p0 & p1 & p2 & p3) >= 0xff00_0000 {
    // SAFETY: the caller guarantees `dst16` points to 16 writable `u32`s (64 bytes).
    unsafe { store_ptr(dst16.cast(), v) };
  } else {
    let zero = _mm512_setzero_si512();
    let inv1 = _mm512_sub_epi16(_mm512_set1_epi16(256), splat_alpha(_mm512_unpacklo_epi8(v, zero)));
    // SAFETY: the caller guarantees `dst16` points to 16 readable/writable `u32`s (64 bytes).
    unsafe {
      let d = load_ptr(dst16.cast());
      store_ptr(dst16.cast(), over_16_inlane_u8(d, v, inv1, zero));
    }
  }
}

/// Block-fill helper: writes 64 pixels at `dp` from LUT/pixel values.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - The destination pointer must be valid for reads and writes of 64 `u32`, with no
///   other live reference to them.
/// - `lut_ptr` must be valid for reads of 1024 `u32` not overlapping the destination.
///   Any `idx` is fine: every lane is masked `& 1023` before use.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn emit_4x_16_avx512<const OPAQUE_LUT: bool>(dp: *mut u32, lut_ptr: *const u32, idx: __m512i, dup4: __m512i) {
  let mut cur = _mm512_and_si512(idx, _mm512_set1_epi32(1023));
  // SAFETY: every lane of `cur` is masked to `0..1024` (1024-entry LUT by contract); the
  // sub-blocks `dp + k*W .. dp + k*W + W` tile exactly the contract's 64 `u32` (k < 64/W).
  unsafe {
    for qi in 0..4usize {
      let q = _mm512_castsi512_si128(cur);
      let a = _mm_cvtsi128_si64(q) as u64;
      let b = _mm_extract_epi64::<1>(q) as u64;
      emit_4x_quad_avx512::<OPAQUE_LUT>(
        dp.add(qi * 16),
        *lut_ptr.add((a as u32) as usize),
        *lut_ptr.add((a >> 32) as usize),
        *lut_ptr.add((b as u32) as usize),
        *lut_ptr.add((b >> 32) as usize),
        dup4,
      );
      cur = _mm512_alignr_epi32::<4>(cur, cur);
    }
  }
}

/// Block-fill helper: writes 32 pixels at `dp` from LUT/pixel values.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - The destination pointer must be valid for reads and writes of 32 `u32`, with no
///   other live reference to them.
/// - `lut_ptr` must be valid for reads of 1024 `u32` not overlapping the destination.
///   Any `idx` is fine: every lane is masked `& 1023` before use.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn emit_4x_8_avx512<const OPAQUE_LUT: bool>(dp: *mut u32, lut_ptr: *const u32, idx: __m256i, dup4: __m512i) {
  let idx_m = _mm256_and_si256(idx, _mm256_set1_epi32(1023));
  // SAFETY: every lane of `idx_m` is masked to `0..1024` (1024-entry LUT by contract); the
  // sub-blocks `dp + k*W .. dp + k*W + W` tile exactly the contract's 32 `u32` (k < 32/W).
  unsafe {
    let emit_q = |dst16: *mut u32, q: __m128i| {
      let a = _mm_cvtsi128_si64(q) as u64;
      let b = _mm_extract_epi64::<1>(q) as u64;
      emit_4x_quad_avx512::<OPAQUE_LUT>(
        dst16,
        *lut_ptr.add((a as u32) as usize),
        *lut_ptr.add((a >> 32) as usize),
        *lut_ptr.add((b as u32) as usize),
        *lut_ptr.add((b >> 32) as usize),
        dup4,
      );
    };
    emit_q(dp, _mm256_castsi256_si128(idx_m));
    emit_q(dp.add(16), _mm256_extracti128_si256::<1>(idx_m));
  }
}

/// Block-fill helper: writes 16 pixels at `dp` from LUT/pixel values.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - The destination pointer must be valid for reads and writes of 16 `u32`, with no
///   other live reference to them.
/// - `lut_ptr` must be valid for reads of 1024 `u32` not overlapping the destination.
///   Any `idx` is fine: every lane is masked `& 1023` before use.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn emit_4x_4_avx512<const OPAQUE_LUT: bool>(dp: *mut u32, lut_ptr: *const u32, idx: __m128i, dup4: __m512i) {
  // SAFETY: Masking each lane with `& 1023` keeps every offset in `0..1024`; caller guarantees `dp` has 16 writable `u32`s.
  unsafe {
    let a = _mm_cvtsi128_si64(idx) as u64;
    let b = _mm_extract_epi64::<1>(idx) as u64;
    emit_4x_quad_avx512::<OPAQUE_LUT>(
      dp,
      *lut_ptr.add(((a as u32) as usize) & 1023),
      *lut_ptr.add(((a >> 32) as usize) & 1023),
      *lut_ptr.add(((b as u32) as usize) & 1023),
      *lut_ptr.add(((b >> 32) as usize) & 1023),
      dup4,
    );
  }
}

/// 8-lane LUT lookup via scalar loads.
///
/// # Safety
/// The CPU must support the AVX-512 set, and `lut_ptr` must be valid for reads
/// of 1024 `u32`. Any `idx` is fine: every lane is masked `& 1023` first.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn lut_load_8_scalar(lut_ptr: *const u32, idx: __m256i) -> __m256i {
  let idx_m = _mm256_and_si256(idx, _mm256_set1_epi32(1023));
  // SAFETY: Every lane in `idx_m` is masked to `0..1024`, and caller guarantees `lut_ptr` has 1024 entries.
  unsafe {
    let load4 = |q: __m128i| -> __m128i {
      let a = _mm_cvtsi128_si64(q) as u64;
      let b = _mm_extract_epi64::<1>(q) as u64;
      let p0 = *lut_ptr.add((a as u32) as usize);
      let p1 = *lut_ptr.add((a >> 32) as usize);
      let p2 = *lut_ptr.add((b as u32) as usize);
      let p3 = *lut_ptr.add((b >> 32) as usize);
      let lo = _mm_cvtsi64_si128((u64::from(p0) | (u64::from(p1) << 32)) as i64);
      let hi = _mm_cvtsi64_si128((u64::from(p2) | (u64::from(p3) << 32)) as i64);
      core::arch::x86_64::_mm_unpacklo_epi64(lo, hi)
    };
    let v0 = load4(_mm256_castsi256_si128(idx_m));
    let v1 = load4(_mm256_extracti128_si256::<1>(idx_m));
    core::arch::x86_64::_mm256_inserti128_si256::<1>(core::arch::x86_64::_mm256_castsi128_si256(v0), v1)
  }
}

/// Masked 8-lane source-over of `sv` onto `dp` (lanes with a clear `mask` bit untouched).
///
/// # Safety
/// The CPU must support the AVX-512 set, and for every set bit `i` of `mask`,
/// `dp.add(i)` must be valid for reads and writes of one `u32` (no other live
/// reference). Masked-off lanes are never accessed (AVX-512 masked load/store
/// suppress them), so `dp` may point at the last `popcount(mask)` pixels of a buffer.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn blend_src_over_k255_8_masked_512(dp: *mut u32, mask: u8, sv: __m256i) {
  // SAFETY: Caller guarantees `dp` has writable `u32` elements for every set bit in `mask`.
  // AVX-512VL masked load/store suppresses memory faults on all zero-mask lanes.
  unsafe {
    let src_nz = _mm256_mask_test_epi32_mask(mask, sv, sv);
    if src_nz == 0 {
      return;
    }
    let opaque_thresh = _mm256_set1_epi32(0xFF00_0000u32 as i32);
    let non_opaque = _mm256_mask_cmplt_epu32_mask(src_nz, sv, opaque_thresh);
    if non_opaque == 0 {
      _mm256_mask_storeu_epi32(dp.cast(), src_nz, sv);
      return;
    }
    let dv = _mm256_maskz_loadu_epi32(mask, dp.cast());
    let s16 = _mm512_cvtepu8_epi16(sv);
    let d16 = _mm512_cvtepu8_epi16(dv);
    let sa = _mm512_shufflehi_epi16::<0xFF>(_mm512_shufflelo_epi16::<0xFF>(s16));
    let inv = _mm512_sub_epi16(_mm512_set1_epi16(256), sa);
    let out16 = _mm512_add_epi16(s16, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d16, inv)));
    let out = _mm512_cvtusepi16_epi8(out16);
    _mm256_mask_storeu_epi32(dp.cast(), src_nz, out);
  }
}

/// Block-fill helper: writes 16 pixels at `dp` from LUT/pixel values.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - The destination pointer must be valid for reads and writes of 16 `u32`, with no
///   other live reference to them.
/// - `lut_ptr` must be valid for reads of 1024 `u32` not overlapping the destination.
///   Any `idx` is fine: every lane is masked `& 1023` before use.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn emit_2x_8_avx512<const OPAQUE_LUT: bool>(dp: *mut u32, lut_ptr: *const u32, idx: __m256i, dup2: __m512i) {
  // SAFETY: Caller guarantees `dp` has 16 writable `u32`s and `lut_ptr` has 1024 entries.
  unsafe {
    let s8 = lut_load_8_scalar(lut_ptr, idx);
    let v = _mm512_permutexvar_epi32(dup2, _mm512_castsi256_si512(s8));
    if OPAQUE_LUT {
      store_ptr(dp.cast(), v);
    } else {
      blend_src_over_k255(&mut *dp.cast::<[u32; 16]>(), v);
    }
  }
}

/// Block-fill helper: writes 32 pixels at `dp` from LUT/pixel values.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`use_avx512()`).
/// - The destination pointer must be valid for reads and writes of 32 `u32`, with no
///   other live reference to them.
/// - `lut_ptr` must be valid for reads of 1024 `u32` not overlapping the destination.
///   Any `idx` is fine: every lane is masked `& 1023` before use.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn emit_2x_16_avx512<const OPAQUE_LUT: bool>(dp: *mut u32, lut_ptr: *const u32, idx: __m512i, dup2: __m512i) {
  let lo_idx = _mm512_castsi512_si256(idx);
  let hi_idx = _mm512_extracti64x4_epi64::<1>(idx);
  // SAFETY: Caller guarantees `dp` has 32 writable `u32`s and `lut_ptr` has 1024 entries.
  unsafe {
    emit_2x_8_avx512::<OPAQUE_LUT>(dp, lut_ptr, lo_idx, dup2);
    emit_2x_8_avx512::<OPAQUE_LUT>(dp.add(16), lut_ptr, hi_idx, dup2);
  }
}

/// Evaluates a full-coverage (`cov == 255`) radial gradient span `[x0, x0 + dst.len())`
/// on scanline `y` using 16-wide AVX-512 `sqrt`, inlined 512-bit smooth-step fills
/// (`32/16/8/4/2`), and `vpermd`/`vpermi2d`/scalar 1x LUT lookups with zero per-iteration
/// `db_zero` branches (`step_y == 0.0` when `sdb == 0.0`).
///
/// # Safety
/// - The CPU must support the AVX-512 set (`avx2,avx512f,avx512bw,avx512dq,avx512vl` plus
///   implied features; see `use_avx512`).
/// - `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the
///   `as_ptr()` of a live `&[u32; 1024]`), and those entries must not overlap
///   `dst` for the duration of the call.
///
/// Nothing else is required for memory safety: every LUT offset is masked
/// `& 1023` / clamped to `0..=1023` (or goes through a permute helper whose window
/// base is clamped), and every store is bounded by `dst.len()`; `ctx`, the float
/// arguments and the split points may hold any value (NaN/inf included).
#[inline(never)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
pub(crate) unsafe fn radial_span_full_precomputed_avx512<const OPAQUE_LUT: bool>(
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

  // SAFETY: (whole block) with `dp = dst.as_mut_ptr()` the only pointer into `dst`:
  // - Invariant `dp + rem == dst.as_ptr() + n`: every block hands `[dp, dp + B)` to an
  //   `emit_*` helper whose contract is exactly B pixels (or stores B pixels) only when
  //   `rem >= B`, then `dp += B`, `rem -= B`; `radial_span_1x_avx512` gets
  //   `count16 = rem >> 4` (`16*count16 <= rem`).
  // - Masked epilogue: `take = rem.min(8)`, `mask = (1 << take) - 1` enables lanes `< take
  //   <= rem` only; AVX-512 masked stores/loads never touch disabled lanes.
  // - LUT: helpers mask every index `& 1023`; scalar tail uses `idx & 1023`.
  // - `to_int_unchecked`: `sq = sqrt(sum of squares).min(1023.0)`: the sum is `>= +0`,
  //   NaN or +inf, and `f32::min` maps NaN/+inf to 1023, so `sq + 0.5 ∈ [0.5, 1023.5]`.
  // - `&mut *dp.cast::<[u32; 16]>()`: `rem >= 16` there and `dp` is the only live pointer.
  unsafe {
    if rem >= 16 {
      // Smooth 32x: 512px per single 16-wide `_mm512_sqrt_ps` (+ 256px 8-wide tail).
      if smooth_step == 32 && rem >= 256 {
        if rem >= 512 {
          let max_sv_512 = _mm512_set1_ps(1023.0);
          let half_512 = _mm512_set1_ps(0.5);
          let sdav_512 = _mm512_set1_ps(ctx.sda);
          let sdbv_512 = _mm512_set1_ps(ctx.sdb);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid32 = _mm512_setr_ps(15.5, 47.5, 79.5, 111.5, 143.5, 175.5, 207.5, 239.5, 271.5, 303.5, 335.5, 367.5, 399.5, 431.5, 463.5, 495.5);
          let mut sx_k = _mm512_add_ps(_mm512_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm512_mul_ps(mid32, sdav_512));
          let mut sy_k = _mm512_add_ps(_mm512_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm512_mul_ps(mid32, sdbv_512));
          let step_x = _mm512_set1_ps(512.0 * ctx.sda);
          let step_y = _mm512_set1_ps(512.0 * ctx.sdb);
          while rem >= 512 {
            let gg = _mm512_add_ps(_mm512_mul_ps(sx_k, sx_k), _mm512_mul_ps(sy_k, sy_k));
            let sq = _mm512_min_ps(_mm512_sqrt_ps(gg), max_sv_512);
            let idx = _mm512_cvttps_epi32(_mm512_add_ps(sq, half_512));
            sx_k = _mm512_add_ps(sx_k, step_x);
            sy_k = _mm512_add_ps(sy_k, step_y);
            emit_32x_16_avx512::<OPAQUE_LUT>(dp, lut_ptr, idx);
            dp = dp.add(512);
            rem -= 512;
          }
          cur_x0 = x0 + (n - rem);
        }
        if rem >= 256 {
          let max_sv_256 = _mm256_set1_ps(1023.0);
          let half_256 = _mm256_set1_ps(0.5);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid32 = _mm256_setr_ps(15.5, 47.5, 79.5, 111.5, 143.5, 175.5, 207.5, 239.5);
          let sx_k = _mm256_add_ps(_mm256_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm256_mul_ps(mid32, _mm256_set1_ps(ctx.sda)));
          let sy_k = _mm256_add_ps(_mm256_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm256_mul_ps(mid32, _mm256_set1_ps(ctx.sdb)));
          let gg = _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), _mm256_mul_ps(sy_k, sy_k));
          let sq = _mm256_min_ps(_mm256_sqrt_ps(gg), max_sv_256);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(sq, half_256));
          emit_32x_8_avx512::<OPAQUE_LUT>(dp, lut_ptr, idx);
          dp = dp.add(256);
          rem -= 256;
          cur_x0 = x0 + (n - rem);
        }
        if rem == 0 {
          return;
        }
      }

      // Smooth 16x: exact 128px block alignment (256px = 2x128px + 128px) matching AVX2 bit-for-bit.
      if smooth_step >= 16 && rem >= 128 {
        if rem >= 256 {
          let max_sv_512 = _mm512_set1_ps(1023.0);
          let half_512 = _mm512_set1_ps(0.5);
          let sdav_512 = _mm512_set1_ps(ctx.sda);
          let sdbv_512 = _mm512_set1_ps(ctx.sdb);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid16 = _mm512_setr_ps(7.5, 23.5, 39.5, 55.5, 71.5, 87.5, 103.5, 119.5, 135.5, 151.5, 167.5, 183.5, 199.5, 215.5, 231.5, 247.5);
          let mut sx_k = _mm512_add_ps(_mm512_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm512_mul_ps(mid16, sdav_512));
          let mut sy_k = _mm512_add_ps(_mm512_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm512_mul_ps(mid16, sdbv_512));
          let step_x = _mm512_set1_ps(256.0 * ctx.sda);
          let step_y = _mm512_set1_ps(256.0 * ctx.sdb);
          while rem >= 256 {
            let gg = _mm512_add_ps(_mm512_mul_ps(sx_k, sx_k), _mm512_mul_ps(sy_k, sy_k));
            let sq = _mm512_min_ps(_mm512_sqrt_ps(gg), max_sv_512);
            let idx = _mm512_cvttps_epi32(_mm512_add_ps(sq, half_512));
            sx_k = _mm512_add_ps(sx_k, step_x);
            sy_k = _mm512_add_ps(sy_k, step_y);
            emit_16x_16_avx512::<OPAQUE_LUT>(dp, lut_ptr, idx);
            dp = dp.add(256);
            rem -= 256;
          }
          cur_x0 = x0 + (n - rem);
        }
        if rem >= 128 {
          let max_sv_256 = _mm256_set1_ps(1023.0);
          let half_256 = _mm256_set1_ps(0.5);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid16 = _mm256_setr_ps(7.5, 23.5, 39.5, 55.5, 71.5, 87.5, 103.5, 119.5);
          let sx_k = _mm256_add_ps(_mm256_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm256_mul_ps(mid16, _mm256_set1_ps(ctx.sda)));
          let sy_k = _mm256_add_ps(_mm256_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm256_mul_ps(mid16, _mm256_set1_ps(ctx.sdb)));
          let gg = _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), _mm256_mul_ps(sy_k, sy_k));
          let sq = _mm256_min_ps(_mm256_sqrt_ps(gg), max_sv_256);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(sq, half_256));
          emit_16x_8_avx512::<OPAQUE_LUT>(dp, lut_ptr, idx);
          dp = dp.add(128);
          rem -= 128;
          cur_x0 = x0 + (n - rem);
        }
        if rem == 0 {
          return;
        }
      }

      // Smooth 8x: exact 64px block alignment (128px = 2x64px + 64px) matching AVX2 bit-for-bit.
      if smooth_step >= 8 && rem >= 64 {
        if rem >= 128 {
          let max_sv_512 = _mm512_set1_ps(1023.0);
          let half_512 = _mm512_set1_ps(0.5);
          let sdav_512 = _mm512_set1_ps(ctx.sda);
          let sdbv_512 = _mm512_set1_ps(ctx.sdb);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid8 = _mm512_setr_ps(3.5, 11.5, 19.5, 27.5, 35.5, 43.5, 51.5, 59.5, 67.5, 75.5, 83.5, 91.5, 99.5, 107.5, 115.5, 123.5);
          let mut sx_k = _mm512_add_ps(_mm512_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm512_mul_ps(mid8, sdav_512));
          let mut sy_k = _mm512_add_ps(_mm512_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm512_mul_ps(mid8, sdbv_512));
          let step_x = _mm512_set1_ps(128.0 * ctx.sda);
          let step_y = _mm512_set1_ps(128.0 * ctx.sdb);
          while rem >= 128 {
            let gg = _mm512_add_ps(_mm512_mul_ps(sx_k, sx_k), _mm512_mul_ps(sy_k, sy_k));
            let sq = _mm512_min_ps(_mm512_sqrt_ps(gg), max_sv_512);
            let idx = _mm512_cvttps_epi32(_mm512_add_ps(sq, half_512));
            sx_k = _mm512_add_ps(sx_k, step_x);
            sy_k = _mm512_add_ps(sy_k, step_y);
            emit_8x_16_avx512::<OPAQUE_LUT>(dp, lut_ptr, idx);
            dp = dp.add(128);
            rem -= 128;
          }
          cur_x0 = x0 + (n - rem);
        }
        if rem >= 64 {
          let max_sv_256 = _mm256_set1_ps(1023.0);
          let half_256 = _mm256_set1_ps(0.5);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid8 = _mm256_setr_ps(3.5, 11.5, 19.5, 27.5, 35.5, 43.5, 51.5, 59.5);
          let sx_k = _mm256_add_ps(_mm256_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm256_mul_ps(mid8, _mm256_set1_ps(ctx.sda)));
          let sy_k = _mm256_add_ps(_mm256_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm256_mul_ps(mid8, _mm256_set1_ps(ctx.sdb)));
          let gg = _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), _mm256_mul_ps(sy_k, sy_k));
          let sq = _mm256_min_ps(_mm256_sqrt_ps(gg), max_sv_256);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(sq, half_256));
          emit_8x_8_avx512::<OPAQUE_LUT>(dp, lut_ptr, idx);
          dp = dp.add(64);
          rem -= 64;
          cur_x0 = x0 + (n - rem);
        }
        if rem == 0 {
          return;
        }
      }

      // Smooth 4x: exact 32px block alignment (64px = 2x32px + 32px) matching AVX2 bit-for-bit.
      if smooth_step >= 4 && rem >= 32 {
        let dup4 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        if rem >= 64 {
          let max_sv_512 = _mm512_set1_ps(1023.0);
          let half_512 = _mm512_set1_ps(0.5);
          let sdav_512 = _mm512_set1_ps(ctx.sda);
          let sdbv_512 = _mm512_set1_ps(ctx.sdb);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid4 = _mm512_setr_ps(1.5, 5.5, 9.5, 13.5, 17.5, 21.5, 25.5, 29.5, 33.5, 37.5, 41.5, 45.5, 49.5, 53.5, 57.5, 61.5);
          let mut sx_k = _mm512_add_ps(_mm512_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm512_mul_ps(mid4, sdav_512));
          let mut sy_k = _mm512_add_ps(_mm512_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm512_mul_ps(mid4, sdbv_512));
          let step_x = _mm512_set1_ps(64.0 * ctx.sda);
          let step_y = _mm512_set1_ps(64.0 * ctx.sdb);
          while rem >= 64 {
            let gg = _mm512_add_ps(_mm512_mul_ps(sx_k, sx_k), _mm512_mul_ps(sy_k, sy_k));
            let sq = _mm512_min_ps(_mm512_sqrt_ps(gg), max_sv_512);
            let idx = _mm512_cvttps_epi32(_mm512_add_ps(sq, half_512));
            sx_k = _mm512_add_ps(sx_k, step_x);
            sy_k = _mm512_add_ps(sy_k, step_y);
            emit_4x_16_avx512::<OPAQUE_LUT>(dp, lut_ptr, idx, dup4);
            dp = dp.add(64);
            rem -= 64;
          }
          cur_x0 = x0 + (n - rem);
        }
        if rem >= 32 {
          let max_sv_256 = _mm256_set1_ps(1023.0);
          let half_256 = _mm256_set1_ps(0.5);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid4 = _mm256_setr_ps(1.5, 5.5, 9.5, 13.5, 17.5, 21.5, 25.5, 29.5);
          let sx_k = _mm256_add_ps(_mm256_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm256_mul_ps(mid4, _mm256_set1_ps(ctx.sda)));
          let sy_k = _mm256_add_ps(_mm256_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm256_mul_ps(mid4, _mm256_set1_ps(ctx.sdb)));
          let gg = _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), _mm256_mul_ps(sy_k, sy_k));
          let sq = _mm256_min_ps(_mm256_sqrt_ps(gg), max_sv_256);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(sq, half_256));
          emit_4x_8_avx512::<OPAQUE_LUT>(dp, lut_ptr, idx, dup4);
          dp = dp.add(32);
          rem -= 32;
          cur_x0 = x0 + (n - rem);
        }
        if rem == 0 {
          return;
        }
      }

      // Smooth 2x: exact 16px block alignment (32px = 2x16px + 16px) matching AVX2 bit-for-bit.
      if smooth_step >= 2 && rem >= 16 {
        let dup2 = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
        if rem >= 32 {
          let max_sv_512 = _mm512_set1_ps(1023.0);
          let half_512 = _mm512_set1_ps(0.5);
          let sdav_512 = _mm512_set1_ps(ctx.sda);
          let sdbv_512 = _mm512_set1_ps(ctx.sdb);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid2 = _mm512_setr_ps(0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5, 16.5, 18.5, 20.5, 22.5, 24.5, 26.5, 28.5, 30.5);
          let mut sx_k = _mm512_add_ps(_mm512_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm512_mul_ps(mid2, sdav_512));
          let mut sy_k = _mm512_add_ps(_mm512_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm512_mul_ps(mid2, sdbv_512));
          let step_x = _mm512_set1_ps(32.0 * ctx.sda);
          let step_y = _mm512_set1_ps(32.0 * ctx.sdb);
          while rem >= 32 {
            let gg = _mm512_add_ps(_mm512_mul_ps(sx_k, sx_k), _mm512_mul_ps(sy_k, sy_k));
            let sq = _mm512_min_ps(_mm512_sqrt_ps(gg), max_sv_512);
            let idx = _mm512_cvttps_epi32(_mm512_add_ps(sq, half_512));
            sx_k = _mm512_add_ps(sx_k, step_x);
            sy_k = _mm512_add_ps(sy_k, step_y);
            emit_2x_16_avx512::<OPAQUE_LUT>(dp, lut_ptr, idx, dup2);
            dp = dp.add(32);
            rem -= 32;
          }
          cur_x0 = x0 + (n - rem);
        }
        if rem >= 16 {
          let max_sv_256 = _mm256_set1_ps(1023.0);
          let half_256 = _mm256_set1_ps(0.5);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid2 = _mm256_setr_ps(0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5);
          let sx_k = _mm256_add_ps(_mm256_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm256_mul_ps(mid2, _mm256_set1_ps(ctx.sda)));
          let sy_k = _mm256_add_ps(_mm256_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm256_mul_ps(mid2, _mm256_set1_ps(ctx.sdb)));
          let gg = _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), _mm256_mul_ps(sy_k, sy_k));
          let sq = _mm256_min_ps(_mm256_sqrt_ps(gg), max_sv_256);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(sq, half_256));
          emit_2x_8_avx512::<OPAQUE_LUT>(dp, lut_ptr, idx, dup2);
          dp = dp.add(16);
          rem -= 16;
          cur_x0 = x0 + (n - rem);
        }
        if rem == 0 {
          return;
        }
      }

      // Exact 1x: 16-wide AVX-512 (vpermd/vpermi2d/scalar loads).
      if rem >= 16 {
        let count16 = rem >> 4;
        let done = count16 << 4;
        radial_span_1x_avx512::<OPAQUE_LUT>(dp, count16, lut_ptr, ctx, row_sx0, row_sy0, cur_x0);
        dp = dp.add(done);
        rem -= done;
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
    }

    // Exact 1x masked 8-wide AVX-512VL epilogue for `rem in 2..=15` (runs 1x for `2..=8`, 2x for `9..=15`).
    if rem >= 2 {
      let max_sv_256 = _mm256_set1_ps(1023.0);
      let half_256 = _mm256_set1_ps(0.5);
      let sdav_256 = _mm256_set1_ps(ctx.sda);
      let sdbv_256 = _mm256_set1_ps(ctx.sdb);
      let lanes8 = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
      while rem >= 2 {
        let take = rem.min(8);
        let mask: u8 = if take == 8 { 0xFF } else { ((1u32 << take) - 1) as u8 };
        let start_col_f = (cur_x0 as i32) as f32;
        let sx_k = _mm256_add_ps(_mm256_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm256_mul_ps(lanes8, sdav_256));
        let sy_k = _mm256_add_ps(_mm256_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm256_mul_ps(lanes8, sdbv_256));
        let gg = _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), _mm256_mul_ps(sy_k, sy_k));
        let sq = _mm256_min_ps(_mm256_sqrt_ps(gg), max_sv_256);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sq, half_256));
        let sv = lut_load_8_scalar(lut_ptr, idx);
        if OPAQUE_LUT {
          _mm256_mask_storeu_epi32(dp.cast(), mask, sv);
        } else {
          blend_src_over_k255_8_masked_512(dp, mask, sv);
        }
        dp = dp.add(take);
        rem -= take;
        cur_x0 += take;
      }
    }

    if rem == 1 {
      let xf = (cur_x0 as i32) as f32;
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
    }
  }
}

/// Evaluates an inner radial chord with optional two-zone (`core_lo..core_hi`) and
/// inner-flat (`flat_lo..flat_hi`) splitting on AVX-512.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`avx2,avx512f,avx512bw,avx512dq,avx512vl` plus
///   implied features; see `use_avx512`).
/// - `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the
///   `as_ptr()` of a live `&[u32; 1024]`), and those entries must not overlap
///   `mid` for the duration of the call.
///
/// Nothing else is required for memory safety: every LUT offset is masked
/// `& 1023` / clamped to `0..=1023` (or goes through a permute helper whose window
/// base is clamped), and every store is bounded by `mid.len()`; `ctx`, the float
/// arguments and the split points may hold any value (NaN/inf included).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn radial_mid_with_core_and_flat_avx512<const OPAQUE_LUT: bool>(
  mid: &mut [u32],
  lut_ptr: *const u32,
  ctx: &super::RadialHoisted,
  row_sx0: f32,
  row_sy0: f32,
  mid_x0: usize,
  flat_lo: usize,
  flat_hi: usize,
  core_lo: usize,
  core_hi: usize,
) {
  let mid_x1 = mid_x0 + mid.len();
  // SAFETY: `seg`, `m_left`, `m_right` are checked sub-slices of `mid` (so disjoint from the
  // LUT by contract); `lut_ptr` is this fn's 1024-entry LUT; the AVX-512 set is this fn's
  // precondition and the closure only runs inside this call.
  let eval_with_flat = |seg: &mut [u32], seg_x0: usize, step: u8| unsafe {
    let seg_x1 = seg_x0 + seg.len();
    let fl = flat_lo.max(seg_x0).min(seg_x1) - seg_x0;
    let fh = flat_hi.max(seg_x0).min(seg_x1) - seg_x0;
    if fh > fl {
      let (m_left, m_rest) = seg.split_at_mut(fl);
      let (m_flat, m_right) = m_rest.split_at_mut(fh - fl);
      if !m_left.is_empty() {
        radial_span_full_precomputed_avx512::<OPAQUE_LUT>(m_left, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0);
      }
      if OPAQUE_LUT {
        fill_u32_local_avx512(m_flat, ctx.inner_px);
      } else if (ctx.inner_px >> 24) != 0 {
        over_uniform_local_avx512(m_flat, ctx.inner_px);
      }
      if !m_right.is_empty() {
        radial_span_full_precomputed_avx512::<OPAQUE_LUT>(m_right, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0 + fh);
      }
    } else if !seg.is_empty() {
      radial_span_full_precomputed_avx512::<OPAQUE_LUT>(seg, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0);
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
  // SAFETY: `t_left`/`t_right` are checked sub-slices of `mid`; LUT + CPU features from
  // this fn's contract.
  unsafe {
    if !t_left.is_empty() {
      radial_span_full_precomputed_avx512::<OPAQUE_LUT>(t_left, lut_ptr, ctx, ctx.tail_smooth_step, row_sx0, row_sy0, mid_x0);
    }
    eval_with_flat(core, mid_x0 + cl, ctx.smooth_step);
    if !t_right.is_empty() {
      radial_span_full_precomputed_avx512::<OPAQUE_LUT>(t_right, lut_ptr, ctx, ctx.tail_smooth_step, row_sx0, row_sy0, mid_x0 + ch);
    }
  }
}

/// Applies outer/flat/core splits to a full-coverage radial span.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`avx2,avx512f,avx512bw,avx512dq,avx512vl` plus
///   implied features; see `use_avx512`).
/// - `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the
///   `as_ptr()` of a live `&[u32; 1024]`), and those entries must not overlap
///   `dst_span` for the duration of the call.
///
/// Nothing else is required for memory safety: every LUT offset is masked
/// `& 1023` / clamped to `0..=1023` (or goes through a permute helper whose window
/// base is clamped), and every store is bounded by `dst_span.len()`; `ctx`, the float
/// arguments and the split points may hold any value (NaN/inf included).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
pub(super) unsafe fn radial_span_full_with_splits_avx512<const OPAQUE_LUT: bool>(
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
      fill_u32_local_avx512(dst_span, ctx.outer_px);
    } else if !ctx.outer_zero {
      over_uniform_local_avx512(dst_span, ctx.outer_px);
    }
    return;
  }
  let (left, rest) = dst_span.split_at_mut(in_lo);
  let (mid, right) = rest.split_at_mut(in_hi - in_lo);
  if !left.is_empty() {
    if OPAQUE_LUT {
      fill_u32_local_avx512(left, ctx.outer_px);
    } else if !ctx.outer_zero {
      over_uniform_local_avx512(left, ctx.outer_px);
    }
  }
  if !right.is_empty() {
    if OPAQUE_LUT {
      fill_u32_local_avx512(right, ctx.outer_px);
    } else if !ctx.outer_zero {
      over_uniform_local_avx512(right, ctx.outer_px);
    }
  }
  let (core_lo, core_hi) = if ctx.tail_smooth_step > ctx.smooth_step {
    ctx.core_bounds(row_sx0, row_sy0, row_lo, row_hi)
  } else {
    (0, 0)
  };
  // SAFETY: `mid` is a checked sub-slice of `dst_span`; LUT + CPU features from this fn's
  // contract; `core_lo/core_hi` may be anything (re-clamped inside).
  unsafe {
    radial_mid_with_core_and_flat_avx512::<OPAQUE_LUT>(mid, lut_ptr, ctx, row_sx0, row_sy0, x0 + in_lo, flat_lo, flat_hi, core_lo, core_hi);
  }
}

#[inline(always)]
fn blend_radial_partial_px_512<const OPAQUE_LUT: bool>(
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

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
fn blend_radial_partial_span_512<const OPAQUE_LUT: bool>(
  dst_span: &mut [u32],
  covu: u32,
  x0: usize,
  row_lo: usize,
  row_hi: usize,
  row_sx0: f32,
  row_sy0: f32,
  ctx: &super::RadialHoisted,
  lut: &[u32; 1024],
) {
  let len = dst_span.len();
  let x1 = x0 + len;
  if x1 <= row_lo || x0 >= row_hi {
    let src = ctx.outer_px;
    if (src >> 24) == 0 {
      return;
    }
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
    return;
  }
  if len >= 4 && x0 >= row_lo && x1 <= row_hi {
    // SAFETY: `dst_span` has `len >= 4` pixels, `lut` has 1024 entries, AVX-512 is active.
    #[allow(unsafe_code)]
    unsafe {
      let lut_ptr = lut.as_ptr();
      let mut dp = dst_span.as_mut_ptr();
      let mut rem = len;
      let mut cur_x0 = x0;
      let max_sv_256 = _mm256_set1_ps(1023.0);
      let half_256 = _mm256_set1_ps(0.5);
      let sdav_256 = _mm256_set1_ps(ctx.sda);
      let sdbv_256 = _mm256_set1_ps(ctx.sdb);
      let sy_sq_256 = _mm256_set1_ps(row_sy0 * row_sy0);
      let lanes8 = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
      let cov16 = _mm512_set1_epi16(covu as i16);
      let c256 = _mm512_set1_epi16(256);
      while rem >= 2 {
        let take = rem.min(8);
        let mask: u8 = if take == 8 { 0xFF } else { ((1u32 << take) - 1) as u8 };
        let start_col_f = (cur_x0 as i32) as f32;
        let sx_k = _mm256_add_ps(_mm256_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm256_mul_ps(lanes8, sdav_256));
        let gg = if ctx.db_zero {
          _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), sy_sq_256)
        } else {
          let sy_k = _mm256_add_ps(_mm256_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm256_mul_ps(lanes8, sdbv_256));
          _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), _mm256_mul_ps(sy_k, sy_k))
        };
        let sq = _mm256_min_ps(_mm256_sqrt_ps(gg), max_sv_256);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sq, half_256));
        let sv = lut_load_8_scalar(lut_ptr, idx);
        let nz = _mm256_mask_test_epi32_mask(mask, sv, sv);
        if nz != 0 {
          let s16 = div255_round(_mm512_mullo_epi16(_mm512_cvtepu8_epi16(sv), cov16));
          let d8 = _mm256_maskz_loadu_epi32(nz, dp.cast());
          let inv1 = _mm512_sub_epi16(c256, splat_alpha(s16));
          let res = _mm512_cvtusepi16_epi8(over_inv1(_mm512_cvtepu8_epi16(d8), s16, inv1));
          _mm256_mask_storeu_epi32(dp.cast(), nz, res);
        }
        dp = dp.add(take);
        rem -= take;
        cur_x0 += take;
      }
      if rem == 1 {
        blend_radial_partial_px_512::<OPAQUE_LUT>(&mut *dp, covu, cur_x0, row_lo, row_hi, row_sx0, row_sy0, ctx, lut);
      }
      return;
    }
  }
  for (k, d) in dst_span.iter_mut().enumerate() {
    blend_radial_partial_px_512::<OPAQUE_LUT>(d, covu, x0 + k, row_lo, row_hi, row_sx0, row_sy0, ctx, lut);
  }
}

/// Evaluates one scanline's Mode-S radial spans on x86_64 AVX-512 using precomputed `ctx`.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
pub(super) fn radial_row_spans_avx512<const OPAQUE_LUT: bool>(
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
          fill_u32_local_avx512(dst_span, ctx.outer_px);
        } else if !ctx.outer_zero {
          over_uniform_local_avx512(dst_span, ctx.outer_px);
        }
        continue;
      }
      let (left, rest) = dst_span.split_at_mut(in_lo);
      let (mid, right) = rest.split_at_mut(in_hi - in_lo);
      if !left.is_empty() {
        if OPAQUE_LUT {
          fill_u32_local_avx512(left, ctx.outer_px);
        } else if !ctx.outer_zero {
          over_uniform_local_avx512(left, ctx.outer_px);
        }
      }
      if !right.is_empty() {
        if OPAQUE_LUT {
          fill_u32_local_avx512(right, ctx.outer_px);
        } else if !ctx.outer_zero {
          over_uniform_local_avx512(right, ctx.outer_px);
        }
      }
      // SAFETY: `lut_ptr` points to 1024 valid `u32` entries; AVX-512 is active.
      #[allow(unsafe_code)]
      unsafe {
        radial_mid_with_core_and_flat_avx512::<OPAQUE_LUT>(mid, lut_ptr, ctx, row_sx0, row_sy0, x0 + in_lo, flat_lo, flat_hi, core_lo, core_hi);
      }
    } else {
      blend_radial_partial_span_512::<OPAQUE_LUT>(dst_span, u32::from(cov), x0, row_lo, row_hi, row_sx0, row_sy0, ctx, lut);
    }
  }
}

/// Hoisted per-shape `PlaneData::Spans` radial replay on x86_64 AVX-512.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_spans_radial_avx512(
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
  let mut core_lo = 0usize;
  let mut core_hi = 0usize;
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
        if ctx.tail_smooth_step > ctx.smooth_step {
          (core_lo, core_hi) = ctx.core_bounds(row_sx0, row_sy0, row_lo, row_hi);
        }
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
      let in_lo = row_lo.max(x0).min(x1) - x0;
      let in_hi = row_hi.max(x0).min(x1) - x0;
      if in_lo >= in_hi {
        if opaque_lut {
          fill_u32_local_avx512(dst_span, ctx.outer_px);
        } else if !ctx.outer_zero {
          over_uniform_local_avx512(dst_span, ctx.outer_px);
        }
        continue;
      }
      let (left, rest) = dst_span.split_at_mut(in_lo);
      let (mid, right) = rest.split_at_mut(in_hi - in_lo);
      if !left.is_empty() {
        if opaque_lut {
          fill_u32_local_avx512(left, ctx.outer_px);
        } else if !ctx.outer_zero {
          over_uniform_local_avx512(left, ctx.outer_px);
        }
      }
      if !right.is_empty() {
        if opaque_lut {
          fill_u32_local_avx512(right, ctx.outer_px);
        } else if !ctx.outer_zero {
          over_uniform_local_avx512(right, ctx.outer_px);
        }
      }
      // SAFETY: `lut_ptr` points to 1024 valid `u32` entries; AVX-512 is active.
      #[allow(unsafe_code)]
      unsafe {
        if opaque_lut { radial_mid_with_core_and_flat_avx512::<true>(mid, lut_ptr, ctx, row_sx0, row_sy0, x0 + in_lo, flat_lo, flat_hi, core_lo, core_hi); } else { radial_mid_with_core_and_flat_avx512::<false>(mid, lut_ptr, ctx, row_sx0, row_sy0, x0 + in_lo, flat_lo, flat_hi, core_lo, core_hi); }
      }
    } else {
      if opaque_lut { blend_radial_partial_span_512::<true>(dst_span, u32::from(cov), x0, row_lo, row_hi, row_sx0, row_sy0, ctx, lut); } else { blend_radial_partial_span_512::<false>(dst_span, u32::from(cov), x0, row_lo, row_hi, row_sx0, row_sy0, ctx, lut); }
    }
  }
  (min_x, max_x_out, min_y, max_y_out)
}

/// Replays all cached coverage rows (`PlaneData::Cov`) for a hoisted radial gradient on x86_64 AVX-512.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_cov_rows_radial_avx512(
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
          } else {
            super::over_uniform_premultiplied(dst_span, ctx.outer_px);
          }
          continue;
        }
        let (left, rest) = dst_span.split_at_mut(in_lo);
        let (mid, right) = rest.split_at_mut(in_hi - in_lo);
        if !left.is_empty() {
          if opaque_lut {
            super::fill_u32_fast(left, ctx.outer_px);
          } else {
            super::over_uniform_premultiplied(left, ctx.outer_px);
          }
        }
        if !right.is_empty() {
          if opaque_lut {
            super::fill_u32_fast(right, ctx.outer_px);
          } else {
            super::over_uniform_premultiplied(right, ctx.outer_px);
          }
        }
        // SAFETY: the AVX-512 set is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`
        // (1024 readable entries); the destination is a checked sub-slice of a distinct `&mut`
        // buffer, so it cannot overlap `lut`.
        #[allow(unsafe_code)]
        unsafe {
          if opaque_lut { radial_mid_with_core_and_flat_avx512::<true>(mid, lut_ptr, ctx, row_sx0, row_sy0, run_x0 + in_lo, flat_lo, flat_hi, core_lo, core_hi); } else { radial_mid_with_core_and_flat_avx512::<false>(mid, lut_ptr, ctx, row_sx0, row_sy0, run_x0 + in_lo, flat_lo, flat_hi, core_lo, core_hi); }
        }
        continue;
      }
      if opaque_lut { blend_radial_partial_px_512::<true>(&mut dst_row[i], u32::from(c), x0 + i, row_lo, row_hi, row_sx0, row_sy0, ctx, lut); } else { blend_radial_partial_px_512::<false>(&mut dst_row[i], u32::from(c), x0 + i, row_lo, row_hi, row_sx0, row_sy0, ctx, lut); }
      i += 1;
    }
  }
  (min_x, max_x_out, min_y, max_y_out)
}

/// Evaluates a full-coverage (`cov == 255`) focal gradient span `[x0, x0 + dst.len())`
/// on scanline `y` using pre-scaled `FocalHoisted` (`s(X) = sqrt(b^2 + gx^2 + gy^2) - b`),
/// with inlined 16-wide AVX-512 `smooth_step` (`32/16/8/4/2`) and `vpermd`/`vpermi2d`/scalar 1x.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`avx2,avx512f,avx512bw,avx512dq,avx512vl` plus
///   implied features; see `use_avx512`).
/// - `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the
///   `as_ptr()` of a live `&[u32; 1024]`), and those entries must not overlap
///   `dst` for the duration of the call.
///
/// Nothing else is required for memory safety: every LUT offset is masked
/// `& 1023` / clamped to `0..=1023` (or goes through a permute helper whose window
/// base is clamped), and every store is bounded by `dst.len()`; `ctx`, the float
/// arguments and the split points may hold any value (NaN/inf included).
#[inline(never)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
pub(crate) unsafe fn focal_span_full_precomputed_avx512(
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
  let lut_i32 = lut_ptr.cast::<i32>();

  // SAFETY: (whole block) with `dp = dst.as_mut_ptr()` the only pointer into `dst`:
  // - Invariant `dp + rem == dst.as_ptr() + n`: every block hands `[dp, dp + B)` to an
  //   `emit_*` helper whose contract is exactly B pixels (or stores B pixels) only when
  //   `rem >= B`, then `dp += B`, `rem -= B`; `radial_span_1x_avx512` gets
  //   `count16 = rem >> 4` (`16*count16 <= rem`).
  // - Masked epilogue: `take = rem.min(8)`, `mask = (1 << take) - 1` enables lanes `< take
  //   <= rem` only; AVX-512 masked stores/loads never touch disabled lanes.
  // - LUT: helpers mask every index `& 1023`; scalar tail uses `idx & 1023`.
  // - `to_int_unchecked`: `s = (..).max(0.0).min(1023.0)`: `f32::max` maps NaN to 0 and
  //   `min` caps +inf, so `s + 0.5 ∈ [0.5, 1023.5]`, finite and in `i32` range.
  // - `&mut *dp.cast::<[u32; 16]>()`: `rem >= 16` there and `dp` is the only live pointer.
  unsafe {
    if rem >= 16 {
      // Smooth 32x: 512px (16-wide sqrt) + 256px (8-wide sqrt).
      if ctx.smooth_step == 32 && rem >= 256 {
        if rem >= 512 {
          let zero_512 = _mm512_setzero_ps();
          let max_sv_512 = _mm512_set1_ps(1023.0);
          let half_512 = _mm512_set1_ps(0.5);
          let bdav_512 = _mm512_set1_ps(ctx.b_da);
          let sav_512 = _mm512_set1_ps(ctx.bar_sa);
          let sbv_512 = _mm512_set1_ps(ctx.bar_sb);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid32 = _mm512_setr_ps(15.5, 47.5, 79.5, 111.5, 143.5, 175.5, 207.5, 239.5, 271.5, 303.5, 335.5, 367.5, 399.5, 431.5, 463.5, 495.5);
          let mut b_k = _mm512_fmadd_ps(mid32, bdav_512, _mm512_set1_ps(row_b0 + start_col_f * ctx.b_da));
          let mut gx_k = _mm512_fmadd_ps(mid32, sav_512, _mm512_set1_ps(row_gx0 + start_col_f * ctx.bar_sa));
          let mut gy_k = _mm512_fmadd_ps(mid32, sbv_512, _mm512_set1_ps(row_gy0 + start_col_f * ctx.bar_sb));
          let step_b = _mm512_set1_ps(512.0 * ctx.b_da);
          let step_x = _mm512_set1_ps(512.0 * ctx.bar_sa);
          let step_y = _mm512_set1_ps(512.0 * ctx.bar_sb);
          while rem >= 512 {
            let gg = _mm512_fmadd_ps(gx_k, gx_k, _mm512_mul_ps(gy_k, gy_k));
            let det = _mm512_fmadd_ps(b_k, b_k, gg);
            let s = _mm512_sub_ps(_mm512_sqrt_ps(det), b_k);
            let sc = _mm512_min_ps(_mm512_max_ps(s, zero_512), max_sv_512);
            let idx = _mm512_cvttps_epi32(_mm512_add_ps(sc, half_512));
            b_k = _mm512_add_ps(b_k, step_b);
            gx_k = _mm512_add_ps(gx_k, step_x);
            gy_k = _mm512_add_ps(gy_k, step_y);
            if opaque_lut { emit_32x_16_avx512::<true>(dp, lut_ptr, idx) } else { emit_32x_16_avx512::<false>(dp, lut_ptr, idx) };
            dp = dp.add(512);
            rem -= 512;
          }
          cur_x0 = x0 + (n - rem);
        }
        if rem >= 256 {
          let zero_256 = _mm256_setzero_ps();
          let max_sv_256 = _mm256_set1_ps(1023.0);
          let half_256 = _mm256_set1_ps(0.5);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid32 = _mm256_setr_ps(15.5, 47.5, 79.5, 111.5, 143.5, 175.5, 207.5, 239.5);
          let b_k = _mm256_add_ps(_mm256_set1_ps(row_b0 + start_col_f * ctx.b_da), _mm256_mul_ps(mid32, _mm256_set1_ps(ctx.b_da)));
          let gx_k = _mm256_add_ps(_mm256_set1_ps(row_gx0 + start_col_f * ctx.bar_sa), _mm256_mul_ps(mid32, _mm256_set1_ps(ctx.bar_sa)));
          let gy_k = _mm256_add_ps(_mm256_set1_ps(row_gy0 + start_col_f * ctx.bar_sb), _mm256_mul_ps(mid32, _mm256_set1_ps(ctx.bar_sb)));
          let gg = _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), _mm256_mul_ps(gy_k, gy_k));
          let det = _mm256_add_ps(_mm256_mul_ps(b_k, b_k), gg);
          let s = _mm256_sub_ps(_mm256_sqrt_ps(det), b_k);
          let sc = _mm256_min_ps(_mm256_max_ps(s, zero_256), max_sv_256);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half_256));
          if opaque_lut { emit_32x_8_avx512::<true>(dp, lut_ptr, idx) } else { emit_32x_8_avx512::<false>(dp, lut_ptr, idx) };
          dp = dp.add(256);
          rem -= 256;
          cur_x0 = x0 + (n - rem);
        }
        if rem == 0 {
          return;
        }
      }

      // Smooth 16x: 256px (16-wide sqrt) + 128px (8-wide sqrt); remainder cascades cleanly to 8x/4x/2x/1x.
      if ctx.smooth_step >= 16 && rem >= 128 {
        if rem >= 256 {
          let zero_512 = _mm512_setzero_ps();
          let max_sv_512 = _mm512_set1_ps(1023.0);
          let half_512 = _mm512_set1_ps(0.5);
          let bdav_512 = _mm512_set1_ps(ctx.b_da);
          let sav_512 = _mm512_set1_ps(ctx.bar_sa);
          let sbv_512 = _mm512_set1_ps(ctx.bar_sb);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid16 = _mm512_setr_ps(7.5, 23.5, 39.5, 55.5, 71.5, 87.5, 103.5, 119.5, 135.5, 151.5, 167.5, 183.5, 199.5, 215.5, 231.5, 247.5);
          let mut b_k = _mm512_fmadd_ps(mid16, bdav_512, _mm512_set1_ps(row_b0 + start_col_f * ctx.b_da));
          let mut gx_k = _mm512_fmadd_ps(mid16, sav_512, _mm512_set1_ps(row_gx0 + start_col_f * ctx.bar_sa));
          let mut gy_k = _mm512_fmadd_ps(mid16, sbv_512, _mm512_set1_ps(row_gy0 + start_col_f * ctx.bar_sb));
          let step_b = _mm512_set1_ps(256.0 * ctx.b_da);
          let step_x = _mm512_set1_ps(256.0 * ctx.bar_sa);
          let step_y = _mm512_set1_ps(256.0 * ctx.bar_sb);
          while rem >= 256 {
            let gg = _mm512_fmadd_ps(gx_k, gx_k, _mm512_mul_ps(gy_k, gy_k));
            let det = _mm512_fmadd_ps(b_k, b_k, gg);
            let s = _mm512_sub_ps(_mm512_sqrt_ps(det), b_k);
            let sc = _mm512_min_ps(_mm512_max_ps(s, zero_512), max_sv_512);
            let idx = _mm512_cvttps_epi32(_mm512_add_ps(sc, half_512));
            b_k = _mm512_add_ps(b_k, step_b);
            gx_k = _mm512_add_ps(gx_k, step_x);
            gy_k = _mm512_add_ps(gy_k, step_y);
            if opaque_lut { emit_16x_16_avx512::<true>(dp, lut_ptr, idx) } else { emit_16x_16_avx512::<false>(dp, lut_ptr, idx) };
            dp = dp.add(256);
            rem -= 256;
          }
          cur_x0 = x0 + (n - rem);
        }
        if rem >= 128 {
          let zero_256 = _mm256_setzero_ps();
          let max_sv_256 = _mm256_set1_ps(1023.0);
          let half_256 = _mm256_set1_ps(0.5);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid16 = _mm256_setr_ps(7.5, 23.5, 39.5, 55.5, 71.5, 87.5, 103.5, 119.5);
          let b_k = _mm256_add_ps(_mm256_set1_ps(row_b0 + start_col_f * ctx.b_da), _mm256_mul_ps(mid16, _mm256_set1_ps(ctx.b_da)));
          let gx_k = _mm256_add_ps(_mm256_set1_ps(row_gx0 + start_col_f * ctx.bar_sa), _mm256_mul_ps(mid16, _mm256_set1_ps(ctx.bar_sa)));
          let gy_k = _mm256_add_ps(_mm256_set1_ps(row_gy0 + start_col_f * ctx.bar_sb), _mm256_mul_ps(mid16, _mm256_set1_ps(ctx.bar_sb)));
          let gg = _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), _mm256_mul_ps(gy_k, gy_k));
          let det = _mm256_add_ps(_mm256_mul_ps(b_k, b_k), gg);
          let s = _mm256_sub_ps(_mm256_sqrt_ps(det), b_k);
          let sc = _mm256_min_ps(_mm256_max_ps(s, zero_256), max_sv_256);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half_256));
          if opaque_lut { emit_16x_8_avx512::<true>(dp, lut_ptr, idx) } else { emit_16x_8_avx512::<false>(dp, lut_ptr, idx) };
          dp = dp.add(128);
          rem -= 128;
          cur_x0 = x0 + (n - rem);
        }
        if rem == 0 {
          return;
        }
      }

      // Smooth 8x: 128px (16-wide sqrt) + 64px (8-wide sqrt); remainder cascades cleanly to 4x/2x/1x.
      if ctx.smooth_step >= 8 && rem >= 64 {
        if rem >= 128 {
          let zero_512 = _mm512_setzero_ps();
          let max_sv_512 = _mm512_set1_ps(1023.0);
          let half_512 = _mm512_set1_ps(0.5);
          let bdav_512 = _mm512_set1_ps(ctx.b_da);
          let sav_512 = _mm512_set1_ps(ctx.bar_sa);
          let sbv_512 = _mm512_set1_ps(ctx.bar_sb);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid8 = _mm512_setr_ps(3.5, 11.5, 19.5, 27.5, 35.5, 43.5, 51.5, 59.5, 67.5, 75.5, 83.5, 91.5, 99.5, 107.5, 115.5, 123.5);
          let mut b_k = _mm512_fmadd_ps(mid8, bdav_512, _mm512_set1_ps(row_b0 + start_col_f * ctx.b_da));
          let mut gx_k = _mm512_fmadd_ps(mid8, sav_512, _mm512_set1_ps(row_gx0 + start_col_f * ctx.bar_sa));
          let mut gy_k = _mm512_fmadd_ps(mid8, sbv_512, _mm512_set1_ps(row_gy0 + start_col_f * ctx.bar_sb));
          let step_b = _mm512_set1_ps(128.0 * ctx.b_da);
          let step_x = _mm512_set1_ps(128.0 * ctx.bar_sa);
          let step_y = _mm512_set1_ps(128.0 * ctx.bar_sb);
          while rem >= 128 {
            let gg = _mm512_fmadd_ps(gx_k, gx_k, _mm512_mul_ps(gy_k, gy_k));
            let det = _mm512_fmadd_ps(b_k, b_k, gg);
            let s = _mm512_sub_ps(_mm512_sqrt_ps(det), b_k);
            let sc = _mm512_min_ps(_mm512_max_ps(s, zero_512), max_sv_512);
            let idx = _mm512_cvttps_epi32(_mm512_add_ps(sc, half_512));
            b_k = _mm512_add_ps(b_k, step_b);
            gx_k = _mm512_add_ps(gx_k, step_x);
            gy_k = _mm512_add_ps(gy_k, step_y);
            if opaque_lut { emit_8x_16_avx512::<true>(dp, lut_ptr, idx) } else { emit_8x_16_avx512::<false>(dp, lut_ptr, idx) };
            dp = dp.add(128);
            rem -= 128;
          }
          cur_x0 = x0 + (n - rem);
        }
        if rem >= 64 {
          let zero_256 = _mm256_setzero_ps();
          let max_sv_256 = _mm256_set1_ps(1023.0);
          let half_256 = _mm256_set1_ps(0.5);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid8 = _mm256_setr_ps(3.5, 11.5, 19.5, 27.5, 35.5, 43.5, 51.5, 59.5);
          let b_k = _mm256_add_ps(_mm256_set1_ps(row_b0 + start_col_f * ctx.b_da), _mm256_mul_ps(mid8, _mm256_set1_ps(ctx.b_da)));
          let gx_k = _mm256_add_ps(_mm256_set1_ps(row_gx0 + start_col_f * ctx.bar_sa), _mm256_mul_ps(mid8, _mm256_set1_ps(ctx.bar_sa)));
          let gy_k = _mm256_add_ps(_mm256_set1_ps(row_gy0 + start_col_f * ctx.bar_sb), _mm256_mul_ps(mid8, _mm256_set1_ps(ctx.bar_sb)));
          let gg = _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), _mm256_mul_ps(gy_k, gy_k));
          let det = _mm256_add_ps(_mm256_mul_ps(b_k, b_k), gg);
          let s = _mm256_sub_ps(_mm256_sqrt_ps(det), b_k);
          let sc = _mm256_min_ps(_mm256_max_ps(s, zero_256), max_sv_256);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half_256));
          if opaque_lut { emit_8x_8_avx512::<true>(dp, lut_ptr, idx) } else { emit_8x_8_avx512::<false>(dp, lut_ptr, idx) };
          dp = dp.add(64);
          rem -= 64;
          cur_x0 = x0 + (n - rem);
        }
        if rem == 0 {
          return;
        }
      }

      // Smooth 4x: 64px, 32px, or 16px blocks.
      if ctx.smooth_step >= 4 && rem >= 16 {
        let dup4 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        if rem >= 64 {
          let zero_512 = _mm512_setzero_ps();
          let max_sv_512 = _mm512_set1_ps(1023.0);
          let half_512 = _mm512_set1_ps(0.5);
          let bdav_512 = _mm512_set1_ps(ctx.b_da);
          let sav_512 = _mm512_set1_ps(ctx.bar_sa);
          let sbv_512 = _mm512_set1_ps(ctx.bar_sb);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid4 = _mm512_setr_ps(1.5, 5.5, 9.5, 13.5, 17.5, 21.5, 25.5, 29.5, 33.5, 37.5, 41.5, 45.5, 49.5, 53.5, 57.5, 61.5);
          let mut b_k = _mm512_fmadd_ps(mid4, bdav_512, _mm512_set1_ps(row_b0 + start_col_f * ctx.b_da));
          let mut gx_k = _mm512_fmadd_ps(mid4, sav_512, _mm512_set1_ps(row_gx0 + start_col_f * ctx.bar_sa));
          let mut gy_k = _mm512_fmadd_ps(mid4, sbv_512, _mm512_set1_ps(row_gy0 + start_col_f * ctx.bar_sb));
          let step_b = _mm512_set1_ps(64.0 * ctx.b_da);
          let step_x = _mm512_set1_ps(64.0 * ctx.bar_sa);
          let step_y = _mm512_set1_ps(64.0 * ctx.bar_sb);
          while rem >= 64 {
            let gg = _mm512_fmadd_ps(gx_k, gx_k, _mm512_mul_ps(gy_k, gy_k));
            let det = _mm512_fmadd_ps(b_k, b_k, gg);
            let s = _mm512_sub_ps(_mm512_sqrt_ps(det), b_k);
            let sc = _mm512_min_ps(_mm512_max_ps(s, zero_512), max_sv_512);
            let idx = _mm512_cvttps_epi32(_mm512_add_ps(sc, half_512));
            b_k = _mm512_add_ps(b_k, step_b);
            gx_k = _mm512_add_ps(gx_k, step_x);
            gy_k = _mm512_add_ps(gy_k, step_y);
            if opaque_lut { emit_4x_16_avx512::<true>(dp, lut_ptr, idx, dup4) } else { emit_4x_16_avx512::<false>(dp, lut_ptr, idx, dup4) };
            dp = dp.add(64);
            rem -= 64;
          }
          cur_x0 = x0 + (n - rem);
        }
        if rem >= 32 {
          let zero_256 = _mm256_setzero_ps();
          let max_sv_256 = _mm256_set1_ps(1023.0);
          let half_256 = _mm256_set1_ps(0.5);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid4 = _mm256_setr_ps(1.5, 5.5, 9.5, 13.5, 17.5, 21.5, 25.5, 29.5);
          let b_k = _mm256_add_ps(_mm256_set1_ps(row_b0 + start_col_f * ctx.b_da), _mm256_mul_ps(mid4, _mm256_set1_ps(ctx.b_da)));
          let gx_k = _mm256_add_ps(_mm256_set1_ps(row_gx0 + start_col_f * ctx.bar_sa), _mm256_mul_ps(mid4, _mm256_set1_ps(ctx.bar_sa)));
          let gy_k = _mm256_add_ps(_mm256_set1_ps(row_gy0 + start_col_f * ctx.bar_sb), _mm256_mul_ps(mid4, _mm256_set1_ps(ctx.bar_sb)));
          let gg = _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), _mm256_mul_ps(gy_k, gy_k));
          let det = _mm256_add_ps(_mm256_mul_ps(b_k, b_k), gg);
          let s = _mm256_sub_ps(_mm256_sqrt_ps(det), b_k);
          let sc = _mm256_min_ps(_mm256_max_ps(s, zero_256), max_sv_256);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half_256));
          if opaque_lut { emit_4x_8_avx512::<true>(dp, lut_ptr, idx, dup4) } else { emit_4x_8_avx512::<false>(dp, lut_ptr, idx, dup4) };
          dp = dp.add(32);
          rem -= 32;
          cur_x0 = x0 + (n - rem);
        }
        if rem >= 16 {
          let start_col_f = (cur_x0 as i32) as f32;
          let mid4 = _mm_setr_ps(1.5, 5.5, 9.5, 13.5);
          let b_k = _mm_add_ps(_mm_set1_ps(row_b0 + start_col_f * ctx.b_da), _mm_mul_ps(mid4, _mm_set1_ps(ctx.b_da)));
          let gx_k = _mm_add_ps(_mm_set1_ps(row_gx0 + start_col_f * ctx.bar_sa), _mm_mul_ps(mid4, _mm_set1_ps(ctx.bar_sa)));
          let gy_k = _mm_add_ps(_mm_set1_ps(row_gy0 + start_col_f * ctx.bar_sb), _mm_mul_ps(mid4, _mm_set1_ps(ctx.bar_sb)));
          let gg = _mm_add_ps(_mm_mul_ps(gx_k, gx_k), _mm_mul_ps(gy_k, gy_k));
          let det = _mm_add_ps(_mm_mul_ps(b_k, b_k), gg);
          let s = _mm_sub_ps(_mm_sqrt_ps(det), b_k);
          let sc = _mm_min_ps(_mm_max_ps(s, _mm_setzero_ps()), _mm_set1_ps(1023.0));
          let idx = _mm_cvttps_epi32(_mm_add_ps(sc, _mm_set1_ps(0.5)));
          if opaque_lut { emit_4x_4_avx512::<true>(dp, lut_ptr, idx, dup4) } else { emit_4x_4_avx512::<false>(dp, lut_ptr, idx, dup4) };
          dp = dp.add(16);
          rem -= 16;
          cur_x0 = x0 + (n - rem);
        }
        if rem == 0 {
          return;
        }
      }

      // Smooth 2x: 32px or 16px blocks.
      if ctx.smooth_step >= 2 && rem >= 16 {
        let dup2 = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
        if rem >= 32 {
          let zero_512 = _mm512_setzero_ps();
          let max_sv_512 = _mm512_set1_ps(1023.0);
          let half_512 = _mm512_set1_ps(0.5);
          let bdav_512 = _mm512_set1_ps(ctx.b_da);
          let sav_512 = _mm512_set1_ps(ctx.bar_sa);
          let sbv_512 = _mm512_set1_ps(ctx.bar_sb);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid2 = _mm512_setr_ps(0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5, 16.5, 18.5, 20.5, 22.5, 24.5, 26.5, 28.5, 30.5);
          let mut b_k = _mm512_fmadd_ps(mid2, bdav_512, _mm512_set1_ps(row_b0 + start_col_f * ctx.b_da));
          let mut gx_k = _mm512_fmadd_ps(mid2, sav_512, _mm512_set1_ps(row_gx0 + start_col_f * ctx.bar_sa));
          let mut gy_k = _mm512_fmadd_ps(mid2, sbv_512, _mm512_set1_ps(row_gy0 + start_col_f * ctx.bar_sb));
          let step_b = _mm512_set1_ps(32.0 * ctx.b_da);
          let step_x = _mm512_set1_ps(32.0 * ctx.bar_sa);
          let step_y = _mm512_set1_ps(32.0 * ctx.bar_sb);
          while rem >= 32 {
            let gg = _mm512_fmadd_ps(gx_k, gx_k, _mm512_mul_ps(gy_k, gy_k));
            let det = _mm512_fmadd_ps(b_k, b_k, gg);
            let s = _mm512_sub_ps(_mm512_sqrt_ps(det), b_k);
            let sc = _mm512_min_ps(_mm512_max_ps(s, zero_512), max_sv_512);
            let idx = _mm512_cvttps_epi32(_mm512_add_ps(sc, half_512));
            b_k = _mm512_add_ps(b_k, step_b);
            gx_k = _mm512_add_ps(gx_k, step_x);
            gy_k = _mm512_add_ps(gy_k, step_y);
            if opaque_lut { emit_2x_16_avx512::<true>(dp, lut_ptr, idx, dup2) } else { emit_2x_16_avx512::<false>(dp, lut_ptr, idx, dup2) };
            dp = dp.add(32);
            rem -= 32;
          }
          cur_x0 = x0 + (n - rem);
        }
        if rem >= 16 {
          let zero_256 = _mm256_setzero_ps();
          let max_sv_256 = _mm256_set1_ps(1023.0);
          let half_256 = _mm256_set1_ps(0.5);
          let start_col_f = (cur_x0 as i32) as f32;
          let mid2 = _mm256_setr_ps(0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5);
          let b_k = _mm256_add_ps(_mm256_set1_ps(row_b0 + start_col_f * ctx.b_da), _mm256_mul_ps(mid2, _mm256_set1_ps(ctx.b_da)));
          let gx_k = _mm256_add_ps(_mm256_set1_ps(row_gx0 + start_col_f * ctx.bar_sa), _mm256_mul_ps(mid2, _mm256_set1_ps(ctx.bar_sa)));
          let gy_k = _mm256_add_ps(_mm256_set1_ps(row_gy0 + start_col_f * ctx.bar_sb), _mm256_mul_ps(mid2, _mm256_set1_ps(ctx.bar_sb)));
          let gg = _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), _mm256_mul_ps(gy_k, gy_k));
          let det = _mm256_add_ps(_mm256_mul_ps(b_k, b_k), gg);
          let s = _mm256_sub_ps(_mm256_sqrt_ps(det), b_k);
          let sc = _mm256_min_ps(_mm256_max_ps(s, zero_256), max_sv_256);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half_256));
          if opaque_lut { emit_2x_8_avx512::<true>(dp, lut_ptr, idx, dup2) } else { emit_2x_8_avx512::<false>(dp, lut_ptr, idx, dup2) };
          dp = dp.add(16);
          rem -= 16;
          cur_x0 = x0 + (n - rem);
        }
        if rem == 0 {
          return;
        }
      }

      // Exact 1x: 16-wide AVX-512 with `vpermd`/`vpermi2d`/scalar loads (no `vpgatherdd`).
      if rem >= 16 {
        let zero_512 = _mm512_setzero_ps();
        let max_sv_512 = _mm512_set1_ps(1023.0);
        let half_512 = _mm512_set1_ps(0.5);
        let bdav_512 = _mm512_set1_ps(ctx.b_da);
        let sav_512 = _mm512_set1_ps(ctx.bar_sa);
        let sbv_512 = _mm512_set1_ps(ctx.bar_sb);
        let start_col_f = (cur_x0 as i32) as f32;
        let lanes = _mm512_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0);
        let mut b_k = _mm512_fmadd_ps(lanes, bdav_512, _mm512_set1_ps(row_b0 + start_col_f * ctx.b_da));
        let mut gx_k = _mm512_fmadd_ps(lanes, sav_512, _mm512_set1_ps(row_gx0 + start_col_f * ctx.bar_sa));
        let mut gy_k = _mm512_fmadd_ps(lanes, sbv_512, _mm512_set1_ps(row_gy0 + start_col_f * ctx.bar_sb));
        let step_b = _mm512_set1_ps(16.0 * ctx.b_da);
        let step_x = _mm512_set1_ps(16.0 * ctx.bar_sa);
        let step_y = _mm512_set1_ps(16.0 * ctx.bar_sb);
        let mask1023 = _mm512_set1_epi32(1023);
        while rem >= 16 {
          let gg = _mm512_fmadd_ps(gx_k, gx_k, _mm512_mul_ps(gy_k, gy_k));
          let det = _mm512_fmadd_ps(b_k, b_k, gg);
          let s = _mm512_sub_ps(_mm512_sqrt_ps(det), b_k);
          let sc = _mm512_min_ps(_mm512_max_ps(s, zero_512), max_sv_512);
          let idx = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_add_ps(sc, half_512)), mask1023);
          b_k = _mm512_add_ps(b_k, step_b);
          gx_k = _mm512_add_ps(gx_k, step_x);
          gy_k = _mm512_add_ps(gy_k, step_y);
          let sv = if ctx.can_vpermd_16 {
            lut_vpermd_16_any(lut_i32, idx)
          } else if ctx.can_vpermi2d_16 {
            lut_vpermi2d_16_any(lut_i32, idx)
          } else {
            lut_load_16_scalar(lut_ptr, idx)
          };
          if opaque_lut {
            store_ptr(dp.cast(), sv);
          } else {
            blend_src_over_k255(&mut *dp.cast::<[u32; 16]>(), sv);
          }
          dp = dp.add(16);
          rem -= 16;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
    }

    // Exact 1x masked 8-wide AVX-512VL epilogue for `rem in 2..=15`.
    if rem >= 2 {
      let zero_256 = _mm256_setzero_ps();
      let max_sv_256 = _mm256_set1_ps(1023.0);
      let half_256 = _mm256_set1_ps(0.5);
      let bdav_256 = _mm256_set1_ps(ctx.b_da);
      let sav_256 = _mm256_set1_ps(ctx.bar_sa);
      let sbv_256 = _mm256_set1_ps(ctx.bar_sb);
      let lanes8 = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
      while rem >= 2 {
        let take = rem.min(8);
        let mask: u8 = if take == 8 { 0xFF } else { ((1u32 << take) - 1) as u8 };
        let start_col_f = (cur_x0 as i32) as f32;
        let b_k = _mm256_add_ps(_mm256_set1_ps(row_b0 + start_col_f * ctx.b_da), _mm256_mul_ps(lanes8, bdav_256));
        let gx_k = _mm256_add_ps(_mm256_set1_ps(row_gx0 + start_col_f * ctx.bar_sa), _mm256_mul_ps(lanes8, sav_256));
        let gy_k = _mm256_add_ps(_mm256_set1_ps(row_gy0 + start_col_f * ctx.bar_sb), _mm256_mul_ps(lanes8, sbv_256));
        let gg = _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), _mm256_mul_ps(gy_k, gy_k));
        let det = _mm256_add_ps(_mm256_mul_ps(b_k, b_k), gg);
        let s = _mm256_sub_ps(_mm256_sqrt_ps(det), b_k);
        let sc = _mm256_min_ps(_mm256_max_ps(s, zero_256), max_sv_256);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half_256));
        let sv = lut_load_8_scalar(lut_ptr, idx);
        if opaque_lut {
          _mm256_mask_storeu_epi32(dp.cast(), mask, sv);
        } else {
          blend_src_over_k255_8_masked_512(dp, mask, sv);
        }
        dp = dp.add(take);
        rem -= take;
        cur_x0 += take;
      }
    }

    if rem == 1 {
      let xf = (cur_x0 as i32) as f32;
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
    }
  }
}

/// Applies outer/flat splits to a full-coverage focal span.
///
/// # Safety
/// - The CPU must support the AVX-512 set (`avx2,avx512f,avx512bw,avx512dq,avx512vl` plus
///   implied features; see `use_avx512`).
/// - `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the
///   `as_ptr()` of a live `&[u32; 1024]`), and those entries must not overlap
///   `dst_span` for the duration of the call.
///
/// Nothing else is required for memory safety: every LUT offset is masked
/// `& 1023` / clamped to `0..=1023` (or goes through a permute helper whose window
/// base is clamped), and every store is bounded by `dst_span.len()`; `ctx`, the float
/// arguments and the split points may hold any value (NaN/inf included).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
pub(crate) unsafe fn focal_span_full_with_splits_avx512<const OPAQUE_LUT: bool>(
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
      fill_u32_local_avx512(dst_span, ctx.outer_px);
    } else if !ctx.outer_zero {
      over_uniform_local_avx512(dst_span, ctx.outer_px);
    }
    return;
  }
  let (left, rest) = dst_span.split_at_mut(in_lo);
  let (mid, right) = rest.split_at_mut(in_hi - in_lo);
  if !left.is_empty() {
    if OPAQUE_LUT {
      fill_u32_local_avx512(left, ctx.outer_px);
    } else if !ctx.outer_zero {
      over_uniform_local_avx512(left, ctx.outer_px);
    }
  }
  if !right.is_empty() {
    if OPAQUE_LUT {
      fill_u32_local_avx512(right, ctx.outer_px);
    } else if !ctx.outer_zero {
      over_uniform_local_avx512(right, ctx.outer_px);
    }
  }
  let mid_x0 = x0 + in_lo;
  let mid_x1 = x0 + in_hi;
  let fl = flat_lo.max(mid_x0).min(mid_x1) - mid_x0;
  let fh = flat_hi.max(mid_x0).min(mid_x1) - mid_x0;
  if fh > fl {
    let (m_left, m_rest) = mid.split_at_mut(fl);
    let (m_flat, m_right) = m_rest.split_at_mut(fh - fl);
    // SAFETY: `m_left` is a checked sub-slice of `dst_span`; LUT + CPU features from this fn's contract.
    unsafe {
      if !m_left.is_empty() {
        focal_span_full_precomputed_avx512(m_left, lut_ptr, ctx, row_b0, row_gx0, row_gy0, mid_x0, OPAQUE_LUT);
      }
    }
    if OPAQUE_LUT {
      fill_u32_local_avx512(m_flat, ctx.inner_px);
    } else if (ctx.inner_px >> 24) != 0 {
      over_uniform_local_avx512(m_flat, ctx.inner_px);
    }
    // SAFETY: `m_right` is a checked sub-slice of `dst_span`; LUT + CPU features from this fn's contract.
    unsafe {
      if !m_right.is_empty() {
        focal_span_full_precomputed_avx512(m_right, lut_ptr, ctx, row_b0, row_gx0, row_gy0, mid_x0 + fh, OPAQUE_LUT);
      }
    }
  } else {
    // SAFETY: `mid` is a checked sub-slice of `dst_span`; LUT + CPU features from this fn's contract.
    unsafe {
      focal_span_full_precomputed_avx512(mid, lut_ptr, ctx, row_b0, row_gx0, row_gy0, mid_x0, OPAQUE_LUT);
    }
  }
}

#[inline(always)]
fn blend_focal_partial_px_512<const OPAQUE_LUT: bool>(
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

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
fn blend_focal_partial_span_512<const OPAQUE_LUT: bool>(
  dst_span: &mut [u32],
  covu: u32,
  x0: usize,
  row_lo: usize,
  row_hi: usize,
  row_b0: f32,
  row_gx0: f32,
  row_gy0: f32,
  ctx: &super::FocalHoisted,
  lut: &[u32; 1024],
) {
  let len = dst_span.len();
  let x1 = x0 + len;
  if x1 <= row_lo || x0 >= row_hi {
    let src = ctx.outer_px;
    if (src >> 24) == 0 {
      return;
    }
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
    return;
  }
  for (k, d) in dst_span.iter_mut().enumerate() {
    blend_focal_partial_px_512::<OPAQUE_LUT>(d, covu, x0 + k, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut);
  }
}

/// Evaluates one scanline's Mode-S focal spans on x86_64 AVX-512 using precomputed `ctx`.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
pub(super) fn focal_row_spans_avx512<const OPAQUE_LUT: bool>(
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
      // SAFETY: `lut_ptr` points to 1024 valid `u32` entries; AVX-512 is active.
      #[allow(unsafe_code)]
      unsafe {
        focal_span_full_with_splits_avx512::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_b0, row_gx0, row_gy0, x0, row_lo, row_hi, flat_lo, flat_hi);
      }
    } else {
      blend_focal_partial_span_512::<OPAQUE_LUT>(dst_span, u32::from(cov), x0, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut);
    }
  }
}

/// Hoisted per-shape `PlaneData::Spans` focal replay on x86_64 AVX-512.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_spans_focal_avx512(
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
      // SAFETY: the AVX-512 set is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`
      // (1024 readable entries); the destination is a checked sub-slice of a distinct `&mut`
      // buffer, so it cannot overlap `lut`.
      #[allow(unsafe_code)]
      unsafe {
        if opaque_lut { focal_span_full_with_splits_avx512::<true>(dst_span, lut_ptr, ctx, row_b0, row_gx0, row_gy0, x0, row_lo, row_hi, flat_lo, flat_hi); } else { focal_span_full_with_splits_avx512::<false>(dst_span, lut_ptr, ctx, row_b0, row_gx0, row_gy0, x0, row_lo, row_hi, flat_lo, flat_hi); }
      }
    } else {
      if opaque_lut { blend_focal_partial_span_512::<true>(dst_span, u32::from(cov), x0, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut); } else { blend_focal_partial_span_512::<false>(dst_span, u32::from(cov), x0, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut); }
    }
  }
  (min_x, max_x_out, min_y, max_y_out)
}

/// Evaluates one dense coverage row `[x0, x0 + dst_row.len())` of a hoisted focal gradient on AVX-512.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
pub(super) fn focal_cov_row_avx512<const OPAQUE_LUT: bool>(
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
      // SAFETY: `lut_ptr` points to 1024 valid `u32` entries; AVX-512 is active.
      #[allow(unsafe_code)]
      unsafe {
        focal_span_full_with_splits_avx512::<OPAQUE_LUT>(&mut dst_row[start..i], lut_ptr, ctx, row_b0, row_gx0, row_gy0, x0 + start, row_lo, row_hi, flat_lo, flat_hi);
      }
      continue;
    }
    blend_focal_partial_px_512::<OPAQUE_LUT>(&mut dst_row[i], u32::from(c), x0 + i, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut);
    i += 1;
  }
}

/// Replays all cached coverage rows (`PlaneData::Cov`) for a hoisted focal gradient on x86_64 AVX-512.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_cov_rows_focal_avx512(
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
    if opaque_lut { focal_cov_row_avx512::<true>(&mut pixels[lo..lo + len], &cov_row[..len], w, y, x0, lut, ctx); } else { focal_cov_row_avx512::<false>(&mut pixels[lo..lo + len], &cov_row[..len], w, y, x0, lut, ctx); }
  }
  (min_x, max_x_out, min_y, max_y_out)
}
