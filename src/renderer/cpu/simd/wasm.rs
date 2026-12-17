//! simd128 kernels for wasm32 (`-C target-feature=+simd128`). Because simd128
//! is enabled at compile time (module-level cfg), the vector arithmetic
//! intrinsics are plain safe calls — no `#[target_feature]` / runtime dispatch
//! needed; only the raw `v128` loads/stores are `unsafe`.
//!
//! No `vld4`-style de-interleave exists in simd128, so the u16 kernels work on
//! the natural interleaved layout: one `v128` = 4 pixels `[R,G,B,A ×4]`,
//! widened to two `u16x8` halves (2 pixels each). u16 lanes never overflow:
//! every product is `(<=255)*(<=255) <= 65025`, `div255_round`'s intermediate
//! stays `<= 65407`, and `over256`'s intermediate stays `<= 65280` with sum
//! `<= 510 < 32768`, which `u8x16_narrow_i16x8` saturates to `255` in hardware.

#[cfg(not(feature = "std"))]
use crate::compat::FloatExt as _;
use core::arch::wasm32::{
  f32x4, f32x4_abs, f32x4_add, f32x4_ge, f32x4_lt, f32x4_max, f32x4_min, f32x4_mul, f32x4_neg, f32x4_splat, f32x4_sqrt, f32x4_sub, i16x8_shuffle, u16x8, u16x8_add, u16x8_extend_high_u8x16,
  u16x8_extend_low_u8x16, u16x8_extmul_high_u8x16, u16x8_extmul_low_u8x16, u16x8_max, u16x8_min, u16x8_mul, u16x8_shr, u16x8_splat, u16x8_sub, u32x4, u32x4_all_true, u32x4_extract_lane, u32x4_splat,
  u32x4_trunc_sat_f32x4, u8x16, u8x16_all_true, u8x16_bitmask, u8x16_eq, u8x16_narrow_i16x8, u8x16_splat, u8x16_swizzle, v128, v128_and, v128_any_true, v128_bitselect, v128_load, v128_or, v128_store,
};

/// Exact `(n + 127) / 255` on u16 lanes for all `n in 0..=65025` (exhaustively
/// verified bit-exact over all 65,026 inputs; `t = n + 128 <= 65153`,
/// `t + (t >> 8) <= 65407 < 65536`).
#[inline(always)]
fn div255_round(n: v128) -> v128 {
  let t = u16x8_add(n, u16x8_splat(128));
  u16x8_shr(u16x8_add(t, u16x8_shr(t, 8)), 8)
}

/// Premultiplied source-over on u16 channel lanes given `inv256 = 256 - sa`.
/// Caller narrows with `u8x16_narrow_i16x8`, which performs unsigned saturating
/// clamping to `255` in hardware (`sum <= 255 + 255 = 510 < 32768`).
#[inline(always)]
fn over256(d: v128, s: v128, inv256: v128) -> v128 {
  u16x8_add(s, u16x8_shr(u16x8_mul(d, inv256), 8))
}

#[inline(always)]
fn alpha_over8(dst: v128, source: v128) -> v128 {
  over256(dst, source, u16x8_sub(u16x8_splat(256), source))
}

/// Returns true iff all 4 RGBA8 pixels in `v` have alpha byte `0xff`
/// (byte indices 3, 7, 11, 15 -> bitmask `0x8888`).
#[inline(always)]
fn all_opaque_rgba(v: v128) -> bool {
  (u8x16_bitmask(u8x16_eq(v, u8x16_splat(0xff))) & 0x8888) == 0x8888
}

/// Replicates each pixel's alpha lane (lanes 3 and 7) across its 4 u16 channels.
#[inline(always)]
fn replicate_u16_alpha(s_half: v128) -> v128 {
  i16x8_shuffle::<3, 3, 3, 3, 7, 7, 7, 7>(s_half, s_half)
}

/// Loads 16 bytes. Sound for any slice: a slice shorter than 16 bytes yields
/// zero (callers pass `chunks_exact(16)` pieces, so the guard folds away).
#[inline(always)]
fn alpha_load(bytes: &[u8]) -> v128 {
  let Some(bytes) = bytes.first_chunk::<16>() else {
    return u8x16_splat(0);
  };
  // SAFETY: `bytes: &[u8; 16]` is 16 readable bytes; wasm `v128_load` permits
  // unaligned accesses.
  #[allow(unsafe_code)]
  unsafe {
    v128_load(bytes.as_ptr().cast::<v128>())
  }
}

/// Stores 16 bytes. Sound for any slice: a slice shorter than 16 bytes is left
/// untouched (callers pass `chunks_exact_mut(16)` pieces, so the guard folds away).
#[inline(always)]
fn alpha_store(bytes: &mut [u8], value: v128) {
  let Some(bytes) = bytes.first_chunk_mut::<16>() else {
    return;
  };
  // SAFETY: `bytes: &mut [u8; 16]` is 16 writable bytes; wasm `v128_store`
  // permits unaligned accesses.
  #[allow(unsafe_code)]
  unsafe {
    v128_store(bytes.as_mut_ptr().cast::<v128>(), value)
  }
}

/// Fast SIMD128 `u32` span fill (16 pixels = 64 bytes per iteration, then 4px
/// overlapping tail). Ready for Phase-2 wiring into `simd::fill_u32_fast`.
#[allow(dead_code)]
#[inline]
pub(super) fn fill_u32_fast_wasm(dst: &mut [u32], color: u32) {
  let len = dst.len();
  if len < 4 {
    for px in dst {
      *px = color;
    }
    return;
  }
  let v = u32x4_splat(color);
  let ptr = dst.as_mut_ptr();
  // SAFETY: `len >= 4`, and every store below writes 4 u32s (16 bytes)
  // strictly within `0..len` (with overlapping tail stores when `len` is not
  // a multiple of 4/16). wasm `v128_store` permits unaligned accesses.
  #[allow(unsafe_code)]
  unsafe {
    if len <= 8 {
      v128_store(ptr.cast::<v128>(), v);
      v128_store(ptr.add(len - 4).cast::<v128>(), v);
      return;
    }
    let mut i = 0usize;
    while i + 16 <= len {
      let p = ptr.add(i);
      v128_store(p.cast::<v128>(), v);
      v128_store(p.add(4).cast::<v128>(), v);
      v128_store(p.add(8).cast::<v128>(), v);
      v128_store(p.add(12).cast::<v128>(), v);
      i += 16;
    }
    while i + 4 <= len {
      v128_store(ptr.add(i).cast::<v128>(), v);
      i += 4;
    }
    if i < len {
      v128_store(ptr.add(len - 4).cast::<v128>(), v);
    }
  }
}

pub(super) fn alpha_blend_solid_wasm(dst: &mut [u8], coverage: &[u8], alpha: u8) {
  if alpha == 0 {
    return;
  }
  let all_ff = u8x16_splat(0xff);
  if alpha == 255 {
    for (dst, coverage) in dst.chunks_exact_mut(16).zip(coverage.chunks_exact(16)) {
      let c = alpha_load(coverage);
      if !v128_any_true(c) {
        continue;
      }
      if u8x16_all_true(u8x16_eq(c, all_ff)) {
        alpha_store(dst, all_ff);
        continue;
      }
      let d = alpha_load(dst);
      if !v128_any_true(d) {
        alpha_store(dst, c);
        continue;
      }
      let sl = u16x8_extend_low_u8x16(c);
      let sh = u16x8_extend_high_u8x16(c);
      alpha_store(dst, u8x16_narrow_i16x8(alpha_over8(u16x8_extend_low_u8x16(d), sl), alpha_over8(u16x8_extend_high_u8x16(d), sh)));
    }
    return;
  }
  let alpha_v = u16x8_splat(u16::from(alpha));
  for (dst, coverage) in dst.chunks_exact_mut(16).zip(coverage.chunks_exact(16)) {
    let c = alpha_load(coverage);
    if !v128_any_true(c) {
      continue;
    }
    let sl = div255_round(u16x8_mul(u16x8_extend_low_u8x16(c), alpha_v));
    let sh = div255_round(u16x8_mul(u16x8_extend_high_u8x16(c), alpha_v));
    let d = alpha_load(dst);
    alpha_store(dst, u8x16_narrow_i16x8(alpha_over8(u16x8_extend_low_u8x16(d), sl), alpha_over8(u16x8_extend_high_u8x16(d), sh)));
  }
}

pub(super) fn alpha_blend_product_wasm(dst: &mut [u8], lhs: &[u8], rhs: &[u8]) {
  for ((dst, lhs), rhs) in dst.chunks_exact_mut(16).zip(lhs.chunks_exact(16)).zip(rhs.chunks_exact(16)) {
    let l = alpha_load(lhs);
    if !v128_any_true(l) {
      continue;
    }
    let r = alpha_load(rhs);
    if !v128_any_true(r) {
      continue;
    }
    let sl = div255_round(u16x8_extmul_low_u8x16(l, r));
    let sh = div255_round(u16x8_extmul_high_u8x16(l, r));
    let d = alpha_load(dst);
    alpha_store(dst, u8x16_narrow_i16x8(alpha_over8(u16x8_extend_low_u8x16(d), sl), alpha_over8(u16x8_extend_high_u8x16(d), sh)));
  }
}

pub(super) fn alpha_blend_uniform_wasm(dst: &mut [u8], source: u8) {
  let src = u16x8_splat(u16::from(source));
  let inv256 = u16x8_splat(256 - u16::from(source));
  let mut iter = dst.chunks_exact_mut(32);
  for chunk in &mut iter {
    // SAFETY: `chunks_exact_mut(32)` provides 32 readable/writable bytes.
    #[allow(unsafe_code)]
    unsafe {
      let ptr = chunk.as_mut_ptr();
      let d0 = v128_load(ptr.cast::<v128>());
      let d1 = v128_load(ptr.add(16).cast::<v128>());
      let o0 = u8x16_narrow_i16x8(over256(u16x8_extend_low_u8x16(d0), src, inv256), over256(u16x8_extend_high_u8x16(d0), src, inv256));
      let o1 = u8x16_narrow_i16x8(over256(u16x8_extend_low_u8x16(d1), src, inv256), over256(u16x8_extend_high_u8x16(d1), src, inv256));
      v128_store(ptr.cast::<v128>(), o0);
      v128_store(ptr.add(16).cast::<v128>(), o1);
    }
  }
  for dst in iter.into_remainder().chunks_exact_mut(16) {
    let d = alpha_load(dst);
    alpha_store(dst, u8x16_narrow_i16x8(over256(u16x8_extend_low_u8x16(d), src, inv256), over256(u16x8_extend_high_u8x16(d), src, inv256)));
  }
}

pub(super) fn alpha_composite_over_wasm(dst: &mut [u8], src: &[u8], opacity: u8) {
  alpha_blend_solid_wasm(dst, src, opacity);
}

pub(super) fn alpha_multiply_wasm(dst: &mut [u8], factors: &[u8]) {
  let zero = u8x16_splat(0);
  let all_ff = u8x16_splat(0xff);
  for (dst, factors) in dst.chunks_exact_mut(16).zip(factors.chunks_exact(16)) {
    let f = alpha_load(factors);
    if !v128_any_true(f) {
      alpha_store(dst, zero);
      continue;
    }
    if u8x16_all_true(u8x16_eq(f, all_ff)) {
      continue;
    }
    let d = alpha_load(dst);
    if !v128_any_true(d) {
      continue;
    }
    let lo = div255_round(u16x8_extmul_low_u8x16(d, f));
    let hi = div255_round(u16x8_extmul_high_u8x16(d, f));
    alpha_store(dst, u8x16_narrow_i16x8(lo, hi));
  }
}

pub(super) fn alpha_matte_wasm(dst: &mut [u8], src: &[u8], opacity: u8, inverted: bool) {
  if !inverted && opacity == 255 {
    alpha_multiply_wasm(dst, src);
    return;
  }
  let opacity_v = u16x8_splat(u16::from(opacity));
  let full = u16x8_splat(255);
  let zero = u8x16_splat(0);
  let all_ff = u8x16_splat(0xff);
  if inverted {
    for (dst, src) in dst.chunks_exact_mut(16).zip(src.chunks_exact(16)) {
      let s = alpha_load(src);
      if !v128_any_true(s) {
        continue;
      }
      if opacity == 255 && u8x16_all_true(u8x16_eq(s, all_ff)) {
        alpha_store(dst, zero);
        continue;
      }
      let d = alpha_load(dst);
      if !v128_any_true(d) {
        continue;
      }
      let (sl, sh) = if opacity == 255 {
        (u16x8_extend_low_u8x16(s), u16x8_extend_high_u8x16(s))
      } else {
        (div255_round(u16x8_mul(u16x8_extend_low_u8x16(s), opacity_v)), div255_round(u16x8_mul(u16x8_extend_high_u8x16(s), opacity_v)))
      };
      let fl = u16x8_sub(full, sl);
      let fh = u16x8_sub(full, sh);
      let lo = div255_round(u16x8_mul(u16x8_extend_low_u8x16(d), fl));
      let hi = div255_round(u16x8_mul(u16x8_extend_high_u8x16(d), fh));
      alpha_store(dst, u8x16_narrow_i16x8(lo, hi));
    }
  } else {
    for (dst, src) in dst.chunks_exact_mut(16).zip(src.chunks_exact(16)) {
      let s = alpha_load(src);
      if !v128_any_true(s) {
        alpha_store(dst, zero);
        continue;
      }
      let d = alpha_load(dst);
      if !v128_any_true(d) {
        continue;
      }
      let fl = div255_round(u16x8_mul(u16x8_extend_low_u8x16(s), opacity_v));
      let fh = div255_round(u16x8_mul(u16x8_extend_high_u8x16(s), opacity_v));
      let lo = div255_round(u16x8_mul(u16x8_extend_low_u8x16(d), fl));
      let hi = div255_round(u16x8_mul(u16x8_extend_high_u8x16(d), fh));
      alpha_store(dst, u8x16_narrow_i16x8(lo, hi));
    }
  }
}

pub(super) fn alpha_mask_combine_wasm(dst: &mut [u8], src: &[u8], mode: u8, inverted: bool, opacity: u8) {
  let opacity_v = u16x8_splat(u16::from(opacity));
  let full = u16x8_splat(255);
  let zero = u8x16_splat(0);
  // Hoist `mode` and `inverted` outside the hot loop.
  macro_rules! run_loop {
    ($inv:expr, $mode_arm:expr) => {
      for (dst, src) in dst.chunks_exact_mut(16).zip(src.chunks_exact(16)) {
        let s = alpha_load(src);
        if !$inv && !v128_any_true(s) {
          if mode == b'i' {
            alpha_store(dst, zero);
          }
          continue;
        }
        let d = alpha_load(dst);
        let (dl, dh) = (u16x8_extend_low_u8x16(d), u16x8_extend_high_u8x16(d));
        let (mut sl, mut sh) = (u16x8_extend_low_u8x16(s), u16x8_extend_high_u8x16(s));
        if $inv {
          sl = u16x8_sub(full, sl);
          sh = u16x8_sub(full, sh);
        }
        let (cl, ch) = if opacity == 255 {
          (sl, sh)
        } else {
          (div255_round(u16x8_mul(sl, opacity_v)), div255_round(u16x8_mul(sh, opacity_v)))
        };
        let f: fn(v128, v128, v128) -> v128 = $mode_arm;
        alpha_store(dst, u8x16_narrow_i16x8(f(dl, cl, full), f(dh, ch, full)));
      }
    };
  }
  #[inline(always)]
  fn op_sub(old: v128, c: v128, full: v128) -> v128 {
    div255_round(u16x8_mul(old, u16x8_sub(full, c)))
  }
  #[inline(always)]
  fn op_intersect(old: v128, c: v128, _full: v128) -> v128 {
    div255_round(u16x8_mul(old, c))
  }
  #[inline(always)]
  fn op_diff(old: v128, c: v128, _full: v128) -> v128 {
    u16x8_sub(u16x8_max(old, c), u16x8_min(old, c))
  }
  #[inline(always)]
  fn op_add(old: v128, c: v128, full: v128) -> v128 {
    u16x8_add(c, div255_round(u16x8_mul(u16x8_sub(full, c), old)))
  }
  match (mode, inverted) {
    (b's', false) => run_loop!(false, op_sub),
    (b's', true) => run_loop!(true, op_sub),
    (b'i', false) => run_loop!(false, op_intersect),
    (b'i', true) => run_loop!(true, op_intersect),
    (b'f', false) => run_loop!(false, op_diff),
    (b'f', true) => run_loop!(true, op_diff),
    (_, false) => run_loop!(false, op_add),
    (_, true) => run_loop!(true, op_add),
  }
}

/// # Safety
/// `ptr` must be valid for reads and writes of 4 `u32`s (16 bytes) and not aliased
/// by a live reference. wasm `v128_load`/`v128_store` have no alignment requirement.
#[inline(always)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn fill4_solid_wasm(ptr: *mut u32, cw: u32, src: v128, sa_w: v128, full_s: v128, full_inv256: v128, full_packed: v128, c256: v128, is_opaque: bool) {
  if cw == 0 {
    return;
  }
  if cw == u32::MAX {
    if is_opaque {
      // SAFETY: caller guarantees `ptr` points to 4 writable u32s (16 bytes).
      #[allow(unsafe_code)]
      unsafe {
        v128_store(ptr.cast::<v128>(), full_packed);
      }
      return;
    }
    // SAFETY: caller guarantees `ptr` points to 4 readable/writable u32s.
    #[allow(unsafe_code)]
    unsafe {
      let d = v128_load(ptr.cast::<v128>());
      if !v128_any_true(d) {
        v128_store(ptr.cast::<v128>(), full_packed);
        return;
      }
      let out = u8x16_narrow_i16x8(over256(u16x8_extend_low_u8x16(d), full_s, full_inv256), over256(u16x8_extend_high_u8x16(d), full_s, full_inv256));
      v128_store(ptr.cast::<v128>(), out);
    }
    return;
  }
  // Compute all 4 pixel coverage-alphas in ONE u16x8 vector instead of two,
  // then replicate each lane across its pixel's 4 channels with `i16x8_shuffle`.
  let cov_u16 = u16x8_extend_low_u8x16(u32x4_splat(cw));
  let ca4 = if is_opaque { cov_u16 } else { div255_round(u16x8_mul(cov_u16, sa_w)) };
  let ca_lo = i16x8_shuffle::<0, 0, 0, 0, 1, 1, 1, 1>(ca4, ca4);
  let ca_hi = i16x8_shuffle::<2, 2, 2, 2, 3, 3, 3, 3>(ca4, ca4);
  let s_lo = div255_round(u16x8_mul(src, ca_lo));
  let s_hi = div255_round(u16x8_mul(src, ca_hi));
  // SAFETY: caller guarantees `ptr` points to 4 readable/writable u32s.
  #[allow(unsafe_code)]
  unsafe {
    let d = v128_load(ptr.cast::<v128>());
    let out = if !v128_any_true(d) {
      u8x16_narrow_i16x8(s_lo, s_hi)
    } else {
      let inv_lo = u16x8_sub(c256, ca_lo);
      let inv_hi = u16x8_sub(c256, ca_hi);
      u8x16_narrow_i16x8(over256(u16x8_extend_low_u8x16(d), s_lo, inv_lo), over256(u16x8_extend_high_u8x16(d), s_hi, inv_hi))
    };
    v128_store(ptr.cast::<v128>(), out);
  }
}

pub(super) fn fill_span_solid_wasm(dst: &mut [u32], cov: &[u8], sr: u32, sg: u32, sb: u32, sa: u32) {
  // Source pattern per pixel is [R,G,B,255]: the 255 alpha lane makes
  // `div255(255*ca+127) == ca` hold exactly, so one multiply yields
  // s_r/s_g/s_b AND s_a = ca in their lanes.
  let sa = sa.min(255);
  let src = u16x8(sr as u16, sg as u16, sb as u16, 255, sr as u16, sg as u16, sb as u16, 255);
  let sa_w = u16x8_splat(sa as u16);
  let c256 = u16x8_splat(256);
  let is_opaque = sa == 255;
  let fs_r = (sr * sa + 127) / 255;
  let fs_g = (sg * sa + 127) / 255;
  let fs_b = (sb * sa + 127) / 255;
  let full_s = u16x8(fs_r as u16, fs_g as u16, fs_b as u16, sa as u16, fs_r as u16, fs_g as u16, fs_b as u16, sa as u16);
  let full_inv256 = u16x8_splat((256 - sa) as u16);
  let full_packed = u32x4_splat(crate::pixel::pack_premultiplied_rgba(fs_r, fs_g, fs_b, sa));

  let n = dst.len().min(cov.len());
  let full8 = n & !7;
  if let (Some(dst8), Some(cov8)) = (dst.get_mut(..full8), cov.get(..full8)) {
    for (dpx, cpx) in dst8.chunks_exact_mut(8).zip(cov8.chunks_exact(8)) {
      let c8 = u64::from_le_bytes(cpx.try_into().unwrap_or([0; 8]));
      if c8 == 0 {
        continue;
      }
      let ptr = dpx.as_mut_ptr();
      if c8 == u64::MAX {
        if is_opaque {
          // SAFETY: `chunks_exact_mut(8)` provides 8 writable u32s (32 bytes).
          #[allow(unsafe_code)]
          unsafe {
            v128_store(ptr.cast::<v128>(), full_packed);
            v128_store(ptr.add(4).cast::<v128>(), full_packed);
          }
        } else {
          // SAFETY: `chunks_exact_mut(8)` provides 8 readable/writable u32s.
          #[allow(unsafe_code)]
          unsafe {
            let d0 = v128_load(ptr.cast::<v128>());
            let d1 = v128_load(ptr.add(4).cast::<v128>());
            if !v128_any_true(v128_or(d0, d1)) {
              v128_store(ptr.cast::<v128>(), full_packed);
              v128_store(ptr.add(4).cast::<v128>(), full_packed);
            } else {
              let o0 = u8x16_narrow_i16x8(over256(u16x8_extend_low_u8x16(d0), full_s, full_inv256), over256(u16x8_extend_high_u8x16(d0), full_s, full_inv256));
              let o1 = u8x16_narrow_i16x8(over256(u16x8_extend_low_u8x16(d1), full_s, full_inv256), over256(u16x8_extend_high_u8x16(d1), full_s, full_inv256));
              v128_store(ptr.cast::<v128>(), o0);
              v128_store(ptr.add(4).cast::<v128>(), o1);
            }
          }
        }
        continue;
      }
      // SAFETY: `ptr` and `ptr.add(4)` each point to 4 readable/writable u32s.
      #[allow(unsafe_code)]
      unsafe {
        fill4_solid_wasm(ptr, c8 as u32, src, sa_w, full_s, full_inv256, full_packed, c256, is_opaque);
        fill4_solid_wasm(ptr.add(4), (c8 >> 32) as u32, src, sa_w, full_s, full_inv256, full_packed, c256, is_opaque);
      }
    }
  }
  if let (Some(dst_rem), Some(cov_rem)) = (dst.get_mut(full8..n), cov.get(full8..n)) {
    for (dpx, cpx) in dst_rem.chunks_exact_mut(4).zip(cov_rem.chunks_exact(4)) {
      let cw = u32::from_le_bytes(cpx.try_into().unwrap_or([0; 4]));
      // SAFETY: `chunks_exact_mut(4)` provides 4 readable/writable u32s.
      #[allow(unsafe_code)]
      unsafe {
        fill4_solid_wasm(dpx.as_mut_ptr(), cw, src, sa_w, full_s, full_inv256, full_packed, c256, is_opaque);
      }
    }
  }
}

/// Ready-to-wire Phase-2 opaque (`sa == 255`) span kernel for `simd::fill_span_solid`.
/// Processes 16px all-255/all-0 interiors at full store bandwidth and SIMD-blends
/// mixed AA edge chunks with zero per-pixel scalar branches.
#[allow(dead_code)]
pub(super) fn fill_span_opaque_wasm(dst: &mut [u32], cov: &[u8], color: u32, sr: u32, sg: u32, sb: u32) {
  let solid = u32x4_splat(color);
  let src = u16x8(sr as u16, sg as u16, sb as u16, 255, sr as u16, sg as u16, sb as u16, 255);
  let c256 = u16x8_splat(256);
  let n = dst.len().min(cov.len());
  let full16 = n & !15;
  if let (Some(dst16), Some(cov16)) = (dst.get_mut(..full16), cov.get(..full16)) {
    for (dpx, cpx) in dst16.chunks_exact_mut(16).zip(cov16.chunks_exact(16)) {
      // SAFETY: exact chunks provide 16 readable coverage bytes and 16 writable u32s.
      #[allow(unsafe_code)]
      unsafe {
        let cv = v128_load(cpx.as_ptr().cast::<v128>());
        if !v128_any_true(cv) {
          continue;
        }
        let ptr = dpx.as_mut_ptr();
        if u8x16_all_true(u8x16_eq(cv, u8x16_splat(0xff))) {
          v128_store(ptr.cast::<v128>(), solid);
          v128_store(ptr.add(4).cast::<v128>(), solid);
          v128_store(ptr.add(8).cast::<v128>(), solid);
          v128_store(ptr.add(12).cast::<v128>(), solid);
          continue;
        }
        let cw0 = u32x4_extract_lane::<0>(cv);
        let cw1 = u32x4_extract_lane::<1>(cv);
        let cw2 = u32x4_extract_lane::<2>(cv);
        let cw3 = u32x4_extract_lane::<3>(cv);
        fill4_solid_wasm(ptr, cw0, src, c256, src, c256, solid, c256, true);
        fill4_solid_wasm(ptr.add(4), cw1, src, c256, src, c256, solid, c256, true);
        fill4_solid_wasm(ptr.add(8), cw2, src, c256, src, c256, solid, c256, true);
        fill4_solid_wasm(ptr.add(12), cw3, src, c256, src, c256, solid, c256, true);
      }
    }
  }
  let rem = n - full16;
  let full4 = full16 + (rem & !3);
  if let (Some(dst4), Some(cov4)) = (dst.get_mut(full16..full4), cov.get(full16..full4)) {
    for (dpx, cpx) in dst4.chunks_exact_mut(4).zip(cov4.chunks_exact(4)) {
      let cw = u32::from_le_bytes(cpx.try_into().unwrap_or([0; 4]));
      // SAFETY: `chunks_exact_mut(4)` provides 4 readable/writable u32s.
      #[allow(unsafe_code)]
      unsafe {
        fill4_solid_wasm(dpx.as_mut_ptr(), cw, src, c256, src, c256, solid, c256, true);
      }
    }
  }
}

pub(super) fn fill_span_uniform_wasm(dst: &mut [u32], ca: u32, s_r: u32, s_g: u32, s_b: u32) {
  let ca = ca.min(255);
  if ca == 0 {
    return;
  }
  let packed = crate::pixel::pack_premultiplied_rgba(s_r, s_g, s_b, ca);
  if ca == 255 {
    fill_u32_fast_wasm(dst, packed);
    return;
  }
  let packed_v = u32x4_splat(packed);
  let s = u16x8(s_r as u16, s_g as u16, s_b as u16, ca as u16, s_r as u16, s_g as u16, s_b as u16, ca as u16);
  let inv256 = u16x8_splat((256 - ca) as u16);
  let mut iter = dst.chunks_exact_mut(8);
  for dpx in &mut iter {
    // SAFETY: `chunks_exact_mut(8)` guarantees 8 readable/writable u32s (32 bytes).
    #[allow(unsafe_code)]
    unsafe {
      let ptr = dpx.as_mut_ptr();
      let d0 = v128_load(ptr.cast::<v128>());
      let d1 = v128_load(ptr.add(4).cast::<v128>());
      if !v128_any_true(v128_or(d0, d1)) {
        v128_store(ptr.cast::<v128>(), packed_v);
        v128_store(ptr.add(4).cast::<v128>(), packed_v);
      } else {
        let o0 = u8x16_narrow_i16x8(over256(u16x8_extend_low_u8x16(d0), s, inv256), over256(u16x8_extend_high_u8x16(d0), s, inv256));
        let o1 = u8x16_narrow_i16x8(over256(u16x8_extend_low_u8x16(d1), s, inv256), over256(u16x8_extend_high_u8x16(d1), s, inv256));
        v128_store(ptr.cast::<v128>(), o0);
        v128_store(ptr.add(4).cast::<v128>(), o1);
      }
    }
  }
  for dpx in iter.into_remainder().chunks_exact_mut(4) {
    // SAFETY: `chunks_exact_mut(4)` guarantees 4 readable/writable u32s (16 bytes).
    #[allow(unsafe_code)]
    unsafe {
      let ptr = dpx.as_mut_ptr();
      let d = v128_load(ptr.cast::<v128>());
      let out = if !v128_any_true(d) {
        packed_v
      } else {
        u8x16_narrow_i16x8(over256(u16x8_extend_low_u8x16(d), s, inv256), over256(u16x8_extend_high_u8x16(d), s, inv256))
      };
      v128_store(ptr.cast::<v128>(), out);
    }
  }
}

pub(super) fn apply_matte_alpha_wasm(dst: &mut [u32], src: &[u32], source_opacity: u8, inverted: bool) {
  let alpha_pack = u8x16(3, 7, 11, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16);
  let opacity = u16x8_splat(u16::from(source_opacity));
  let full = u16x8_splat(255);
  let zero = u32x4_splat(0);
  let op255 = source_opacity == 255;

  if inverted {
    for (dpx, spx) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
      // SAFETY: `chunks_exact(4)` guarantees 4 readable/writable u32s (16 bytes).
      #[allow(unsafe_code)]
      let s = unsafe { v128_load(spx.as_ptr().cast::<v128>()) };
      if !v128_any_true(s) {
        continue;
      }
      if op255 && all_opaque_rgba(s) {
        // SAFETY: same 16-byte destination span.
        #[allow(unsafe_code)]
        unsafe {
          v128_store(dpx.as_mut_ptr().cast::<v128>(), zero);
        }
        continue;
      }
      // SAFETY: same 16-byte destination span.
      #[allow(unsafe_code)]
      let d = unsafe { v128_load(dpx.as_ptr().cast::<v128>()) };
      if !v128_any_true(d) {
        continue;
      }
      let a4 = u16x8_extend_low_u8x16(u8x16_swizzle(s, alpha_pack));
      let scaled = if op255 { a4 } else { div255_round(u16x8_mul(a4, opacity)) };
      let f4 = u16x8_sub(full, scaled);
      let fl = i16x8_shuffle::<0, 0, 0, 0, 1, 1, 1, 1>(f4, f4);
      let fh = i16x8_shuffle::<2, 2, 2, 2, 3, 3, 3, 3>(f4, f4);
      let out = u8x16_narrow_i16x8(div255_round(u16x8_mul(u16x8_extend_low_u8x16(d), fl)), div255_round(u16x8_mul(u16x8_extend_high_u8x16(d), fh)));
      // SAFETY: same 16-byte destination span.
      #[allow(unsafe_code)]
      unsafe {
        v128_store(dpx.as_mut_ptr().cast::<v128>(), out);
      }
    }
  } else {
    for (dpx, spx) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
      // SAFETY: `chunks_exact(4)` guarantees 4 readable/writable u32s (16 bytes).
      #[allow(unsafe_code)]
      let s = unsafe { v128_load(spx.as_ptr().cast::<v128>()) };
      if !v128_any_true(s) {
        // SAFETY: same 16-byte destination span.
        #[allow(unsafe_code)]
        unsafe {
          v128_store(dpx.as_mut_ptr().cast::<v128>(), zero);
        }
        continue;
      }
      if op255 && all_opaque_rgba(s) {
        continue;
      }
      // SAFETY: same 16-byte destination span.
      #[allow(unsafe_code)]
      let d = unsafe { v128_load(dpx.as_ptr().cast::<v128>()) };
      if !v128_any_true(d) {
        continue;
      }
      let a4 = u16x8_extend_low_u8x16(u8x16_swizzle(s, alpha_pack));
      let f4 = if op255 { a4 } else { div255_round(u16x8_mul(a4, opacity)) };
      let fl = i16x8_shuffle::<0, 0, 0, 0, 1, 1, 1, 1>(f4, f4);
      let fh = i16x8_shuffle::<2, 2, 2, 2, 3, 3, 3, 3>(f4, f4);
      let out = u8x16_narrow_i16x8(div255_round(u16x8_mul(u16x8_extend_low_u8x16(d), fl)), div255_round(u16x8_mul(u16x8_extend_high_u8x16(d), fh)));
      // SAFETY: same 16-byte destination span.
      #[allow(unsafe_code)]
      unsafe {
        v128_store(dpx.as_mut_ptr().cast::<v128>(), out);
      }
    }
  }
}

/// # Safety
/// `dptr` must be valid for reads and writes of 4 `u32`s (16 bytes) and not aliased
/// by a live reference.
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn composite4_k255_wasm(dptr: *mut u32, s: v128, c256: v128) {
  if !v128_any_true(s) {
    return;
  }
  if all_opaque_rgba(s) {
    // SAFETY: caller guarantees `dptr` points to 4 writable u32s (16 bytes).
    #[allow(unsafe_code)]
    unsafe {
      v128_store(dptr.cast::<v128>(), s);
    }
    return;
  }
  // SAFETY: caller guarantees `dptr` points to 4 readable/writable u32s.
  #[allow(unsafe_code)]
  unsafe {
    let d = v128_load(dptr.cast::<v128>());
    if !v128_any_true(d) {
      v128_store(dptr.cast::<v128>(), s);
      return;
    }
    let s_lo = u16x8_extend_low_u8x16(s);
    let s_hi = u16x8_extend_high_u8x16(s);
    let inv_lo = u16x8_sub(c256, replicate_u16_alpha(s_lo));
    let inv_hi = u16x8_sub(c256, replicate_u16_alpha(s_hi));
    let out = u8x16_narrow_i16x8(over256(u16x8_extend_low_u8x16(d), s_lo, inv_lo), over256(u16x8_extend_high_u8x16(d), s_hi, inv_hi));
    v128_store(dptr.cast::<v128>(), out);
  }
}

pub(super) fn composite_over_wasm(dst: &mut [u32], src: &[u32], k: u32) {
  if k == 0 {
    return;
  }
  let c256 = u16x8_splat(256);
  if k == 255 {
    let n = dst.len().min(src.len());
    let full16 = n & !15;
    if let (Some(dst16), Some(src16)) = (dst.get_mut(..full16), src.get(..full16)) {
      for (dpx, spx) in dst16.chunks_exact_mut(16).zip(src16.chunks_exact(16)) {
        let dptr = dpx.as_mut_ptr();
        let sptr = spx.as_ptr();
        // SAFETY: `chunks_exact(16)` provides 16 readable source u32s and 16 writable dest u32s (64 bytes).
        #[allow(unsafe_code)]
        unsafe {
          let s0 = v128_load(sptr.cast::<v128>());
          let s1 = v128_load(sptr.add(4).cast::<v128>());
          let s2 = v128_load(sptr.add(8).cast::<v128>());
          let s3 = v128_load(sptr.add(12).cast::<v128>());
          if !v128_any_true(v128_or(v128_or(s0, s1), v128_or(s2, s3))) {
            continue;
          }
          if all_opaque_rgba(v128_and(v128_and(s0, s1), v128_and(s2, s3))) {
            v128_store(dptr.cast::<v128>(), s0);
            v128_store(dptr.add(4).cast::<v128>(), s1);
            v128_store(dptr.add(8).cast::<v128>(), s2);
            v128_store(dptr.add(12).cast::<v128>(), s3);
            continue;
          }
          composite4_k255_wasm(dptr, s0, c256);
          composite4_k255_wasm(dptr.add(4), s1, c256);
          composite4_k255_wasm(dptr.add(8), s2, c256);
          composite4_k255_wasm(dptr.add(12), s3, c256);
        }
      }
    }
    if let (Some(dst_rem), Some(src_rem)) = (dst.get_mut(full16..n), src.get(full16..n)) {
      for (dpx, spx) in dst_rem.chunks_exact_mut(4).zip(src_rem.chunks_exact(4)) {
        // SAFETY: `chunks_exact(4)` provides 4 readable source u32s and 4 writable dest u32s.
        #[allow(unsafe_code)]
        unsafe {
          let s = v128_load(spx.as_ptr().cast::<v128>());
          composite4_k255_wasm(dpx.as_mut_ptr(), s, c256);
        }
      }
    }
    return;
  }

  let kq = u16x8_splat(k as u16);
  for (dpx, spx) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
    // SAFETY: `chunks_exact(4)` guarantees 4 readable source u32s (16 bytes).
    #[allow(unsafe_code)]
    let s = unsafe { v128_load(spx.as_ptr().cast::<v128>()) };
    if !v128_any_true(s) {
      continue;
    }
    let s_lo = div255_round(u16x8_mul(u16x8_extend_low_u8x16(s), kq));
    let s_hi = div255_round(u16x8_mul(u16x8_extend_high_u8x16(s), kq));
    if !v128_any_true(v128_or(s_lo, s_hi)) {
      continue;
    }
    // SAFETY: `chunks_exact_mut(4)` guarantees 4 readable/writable dest u32s.
    #[allow(unsafe_code)]
    unsafe {
      let d = v128_load(dpx.as_ptr().cast::<v128>());
      let out = if !v128_any_true(d) {
        u8x16_narrow_i16x8(s_lo, s_hi)
      } else {
        // Scaled alphas already live in lanes 3 & 7 of `s_lo` / `s_hi` — replicate
        // them directly rather than running two extra `div255_round` passes.
        let inv_lo = u16x8_sub(c256, replicate_u16_alpha(s_lo));
        let inv_hi = u16x8_sub(c256, replicate_u16_alpha(s_hi));
        u8x16_narrow_i16x8(over256(u16x8_extend_low_u8x16(d), s_lo, inv_lo), over256(u16x8_extend_high_u8x16(d), s_hi, inv_hi))
      };
      v128_store(dpx.as_mut_ptr().cast::<v128>(), out);
    }
  }
}

/// Clamp + LUT index conversion shared by the gradient kernels:
/// `idx = trunc(clamp(t,0,1)*scale + 0.5)`, with lanes failing `valid`
/// forced to the `u32::MAX` sentinel (LUT miss -> transparent 0).
#[inline(always)]
fn lut_indices(t: v128, valid: v128, scale: v128) -> v128 {
  let tc = f32x4_min(f32x4_max(t, f32x4_splat(0.0)), f32x4_splat(1.0));
  let fidx = f32x4_add(f32x4_mul(tc, scale), f32x4_splat(0.5));
  let idx = u32x4_trunc_sat_f32x4(fidx);
  v128_bitselect(idx, u32x4_splat(u32::MAX), valid)
}

/// Fast path for 1024-entry LUTs with `scale == 1023.0` when all 4 lanes are valid.
#[inline(always)]
fn lut_indices_fast1024(t: v128, scale: v128) -> v128 {
  let tc = f32x4_min(f32x4_max(t, f32x4_splat(0.0)), f32x4_splat(1.0));
  u32x4_trunc_sat_f32x4(f32x4_add(f32x4_mul(tc, scale), f32x4_splat(0.5)))
}

#[inline(always)]
fn lut_store_general(chunk: &mut [u32], lut: &[u32], idx: v128) {
  let i0 = u32x4_extract_lane::<0>(idx) as usize;
  let i1 = u32x4_extract_lane::<1>(idx) as usize;
  let i2 = u32x4_extract_lane::<2>(idx) as usize;
  let i3 = u32x4_extract_lane::<3>(idx) as usize;
  if let [o0, o1, o2, o3] = chunk {
    *o0 = lut.get(i0).copied().unwrap_or(0);
    *o1 = lut.get(i1).copied().unwrap_or(0);
    *o2 = lut.get(i2).copied().unwrap_or(0);
    *o3 = lut.get(i3).copied().unwrap_or(0);
  }
}

#[inline(always)]
fn lut_store_finite1024(chunk: &mut [u32], lut: &[u32; 1024], t: v128, scale: v128) {
  let idx = lut_indices_fast1024(t, scale);
  let p0 = lut[(u32x4_extract_lane::<0>(idx) as usize) & 1023];
  let p1 = lut[(u32x4_extract_lane::<1>(idx) as usize) & 1023];
  let p2 = lut[(u32x4_extract_lane::<2>(idx) as usize) & 1023];
  let p3 = lut[(u32x4_extract_lane::<3>(idx) as usize) & 1023];
  if let [o0, o1, o2, o3] = chunk {
    *o0 = p0;
    *o1 = p1;
    *o2 = p2;
    *o3 = p3;
  }
}

#[inline(always)]
fn lut_store_fast1024(chunk: &mut [u32], lut: &[u32; 1024], t: v128, valid: v128, scale: v128) {
  if u32x4_all_true(valid) {
    lut_store_finite1024(chunk, lut, t, scale);
  } else {
    lut_store_general(chunk, lut, lut_indices(t, valid, scale));
  }
}

#[inline(always)]
fn blend4_over_k255_words(dpx: &mut [u32], p0: u32, p1: u32, p2: u32, p3: u32) {
  if (p0 | p1 | p2 | p3) == 0 {
    return;
  }
  if (p0 & p1 & p2 & p3) >= 0xff00_0000 {
    if let [o0, o1, o2, o3] = dpx {
      *o0 = p0;
      *o1 = p1;
      *o2 = p2;
      *o3 = p3;
    }
    return;
  }
  let s = u32x4(p0, p1, p2, p3);
  // Length guard (L5): callers pass 4-element exact chunks, so this folds away.
  let Some(dpx) = dpx.first_chunk_mut::<4>() else {
    return;
  };
  // SAFETY: `dpx: &mut [u32; 4]` is 16 readable/writable bytes.
  #[allow(unsafe_code)]
  unsafe {
    let d = v128_load(dpx.as_ptr().cast::<v128>());
    if !v128_any_true(d) {
      v128_store(dpx.as_mut_ptr().cast::<v128>(), s);
      return;
    }
    let c256 = u16x8_splat(256);
    let s_lo = u16x8_extend_low_u8x16(s);
    let s_hi = u16x8_extend_high_u8x16(s);
    let inv_lo = u16x8_sub(c256, replicate_u16_alpha(s_lo));
    let inv_hi = u16x8_sub(c256, replicate_u16_alpha(s_hi));
    let out = u8x16_narrow_i16x8(over256(u16x8_extend_low_u8x16(d), s_lo, inv_lo), over256(u16x8_extend_high_u8x16(d), s_hi, inv_hi));
    v128_store(dpx.as_mut_ptr().cast::<v128>(), out);
  }
}

#[inline(always)]
fn lut_blend_over_finite1024(dpx: &mut [u32], lut: &[u32; 1024], t: v128, scale: v128) {
  let idx = lut_indices_fast1024(t, scale);
  let p0 = lut[(u32x4_extract_lane::<0>(idx) as usize) & 1023];
  let p1 = lut[(u32x4_extract_lane::<1>(idx) as usize) & 1023];
  let p2 = lut[(u32x4_extract_lane::<2>(idx) as usize) & 1023];
  let p3 = lut[(u32x4_extract_lane::<3>(idx) as usize) & 1023];
  blend4_over_k255_words(dpx, p0, p1, p2, p3);
}

#[inline(always)]
fn lut_blend_over_general(dpx: &mut [u32], lut: &[u32], idx: v128) {
  let p0 = lut.get(u32x4_extract_lane::<0>(idx) as usize).copied().unwrap_or(0);
  let p1 = lut.get(u32x4_extract_lane::<1>(idx) as usize).copied().unwrap_or(0);
  let p2 = lut.get(u32x4_extract_lane::<2>(idx) as usize).copied().unwrap_or(0);
  let p3 = lut.get(u32x4_extract_lane::<3>(idx) as usize).copied().unwrap_or(0);
  blend4_over_k255_words(dpx, p0, p1, p2, p3);
}

#[inline(always)]
fn lut_blend_over_fast1024(dpx: &mut [u32], lut: &[u32; 1024], t: v128, valid: v128, scale: v128) {
  if u32x4_all_true(valid) {
    lut_blend_over_finite1024(dpx, lut, t, scale);
  } else {
    lut_blend_over_general(dpx, lut, lut_indices(t, valid, scale));
  }
}

/// Splits a 4-pixel-aligned linear gradient span `[0..n)` into `(pre_end, post_start, pre_c, post_c)`
/// where `pre_end` and `post_start` are multiples of 4 and `[0..pre_end)` / `[post_start..n)` are
/// IEEE-754 verified clamped to `pre_c` / `post_c`.
#[inline]
fn linear_clamped_splits_aligned4(n: usize, lut: &[u32; 1024], row_base: f32, dt: f32, x_start: f32) -> Option<(usize, usize, u32, u32)> {
  if n < 16 || n > (1 << 22) || !row_base.is_finite() || !dt.is_finite() || dt == 0.0 || !x_start.is_finite() {
    return None;
  }
  let t0 = row_base + x_start * dt;
  let t1 = row_base + (x_start + ((n - 1) as i32) as f32) * dt;
  if !t0.is_finite() || !t1.is_finite() {
    return None;
  }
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
  // Round inward to multiples of 4 so the remaining middle span stays 4-aligned
  // and strictly inside the verified clamped bounds.
  pre_end &= !3;
  post_start = ((post_start + 3) & !3).min(n);
  if post_start < pre_end {
    post_start = pre_end;
  }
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

#[inline]
fn over_uniform_premult_wasm(dst: &mut [u32], color: u32) {
  if color == 0 {
    return;
  }
  let sa = color >> 24;
  if sa == 255 {
    fill_u32_fast_wasm(dst, color);
    return;
  }
  fill_span_uniform_wasm(dst, sa, color & 0xff, (color >> 8) & 0xff, (color >> 16) & 0xff);
}

/// 4-lane (2× unrolled to 8px/iter) linear gradient LUT fill:
/// `t = row_base + X·dt` at absolute device column `X = x_start + lane`.
pub(super) fn linear_lut_fill_wasm(mut out: &mut [u32], lut: &[u32], row_base: f32, dt: f32, mut x_start: f32, scale: f32) {
  let t0v = f32x4_splat(row_base);
  let dtv = f32x4_splat(dt);
  let four = f32x4_splat(4.0);
  let eight = f32x4_splat(8.0);
  let inf = f32x4_splat(f32::INFINITY);
  let scalev = f32x4_splat(scale);

  if let (Ok(lut1024), true) = (<&[u32; 1024]>::try_from(lut), scale == 1023.0) {
    if let Some((pre_end, post_start, pre_c, post_c)) = linear_clamped_splits_aligned4(out.len(), lut1024, row_base, dt, x_start) {
      let (pre, rest) = out.split_at_mut(pre_end);
      let (mid, post) = rest.split_at_mut(post_start - pre_end);
      if !pre.is_empty() {
        fill_u32_fast_wasm(pre, pre_c);
      }
      if !post.is_empty() {
        fill_u32_fast_wasm(post, post_c);
      }
      if mid.is_empty() {
        return;
      }
      out = mid;
      x_start += pre_end as f32;
    }
    let all_finite = !out.is_empty()
      && (row_base + x_start * dt).is_finite()
      && (row_base + (x_start + (out.len() - 1) as f32) * dt).is_finite();
    if all_finite {
      let mut kf0 = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
      let mut kf1 = f32x4_add(kf0, four);
      let mut iter = out.chunks_exact_mut(8);
      for chunk in &mut iter {
        let t0 = f32x4_add(t0v, f32x4_mul(kf0, dtv));
        let t1 = f32x4_add(t0v, f32x4_mul(kf1, dtv));
        let (c0, c1) = chunk.split_at_mut(4);
        lut_store_finite1024(c0, lut1024, t0, scalev);
        lut_store_finite1024(c1, lut1024, t1, scalev);
        kf0 = f32x4_add(kf0, eight);
        kf1 = f32x4_add(kf1, eight);
      }
      for chunk in iter.into_remainder().chunks_exact_mut(4) {
        let t = f32x4_add(t0v, f32x4_mul(kf0, dtv));
        lut_store_finite1024(chunk, lut1024, t, scalev);
        kf0 = f32x4_add(kf0, four);
      }
      return;
    }
    let mut kf0 = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
    for chunk in out.chunks_exact_mut(4) {
      let t = f32x4_add(t0v, f32x4_mul(kf0, dtv));
      let finite = f32x4_lt(f32x4_abs(t), inf);
      lut_store_fast1024(chunk, lut1024, t, finite, scalev);
      kf0 = f32x4_add(kf0, four);
    }
    return;
  }

  let mut kf = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
  for chunk in out.chunks_exact_mut(4) {
    let t = f32x4_add(t0v, f32x4_mul(kf, dtv));
    let finite = f32x4_lt(f32x4_abs(t), inf);
    lut_store_general(chunk, lut, lut_indices(t, finite, scalev));
    kf = f32x4_add(kf, four);
  }
}

pub(super) fn linear_lut_over_wasm(mut dst: &mut [u32], lut: &[u32], row_base: f32, dt: f32, mut x_start: f32, scale: f32) {
  let t0v = f32x4_splat(row_base);
  let dtv = f32x4_splat(dt);
  let four = f32x4_splat(4.0);
  let eight = f32x4_splat(8.0);
  let inf = f32x4_splat(f32::INFINITY);
  let scalev = f32x4_splat(scale);

  if let (Ok(lut1024), true) = (<&[u32; 1024]>::try_from(lut), scale == 1023.0) {
    if let Some((pre_end, post_start, pre_c, post_c)) = linear_clamped_splits_aligned4(dst.len(), lut1024, row_base, dt, x_start) {
      let (pre, rest) = dst.split_at_mut(pre_end);
      let (mid, post) = rest.split_at_mut(post_start - pre_end);
      if !pre.is_empty() {
        over_uniform_premult_wasm(pre, pre_c);
      }
      if !post.is_empty() {
        over_uniform_premult_wasm(post, post_c);
      }
      if mid.is_empty() {
        return;
      }
      dst = mid;
      x_start += pre_end as f32;
    }
    let all_finite = !dst.is_empty()
      && (row_base + x_start * dt).is_finite()
      && (row_base + (x_start + (dst.len() - 1) as f32) * dt).is_finite();
    if all_finite {
      let mut kf0 = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
      let mut kf1 = f32x4_add(kf0, four);
      let mut iter = dst.chunks_exact_mut(8);
      for chunk in &mut iter {
        let t0 = f32x4_add(t0v, f32x4_mul(kf0, dtv));
        let t1 = f32x4_add(t0v, f32x4_mul(kf1, dtv));
        let (c0, c1) = chunk.split_at_mut(4);
        lut_blend_over_finite1024(c0, lut1024, t0, scalev);
        lut_blend_over_finite1024(c1, lut1024, t1, scalev);
        kf0 = f32x4_add(kf0, eight);
        kf1 = f32x4_add(kf1, eight);
      }
      for chunk in iter.into_remainder().chunks_exact_mut(4) {
        let t = f32x4_add(t0v, f32x4_mul(kf0, dtv));
        lut_blend_over_finite1024(chunk, lut1024, t, scalev);
        kf0 = f32x4_add(kf0, four);
      }
      return;
    }
    let mut kf0 = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
    for chunk in dst.chunks_exact_mut(4) {
      let t = f32x4_add(t0v, f32x4_mul(kf0, dtv));
      let finite = f32x4_lt(f32x4_abs(t), inf);
      lut_blend_over_fast1024(chunk, lut1024, t, finite, scalev);
      kf0 = f32x4_add(kf0, four);
    }
    return;
  }

  let mut kf = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
  for chunk in dst.chunks_exact_mut(4) {
    let t = f32x4_add(t0v, f32x4_mul(kf, dtv));
    let finite = f32x4_lt(f32x4_abs(t), inf);
    lut_blend_over_general(chunk, lut, lut_indices(t, finite, scalev));
    kf = f32x4_add(kf, four);
  }
}

/// 4-lane (2× unrolled to 8px/iter to hide `f32x4_sqrt` latency) radial
/// gradient LUT fill; mul + add (NOT fma) mirrors scalar `ddx*ddx + ddy*ddy`.
#[allow(clippy::too_many_arguments)]
pub(super) fn radial_lut_fill_wasm(out: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32, scale: f32) {
  let dav = f32x4_splat(da);
  let dbv = f32x4_splat(db);
  let ddx0v = f32x4_splat(dd0x);
  let ddy0v = f32x4_splat(dd0y);
  let inv_rv = f32x4_splat(inv_r);
  let four = f32x4_splat(4.0);
  let eight = f32x4_splat(8.0);
  let inf = f32x4_splat(f32::INFINITY);
  let scalev = f32x4_splat(scale);

  if let (Ok(lut1024), true) = (<&[u32; 1024]>::try_from(lut), scale == 1023.0) {
    let x_end = x_start + (out.len().saturating_sub(1)) as f32;
    let max_ddx = (dd0x + x_start * da).abs().max((dd0x + x_end * da).abs());
    let max_ddy = (dd0y + x_start * db).abs().max((dd0y + x_end * db).abs());
    let all_finite = !out.is_empty() && max_ddx < 1e18 && max_ddy < 1e18 && inv_r.is_finite() && ((max_ddx * max_ddx + max_ddy * max_ddy).sqrt() * inv_r).is_finite();
    if all_finite {
      let mut kf0 = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
      let mut kf1 = f32x4_add(kf0, four);
      let mut iter = out.chunks_exact_mut(8);
      for chunk in &mut iter {
        let ddx0 = f32x4_add(ddx0v, f32x4_mul(kf0, dav));
        let ddy0 = f32x4_add(ddy0v, f32x4_mul(kf0, dbv));
        let ddx1 = f32x4_add(ddx0v, f32x4_mul(kf1, dav));
        let ddy1 = f32x4_add(ddy0v, f32x4_mul(kf1, dbv));
        let gg0 = f32x4_add(f32x4_mul(ddx0, ddx0), f32x4_mul(ddy0, ddy0));
        let gg1 = f32x4_add(f32x4_mul(ddx1, ddx1), f32x4_mul(ddy1, ddy1));
        let t0 = f32x4_mul(f32x4_sqrt(gg0), inv_rv);
        let t1 = f32x4_mul(f32x4_sqrt(gg1), inv_rv);
        let (c0, c1) = chunk.split_at_mut(4);
        lut_store_finite1024(c0, lut1024, t0, scalev);
        lut_store_finite1024(c1, lut1024, t1, scalev);
        kf0 = f32x4_add(kf0, eight);
        kf1 = f32x4_add(kf1, eight);
      }
      for chunk in iter.into_remainder().chunks_exact_mut(4) {
        let ddx = f32x4_add(ddx0v, f32x4_mul(kf0, dav));
        let ddy = f32x4_add(ddy0v, f32x4_mul(kf0, dbv));
        let gg = f32x4_add(f32x4_mul(ddx, ddx), f32x4_mul(ddy, ddy));
        let t = f32x4_mul(f32x4_sqrt(gg), inv_rv);
        lut_store_finite1024(chunk, lut1024, t, scalev);
        kf0 = f32x4_add(kf0, four);
      }
      return;
    }
    let mut kf0 = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
    for chunk in out.chunks_exact_mut(4) {
      let ddx = f32x4_add(ddx0v, f32x4_mul(kf0, dav));
      let ddy = f32x4_add(ddy0v, f32x4_mul(kf0, dbv));
      let gg = f32x4_add(f32x4_mul(ddx, ddx), f32x4_mul(ddy, ddy));
      let t = f32x4_mul(f32x4_sqrt(gg), inv_rv);
      let finite = f32x4_lt(f32x4_abs(t), inf);
      lut_store_fast1024(chunk, lut1024, t, finite, scalev);
      kf0 = f32x4_add(kf0, four);
    }
    return;
  }

  let mut kf = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
  for chunk in out.chunks_exact_mut(4) {
    let ddx = f32x4_add(ddx0v, f32x4_mul(kf, dav));
    let ddy = f32x4_add(ddy0v, f32x4_mul(kf, dbv));
    let gg = f32x4_add(f32x4_mul(ddx, ddx), f32x4_mul(ddy, ddy));
    let t = f32x4_mul(f32x4_sqrt(gg), inv_rv);
    let finite = f32x4_lt(f32x4_abs(t), inf);
    lut_store_general(chunk, lut, lut_indices(t, finite, scalev));
    kf = f32x4_add(kf, four);
  }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn radial_lut_over_wasm(dst: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32, scale: f32) {
  let dav = f32x4_splat(da);
  let dbv = f32x4_splat(db);
  let ddx0v = f32x4_splat(dd0x);
  let ddy0v = f32x4_splat(dd0y);
  let inv_rv = f32x4_splat(inv_r);
  let four = f32x4_splat(4.0);
  let eight = f32x4_splat(8.0);
  let inf = f32x4_splat(f32::INFINITY);
  let scalev = f32x4_splat(scale);

  if let (Ok(lut1024), true) = (<&[u32; 1024]>::try_from(lut), scale == 1023.0) {
    let x_end = x_start + (dst.len().saturating_sub(1)) as f32;
    let max_ddx = (dd0x + x_start * da).abs().max((dd0x + x_end * da).abs());
    let max_ddy = (dd0y + x_start * db).abs().max((dd0y + x_end * db).abs());
    let all_finite = !dst.is_empty() && max_ddx < 1e18 && max_ddy < 1e18 && inv_r.is_finite() && ((max_ddx * max_ddx + max_ddy * max_ddy).sqrt() * inv_r).is_finite();
    if all_finite {
      let mut kf0 = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
      let mut kf1 = f32x4_add(kf0, four);
      let mut iter = dst.chunks_exact_mut(8);
      for chunk in &mut iter {
        let ddx0 = f32x4_add(ddx0v, f32x4_mul(kf0, dav));
        let ddy0 = f32x4_add(ddy0v, f32x4_mul(kf0, dbv));
        let ddx1 = f32x4_add(ddx0v, f32x4_mul(kf1, dav));
        let ddy1 = f32x4_add(ddy0v, f32x4_mul(kf1, dbv));
        let gg0 = f32x4_add(f32x4_mul(ddx0, ddx0), f32x4_mul(ddy0, ddy0));
        let gg1 = f32x4_add(f32x4_mul(ddx1, ddx1), f32x4_mul(ddy1, ddy1));
        let t0 = f32x4_mul(f32x4_sqrt(gg0), inv_rv);
        let t1 = f32x4_mul(f32x4_sqrt(gg1), inv_rv);
        let (c0, c1) = chunk.split_at_mut(4);
        lut_blend_over_finite1024(c0, lut1024, t0, scalev);
        lut_blend_over_finite1024(c1, lut1024, t1, scalev);
        kf0 = f32x4_add(kf0, eight);
        kf1 = f32x4_add(kf1, eight);
      }
      for chunk in iter.into_remainder().chunks_exact_mut(4) {
        let ddx = f32x4_add(ddx0v, f32x4_mul(kf0, dav));
        let ddy = f32x4_add(ddy0v, f32x4_mul(kf0, dbv));
        let gg = f32x4_add(f32x4_mul(ddx, ddx), f32x4_mul(ddy, ddy));
        let t = f32x4_mul(f32x4_sqrt(gg), inv_rv);
        lut_blend_over_finite1024(chunk, lut1024, t, scalev);
        kf0 = f32x4_add(kf0, four);
      }
      return;
    }
    let mut kf0 = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
    for chunk in dst.chunks_exact_mut(4) {
      let ddx = f32x4_add(ddx0v, f32x4_mul(kf0, dav));
      let ddy = f32x4_add(ddy0v, f32x4_mul(kf0, dbv));
      let gg = f32x4_add(f32x4_mul(ddx, ddx), f32x4_mul(ddy, ddy));
      let t = f32x4_mul(f32x4_sqrt(gg), inv_rv);
      let finite = f32x4_lt(f32x4_abs(t), inf);
      lut_blend_over_fast1024(chunk, lut1024, t, finite, scalev);
      kf0 = f32x4_add(kf0, four);
    }
    return;
  }

  let mut kf = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
  for chunk in dst.chunks_exact_mut(4) {
    let ddx = f32x4_add(ddx0v, f32x4_mul(kf, dav));
    let ddy = f32x4_add(ddy0v, f32x4_mul(kf, dbv));
    let gg = f32x4_add(f32x4_mul(ddx, ddx), f32x4_mul(ddy, ddy));
    let t = f32x4_mul(f32x4_sqrt(gg), inv_rv);
    let finite = f32x4_lt(f32x4_abs(t), inf);
    lut_blend_over_general(chunk, lut, lut_indices(t, finite, scalev));
    kf = f32x4_add(kf, four);
  }
}

/// 4-lane (2× unrolled to 8px/iter) focal (highlight) radial LUT fill; keeps
/// the scalar absolute-X Horner rounding protocol so SIMD tails match bit-exact.
#[allow(clippy::too_many_arguments)]
pub(super) fn focal_lut_fill_wasm(out: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32, scale: f32) {
  let (b0, db, d0, d1, d2) = super::focal_row_coefficients(g0x, g0y, sa, sb, dx, dy, a);
  let (b0v, dbv) = (f32x4_splat(b0), f32x4_splat(db));
  let (d0v, d1v, d2v) = (f32x4_splat(d0), f32x4_splat(d1), f32x4_splat(d2));
  let inv2av = f32x4_splat(inv2a);
  let rv = f32x4_splat(r);
  let four = f32x4_splat(4.0);
  let eight = f32x4_splat(8.0);
  let zero = f32x4_splat(0.0);
  let inf = f32x4_splat(f32::INFINITY);
  let scalev = f32x4_splat(scale);

  if let (Ok(lut1024), true) = (<&[u32; 1024]>::try_from(lut), scale == 1023.0) {
    let mut kf0 = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
    let mut kf1 = f32x4_add(kf0, four);
    let mut iter = out.chunks_exact_mut(8);
    for chunk in &mut iter {
      let b0_ = f32x4_add(b0v, f32x4_mul(kf0, dbv));
      let b1_ = f32x4_add(b0v, f32x4_mul(kf1, dbv));
      let det0 = f32x4_add(d0v, f32x4_mul(kf0, f32x4_add(d1v, f32x4_mul(kf0, d2v))));
      let det1 = f32x4_add(d0v, f32x4_mul(kf1, f32x4_add(d1v, f32x4_mul(kf1, d2v))));
      let sq0 = f32x4_sqrt(det0);
      let sq1 = f32x4_sqrt(det1);
      let nb0 = f32x4_neg(b0_);
      let nb1 = f32x4_neg(b1_);
      let root0 = f32x4_max(f32x4_mul(f32x4_sub(nb0, sq0), inv2av), f32x4_mul(f32x4_add(nb0, sq0), inv2av));
      let root1 = f32x4_max(f32x4_mul(f32x4_sub(nb1, sq1), inv2av), f32x4_mul(f32x4_add(nb1, sq1), inv2av));
      let v0 = v128_and(v128_and(f32x4_ge(det0, zero), f32x4_ge(f32x4_mul(rv, root0), zero)), f32x4_lt(f32x4_abs(root0), inf));
      let v1 = v128_and(v128_and(f32x4_ge(det1, zero), f32x4_ge(f32x4_mul(rv, root1), zero)), f32x4_lt(f32x4_abs(root1), inf));
      let (c0, c1) = chunk.split_at_mut(4);
      lut_store_fast1024(c0, lut1024, root0, v0, scalev);
      lut_store_fast1024(c1, lut1024, root1, v1, scalev);
      kf0 = f32x4_add(kf0, eight);
      kf1 = f32x4_add(kf1, eight);
    }
    for chunk in iter.into_remainder().chunks_exact_mut(4) {
      let b = f32x4_add(b0v, f32x4_mul(kf0, dbv));
      let det = f32x4_add(d0v, f32x4_mul(kf0, f32x4_add(d1v, f32x4_mul(kf0, d2v))));
      let sq = f32x4_sqrt(det);
      let nb = f32x4_neg(b);
      let root = f32x4_max(f32x4_mul(f32x4_sub(nb, sq), inv2av), f32x4_mul(f32x4_add(nb, sq), inv2av));
      let valid = v128_and(v128_and(f32x4_ge(det, zero), f32x4_ge(f32x4_mul(rv, root), zero)), f32x4_lt(f32x4_abs(root), inf));
      lut_store_fast1024(chunk, lut1024, root, valid, scalev);
      kf0 = f32x4_add(kf0, four);
    }
    return;
  }

  let mut kf = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
  for chunk in out.chunks_exact_mut(4) {
    let b = f32x4_add(b0v, f32x4_mul(kf, dbv));
    let det = f32x4_add(d0v, f32x4_mul(kf, f32x4_add(d1v, f32x4_mul(kf, d2v))));
    let sq = f32x4_sqrt(det);
    let nb = f32x4_neg(b);
    let root = f32x4_max(f32x4_mul(f32x4_sub(nb, sq), inv2av), f32x4_mul(f32x4_add(nb, sq), inv2av));
    let valid = v128_and(v128_and(f32x4_ge(det, zero), f32x4_ge(f32x4_mul(rv, root), zero)), f32x4_lt(f32x4_abs(root), inf));
    lut_store_general(chunk, lut, lut_indices(root, valid, scalev));
    kf = f32x4_add(kf, four);
  }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn focal_lut_over_wasm(dst: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32, scale: f32) {
  let (b0, db, d0, d1, d2) = super::focal_row_coefficients(g0x, g0y, sa, sb, dx, dy, a);
  let (b0v, dbv) = (f32x4_splat(b0), f32x4_splat(db));
  let (d0v, d1v, d2v) = (f32x4_splat(d0), f32x4_splat(d1), f32x4_splat(d2));
  let inv2av = f32x4_splat(inv2a);
  let rv = f32x4_splat(r);
  let four = f32x4_splat(4.0);
  let eight = f32x4_splat(8.0);
  let zero = f32x4_splat(0.0);
  let inf = f32x4_splat(f32::INFINITY);
  let scalev = f32x4_splat(scale);

  if let (Ok(lut1024), true) = (<&[u32; 1024]>::try_from(lut), scale == 1023.0) {
    let mut kf0 = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
    let mut kf1 = f32x4_add(kf0, four);
    let mut iter = dst.chunks_exact_mut(8);
    for chunk in &mut iter {
      let b0_ = f32x4_add(b0v, f32x4_mul(kf0, dbv));
      let b1_ = f32x4_add(b0v, f32x4_mul(kf1, dbv));
      let det0 = f32x4_add(d0v, f32x4_mul(kf0, f32x4_add(d1v, f32x4_mul(kf0, d2v))));
      let det1 = f32x4_add(d0v, f32x4_mul(kf1, f32x4_add(d1v, f32x4_mul(kf1, d2v))));
      let sq0 = f32x4_sqrt(det0);
      let sq1 = f32x4_sqrt(det1);
      let nb0 = f32x4_neg(b0_);
      let nb1 = f32x4_neg(b1_);
      let root0 = f32x4_max(f32x4_mul(f32x4_sub(nb0, sq0), inv2av), f32x4_mul(f32x4_add(nb0, sq0), inv2av));
      let root1 = f32x4_max(f32x4_mul(f32x4_sub(nb1, sq1), inv2av), f32x4_mul(f32x4_add(nb1, sq1), inv2av));
      let v0 = v128_and(v128_and(f32x4_ge(det0, zero), f32x4_ge(f32x4_mul(rv, root0), zero)), f32x4_lt(f32x4_abs(root0), inf));
      let v1 = v128_and(v128_and(f32x4_ge(det1, zero), f32x4_ge(f32x4_mul(rv, root1), zero)), f32x4_lt(f32x4_abs(root1), inf));
      let (c0, c1) = chunk.split_at_mut(4);
      lut_blend_over_fast1024(c0, lut1024, root0, v0, scalev);
      lut_blend_over_fast1024(c1, lut1024, root1, v1, scalev);
      kf0 = f32x4_add(kf0, eight);
      kf1 = f32x4_add(kf1, eight);
    }
    for chunk in iter.into_remainder().chunks_exact_mut(4) {
      let b = f32x4_add(b0v, f32x4_mul(kf0, dbv));
      let det = f32x4_add(d0v, f32x4_mul(kf0, f32x4_add(d1v, f32x4_mul(kf0, d2v))));
      let sq = f32x4_sqrt(det);
      let nb = f32x4_neg(b);
      let root = f32x4_max(f32x4_mul(f32x4_sub(nb, sq), inv2av), f32x4_mul(f32x4_add(nb, sq), inv2av));
      let valid = v128_and(v128_and(f32x4_ge(det, zero), f32x4_ge(f32x4_mul(rv, root), zero)), f32x4_lt(f32x4_abs(root), inf));
      lut_blend_over_fast1024(chunk, lut1024, root, valid, scalev);
      kf0 = f32x4_add(kf0, four);
    }
    return;
  }

  let mut kf = f32x4_add(f32x4_splat(x_start), f32x4(0.0, 1.0, 2.0, 3.0));
  for chunk in dst.chunks_exact_mut(4) {
    let b = f32x4_add(b0v, f32x4_mul(kf, dbv));
    let det = f32x4_add(d0v, f32x4_mul(kf, f32x4_add(d1v, f32x4_mul(kf, d2v))));
    let sq = f32x4_sqrt(det);
    let nb = f32x4_neg(b);
    let root = f32x4_max(f32x4_mul(f32x4_sub(nb, sq), inv2av), f32x4_mul(f32x4_add(nb, sq), inv2av));
    let valid = v128_and(v128_and(f32x4_ge(det, zero), f32x4_ge(f32x4_mul(rv, root), zero)), f32x4_lt(f32x4_abs(root), inf));
    lut_blend_over_general(chunk, lut, lut_indices(root, valid, scalev));
    kf = f32x4_add(kf, four);
  }
}

/// Ready-to-wire Phase-2 hoisted solid coverage-row replay (`PlaneData::Cov`)
/// for `simd::fill_cov_rows_solid`. Hoists all color setup once per shape and
/// skips/stores 16px interiors with SIMD128.
#[allow(dead_code, clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_cov_rows_solid_wasm<const OPAQUE: bool>(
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
  let color = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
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
    let lo = y * w + x0;
    let hi = lo + len;
    let (Some(dst_row), Some(cov_row)) = (pixels.get_mut(lo..hi), data.get(off..off + len)) else {
      break;
    };
    if len > 0 {
      min_x = min_x.min(x0);
      max_x = max_x.max(x0 + len);
      min_y = min_y.min(y);
      max_y = max_y.max(y);
      if track_rows {
        on_row(y, x0, x0 + len);
      }
      let full4 = len & !3;
      if full4 >= 4 {
        let (dv, dt) = dst_row.split_at_mut(full4);
        let (cv, ct) = cov_row.split_at(full4);
        if OPAQUE {
          fill_span_opaque_wasm(dv, cv, color, sr, sg, sb);
        } else {
          fill_span_solid_wasm(dv, cv, sr, sg, sb, sa);
        }
        for (d, &c) in dt.iter_mut().zip(ct.iter()) {
          if c == 0 {
            continue;
          }
          if OPAQUE && c == 255 {
            *d = color;
            continue;
          }
          let ca = if OPAQUE { u32::from(c) } else { super::div255_round_u8(u32::from(c), sa) };
          if ca == 0 {
            continue;
          }
          let s_rb = super::div255_round_pair(rb_src, ca);
          let s_ga_hi = super::div255_round_pair_hi(ga_src, ca);
          *d = super::blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - ca);
        }
      } else {
        for (d, &c) in dst_row.iter_mut().zip(cov_row.iter()) {
          if c == 0 {
            continue;
          }
          if OPAQUE && c == 255 {
            *d = color;
            continue;
          }
          let ca = if OPAQUE { u32::from(c) } else { super::div255_round_u8(u32::from(c), sa) };
          if ca == 0 {
            continue;
          }
          let s_rb = super::div255_round_pair(rb_src, ca);
          let s_ga_hi = super::div255_round_pair_hi(ga_src, ca);
          *d = super::blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - ca);
        }
      }
    }
    off += len;
  }
  (min_x, max_x, min_y, max_y)
}

/// Ready-to-wire Phase-2 hoisted solid uniform-span replay (`PlaneData::Spans`)
/// for `simd::fill_spans_solid`.
#[allow(dead_code, clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_spans_solid_wasm<const OPAQUE: bool>(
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
  let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let mut cur_y = usize::MAX;
  let mut cur_x0 = usize::MAX;
  let mut cur_x1 = 0usize;
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;

  for &s in spans {
    let (y, x0, len, cov) = super::super::executor::unpack_span(s);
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
    let lo = y * w + x0;
    let Some(dst_row) = pixels.get_mut(lo..lo + len) else {
      break;
    };
    if OPAQUE && cov == 255 {
      fill_u32_fast_wasm(dst_row, solid);
      continue;
    }
    let ca = if OPAQUE { u32::from(cov) } else { super::div255_round_u8(u32::from(cov), sa) };
    if ca == 0 {
      continue;
    }
    if ca == 255 {
      fill_u32_fast_wasm(dst_row, solid);
      continue;
    }
    let s_rb = super::div255_round_pair(rb_src, ca);
    let s_ga_hi = super::div255_round_pair_hi(ga_src, ca);
    let full4 = len & !3;
    if full4 >= 4 {
      let (dv, dt) = dst_row.split_at_mut(full4);
      fill_span_uniform_wasm(dv, ca, s_rb & 0xff, (s_ga_hi >> 8) & 0xff, s_rb >> 16);
      let inv = 256 - ca;
      for d in dt {
        *d = super::blend_over_premult_swar(*d, s_rb, s_ga_hi, inv);
      }
    } else {
      let inv = 256 - ca;
      for d in dst_row {
        *d = super::blend_over_premult_swar(*d, s_rb, s_ga_hi, inv);
      }
    }
  }
  if track_rows && cur_y != usize::MAX {
    on_row(cur_y, cur_x0, cur_x1);
  }
  (min_x, max_x, min_y, max_y)
}
