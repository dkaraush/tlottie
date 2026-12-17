//! Pixel-format helpers shared by renderers, browser output, and tools.

#![allow(unsafe_code)]

/// Fixed-point 16-bit reciprocal table `ceil((255 << 16) / a)` for `a in 1..=255`
/// (`UNPREMULT_RECIP[0] = 0`, `UNPREMULT_RECIP[255] = 65536`).
///
/// Exhaustively bit-exact across all `256 * 256` `(channel, alpha)` pairs:
/// `((c * UNPREMULT_RECIP[a] + 0x8000) >> 16).min(255)` equals
/// `if a == 0 { 0 } else if a == 255 { c } else { ((c * 255 + a / 2) / a).min(255) }`,
/// and `255 * UNPREMULT_RECIP[1] + 0x8000 = 4_261_511_168 < 2^32` (never overflows `u32`).
const UNPREMULT_RECIP: [u32; 256] = {
  let mut table = [0u32; 256];
  let mut a = 1usize;
  while a < 256 {
    table[a] = ((255u32 << 16) + (a as u32) - 1) / (a as u32);
    a += 1;
  }
  table
};

/// Packs premultiplied channels as `0xAABBGGRR`, which is RGBA byte order
/// in little-endian memory.
#[inline]
pub(crate) const fn pack_premultiplied_rgba(red: u32, green: u32, blue: u32, alpha: u32) -> u32 {
  (alpha << 24) | (blue << 16) | (green << 8) | red
}

/// Converts one premultiplied RGBA8 word to straight-alpha RGBA8.
#[inline]
#[allow(dead_code)]
pub(crate) fn premultiplied_rgba_to_straight(pixel: u32) -> [u8; 4] {
  let alpha = pixel >> 24;
  if alpha == 0 {
    return [0, 0, 0, 0];
  }
  if alpha == 255 {
    return [pixel as u8, (pixel >> 8) as u8, (pixel >> 16) as u8, 255];
  }
  let recip = UNPREMULT_RECIP[alpha as usize];
  let red = (((pixel & 0xff) * recip + 0x8000) >> 16).min(255) as u8;
  let green = ((((pixel >> 8) & 0xff) * recip + 0x8000) >> 16).min(255) as u8;
  let blue = ((((pixel >> 16) & 0xff) * recip + 0x8000) >> 16).min(255) as u8;
  [red, green, blue, alpha as u8]
}

/// Converts one premultiplied RGBA8 `0xAABBGGRR` word to straight-alpha `0xAABBGGRR`.
#[inline(always)]
fn premultiplied_rgba_to_straight_word(pixel: u32) -> u32 {
  let alpha = pixel >> 24;
  if alpha == 255 || pixel == 0 {
    return pixel;
  }
  if alpha == 0 {
    return 0;
  }
  let recip = UNPREMULT_RECIP[alpha as usize];
  let red = (((pixel & 0xff) * recip + 0x8000) >> 16).min(255);
  let green = ((((pixel >> 8) & 0xff) * recip + 0x8000) >> 16).min(255);
  let blue = ((((pixel >> 16) & 0xff) * recip + 0x8000) >> 16).min(255);
  (alpha << 24) | (blue << 16) | (green << 8) | red
}

/// Converts premultiplied RGBA8 `0xAABBGGRR` words to straight-alpha `0xAABBGGRR`
/// in place. All-zero and all-opaque spans are skipped without writing memory.
#[allow(dead_code)]
pub(crate) fn premultiplied_rgba_to_straight_in_place(pixels: &mut [u32]) {
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  premultiplied_rgba_to_straight_in_place_wasm(pixels);
  #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
  premultiplied_rgba_to_straight_in_place_scalar(pixels);
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[allow(dead_code)]
fn premultiplied_rgba_to_straight_in_place_scalar(pixels: &mut [u32]) {
  for pixel in pixels {
    let p = *pixel;
    if p != 0 && (p >> 24) != 255 {
      *pixel = premultiplied_rgba_to_straight_word(p);
    }
  }
}

/// Converts premultiplied RGBA8 pixels to straight-alpha RGBA8.
///
/// WebAssembly uses a SIMD128 path with 16-pixel all-zero/all-opaque fast
/// paths and branchless reciprocal-multiply un-premultiplication for partial
/// alpha, bit-exact with [`premultiplied_rgba_to_straight`].
#[allow(dead_code)]
pub(crate) fn premultiplied_rgba_to_straight_slice(src: &[u32], dst: &mut [u8]) {
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  premultiplied_rgba_to_straight_slice_wasm(src, dst);
  #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
  premultiplied_rgba_to_straight_slice_scalar(src, dst);
}

#[allow(dead_code)]
pub(crate) fn premultiplied_rgba_to_straight_slice_scalar(src: &[u32], dst: &mut [u8]) {
  for (&pixel, rgba) in src.iter().zip(dst.chunks_exact_mut(4)) {
    rgba.copy_from_slice(&premultiplied_rgba_to_straight(pixel));
  }
}

/// Expands Alpha8 pixels into straight-alpha RGBA8 using one constant RGB
/// color encoded as `0x00RRGGBB`.
pub(crate) fn alpha8_to_rgba_slice(src: &[u8], dst: &mut [u8], color: u32) {
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  alpha8_to_rgba_slice_wasm(src, dst, color);
  #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
  alpha8_to_rgba_slice_scalar(src, dst, color);
}

pub(crate) fn alpha8_to_rgba_slice_scalar(src: &[u8], dst: &mut [u8], color: u32) {
  let red = (color >> 16) as u8;
  let green = (color >> 8) as u8;
  let blue = color as u8;
  for (&alpha, rgba) in src.iter().zip(dst.chunks_exact_mut(4)) {
    rgba.copy_from_slice(&[red, green, blue, alpha]);
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn alpha8_to_rgba_slice_wasm(src: &[u8], dst: &mut [u8], color: u32) {
  use core::arch::wasm32::{u8x16, u8x16_swizzle, v128, v128_any_true, v128_load, v128_or, v128_store};

  let red = (color >> 16) as u8;
  let green = (color >> 8) as u8;
  let blue = color as u8;
  let rgb = u8x16(red, green, blue, 0, red, green, blue, 0, red, green, blue, 0, red, green, blue, 0);
  // WebAssembly swizzle indices outside 0..16 produce zero. Each mask
  // places four source alpha bytes into the A positions of four RGBA pixels.
  let alpha0 = u8x16(16, 16, 16, 0, 16, 16, 16, 1, 16, 16, 16, 2, 16, 16, 16, 3);
  let alpha1 = u8x16(16, 16, 16, 4, 16, 16, 16, 5, 16, 16, 16, 6, 16, 16, 16, 7);
  let alpha2 = u8x16(16, 16, 16, 8, 16, 16, 16, 9, 16, 16, 16, 10, 16, 16, 16, 11);
  let alpha3 = u8x16(16, 16, 16, 12, 16, 16, 16, 13, 16, 16, 16, 14, 16, 16, 16, 15);
  let pixels = src.len().min(dst.len() / 4);
  let full = pixels - pixels % 16;

  if let (Some(src16), Some(dst64)) = (src.get(..full), dst.get_mut(..full * 4)) {
    for (input, output) in src16.chunks_exact(16).zip(dst64.chunks_exact_mut(64)) {
      // SAFETY: the exact chunks provide 16 readable input bytes and four
      // disjoint 16-byte output ranges. wasm v128 permits unaligned access.
      let alpha = unsafe { v128_load(input.as_ptr().cast::<v128>()) };
      let out_ptr = output.as_mut_ptr();
      if !v128_any_true(alpha) {
        // SAFETY: `output` has 64 writable bytes across offsets 0, 16, 32, 48.
        unsafe {
          v128_store(out_ptr.cast::<v128>(), rgb);
          v128_store(out_ptr.add(16).cast::<v128>(), rgb);
          v128_store(out_ptr.add(32).cast::<v128>(), rgb);
          v128_store(out_ptr.add(48).cast::<v128>(), rgb);
        }
      } else {
        // SAFETY: `output` has 64 writable bytes across offsets 0, 16, 32, 48.
        unsafe {
          v128_store(out_ptr.cast::<v128>(), v128_or(rgb, u8x16_swizzle(alpha, alpha0)));
          v128_store(out_ptr.add(16).cast::<v128>(), v128_or(rgb, u8x16_swizzle(alpha, alpha1)));
          v128_store(out_ptr.add(32).cast::<v128>(), v128_or(rgb, u8x16_swizzle(alpha, alpha2)));
          v128_store(out_ptr.add(48).cast::<v128>(), v128_or(rgb, u8x16_swizzle(alpha, alpha3)));
        }
      }
    }
  }

  if let (Some(src_tail), Some(dst_tail)) = (src.get(full..pixels), dst.get_mut(full * 4..pixels * 4)) {
    alpha8_to_rgba_slice_scalar(src_tail, dst_tail, color);
  }
}

/// Branchless 4-pixel WASM SIMD128 un-premultiply using `UNPREMULT_RECIP`.
/// Handles transparent (`a == 0`, including non-zero RGB), opaque (`a == 255`),
/// and partial-alpha (`1..=254`) lanes bit-exactly with the scalar oracle.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn unpremult_v128_wasm(v: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
  use core::arch::wasm32::{u32x4, u32x4_add, u32x4_min, u32x4_mul, u32x4_shl, u32x4_shr, u32x4_splat, u8x16_extract_lane, v128_and, v128_or};

  let a0 = u8x16_extract_lane::<3>(v) as usize;
  let a1 = u8x16_extract_lane::<7>(v) as usize;
  let a2 = u8x16_extract_lane::<11>(v) as usize;
  let a3 = u8x16_extract_lane::<15>(v) as usize;
  let rec = u32x4(UNPREMULT_RECIP[a0], UNPREMULT_RECIP[a1], UNPREMULT_RECIP[a2], UNPREMULT_RECIP[a3]);
  let mask_ff = u32x4_splat(0xff);
  let half = u32x4_splat(0x8000);
  let r = v128_and(v, mask_ff);
  let g = v128_and(u32x4_shr(v, 8), mask_ff);
  let b = v128_and(u32x4_shr(v, 16), mask_ff);
  let a = v128_and(v, u32x4_splat(0xff00_0000));
  let r_out = u32x4_min(u32x4_shr(u32x4_add(u32x4_mul(r, rec), half), 16), mask_ff);
  let g_out = u32x4_min(u32x4_shr(u32x4_add(u32x4_mul(g, rec), half), 16), mask_ff);
  let b_out = u32x4_min(u32x4_shr(u32x4_add(u32x4_mul(b, rec), half), 16), mask_ff);
  v128_or(v128_or(r_out, u32x4_shl(g_out, 8)), v128_or(u32x4_shl(b_out, 16), a))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn all_opaque_rgba_wasm(v: core::arch::wasm32::v128, all_ff: core::arch::wasm32::v128) -> bool {
  use core::arch::wasm32::{u8x16_bitmask, u8x16_eq};
  (u8x16_bitmask(u8x16_eq(v, all_ff)) & 0x8888) == 0x8888
}

/// # Safety
/// `ptr` must be valid for writes of 4 `u32`s (16 bytes) and not aliased by a live
/// reference. `v` is passed by value, so nothing is read through `ptr`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn unpremult_chunk4_in_place_wasm(ptr: *mut u32, v: core::arch::wasm32::v128, zero: core::arch::wasm32::v128, all_ff: core::arch::wasm32::v128) {
  use core::arch::wasm32::{u32x4_eq, u8x16_bitmask, u8x16_eq, v128, v128_any_true, v128_or, v128_store};

  if !v128_any_true(v) {
    return;
  }
  // A pixel is unchanged in-place iff all 4 bytes are 0 (`u32 == 0`) OR its
  // alpha byte (bytes 3, 7, 11, 15 -> mask 0x8888) is 0xff.
  let unchanged = v128_or(u32x4_eq(v, zero), u8x16_eq(v, all_ff));
  if (u8x16_bitmask(unchanged) & 0x8888) == 0x8888 {
    return;
  }
  // SAFETY: caller guarantees `ptr` points to 4 writable `u32`s (16 bytes).
  unsafe {
    v128_store(ptr.cast::<v128>(), unpremult_v128_wasm(v));
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn premultiplied_rgba_to_straight_in_place_wasm(pixels: &mut [u32]) {
  use core::arch::wasm32::{u32x4_splat, u8x16_splat, v128, v128_and, v128_any_true, v128_load, v128_or};

  let zero = u32x4_splat(0);
  let all_ff = u8x16_splat(0xff);
  let len = pixels.len();
  let full16 = len & !15;

  if let Some(head16) = pixels.get_mut(..full16) {
    for chunk in head16.chunks_exact_mut(16) {
      let ptr = chunk.as_mut_ptr();
      // SAFETY: `chunks_exact_mut(16)` provides 16 readable/writable `u32`s (64 bytes).
      let (v0, v1, v2, v3) = unsafe {
        (
          v128_load(ptr.cast::<v128>()),
          v128_load(ptr.add(4).cast::<v128>()),
          v128_load(ptr.add(8).cast::<v128>()),
          v128_load(ptr.add(12).cast::<v128>()),
        )
      };
      // Fast-skip 64-byte all-zero cache lines with zero memory writes.
      if !v128_any_true(v128_or(v128_or(v0, v1), v128_or(v2, v3))) {
        continue;
      }
      // Fast-skip 64-byte all-opaque cache lines (`alpha == 0xff` in all 16 lanes).
      if all_opaque_rgba_wasm(v128_and(v128_and(v0, v1), v128_and(v2, v3)), all_ff) {
        continue;
      }
      // SAFETY: each 4-pixel sub-range lies within the 16-element `chunk`.
      unsafe {
        unpremult_chunk4_in_place_wasm(ptr, v0, zero, all_ff);
        unpremult_chunk4_in_place_wasm(ptr.add(4), v1, zero, all_ff);
        unpremult_chunk4_in_place_wasm(ptr.add(8), v2, zero, all_ff);
        unpremult_chunk4_in_place_wasm(ptr.add(12), v3, zero, all_ff);
      }
    }
  }

  let rem = len - full16;
  let full4 = full16 + (rem & !3);
  if let Some(mid4) = pixels.get_mut(full16..full4) {
    for chunk in mid4.chunks_exact_mut(4) {
      let ptr = chunk.as_mut_ptr();
      // SAFETY: `chunks_exact_mut(4)` provides 4 readable/writable `u32`s (16 bytes).
      unsafe {
        let v = v128_load(ptr.cast::<v128>());
        unpremult_chunk4_in_place_wasm(ptr, v, zero, all_ff);
      }
    }
  }

  if let Some(tail) = pixels.get_mut(full4..) {
    for pixel in tail {
      let p = *pixel;
      if p != 0 && (p >> 24) != 255 {
        *pixel = premultiplied_rgba_to_straight_word(p);
      }
    }
  }
}

/// # Safety
/// `out` must be valid for writes of 16 bytes and not aliased by a live reference.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(dead_code)]
#[inline(always)]
unsafe fn unpremult_chunk4_slice_wasm(out: *mut u8, v: core::arch::wasm32::v128, zero: core::arch::wasm32::v128, all_ff: core::arch::wasm32::v128) {
  use core::arch::wasm32::{u32x4_eq, u8x16_bitmask, u8x16_eq, v128, v128_or, v128_store};

  let unchanged = v128_or(u32x4_eq(v, zero), u8x16_eq(v, all_ff));
  let res = if (u8x16_bitmask(unchanged) & 0x8888) == 0x8888 { v } else { unpremult_v128_wasm(v) };
  // SAFETY: caller guarantees `out` points to 16 writable bytes.
  unsafe {
    v128_store(out.cast::<v128>(), res);
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(dead_code)]
fn premultiplied_rgba_to_straight_slice_wasm(src: &[u32], dst: &mut [u8]) {
  use core::arch::wasm32::{u32x4_splat, u8x16_splat, v128, v128_and, v128_any_true, v128_load, v128_or, v128_store};

  let zero = u32x4_splat(0);
  let all_ff = u8x16_splat(0xff);
  let pixels = src.len().min(dst.len() / 4);
  let full16 = pixels & !15;

  if let (Some(src16), Some(dst64)) = (src.get(..full16), dst.get_mut(..full16 * 4)) {
    for (input, output) in src16.chunks_exact(16).zip(dst64.chunks_exact_mut(64)) {
      let sp = input.as_ptr();
      let dp = output.as_mut_ptr();
      // SAFETY: exact chunks provide 64 readable source bytes and 64 writable destination bytes.
      let (v0, v1, v2, v3) = unsafe {
        (
          v128_load(sp.cast::<v128>()),
          v128_load(sp.add(4).cast::<v128>()),
          v128_load(sp.add(8).cast::<v128>()),
          v128_load(sp.add(12).cast::<v128>()),
        )
      };
      if !v128_any_true(v128_or(v128_or(v0, v1), v128_or(v2, v3))) {
        // SAFETY: `dp..dp+64` is writable.
        unsafe {
          v128_store(dp.cast::<v128>(), zero);
          v128_store(dp.add(16).cast::<v128>(), zero);
          v128_store(dp.add(32).cast::<v128>(), zero);
          v128_store(dp.add(48).cast::<v128>(), zero);
        }
        continue;
      }
      if all_opaque_rgba_wasm(v128_and(v128_and(v0, v1), v128_and(v2, v3)), all_ff) {
        // SAFETY: `dp..dp+64` is writable.
        unsafe {
          v128_store(dp.cast::<v128>(), v0);
          v128_store(dp.add(16).cast::<v128>(), v1);
          v128_store(dp.add(32).cast::<v128>(), v2);
          v128_store(dp.add(48).cast::<v128>(), v3);
        }
        continue;
      }
      // SAFETY: each 16-byte sub-range lies within `dp..dp+64`.
      unsafe {
        unpremult_chunk4_slice_wasm(dp, v0, zero, all_ff);
        unpremult_chunk4_slice_wasm(dp.add(16), v1, zero, all_ff);
        unpremult_chunk4_slice_wasm(dp.add(32), v2, zero, all_ff);
        unpremult_chunk4_slice_wasm(dp.add(48), v3, zero, all_ff);
      }
    }
  }

  let rem = pixels - full16;
  let full4 = full16 + (rem & !3);
  if let (Some(src4), Some(dst16)) = (src.get(full16..full4), dst.get_mut(full16 * 4..full4 * 4)) {
    for (input, output) in src4.chunks_exact(4).zip(dst16.chunks_exact_mut(16)) {
      // SAFETY: exact chunks provide 16 readable source bytes and 16 writable destination bytes.
      unsafe {
        let v = v128_load(input.as_ptr().cast::<v128>());
        unpremult_chunk4_slice_wasm(output.as_mut_ptr(), v, zero, all_ff);
      }
    }
  }

  if let (Some(src_tail), Some(dst_tail)) = (src.get(full4..pixels), dst.get_mut(full4 * 4..pixels * 4)) {
    premultiplied_rgba_to_straight_slice_scalar(src_tail, dst_tail);
  }
}

#[cfg(test)]
#[path = "tests/pixel.rs"]
mod tests;
