//! Miri-only scalar models of the ARMv7 NEON instructions used by the
//! `target_arch = "arm"` inline-assembly kernels.
//!
//! Miri cannot execute `asm!`, so every arm32 asm block has a `#[cfg(miri)]`
//! twin built from these helpers. Each helper models exactly one instruction
//! (or one fixed instruction idiom) so that the twin performs the same memory
//! accesses (same addresses, same byte extents, same trip counts) and produces
//! bit-identical results.
#![allow(unsafe_code, dead_code)]

/// Records (once per site, on stderr) that the Miri model for arm32 asm site
/// `site` was executed, so test logs prove the models are exercised.
#[inline(never)]
pub(crate) fn hit(site: usize, name: &str) {
  use core::sync::atomic::{AtomicBool, Ordering};
  static SEEN: [AtomicBool; 32] = [const { AtomicBool::new(false) }; 32];
  if !SEEN[site].swap(true, Ordering::Relaxed) {
    #[cfg(any(test, feature = "std"))]
    std::eprintln!("[neon32-model] site {site:2} {name} exercised");
    #[cfg(not(any(test, feature = "std")))]
    let _ = name;
  }
}

/// `vld1.{8,16,32} {dN, dN+1}, [p]`: reads exactly the 16 bytes `p..p+16`
/// (no alignment requirement without an `:align` qualifier; Linux runs with
/// `SCTLR.A = 0`).
///
/// # Safety
/// `p..p+16` must be readable.
#[inline(always)]
pub(crate) unsafe fn vld1_q(p: *const u8) -> [u8; 16] {
  // SAFETY: caller guarantees 16 readable bytes at `p`.
  unsafe { p.cast::<[u8; 16]>().read_unaligned() }
}

/// `vst1.{8,16,32} {dN, dN+1}, [p]`: writes exactly the 16 bytes `p..p+16`.
///
/// # Safety
/// `p..p+16` must be writable.
#[inline(always)]
pub(crate) unsafe fn vst1_q(p: *mut u8, v: [u8; 16]) {
  // SAFETY: caller guarantees 16 writable bytes at `p`.
  unsafe { p.cast::<[u8; 16]>().write_unaligned(v) }
}

/// `vdup.32 qN, r`: the 16-byte register image (little-endian lanes).
#[inline(always)]
pub(crate) fn vdup32_q(x: u32) -> [u8; 16] {
  let b = x.to_le_bytes();
  let mut o = [0u8; 16];
  for k in 0..16 {
    o[k] = b[k & 3];
  }
  o
}

/// `vdup.8 qN/dN, r`: broadcasts the LOW byte of `r` (upper bits ignored).
#[inline(always)]
pub(crate) fn vdup8(x: u32) -> u8 {
  x as u8
}

/// `vorr d2, d0, d1` + `vmov t0, t1, d2` + `orrs t0, t0, t1` → `Z` flag clear.
#[inline(always)]
pub(crate) fn any_nonzero(v: &[u8]) -> bool {
  v.iter().fold(0u8, |a, &b| a | b) != 0
}

/// `vmull.u8 q, d, d'` lane: `u8 × u8 → u16` (exact, max 65025).
#[inline(always)]
pub(crate) fn vmull_u8(a: u8, b: u8) -> u16 {
  u16::from(a) * u16::from(b)
}

/// `vrsra.u16 q, q, #8` with `Vd == Vm`: `x + ((x + 128) >> 8)`, the rounding
/// shift evaluated in infinite precision and the accumulate wrapping mod 2^16.
#[inline(always)]
pub(crate) fn vrsra_self_u16_8(x: u16) -> u16 {
  x.wrapping_add(((u32::from(x) + 128) >> 8) as u16)
}

/// `vrshrn.i16 d, q, #8` lane: `(x + 128) >> 8` in infinite precision, then
/// truncated to 8 bits (non-saturating narrow).
#[inline(always)]
pub(crate) fn vrshrn_i16_8(x: u16) -> u8 {
  ((u32::from(x) + 128) >> 8) as u8
}

/// `vshrn.i16 d, q, #8` lane: truncating `x >> 8`.
#[inline(always)]
pub(crate) fn vshrn_i16_8(x: u16) -> u8 {
  (x >> 8) as u8
}

/// `vqadd.u8` lane.
#[inline(always)]
pub(crate) fn vqadd_u8(a: u8, b: u8) -> u8 {
  a.saturating_add(b)
}

/// The `vmull.u8` + `vrsra.u16 #8` + `vrshrn.i16 #8` idiom (rounded `a*b/255`).
#[inline(always)]
pub(crate) fn mul_rsra_rshrn(a: u8, b: u8) -> u8 {
  vrshrn_i16_8(vrsra_self_u16_8(vmull_u8(a, b)))
}

/// The `vmull.u8` + `vshrn.i16 #8` + `vqadd.u8` SrcOver idiom: `sat(s + (d*inv >> 8))`.
#[inline(always)]
pub(crate) fn srcover_lane(d: u8, inv: u8, s: u8) -> u8 {
  vqadd_u8(s, vshrn_i16_8(vmull_u8(d, inv)))
}

/// `vabs.s16` (wrapping: `|-32768| = -32768`) + `vqmovun.s16` lane.
#[inline(always)]
pub(crate) fn vabs_vqmovun_s16(x: i16) -> u8 {
  let a = x.wrapping_abs();
  if a < 0 {
    0
  } else if a > 255 {
    255
  } else {
    a as u8
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Differential self-check: the NEON-idiom models agree with the crate's
  /// scalar SWAR reference helpers on all inputs (exhaustive over `u8 × u8`).
  #[test]
  fn neon32_model_matches_scalar_reference() {
    for a in 0..=255u32 {
      for b in 0..=255u32 {
        // rounded a*b/255 (exact div255 rounding)
        let want = (a * b + 127) / 255;
        assert_eq!(u32::from(mul_rsra_rshrn(a as u8, b as u8)), want, "a={a} b={b}");
        assert_eq!(
          mul_rsra_rshrn(a as u8, b as u8) as u32,
          crate::simd::div255_round_pair(a, b) & 0xff,
          "div255_round_pair a={a} b={b}"
        );
      }
    }
    // vrshrn narrow truncates rather than saturates.
    assert_eq!(vrshrn_i16_8(0xffff), 0);
    assert_eq!(vrsra_self_u16_8(0xffff), 0xffffu16.wrapping_add(256));
    assert_eq!(vabs_vqmovun_s16(i16::MIN), 0);
    assert_eq!(vabs_vqmovun_s16(-300), 255);
    assert_eq!(vabs_vqmovun_s16(-7), 7);
    assert_eq!(vdup8(0x1ff), 0xff);
  }

  /// SrcOver lane model agrees with `blend_over_premult_swar` per channel.
  #[test]
  fn neon32_srcover_matches_swar() {
    for sa in [1u32, 2, 77, 128, 254, 255] {
      let inv = 256 - sa;
      for d in [0u32, 1, 0x80ff_7f01, 0xffff_ffff, 0x1234_5678] {
        // Valid premultiplied source (every channel <= alpha), so neither the
        // saturating NEON add nor the wrapping SWAR add can overflow.
        let s = sa << 24 | (sa.min(0x3c) << 8) | sa.min(0x20) | ((sa / 2) << 16);
        let s_rb = s & 0x00ff_00ff;
        let s_ga = s & 0xff00_ff00;
        let want = crate::simd::blend_over_premult_swar(d, s_rb, s_ga, inv);
        let db = d.to_le_bytes();
        let sb = s.to_le_bytes();
        let mut got = [0u8; 4];
        for k in 0..4 {
          got[k] = srcover_lane(db[k], inv as u8, sb[k]);
        }
        assert_eq!(u32::from_le_bytes(got), want, "sa={sa} d={d:#x}");
      }
    }
  }
}
