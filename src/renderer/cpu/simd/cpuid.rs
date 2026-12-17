//! Runtime x86 feature detection for builds without `std`.
//!
//! `is_x86_feature_detected!` lives in `std`, so a `no_std` build would
//! otherwise be stuck on the SSE2 kernels no matter what the CPU can do.
//! This reproduces the parts of it the vector kernels need, straight from
//! `CPUID` and `XGETBV`.
//!
//! Checking the CPUID feature bit alone is not enough: the wider register
//! files only exist if the OS has enabled saving them across context
//! switches, and using them when it has not is a fault, not slow code. So
//! every query below confirms `OSXSAVE` and the matching `XCR0` bits first.
//!
//! A `std` test asserts this agrees with `is_x86_feature_detected!` on
//! whatever machine runs the suite, which is what keeps the two paths from
//! drifting apart.

#![allow(unsafe_code)]
// Only the `no_std` dispatch calls into here, but the module stays compiled
// under `std` so the agreement test below can run against the very detector
// it has to match. Without that test the two paths could drift silently.
#![cfg_attr(feature = "std", allow(dead_code))]

use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};
use core::sync::atomic::{AtomicU8, Ordering};

const UNKNOWN: u8 = 0;
const ABSENT: u8 = 1;
const PRESENT: u8 = 2;

/// `XCR0` bits 1..=2: XMM and YMM state. Required for AVX and AVX2.
const XCR0_YMM: u64 = 0b0000_0110;
/// `XCR0` bits 1,2,5,6,7: the above plus opmask, ZMM_Hi256 and Hi16_ZMM.
const XCR0_ZMM: u64 = 0b1110_0110;

/// Reads `XCR0`.
///
/// # Safety
/// The CPU must report `XSAVE` (CPUID.1:ECX bit 26, required by the
/// `target_feature`) and the OS must have set `CR4.OSXSAVE` (CPUID.1:ECX
/// bit 27); `XGETBV` raises #UD otherwise.
#[inline]
#[target_feature(enable = "xsave")]
unsafe fn xcr0() -> u64 {
  // SAFETY: forwarded from this fn's contract (XSAVE + OSXSAVE); `ECX = 0` selects XCR0,
  // which every XSAVE-capable CPU implements.
  unsafe { _xgetbv(0) }
}

/// CPUID leaf 1 ECX bits for the features rustc implies from `avx2` /
/// `avx512f`: SSE3 (0), SSSE3 (9), FMA (12), SSE4.1 (19), SSE4.2 (20),
/// XSAVE (26), OSXSAVE (27), AVX (28), F16C (29).
const L1_SSE3: u32 = 1 << 0;
const L1_SSSE3: u32 = 1 << 9;
const L1_FMA: u32 = 1 << 12;
const L1_SSE41: u32 = 1 << 19;
const L1_SSE42: u32 = 1 << 20;
const L1_XSAVE: u32 = 1 << 26;
const L1_OSXSAVE: u32 = 1 << 27;
const L1_AVX: u32 = 1 << 28;
const L1_F16C: u32 = 1 << 29;
/// Everything `#[target_feature(enable = "avx2")]` implies besides `avx2`
/// itself (see `use_avx2` in the parent module).
const L1_AVX2_IMPLIED: u32 = L1_SSE3 | L1_SSSE3 | L1_SSE41 | L1_SSE42 | L1_AVX;
/// Extra features `avx512f` implies.
const L1_AVX512_IMPLIED: u32 = L1_FMA | L1_F16C;

/// CPUID leaf 1 ECX (leaf 1 exists on every x86_64 part).
fn leaf1_ecx() -> u32 {
  __cpuid(1).ecx
}

/// True when the CPU reports `XSAVE` + `OSXSAVE` and the OS preserves every
/// register bank in `mask`.
fn os_preserves(mask: u64) -> bool {
  let ecx = leaf1_ecx();
  if ecx & (L1_XSAVE | L1_OSXSAVE) != (L1_XSAVE | L1_OSXSAVE) {
    return false;
  }
  // SAFETY: `xcr0` is `#[target_feature(enable = "xsave")]` + `XGETBV`; the
  // CPU reports XSAVE (leaf 1 ECX bit 26, checked just above) and the OS has
  // set CR4.OSXSAVE (bit 27, checked just above), which is exactly XGETBV's
  // precondition and the `xsave` feature the function enables.
  let xcr0 = unsafe { xcr0() };
  xcr0 & mask == mask
}

/// Extended-feature flags, or `None` when the CPU predates CPUID leaf 7.
fn leaf7_ebx() -> Option<u32> {
  // Leaf 0 is always present and reports the highest valid leaf.
  let max_leaf = __cpuid(0).eax;
  if max_leaf < 7 {
    return None;
  }
  // Guarded by the max-leaf check above.
  Some(__cpuid_count(7, 0).ebx)
}

fn detect_avx2() -> bool {
  os_preserves(XCR0_YMM) && leaf1_ecx() & L1_AVX2_IMPLIED == L1_AVX2_IMPLIED && leaf7_ebx().is_some_and(|ebx| ebx & (1 << 5) != 0)
}

fn detect_avx512() -> bool {
  if !os_preserves(XCR0_ZMM) || !detect_avx2() || leaf1_ecx() & L1_AVX512_IMPLIED != L1_AVX512_IMPLIED {
    return false;
  }
  // Every feature the AVX-512 kernels name in their `target_feature` list:
  // avx2 (5), f (16), dq (17), bw (30), vl (31). Detecting a subset would let
  // a dispatched kernel execute an instruction the CPU does not implement.
  leaf7_ebx().is_some_and(|ebx| {
    let has = |bit: u32| ebx & (1 << bit) != 0;
    has(5) && has(16) && has(17) && has(30) && has(31)
  })
}

/// Caches one probe. A race just runs the probe twice and stores the same
/// answer, so `Relaxed` is enough — there is nothing to publish but the
/// verdict itself.
fn cached(cell: &AtomicU8, probe: fn() -> bool) -> bool {
  match cell.load(Ordering::Relaxed) {
    PRESENT => true,
    ABSENT => false,
    _ => {
      let found = probe();
      cell.store(if found { PRESENT } else { ABSENT }, Ordering::Relaxed);
      found
    }
  }
}

pub(super) fn avx2() -> bool {
  static CACHE: AtomicU8 = AtomicU8::new(UNKNOWN);
  cached(&CACHE, detect_avx2)
}

pub(super) fn avx512() -> bool {
  static CACHE: AtomicU8 = AtomicU8::new(UNKNOWN);
  cached(&CACHE, detect_avx512)
}

/// The `no_std` path must reach the same verdict as `std`'s detector; if it
/// ever says yes where `std` says no, the kernels fault.
#[cfg(all(test, feature = "std"))]
mod tests {
  #[test]
  fn matches_the_std_detector() {
    let avx2 = std::is_x86_feature_detected!("avx2")
      && std::is_x86_feature_detected!("avx")
      && std::is_x86_feature_detected!("sse4.2")
      && std::is_x86_feature_detected!("sse4.1")
      && std::is_x86_feature_detected!("ssse3")
      && std::is_x86_feature_detected!("sse3");
    assert_eq!(super::avx2(), avx2, "avx2");
    assert_eq!(super::avx2(), crate::simd::use_avx2(), "avx2 vs use_avx2");
    assert_eq!(super::avx512(), crate::simd::use_avx512(), "avx512 vs use_avx512");
    assert_eq!(
      super::avx512(),
      avx2
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c")
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("avx512vl"),
      "avx512"
    );
  }

  #[test]
  fn repeated_queries_are_stable() {
    let (a, b) = (super::avx2(), super::avx512());
    for _ in 0..8 {
      assert_eq!(super::avx2(), a);
      assert_eq!(super::avx512(), b);
    }
  }
}
