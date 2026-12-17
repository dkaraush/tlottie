//! ARMv7 NEON gradient span kernels (`target_arch = "arm"`), runtime-gated on
//! `HWCAP_NEON` (`raster::arm32_has_neon()`), written as inline asm because
//! `core::arch::arm` NEON intrinsics are unstable.
//!
//! Every asm block:
//! - uses only caller-saved NEON registers (`q0`–`q3`, `q8`–`q15`) and
//!   compiler-allocated core registers. Clobbers are declared as the aliased
//!   `d` registers (`d0`–`d7`, `d16`–`d31`): on this target (no compile-time
//!   `neon` feature) LLVM silently ignores `q`-register clobbers, so a `q0`
//!   clobber would NOT stop the compiler from keeping an `f32` live in `s0`–`s3`
//!   across the asm (observed in codegen); `d` clobbers are honored;
//! - is a do-while loop entered only after an explicit `count4 != 0` guard;
//! - has a `#[cfg(miri)]` Rust model performing the same memory accesses
//!   (same addresses, extents, trip counts) with the same arithmetic.
//!
//! Gather safety: LUT indices are clamped in the vector domain with
//! `vmin.u32 idx, idx, len - 1` (unsigned, so even a NaN/negative conversion
//! result cannot exceed `lut.len() - 1`) before any load, so every `ldr` from
//! `lut` is in bounds independent of floating-point reasoning.
//!
//! Numerics: the scalar oracle uses IEEE VFP arithmetic; ARMv7 NEON float ops
//! flush subnormal inputs/results to zero. Results are bit-identical whenever no
//! subnormal (`|x| < 2^-126`) operand or intermediate occurs; the dispatchers
//! additionally require `|inv_r|`/`|dt|` bounds so a flushed `x² < 2^-126`
//! can only move `t` by `< 2^-50`, which cannot change a LUT index except at an
//! exact rounding tie. `vsqrt.f32` runs on the (IEEE) VFP unit, as in the oracle.
#![allow(unsafe_code)]

/// Parameter block shared by the gradient kernels (16-byte rows, `f32` bits):
/// row 0 `[a, b, c, scale]` (by-scalar multipliers, `d0`/`d1`), rows 1–2 the
/// per-iteration addends (reloaded each iteration into `q11`/`q12`), row 3
/// `x_start` ×4, row 4 lane offsets `[0, 1, 2, 3]`, row 5 `4.0` ×4,
/// row 6 `0.5` ×4, row 7 `1.0` ×4, row 8 `lut.len() - 1` ×4 (`u32`).
#[repr(C, align(16))]
struct Prm([u32; 36]);

impl Prm {
  fn new(row0: [f32; 4], add1: f32, add2: f32, x_start: f32, lenm1: u32) -> Self {
    let mut p = [0u32; 36];
    for k in 0..4 {
      p[k] = row0[k].to_bits();
      p[4 + k] = add1.to_bits();
      p[8 + k] = add2.to_bits();
      p[12 + k] = x_start.to_bits();
      p[16 + k] = (k as f32).to_bits();
      p[20 + k] = 4.0f32.to_bits();
      p[24 + k] = 0.5f32.to_bits();
      p[28 + k] = 1.0f32.to_bits();
      p[32 + k] = lenm1;
    }
    Prm(p)
  }
}

/// Sanitized LUT scale exactly as `lut_index_clamped` applies it.
#[inline(always)]
fn sane_scale(scale: f32) -> f32 {
  if scale >= 0.0 && scale <= (1 << 22) as f32 { scale } else { 0.0 }
}

/// Whether `v` is zero or a normal finite `f32` (no subnormal/NaN/inf).
#[inline(always)]
fn zero_or_normal(v: f32) -> bool {
  v == 0.0 || v.is_normal()
}

/// Kernel kind selector (compile-time).
const RADIAL: u8 = 0;
const LINEAR: u8 = 1;

/// Shared Miri model of the four gradient kernels: per 4-pixel iteration reads
/// rows 1–2 of `prm` (32 bytes), computes 4 `t` values exactly like the asm,
/// reads `lut[idx]` for the 4 clamped indices, and stores (`OVER = false`) or
/// reads+blends+stores (`OVER = true`) the 16 bytes at `dst`.
///
/// # Safety
/// Same as the asm kernels: `count4 > 0`, `4 * count4` readable/writable `u32`s
/// at `dst`, `lut` has `prm` row 8 + 1 readable `u32`s.
#[cfg(miri)]
unsafe fn model<const KIND: u8, const OVER: bool>(mut dst: *mut u32, count4: usize, lut: *const u32, prm: &Prm) {
  use crate::renderer::cpu::neon32_model as m;
  m::hit(15 + usize::from(KIND) * 2 + usize::from(OVER), "simd::arm32 gradient kernel");
  let f = |i: usize| f32::from_bits(prm.0[i]);
  let lenm1 = prm.0[32];
  let mut k = [f(16), f(17), f(18), f(19)];
  for _ in 0..count4 {
    // SAFETY: rows 1–2 are inside `prm` (36 words).
    let rows: [u32; 8] = unsafe { core::ptr::from_ref(prm).cast::<u32>().add(4).cast::<[u32; 8]>().read() };
    let mut idx = [0u32; 4];
    let mut fin = [false; 4];
    for l in 0..4 {
      let xf = f(12) + k[l];
      let t = if KIND == RADIAL {
        let ddx = xf * f(0) + f32::from_bits(rows[l]);
        let ddy = xf * f(1) + f32::from_bits(rows[4 + l]);
        (ddx * ddx + ddy * ddy).sqrt() * f(2)
      } else {
        xf * f(0) + f32::from_bits(rows[l])
      };
      fin[l] = (t - t) == 0.0;
      let c = if t > 0.0 { t } else { 0.0 };
      let c = if c < 1.0 { c } else { 1.0 };
      let v = c * f(3) + 0.5;
      // `vcvt.u32.f32`: truncate, NaN -> 0, saturate.
      let u = if v.is_nan() { 0 } else { v as u32 };
      idx[l] = if fin[l] { u.min(lenm1) } else { 0 };
      k[l] += f(20);
    }
    for l in 0..4 {
      // SAFETY: `idx[l] <= lenm1 < lut.len()` (caller); `dst + l` is inside the `4 * count4` span.
      unsafe {
        let s = if fin[l] { lut.add(idx[l] as usize).read() } else { lut.add(idx[l] as usize).read() & 0 };
        let p = dst.add(l);
        if OVER {
          let d = p.read();
          let na = 255 - (s >> 24);
          let mut o = 0u32;
          for sh in [0u32, 8, 16, 24] {
            let dc = (d >> sh) & 0xff;
            let att = (dc * na + dc) >> 8;
            o |= u32::from(m::vqadd_u8(att as u8, ((s >> sh) & 0xff) as u8)) << sh;
          }
          p.write(o);
        } else {
          p.write(s);
        }
      }
    }
    // SAFETY: stays within (or one past) the `4 * count4` span.
    dst = unsafe { dst.add(4) };
  }
}

/// Radial (`KIND = RADIAL`, row0 `[da, db, inv_r, scale]`, rows 1–2 `dd0x`, `dd0y`) or linear
/// (`KIND = LINEAR`, row0 `[dt, 0, 0, scale]`, row 1 `row_base`) LUT kernel over `4 * count4`
/// pixels, storing (`OVER = false`) or k=255 source-over blending (`OVER = true`) into `dst`.
///
/// # Safety
/// - The CPU supports NEON (`arm32_has_neon()`).
/// - `count4 > 0`; `dst` is valid for reads and writes of `4 * count4` `u32`s.
/// - `lut` is valid for reads of `prm` row 8 (`lenm1`) `+ 1` `u32`s.
#[cfg(not(miri))]
unsafe fn kernel<const KIND: u8, const OVER: bool>(dst: *mut u32, count4: usize, lut: *const u32, prm: &Prm) {
  let p = prm.0.as_ptr();
  // SAFETY (all four blocks): caller guarantees NEON, `count4 > 0` (the loop is do-while),
  // `4 * count4` readable+writable `u32`s at `dst` (one 16-byte `vld1`/`vst1` per iteration,
  // `dst` post-incremented by 16 bytes, `cnt` decremented to 0), and `lenm1 + 1` readable
  // `u32`s at `lut`. Each gather index is `vmin.u32`-clamped to `lenm1` (row 8) and then
  // AND-masked (which can only lower it), so every `ldr [lut, idx, lsl #2]` is in bounds.
  // `prm` is a live 144-byte local (`Prm`); only its 144 bytes are read. Only caller-saved
  // NEON registers (q0–q3, q8–q15) are used and all are declared clobbered; `subs` writes
  // the flags, so `preserves_flags` is not claimed.
  unsafe {
    match (KIND, OVER) {
      (RADIAL, false) => core::arch::asm!(
        ".fpu neon",
        "vld1.32 {{d0, d1}}, [{p}]!",
        "add {t0}, {p}, #32",
        "vld1.32 {{d20, d21}}, [{t0}]!",
        "vld1.32 {{d16, d17}}, [{t0}]!",
        "vld1.32 {{d18, d19}}, [{t0}]!",
        "vld1.32 {{d26, d27}}, [{t0}]!",
        "vld1.32 {{d28, d29}}, [{t0}]!",
        "vld1.32 {{d30, d31}}, [{t0}]",
        "2:",
        "vld1.32 {{d22, d23, d24, d25}}, [{p}]",
        "vadd.f32 q1, q10, q8",
        "vadd.f32 q8, q8, q9",
        "vmul.f32 q2, q1, d0[0]",
        "vmul.f32 q3, q1, d0[1]",
        "vadd.f32 q2, q2, q11",
        "vadd.f32 q3, q3, q12",
        "vmul.f32 q2, q2, q2",
        "vmul.f32 q3, q3, q3",
        "vadd.f32 q2, q2, q3",
        "vsqrt.f32 s8, s8",
        "vsqrt.f32 s9, s9",
        "vsqrt.f32 s10, s10",
        "vsqrt.f32 s11, s11",
        "vmul.f32 q2, q2, d1[0]",
        "vsub.f32 q3, q2, q2",
        "vceq.f32 q3, q3, #0",
        "vmov.i32 q1, #0",
        "vmax.f32 q2, q2, q1",
        "vmin.f32 q2, q2, q14",
        "vmul.f32 q2, q2, d1[1]",
        "vadd.f32 q2, q2, q13",
        "vcvt.u32.f32 q2, q2",
        "vmin.u32 q2, q2, q15",
        "vand q2, q2, q3",
        "vmov {t0}, {t1}, d4",
        "vmov {t2}, {t3}, d5",
        "ldr {t0}, [{lut}, {t0}, lsl #2]",
        "ldr {t1}, [{lut}, {t1}, lsl #2]",
        "ldr {t2}, [{lut}, {t2}, lsl #2]",
        "ldr {t3}, [{lut}, {t3}, lsl #2]",
        "vmov d4, {t0}, {t1}",
        "vmov d5, {t2}, {t3}",
        "vand q2, q2, q3",
        "vst1.32 {{d4, d5}}, [{dst}]!",
        "subs {cnt}, {cnt}, #1",
        "bne 2b",
        p = inout(reg) p => _,
        dst = inout(reg) dst => _,
        cnt = inout(reg) count4 => _,
        lut = in(reg) lut,
        t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _,
        out("d0") _, out("d1") _, out("d2") _, out("d3") _, out("d4") _, out("d5") _, out("d6") _, out("d7") _,
        out("d16") _, out("d17") _, out("d18") _, out("d19") _, out("d20") _, out("d21") _, out("d22") _, out("d23") _,
        out("d24") _, out("d25") _, out("d26") _, out("d27") _, out("d28") _, out("d29") _, out("d30") _, out("d31") _,
        options(nostack),
      ),
      (RADIAL, true) => core::arch::asm!(
        ".fpu neon",
        "vld1.32 {{d0, d1}}, [{p}]!",
        "add {t0}, {p}, #32",
        "vld1.32 {{d20, d21}}, [{t0}]!",
        "vld1.32 {{d16, d17}}, [{t0}]!",
        "vld1.32 {{d18, d19}}, [{t0}]!",
        "vld1.32 {{d26, d27}}, [{t0}]!",
        "vld1.32 {{d28, d29}}, [{t0}]!",
        "vld1.32 {{d30, d31}}, [{t0}]",
        "2:",
        "vld1.32 {{d22, d23, d24, d25}}, [{p}]",
        "vadd.f32 q1, q10, q8",
        "vadd.f32 q8, q8, q9",
        "vmul.f32 q2, q1, d0[0]",
        "vmul.f32 q3, q1, d0[1]",
        "vadd.f32 q2, q2, q11",
        "vadd.f32 q3, q3, q12",
        "vmul.f32 q2, q2, q2",
        "vmul.f32 q3, q3, q3",
        "vadd.f32 q2, q2, q3",
        "vsqrt.f32 s8, s8",
        "vsqrt.f32 s9, s9",
        "vsqrt.f32 s10, s10",
        "vsqrt.f32 s11, s11",
        "vmul.f32 q2, q2, d1[0]",
        "vsub.f32 q3, q2, q2",
        "vceq.f32 q3, q3, #0",
        "vmov.i32 q1, #0",
        "vmax.f32 q2, q2, q1",
        "vmin.f32 q2, q2, q14",
        "vmul.f32 q2, q2, d1[1]",
        "vadd.f32 q2, q2, q13",
        "vcvt.u32.f32 q2, q2",
        "vmin.u32 q2, q2, q15",
        "vand q2, q2, q3",
        "vmov {t0}, {t1}, d4",
        "vmov {t2}, {t3}, d5",
        "ldr {t0}, [{lut}, {t0}, lsl #2]",
        "ldr {t1}, [{lut}, {t1}, lsl #2]",
        "ldr {t2}, [{lut}, {t2}, lsl #2]",
        "ldr {t3}, [{lut}, {t3}, lsl #2]",
        "vmov d4, {t0}, {t1}",
        "vmov d5, {t2}, {t3}",
        "vand q2, q2, q3",
        "vld1.32 {{d2, d3}}, [{dst}]",
        "vshr.u32 q3, q2, #24",
        "vsli.32 q3, q3, #8",
        "vsli.32 q3, q3, #16",
        "vmvn q3, q3",
        "vmull.u8 q11, d2, d6",
        "vaddw.u8 q11, q11, d2",
        "vshrn.i16 d2, q11, #8",
        "vmull.u8 q11, d3, d7",
        "vaddw.u8 q11, q11, d3",
        "vshrn.i16 d3, q11, #8",
        "vqadd.u8 q1, q1, q2",
        "vst1.32 {{d2, d3}}, [{dst}]!",
        "subs {cnt}, {cnt}, #1",
        "bne 2b",
        p = inout(reg) p => _,
        dst = inout(reg) dst => _,
        cnt = inout(reg) count4 => _,
        lut = in(reg) lut,
        t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _,
        out("d0") _, out("d1") _, out("d2") _, out("d3") _, out("d4") _, out("d5") _, out("d6") _, out("d7") _,
        out("d16") _, out("d17") _, out("d18") _, out("d19") _, out("d20") _, out("d21") _, out("d22") _, out("d23") _,
        out("d24") _, out("d25") _, out("d26") _, out("d27") _, out("d28") _, out("d29") _, out("d30") _, out("d31") _,
        options(nostack),
      ),
      (_, false) => core::arch::asm!(
        ".fpu neon",
        "vld1.32 {{d0, d1}}, [{p}]!",
        "add {t0}, {p}, #32",
        "vld1.32 {{d20, d21}}, [{t0}]!",
        "vld1.32 {{d16, d17}}, [{t0}]!",
        "vld1.32 {{d18, d19}}, [{t0}]!",
        "vld1.32 {{d26, d27}}, [{t0}]!",
        "vld1.32 {{d28, d29}}, [{t0}]!",
        "vld1.32 {{d30, d31}}, [{t0}]",
        "vld1.32 {{d22, d23}}, [{p}]",
        "2:",
        "vadd.f32 q1, q10, q8",
        "vadd.f32 q8, q8, q9",
        "vmul.f32 q2, q1, d0[0]",
        "vadd.f32 q2, q2, q11",
        "vsub.f32 q3, q2, q2",
        "vceq.f32 q3, q3, #0",
        "vmov.i32 q1, #0",
        "vmax.f32 q2, q2, q1",
        "vmin.f32 q2, q2, q14",
        "vmul.f32 q2, q2, d1[1]",
        "vadd.f32 q2, q2, q13",
        "vcvt.u32.f32 q2, q2",
        "vmin.u32 q2, q2, q15",
        "vand q2, q2, q3",
        "vmov {t0}, {t1}, d4",
        "vmov {t2}, {t3}, d5",
        "ldr {t0}, [{lut}, {t0}, lsl #2]",
        "ldr {t1}, [{lut}, {t1}, lsl #2]",
        "ldr {t2}, [{lut}, {t2}, lsl #2]",
        "ldr {t3}, [{lut}, {t3}, lsl #2]",
        "vmov d4, {t0}, {t1}",
        "vmov d5, {t2}, {t3}",
        "vand q2, q2, q3",
        "vst1.32 {{d4, d5}}, [{dst}]!",
        "subs {cnt}, {cnt}, #1",
        "bne 2b",
        p = inout(reg) p => _,
        dst = inout(reg) dst => _,
        cnt = inout(reg) count4 => _,
        lut = in(reg) lut,
        t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _,
        out("d0") _, out("d1") _, out("d2") _, out("d3") _, out("d4") _, out("d5") _, out("d6") _, out("d7") _,
        out("d16") _, out("d17") _, out("d18") _, out("d19") _, out("d20") _, out("d21") _, out("d22") _, out("d23") _,
        out("d24") _, out("d25") _, out("d26") _, out("d27") _, out("d28") _, out("d29") _, out("d30") _, out("d31") _,
        options(nostack),
      ),
      (_, true) => core::arch::asm!(
        ".fpu neon",
        "vld1.32 {{d0, d1}}, [{p}]!",
        "add {t0}, {p}, #32",
        "vld1.32 {{d20, d21}}, [{t0}]!",
        "vld1.32 {{d16, d17}}, [{t0}]!",
        "vld1.32 {{d18, d19}}, [{t0}]!",
        "vld1.32 {{d26, d27}}, [{t0}]!",
        "vld1.32 {{d28, d29}}, [{t0}]!",
        "vld1.32 {{d30, d31}}, [{t0}]",
        "vld1.32 {{d24, d25}}, [{p}]",
        "2:",
        "vadd.f32 q1, q10, q8",
        "vadd.f32 q8, q8, q9",
        "vmul.f32 q2, q1, d0[0]",
        "vadd.f32 q2, q2, q12",
        "vsub.f32 q3, q2, q2",
        "vceq.f32 q3, q3, #0",
        "vmov.i32 q1, #0",
        "vmax.f32 q2, q2, q1",
        "vmin.f32 q2, q2, q14",
        "vmul.f32 q2, q2, d1[1]",
        "vadd.f32 q2, q2, q13",
        "vcvt.u32.f32 q2, q2",
        "vmin.u32 q2, q2, q15",
        "vand q2, q2, q3",
        "vmov {t0}, {t1}, d4",
        "vmov {t2}, {t3}, d5",
        "ldr {t0}, [{lut}, {t0}, lsl #2]",
        "ldr {t1}, [{lut}, {t1}, lsl #2]",
        "ldr {t2}, [{lut}, {t2}, lsl #2]",
        "ldr {t3}, [{lut}, {t3}, lsl #2]",
        "vmov d4, {t0}, {t1}",
        "vmov d5, {t2}, {t3}",
        "vand q2, q2, q3",
        "vld1.32 {{d2, d3}}, [{dst}]",
        "vshr.u32 q3, q2, #24",
        "vsli.32 q3, q3, #8",
        "vsli.32 q3, q3, #16",
        "vmvn q3, q3",
        "vmull.u8 q11, d2, d6",
        "vaddw.u8 q11, q11, d2",
        "vshrn.i16 d2, q11, #8",
        "vmull.u8 q11, d3, d7",
        "vaddw.u8 q11, q11, d3",
        "vshrn.i16 d3, q11, #8",
        "vqadd.u8 q1, q1, q2",
        "vst1.32 {{d2, d3}}, [{dst}]!",
        "subs {cnt}, {cnt}, #1",
        "bne 2b",
        p = inout(reg) p => _,
        dst = inout(reg) dst => _,
        cnt = inout(reg) count4 => _,
        lut = in(reg) lut,
        t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _,
        out("d0") _, out("d1") _, out("d2") _, out("d3") _, out("d4") _, out("d5") _, out("d6") _, out("d7") _,
        out("d16") _, out("d17") _, out("d18") _, out("d19") _, out("d20") _, out("d21") _, out("d22") _, out("d23") _,
        out("d24") _, out("d25") _, out("d26") _, out("d27") _, out("d28") _, out("d29") _, out("d30") _, out("d31") _,
        options(nostack),
      ),
    }
  }
}

/// Runs `kernel::<KIND, OVER>` over the 4-aligned head of `dst` and returns the number of
/// pixels processed (`0` if NEON is unavailable or preconditions fail; the caller then
/// handles everything with its scalar oracle).
#[inline(always)]
fn run<const KIND: u8, const OVER: bool>(dst: &mut [u32], lut: &[u32], prm: &Prm) -> usize {
  let count4 = dst.len() / 4;
  if count4 == 0 || lut.is_empty() || lut.len() > (1 << 24) || !crate::raster::arm32_has_neon() {
    return 0;
  }
  debug_assert_eq!(prm.0[32] as usize, lut.len() - 1);
  // SAFETY: NEON verified above; `count4 > 0`; `dst` holds `>= 4 * count4` `u32`s
  // (exclusive borrow); `prm` row 8 is `lut.len() - 1` (set by every caller via `Prm::new`
  // from this same `lut`), so `lut` is readable at every clamped index.
  unsafe {
    #[cfg(not(miri))]
    kernel::<KIND, OVER>(dst.as_mut_ptr(), count4, lut.as_ptr(), prm);
    #[cfg(miri)]
    model::<KIND, OVER>(dst.as_mut_ptr(), count4, lut.as_ptr(), prm);
  }
  4 * count4
}

/// NEON radial LUT fill/over head; returns pixels processed (multiple of 4, possibly 0).
#[allow(clippy::too_many_arguments)]
pub(crate) fn radial_lut<const OVER: bool>(dst: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32, scale: f32) -> usize {
  if lut.is_empty()
    || !(zero_or_normal(dd0x) && zero_or_normal(dd0y) && zero_or_normal(da) && zero_or_normal(db) && zero_or_normal(inv_r) && zero_or_normal(x_start))
    || inv_r.abs() > 1.0e12
  {
    return 0;
  }
  let prm = Prm::new([da, db, inv_r, sane_scale(scale)], dd0x, dd0y, x_start, (lut.len() - 1) as u32);
  run::<RADIAL, OVER>(dst, lut, &prm)
}

/// NEON linear LUT fill/over head; returns pixels processed (multiple of 4, possibly 0).
pub(crate) fn linear_lut<const OVER: bool>(dst: &mut [u32], lut: &[u32], row_base: f32, dt: f32, x_start: f32, scale: f32) -> usize {
  if lut.is_empty() || !(zero_or_normal(row_base) && zero_or_normal(dt) && zero_or_normal(x_start)) {
    return 0;
  }
  // Row 1 = `row_base` for the fill kernel (`q11`), row 2 = `row_base` for the over kernel (`q12`).
  let prm = Prm::new([dt, 0.0, 0.0, sane_scale(scale)], row_base, row_base, x_start, (lut.len() - 1) as u32);
  run::<LINEAR, OVER>(dst, lut, &prm)
}

/// Miri model of [`composite_kernel`]: per 4-pixel iteration reads 16 bytes at `src`, reads and
/// writes 16 bytes at `dst`, computing the same per-channel arithmetic.
///
/// # Safety
/// Same as [`composite_kernel`].
#[cfg(miri)]
unsafe fn composite_model<const SCALE: bool>(mut dst: *mut u32, mut src: *const u32, count4: usize, k: u32) {
  use crate::renderer::cpu::neon32_model as m;
  m::hit(19 + usize::from(SCALE), "simd::arm32 composite kernel");
  for _ in 0..count4 {
    for l in 0..4 {
      // SAFETY: `l < 4` and the iteration's 16-byte windows are inside the caller's spans.
      unsafe {
        let mut s = src.add(l).read();
        if SCALE {
          let mut o = 0u32;
          for sh in [0u32, 8, 16, 24] {
            o |= u32::from(m::mul_rsra_rshrn(((s >> sh) & 0xff) as u8, k as u8)) << sh;
          }
          s = o;
        }
        let p = dst.add(l);
        let d = p.read();
        let na = 255 - (s >> 24);
        let mut o = 0u32;
        for sh in [0u32, 8, 16, 24] {
          let dc = (d >> sh) & 0xff;
          o |= u32::from(m::vqadd_u8(((dc * na + dc) >> 8) as u8, ((s >> sh) & 0xff) as u8)) << sh;
        }
        p.write(o);
      }
    }
    // SAFETY: advances within (or one past) the caller's spans.
    unsafe {
      dst = dst.add(4);
      src = src.add(4);
    }
  }
}

/// `dst = sat(s' + (dst * (256 - s'.a) >> 8))` over `4 * count4` pixels, with `s' = src`
/// (`SCALE = false`, i.e. `k == 255`) or `s'` = per-channel rounded `src * k / 255`
/// (`vmull.u8` + `vrsra.u16 #8` + `vrshrn.i16 #8`, exact `(c*k+127)/255`).
/// `dst * (256 - a) >> 8` is computed as `(dst * (255 - a) + dst) >> 8` (≤ 65280, no overflow).
///
/// # Safety
/// - The CPU supports NEON (`arm32_has_neon()`); `count4 > 0`; `k <= 255`.
/// - `dst` is valid for reads+writes and `src` for reads of `4 * count4` `u32`s; they may not
///   partially overlap (exact aliasing is not used by callers either).
#[cfg(not(miri))]
unsafe fn composite_kernel<const SCALE: bool>(dst: *mut u32, src: *const u32, count4: usize, k: u32) {
  // SAFETY: caller guarantees NEON, `count4 > 0` (do-while loop), and `4 * count4` valid
  // `u32`s at `dst` (read+write) and `src` (read); each iteration touches exactly 16 bytes of
  // each, post-incrementing both pointers by 16 and decrementing `cnt` to 0. Only caller-saved
  // q0–q3/q11 are used (declared); `subs` writes flags.
  unsafe {
    if SCALE {
      core::arch::asm!(
        ".fpu neon",
        "vdup.8 d0, {k}",
        "2:",
        "vld1.32 {{d4, d5}}, [{src}]!",
        "vld1.32 {{d2, d3}}, [{dst}]",
        "vmull.u8 q11, d4, d0",
        "vrsra.u16 q11, q11, #8",
        "vrshrn.i16 d4, q11, #8",
        "vmull.u8 q11, d5, d0",
        "vrsra.u16 q11, q11, #8",
        "vrshrn.i16 d5, q11, #8",
        "vshr.u32 q3, q2, #24",
        "vsli.32 q3, q3, #8",
        "vsli.32 q3, q3, #16",
        "vmvn q3, q3",
        "vmull.u8 q11, d2, d6",
        "vaddw.u8 q11, q11, d2",
        "vshrn.i16 d2, q11, #8",
        "vmull.u8 q11, d3, d7",
        "vaddw.u8 q11, q11, d3",
        "vshrn.i16 d3, q11, #8",
        "vqadd.u8 q1, q1, q2",
        "vst1.32 {{d2, d3}}, [{dst}]!",
        "subs {cnt}, {cnt}, #1",
        "bne 2b",
        dst = inout(reg) dst => _,
        src = inout(reg) src => _,
        cnt = inout(reg) count4 => _,
        k = in(reg) k,
        out("d0") _, out("d1") _, out("d2") _, out("d3") _, out("d4") _, out("d5") _, out("d6") _, out("d7") _, out("d22") _, out("d23") _,
        options(nostack),
      );
    } else {
      core::arch::asm!(
        ".fpu neon",
        "2:",
        "vld1.32 {{d4, d5}}, [{src}]!",
        "vld1.32 {{d2, d3}}, [{dst}]",
        "vshr.u32 q3, q2, #24",
        "vsli.32 q3, q3, #8",
        "vsli.32 q3, q3, #16",
        "vmvn q3, q3",
        "vmull.u8 q11, d2, d6",
        "vaddw.u8 q11, q11, d2",
        "vshrn.i16 d2, q11, #8",
        "vmull.u8 q11, d3, d7",
        "vaddw.u8 q11, q11, d3",
        "vshrn.i16 d3, q11, #8",
        "vqadd.u8 q1, q1, q2",
        "vst1.32 {{d2, d3}}, [{dst}]!",
        "subs {cnt}, {cnt}, #1",
        "bne 2b",
        dst = inout(reg) dst => _,
        src = inout(reg) src => _,
        cnt = inout(reg) count4 => _,
        out("d2") _, out("d3") _, out("d4") _, out("d5") _, out("d6") _, out("d7") _, out("d22") _, out("d23") _,
        options(nostack),
      );
    }
  }
}

/// NEON `composite_over_span` head; returns pixels processed (multiple of 4, possibly 0).
pub(crate) fn composite_over(dst: &mut [u32], src: &[u32], k: u32) -> usize {
  let count4 = dst.len().min(src.len()) / 4;
  if count4 == 0 || k > 255 || !crate::raster::arm32_has_neon() {
    return 0;
  }
  // SAFETY: NEON verified; `count4 > 0`; `dst` (exclusive) and `src` (shared, so not
  // overlapping `dst`) each hold `>= 4 * count4` `u32`s; `k <= 255`.
  unsafe {
    #[cfg(not(miri))]
    {
      if k == 255 {
        composite_kernel::<false>(dst.as_mut_ptr(), src.as_ptr(), count4, k);
      } else {
        composite_kernel::<true>(dst.as_mut_ptr(), src.as_ptr(), count4, k);
      }
    }
    #[cfg(miri)]
    {
      if k == 255 {
        composite_model::<false>(dst.as_mut_ptr(), src.as_ptr(), count4, k);
      } else {
        composite_model::<true>(dst.as_mut_ptr(), src.as_ptr(), count4, k);
      }
    }
  }
  4 * count4
}


/// Stores `color` into the first `16 * (dst.len() / 16)` pixels of `dst` with 64-byte NEON
/// store bursts; returns the number of pixels written (possibly 0).
pub(crate) fn fill_u32(dst: &mut [u32], color: u32) -> usize {
  let count16 = dst.len() / 16;
  if count16 == 0 || !crate::raster::arm32_has_neon() {
    return 0;
  }
  let p = dst.as_mut_ptr();
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: `count16` iterations, each writing exactly the
  // 64 bytes at `p + 16 * i` pixels, all inside `dst` (`16 * count16 <= dst.len()`).
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(21, "simd::arm32::fill_u32");
    let q = m::vdup32_q(color);
    for i in 0..count16 {
      for j in 0..4 {
        m::vst1_q(p.add(16 * i + 4 * j).cast::<u8>(), q);
      }
    }
  }
  #[cfg(not(miri))]
  // SAFETY: NEON verified above; `count16 > 0` (do-while loop); `dst` is exclusively borrowed
  // and holds `>= 16 * count16` `u32`s; each iteration stores exactly 64 bytes at `{p}` and
  // post-increments it by 64, decrementing `{cnt}` to 0. Only caller-saved q0/q1 are used
  // (declared); `subs` writes flags.
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vdup.32 q0, {c}",
      "vmov q1, q0",
      "2:",
      "vst1.32 {{d0, d1, d2, d3}}, [{p}]!",
      "vst1.32 {{d0, d1, d2, d3}}, [{p}]!",
      "subs {cnt}, {cnt}, #1",
      "bne 2b",
      p = inout(reg) p => _,
      cnt = inout(reg) count16 => _,
      c = in(reg) color,
      out("d0") _, out("d1") _, out("d2") _, out("d3") _,
      options(nostack),
    );
  }
  16 * count16
}


/// NEON bbox + Manhattan-perimeter accumulation for `RasterMetrics::new`, mirroring the
/// AArch64 path lane-for-lane: `st` holds `[min4, max4, perim4, prev4]` (`min4`/`max4` as
/// `[x, y, x, y]`, `prev4[2..4]` = previous point). Consumes points `pts[1..1 + 2 * count2]`
/// two at a time (`count2 = (pts.len() - 1) / 2`) and returns the index of the first
/// unconsumed point (`0` if nothing was done: fewer than 3 points or no NEON).
///
/// Numerics: NEON `vmin`/`vmax` return NaN for NaN inputs (vs. `minnum` in the scalar loop);
/// a NaN point also makes the perimeter NaN, which `RasterMetrics` callers reject either way.
/// Subnormal coordinates are flushed (only affects sub-`2^-126` bbox values).
pub(crate) fn raster_metrics(pts: &[crate::math::Vec2], st: &mut [f32; 16]) -> usize {
  if pts.len() < 3 || !crate::raster::arm32_has_neon() {
    return 0;
  }
  let count2 = (pts.len() - 1) / 2;
  // `Vec2` is `#[repr(C)] { x: f32, y: f32 }`; points `1..1 + 2 * count2` are in bounds.
  let p = pts[1..].as_ptr().cast::<f32>();
  let sp = st.as_mut_ptr();
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: reads `st[0..16]`, then per pair `k < count2` reads
  // the 16 bytes of points `1 + 2k, 2 + 2k` (in bounds: `2 * count2 <= pts.len() - 1`), and
  // finally writes `st[0..16]`.
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(25, "simd::arm32::raster_metrics");
    let mut v = *st;
    for k in 0..count2 {
      let c = p.add(4 * k).cast::<[f32; 4]>().read_unaligned();
      let prv = [v[14], v[15], c[0], c[1]];
      for l in 0..4 {
        v[l] = if v[l].is_nan() || c[l].is_nan() { f32::NAN } else if c[l] < v[l] { c[l] } else { v[l] };
        v[4 + l] = if v[4 + l].is_nan() || c[l].is_nan() { f32::NAN } else if c[l] > v[4 + l] { c[l] } else { v[4 + l] };
        v[8 + l] += (c[l] - prv[l]).abs();
        v[12 + l] = c[l];
      }
    }
    *st = v;
  }
  #[cfg(not(miri))]
  // SAFETY: NEON verified above; `count2 >= 1` (do-while loop) because `pts.len() >= 3`; the loop
  // reads exactly `16 * count2` bytes starting at point 1 (post-increment), all inside `pts`;
  // `st` is an exclusive 64-byte array read at entry and written at exit. Only caller-saved
  // d0-d3/d16-d23 are written (declared); `subs` writes the flags.
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vld1.32 {{d16, d17, d18, d19}}, [{st}]!",
      "vld1.32 {{d20, d21, d22, d23}}, [{st}]",
      "2:",
      "vld1.32 {{d0, d1}}, [{p}]!",
      "vmin.f32 q8, q8, q0",
      "vmax.f32 q9, q9, q0",
      "vext.32 q1, q11, q0, #2",
      "vsub.f32 q1, q0, q1",
      "vabs.f32 q1, q1",
      "vadd.f32 q10, q10, q1",
      "vmov q11, q0",
      "subs {cnt}, {cnt}, #1",
      "bne 2b",
      "sub {st}, {st}, #32",
      "vst1.32 {{d16, d17, d18, d19}}, [{st}]!",
      "vst1.32 {{d20, d21, d22, d23}}, [{st}]",
      st = inout(reg) sp => _,
      p = inout(reg) p => _,
      cnt = inout(reg) count2 => _,
      out("d0") _, out("d1") _, out("d2") _, out("d3") _,
      out("d16") _, out("d17") _, out("d18") _, out("d19") _,
      out("d20") _, out("d21") _, out("d22") _, out("d23") _,
      options(nostack),
    );
  }
  1 + 2 * count2
}

#[cfg(test)]
mod tests {
  use super::*;

  fn rng(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
  }

  fn lut_of(len: usize, seed: u32) -> alloc::vec::Vec<u32> {
    let mut st = seed | 1;
    (0..len)
      .map(|_| {
        let v = rng(&mut st);
        let a = v >> 24;
        // Mix of opaque, transparent, premultiplied and over-range (unpremultiplied) entries.
        match v & 3 {
          0 => v | 0xff00_0000,
          1 => 0,
          2 => (a << 24) | ((v & 0xff) * a / 255) | ((((v >> 8) & 0xff) * a / 255) << 8),
          _ => v,
        }
      })
      .collect()
  }

  fn check_radial(len: usize, dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32, seed: u32) {
    let lut = lut_of(1024, seed);
    let scale = 1023.0;
    let mut st = seed.wrapping_mul(7) | 1;
    let bg: alloc::vec::Vec<u32> = (0..len).map(|_| rng(&mut st)).collect();
    for over in [false, true] {
      let mut a = bg.clone();
      let mut b = bg.clone();
      let done = if over {
        radial_lut::<true>(&mut a, &lut, dd0x, dd0y, da, db, inv_r, x_start, scale)
      } else {
        radial_lut::<false>(&mut a, &lut, dd0x, dd0y, da, db, inv_r, x_start, scale)
      };
      assert_eq!(done, len & !3);
      for (k, d) in b.iter_mut().enumerate().take(done) {
        let xf = x_start + (k as i32) as f32;
        let ddx = dd0x + xf * da;
        let ddy = dd0y + xf * db;
        let t = (ddx * ddx + ddy * ddy).sqrt() * inv_r;
        let s = if t.is_finite() { lut[super::super::lut_index_clamped(t, scale)] } else { 0 };
        if over {
          super::super::over_px_k255(d, s);
        } else {
          *d = s;
        }
      }
      for k in 0..done {
        assert_eq!(a[k], b[k], "radial over={over} k={k} len={len} bg={:08x}", bg[k]);
      }
      assert_eq!(&a[done..], &bg[done..]);
    }
  }

  fn check_linear(len: usize, row_base: f32, dt: f32, x_start: f32, seed: u32) {
    let lut = lut_of(1024, seed);
    let scale = 1023.0;
    let mut st = seed.wrapping_mul(9) | 1;
    let bg: alloc::vec::Vec<u32> = (0..len).map(|_| rng(&mut st)).collect();
    for over in [false, true] {
      let mut a = bg.clone();
      let mut b = bg.clone();
      let done = if over { linear_lut::<true>(&mut a, &lut, row_base, dt, x_start, scale) } else { linear_lut::<false>(&mut a, &lut, row_base, dt, x_start, scale) };
      assert_eq!(done, len & !3);
      for (k, d) in b.iter_mut().enumerate().take(done) {
        let t = row_base + (x_start + (k as i32) as f32) * dt;
        let s = if t.is_finite() { lut[super::super::lut_index_clamped(t, scale)] } else { 0 };
        if over {
          super::super::over_px_k255(d, s);
        } else {
          *d = s;
        }
      }
      for k in 0..done {
        assert_eq!(a[k], b[k], "linear over={over} k={k}");
      }
    }
  }

  #[test]
  fn arm32_gradient_kernels_match_scalar() {
    let n = if cfg!(miri) { 9 } else { 203 };
    check_radial(n, -40.5, -13.25, 1.0, 0.0, 1.0 / 57.0, 0.0, 1);
    check_radial(n, -17.0, 22.0, 0.7071, -0.7071, 1.0 / 33.5, 3.0, 2);
    check_radial(n, 1e6, -1e6, 3.0, 2.0, 1e-7, 100.0, 3);
    check_radial(n, f32::MAX, 1.0, 1.0, 1.0, 1.0, 0.0, 4);
    check_linear(n, -0.25, 1.0 / 150.0, 0.0, 5);
    check_linear(n, 1.5, -1.0 / 77.0, 13.0, 6);
    check_linear(n, 0.3, 0.0, 0.0, 7);
    check_linear(n, -1e30, 1e29, 0.0, 8);
    if !cfg!(miri) {
      let mut st = 12345u32;
      for it in 0..400 {
        let f = |st: &mut u32, s: f32| ((rng(st) as f32) / (u32::MAX as f32) - 0.5) * s;
        let len = (rng(&mut st) % 300) as usize;
        check_radial(len, f(&mut st, 800.0), f(&mut st, 800.0), f(&mut st, 4.0), f(&mut st, 4.0), 1.0 / (1.0 + f(&mut st, 600.0).abs()), (rng(&mut st) % 500) as f32, it);
        check_linear(len, f(&mut st, 4.0), f(&mut st, 0.05), (rng(&mut st) % 500) as f32, it + 1000);
      }
    }
  }

  #[test]
  fn arm32_fill_u32_exact_extent() {
    for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 100] {
      let mut v = alloc::vec![7u32; len + 8];
      let done = fill_u32(&mut v[4..4 + len], 0xdead_beef);
      assert_eq!(done, len & !15);
      assert!(v[..4].iter().all(|&x| x == 7));
      assert!(v[4..4 + done].iter().all(|&x| x == 0xdead_beef));
      assert!(v[4 + done..].iter().all(|&x| x == 7));
    }
  }

  #[test]
  fn arm32_fill_span_uniform_matches_swar() {
    let mut st = 4242u32;
    let n = if cfg!(miri) { 3 } else { 3000 };
    for _ in 0..n {
      let len = (rng(&mut st) % 40) as usize;
      let cov = (rng(&mut st) & 255) as u8;
      let (sr, sg, sb) = (rng(&mut st) & 255, rng(&mut st) & 255, rng(&mut st) & 255);
      let sa = if rng(&mut st) & 1 == 0 { 255 } else { rng(&mut st) & 255 };
      let bg: alloc::vec::Vec<u32> = (0..len).map(|_| rng(&mut st)).collect();
      let mut a = bg.clone();
      super::super::fill_span_uniform(&mut a, cov, sr, sg, sb, sa);
      let mut b = bg.clone();
      let ca = super::super::div255_round_u8(u32::from(cov), sa);
      if cov != 0 && ca != 0 {
        let s_rb = super::super::div255_round_pair(sr | (sb << 16), ca);
        let s_ga_hi = (super::super::div255_round_u8(sg, ca) << 8) | (ca << 24);
        for d in b.iter_mut() {
          *d = if ca == 255 { crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255) } else { super::super::blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - ca) };
        }
      }
      assert_eq!(a, b, "cov={cov} sa={sa}");
      // Opaque packed path.
      let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
      let (rb_src, ga_src) = (sr | (sb << 16), sg | (255 << 16));
      let mut a = bg.clone();
      super::super::fill_span_uniform_opaque_packed(&mut a, cov, solid, rb_src, ga_src);
      let mut b = bg.clone();
      let ca = u32::from(cov);
      if ca != 0 {
        let s_rb = super::super::div255_round_pair(rb_src, ca);
        let s_ga_hi = super::super::div255_round_pair_hi(ga_src, ca);
        for d in b.iter_mut() {
          *d = if ca == 255 { solid } else { super::super::blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - ca) };
        }
      }
      assert_eq!(a, b, "packed cov={cov}");
    }
  }

  #[test]
  fn arm32_raster_metrics_matches_reference() {
    use crate::math::Vec2;
    let mut st0 = 99u32;
    let iters = if cfg!(miri) { 3 } else { 2000 };
    for _ in 0..iters {
      let len = 3 + (rng(&mut st0) % 40) as usize;
      let pts: alloc::vec::Vec<Vec2> = (0..len).map(|_| Vec2::new((rng(&mut st0) % 20000) as f32 / 7.0 - 900.0, (rng(&mut st0) % 20000) as f32 / 3.0 - 400.0)).collect();
      let p0 = pts[0];
      let mut st = [p0.x, p0.y, p0.x, p0.y, p0.x, p0.y, p0.x, p0.y, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, p0.x, p0.y];
      let done = raster_metrics(&pts, &mut st);
      assert_eq!(done, 1 + 2 * ((len - 1) / 2));
      let (mut x0, mut y0, mut x1, mut y1, mut per) = (p0.x, p0.y, p0.x, p0.y, 0.0f64);
      for k in 1..done {
        let (p, q) = (pts[k], pts[k - 1]);
        x0 = x0.min(p.x);
        y0 = y0.min(p.y);
        x1 = x1.max(p.x);
        y1 = y1.max(p.y);
        per += f64::from((p.x - q.x).abs()) + f64::from((p.y - q.y).abs());
      }
      assert_eq!((st[0].min(st[2]), st[1].min(st[3]), st[4].max(st[6]), st[5].max(st[7])), (x0, y0, x1, y1));
      let got = f64::from((st[8] + st[9]) + (st[10] + st[11]));
      assert!((got - per).abs() <= 1e-4 * per.max(1.0), "perim {got} vs {per}");
      assert_eq!((st[14], st[15]), (pts[done - 1].x, pts[done - 1].y));
    }
  }

  #[test]
  fn arm32_fill_span_solid_matches_scalar() {
    let mut st = 777u32;
    let n = if cfg!(miri) { 4 } else { 4000 };
    for _ in 0..n {
      let len = (rng(&mut st) % 70) as usize;
      // Runs of 0 / 255 / random coverage so every word class is hit.
      let mut cov = alloc::vec::Vec::with_capacity(len);
      while cov.len() < len {
        let run = 1 + (rng(&mut st) % 20) as usize;
        let kind = rng(&mut st) % 3;
        for _ in 0..run.min(len - cov.len()) {
          cov.push(match kind {
            0 => 0u8,
            1 => 255,
            _ => rng(&mut st) as u8,
          });
        }
      }
      let (sr, sg, sb) = (rng(&mut st) & 255, rng(&mut st) & 255, rng(&mut st) & 255);
      let sa = if rng(&mut st) & 1 == 0 { 255 } else { rng(&mut st) & 255 };
      let bg: alloc::vec::Vec<u32> = (0..len).map(|_| rng(&mut st)).collect();
      let mut a = bg.clone();
      super::super::fill_span_solid(&mut a, &cov, sr, sg, sb, sa, false);
      let mut b = bg.clone();
      super::super::fill_span_solid_scalar(&mut b, &cov, sr, sg, sb, sa);
      assert_eq!(a, b, "sa={sa} cov={cov:?}");
    }
  }

  #[test]
  fn arm32_composite_matches_scalar() {
    let mut st = 777u32;
    let n = if cfg!(miri) { 2 } else { 300 };
    for _ in 0..n {
      let len = (rng(&mut st) % 70) as usize;
      let k = match rng(&mut st) % 4 {
        0 => 255,
        1 => 0,
        _ => rng(&mut st) & 255,
      };
      let src: alloc::vec::Vec<u32> = (0..len).map(|_| rng(&mut st)).collect();
      let bg: alloc::vec::Vec<u32> = (0..len).map(|_| rng(&mut st)).collect();
      let mut a = bg.clone();
      let mut b = bg.clone();
      let done = composite_over(&mut a, &src, k);
      assert_eq!(done, len & !3);
      super::super::composite_over_scalar(&mut b[..done], &src[..done], k);
      assert_eq!(a, b, "k={k}");
    }
  }
}
