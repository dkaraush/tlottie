//! Scanline coverage rasterizer, signed-area accumulation style (font-rs):
//! each polygon edge deposits signed per-pixel area deltas; a prefix sum
//! per row yields winding-number coverage with analytic anti-aliasing.
//!
//! v0 keeps a full w×h f32 accumulation buffer. The cell/RLE engine with
//! small-mask output replaces this in the rasterizer phase.

#[cfg(not(feature = "std"))]
use crate::compat::FloatExt as _;
use crate::geometry::Contour;
use crate::model::FillRule;
use alloc::vec;
use alloc::vec::Vec;

#[path = "mapped_accumulator.rs"]
mod mapped_accumulator;
use mapped_accumulator::Accumulator;
pub(crate) use mapped_accumulator::release_cached_memory;

pub(crate) struct Rasterizer {
  w: usize,
  h: usize,
  acc: Accumulator,
  /// Rows/columns touched: sweep and clear cost scale with the shape's
  /// bounding box, not the canvas (critical: dozens of small paints per
  /// frame at 512px would otherwise each pay full-width row walks).
  min_y: usize,
  max_y: usize,
  /// Per-row touched x-range (inclusive min, inclusive max of spill cell).
  /// Thin diagonal shapes (strokes!) touch few columns per row; sweeping
  /// each row only within its own range beats a global bounding box.
  rows: Vec<(u32, u32)>,
  /// Scratch coverage row, reused across sweeps.
  cov: Vec<u8>,
  /// True when `acc` currently holds `Q7.8` signed 16-bit deltas (`1.0 == 256`)
  /// in the first half of the backing buffer instead of `f32` deltas.
  i16_active: bool,
  /// Upper bound on total monotone downward chains (`K`) accumulated in the active
  /// `i16` pass (bounded `<= MAX_I16_RUNS = 125` so max winding magnitude
  /// `<= 125 * 256 = 32,000 < i16::MAX` — overflow is mathematically impossible
  /// for ANY vertex count).
  i16_runs: usize,
  /// First canvas row mapped to accumulator row 0 while `i16_active` (row
  /// window). Shapes are packed at the start of the (lazily zeroed) buffer
  /// instead of at their canvas rows, so a fresh instance only first-touches
  /// (page-faults) about one shape's height of accumulator rather than every
  /// row any shape ever covers. Always `0` on targets without the windowed
  /// i16 kernels. Indexing is `(y - y_base) * stride + x <= y * stride + x`,
  /// so every existing upper-bound proof (`(y_end + 1) * stride <= len`) holds.
  y_base: usize,
}

impl Drop for Rasterizer {
  /// Returns the (re-zeroed) accumulator to the process-wide pool so the next
  /// renderer instance does not page-fault it in again on its first frame.
  fn drop(&mut self) {
    // `reset` zeroes every still-dirty row (no-op in the usual already-swept
    // state), restoring the all-zero invariant `reshape`/the pool rely on.
    self.reset();
    core::mem::replace(&mut self.acc, Accumulator::empty()).recycle();
  }
}

/// Maximum total downward y-monotone runs across all contours in a single `i16`
/// `Q7.8` pass. Every closed contour with exact vertex `y` quantization has
/// equal positive and negative sums per scanline, each bounded by
/// `K * 256 <= 125 * 256 = 32,000 < 32,767 = i16::MAX`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
const MAX_I16_RUNS: usize = 125;

/// Bit-exact reciprocal LUT for 2-row integer `Q23.8` vertical deltas `dy_fp ∈ 2..=512`
/// (unconditional L1 load, replacing 14-cycle `vdivss`/`fdiv` on x86_64, ARM64, WASM, and ARM32).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
static INV_DY_FP: [f32; 513] = {
  let mut lut = [0.0f32; 513];
  let mut i = 1usize;
  while i <= 512 {
    lut[i] = 1.0f32 / (i as f32);
    i += 1;
  }
  lut
};

/// Bit-exact pre-scaled reciprocal LUT `256.0 / dy_fp` for 3–8 row edges (`dy_fp <= 2048`),
/// eliminating both the `256.0` multiply and 14-cycle `vdivss`/`fdiv` on multi-row edges.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
static INV_DY_FP_256: [f32; 2049] = {
  let mut lut = [0.0f32; 2049];
  let mut i = 1usize;
  while i <= 2048 {
    lut[i] = 256.0f32 / (i as f32);
    i += 1;
  }
  lut
};

/// Counts monotone downward and upward y-runs per-run across 64 horizontal
/// y-bands covering `0..h`. Each monotone run increments only the bands it
/// actually spans (with `±1` px band padding for rounding), so jagged or
/// multi-kink contours whose total run count exceeds `MAX_I16_RUNS` still stay
/// in `Q7.8` `i16` mode whenever no single band exceeds `MAX_I16_RUNS`.
/// Returns `usize::MAX` if any vertex has a non-finite `y`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
#[cold]
#[inline(never)]
fn max_band_down_runs(contours: &[Contour], ty: f32, h: usize) -> usize {
  let mut down_diff = [0i32; 65];
  let mut up_diff = [0i32; 65];
  let hmax = h as f32;
  let inv_h = if h > 0 { 64.0 / hmax } else { 0.0 };
  #[inline(always)]
  fn add_run(diff: &mut [i32; 65], y0: f32, y1: f32, ty: f32, hmax: f32, inv_h: f32) {
    let ry0 = y0 + ty;
    let ry1 = y1 + ty;
    if ry1 <= 0.0 || ry0 >= hmax {
      return;
    }
    // Saturating `as` casts (no `unsafe`): for the finite in-range products
    // `[0.0, 64.0]` reached from the caller they truncate exactly like
    // `to_int_unchecked`, and any other input (NaN/inf) maps to a defined value.
    let (b0, b1) = {
      let i0 = ((ry0 - 1.0).max(0.0) * inv_h) as i32;
      let i1 = ((ry1 + 1.0).min(hmax) * inv_h) as i32;
      ((i0.max(0) as usize).min(63), ((i1.max(0) as usize) + 1).min(63))
    };
    diff[b0] = diff[b0].saturating_add(1);
    diff[b1 + 1] = diff[b1 + 1].saturating_sub(1);
  }
  #[inline(always)]
  fn step(ny: f32, py: &mut f32, dir: &mut i8, run_start: &mut f32, down_diff: &mut [i32; 65], up_diff: &mut [i32; 65], ty: f32, hmax: f32, inv_h: f32) {
    if ny > *py {
      if *dir < 0 {
        add_run(up_diff, *py, *run_start, ty, hmax, inv_h);
        *run_start = *py;
        *dir = 1;
      } else if *dir == 0 {
        *run_start = *py;
        *dir = 1;
      }
    } else if ny < *py {
      if *dir > 0 {
        add_run(down_diff, *run_start, *py, ty, hmax, inv_h);
        *run_start = *py;
        *dir = -1;
      } else if *dir == 0 {
        *run_start = *py;
        *dir = -1;
      }
    }
    *py = ny;
  }
  for c in contours {
    let pts = c.points.as_slice();
    if pts.len() < 3 {
      continue;
    }
    let f0y = pts[0].y;
    if !f0y.is_finite() {
      return usize::MAX;
    }
    let mut py = f0y;
    let mut dir = 0i8;
    let mut run_start = f0y;
    for pt in &pts[1..] {
      let ny = pt.y;
      if !ny.is_finite() {
        return usize::MAX;
      }
      step(ny, &mut py, &mut dir, &mut run_start, &mut down_diff, &mut up_diff, ty, hmax, inv_h);
    }
    step(f0y, &mut py, &mut dir, &mut run_start, &mut down_diff, &mut up_diff, ty, hmax, inv_h);
    if dir > 0 {
      add_run(&mut down_diff, run_start, py, ty, hmax, inv_h);
    } else if dir < 0 {
      add_run(&mut up_diff, py, run_start, ty, hmax, inv_h);
    }
  }
  let mut cur_down = 0i32;
  let mut cur_up = 0i32;
  let mut mx = 0i32;
  for i in 0..64 {
    cur_down += down_diff[i];
    cur_up += up_diff[i];
    mx = mx.max(cur_down).max(cur_up);
  }
  mx.max(0) as usize
}

const ROW_EMPTY: (u32, u32) = (u32::MAX, 0);

/// Folds one contour's in-bounds y-range into the row-window base: the
/// deposit loop's first row `c_y0` for in-bounds contours, `0` for clipped
/// ones (`None`). Saturating casts only; values are finite in `[0, h]`.
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
#[inline(always)]
fn win_note(base: &mut usize, range: Option<(f32, f32)>, h: usize) {
  match range {
    Some((y0, y1)) => {
      if y1 > y0 {
        let c_y0 = ((((y0 * 256.0 + 0.5) as i32) >> 8).max(0) as usize).min(h.saturating_sub(1));
        *base = (*base).min(c_y0);
      }
    }
    None => *base = 0,
  }
}

/// Fast branchless clamp into `[0.0, hi]` for non-negative finite `hi`.
/// Maps NaN to `0.0` (safe finite output) and compiles to `maxss` + `minss`
/// on x86_64 and `fmaxnm` + `fcmp` + `fcsel` (without sNaN self-canonicalizing
/// `fminnm` ops) on aarch64.
#[inline(always)]
fn clamp_0_hi(v: f32, hi: f32) -> f32 {
  let v = if v > 0.0 { v } else { 0.0 };
  if v < hi { v } else { hi }
}

/// Clamps a DDA column estimate into the contour's proven `[lo, hi]` x-range
/// (NaN maps to `lo`). Identity for every in-range value, so it only ever acts on
/// accumulated `f32` rounding drift; it makes the in-bounds deposit preconditions
/// hold for ALL `Limits` (any `w, h < 2^23`) instead of only measured defaults.
#[inline(always)]
fn clamp_x(v: f32, lo: f32, hi: f32) -> f32 {
  let v = if v >= lo { v } else { lo };
  if v <= hi {
    v
  } else {
    hi
  }
}

/// Exact `(c.ceil() as usize, c.ceil())` for `c` already proven finite and in
/// `[0.0, (1 << 23) as f32]`.
///
/// # Safety
/// `c` must be finite and in `[0.0, 2^23]` (the `to_int_unchecked` domain).
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn ceil_clamped_nonneg(c: f32) -> (usize, f32) {
  #[cfg(all(target_arch = "aarch64", feature = "std"))]
  {
    let cf = c.ceil();
    // SAFETY: caller guarantees `c` finite in `[0.0, 2^23]`, so `cf` is an exact integer in `[0.0, 2^23]`.
    let ci = unsafe { cf.to_int_unchecked::<i32>() };
    (ci as usize, cf)
  }
  #[cfg(not(all(target_arch = "aarch64", feature = "std")))]
  {
    // SAFETY: caller guarantees `c` finite in `[0.0, 2^23]` (fits `i32`).
    let i = unsafe { c.to_int_unchecked::<i32>() };
    let fi = i as f32;
    let ci = i + i32::from(c > fi);
    (ci as usize, ci as f32)
  }
}

impl Rasterizer {
  pub fn new(w: usize, h: usize) -> Self {
    // Row stride is w+1: edges that land exactly on x == w deposit their
    // delta into the row's own slack slot instead of leaking into the
    // next row's first pixel (which would corrupt its winding).
    Rasterizer {
      w,
      h,
      acc: Accumulator::new_zeroed((w + 1).saturating_mul(h).saturating_add(1)),
      min_y: usize::MAX,
      max_y: 0,
      rows: vec![ROW_EMPTY; h],
      cov: vec![0; w],
      i16_active: false,
      i16_runs: 0,
      y_base: 0,
    }
  }

  fn stride(&self) -> usize {
    self.w + 1
  }

  /// Re-targets a pooled rasterizer to new dimensions, reusing the
  /// allocations. Callers must hand back rasterizers in the reset state
  /// (acc all-zero, rows all ROW_EMPTY) — then only growth needs filling.
  pub fn reshape(&mut self, w: usize, h: usize) {
    let need = (w + 1).saturating_mul(h).saturating_add(1);
    if self.acc.len() < need {
      self.acc.resize_zeroed(need);
    }
    if self.rows.len() < h {
      self.rows.resize(h, ROW_EMPTY);
    }
    if self.cov.len() < w {
      self.cov.resize(w, 0);
    }
    self.w = w;
    self.h = h;
    self.min_y = usize::MAX;
    self.max_y = 0;
    self.i16_active = false;
    self.i16_runs = 0;
  }

  /// Promotes active `Q7.8` `i16` accumulator rows to `f32` in-place (descending
  /// index order so writing `f32[idx]` and zeroing `i16[idx]` never clobbers
  /// unread `i16` slots or already-written `f32` slots). Used only when a
  /// multi-call `fill_contours` sequence exceeds `MAX_I16_PTS` or adds an
  /// out-of-bounds contour.
  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
  #[cold]
  #[inline(never)]
  fn promote_i16_to_f32(&mut self) {
    if !self.i16_active {
      return;
    }
    // Move the row window back to absolute rows so the in-place widening
    // below keeps its original (absolute-index) aliasing proof.
    self.rebase_i16(0);
    if self.min_y <= self.max_y {
      let stride = self.stride();
      let acc_len = self.acc.len();
      if let Some(acc_f32) = self.acc.get_mut(0..acc_len) {
        let base_f32 = acc_f32.as_mut_ptr();
        let base_i16 = base_f32.cast::<i16>();
        let y_hi = self.max_y.min(self.h.saturating_sub(1));
        for y in (self.min_y..=y_hi).rev() {
          let Some(&(rx0, rx1)) = self.rows.get(y) else {
            continue;
          };
          if rx0 == ROW_EMPTY.0 {
            continue;
          }
          let x0 = rx0 as usize;
          let x1 = (rx1 as usize + 2).min(stride);
          let lo = y.saturating_mul(stride).saturating_add(x0);
          let hi = y.saturating_mul(stride).saturating_add(x1).min(acc_len);
          for idx in (lo..hi).rev() {
            // SAFETY: `idx < acc_len`; iterating `idx` strictly descending means
            // `4 * idx2 >= 4 * (idx + 1) > 2 * idx + 2` for every earlier write
            // `idx2 > idx`, so `base_i16.add(idx)` is untouched and zeroing it
            // leaves untouched `f32` slots (`idx / 2`) zero.
            #[allow(unsafe_code)]
            unsafe {
              let v = *base_i16.add(idx);
              if idx > 0 {
                *base_i16.add(idx) = 0;
              }
              *base_f32.add(idx) = (v as f32) * (1.0 / 256.0);
            }
          }
        }
      }
    }
    self.i16_active = false;
    self.i16_runs = 0;
  }

  pub fn reset(&mut self) {
    if self.min_y <= self.max_y {
      let stride = self.stride();
      let y_hi = self.max_y.min(self.h.saturating_sub(1));
      if self.i16_active {
        let need_i16 = stride.saturating_mul(self.h).saturating_add(1);
        let y_base = self.y_base;
        if let Some(acc_i16) = self.acc.get_mut_i16(need_i16) {
          for y in self.min_y..=y_hi {
            let Some(&(rx0, rx1)) = self.rows.get(y) else {
              continue;
            };
            if rx0 == ROW_EMPTY.0 {
              continue;
            }
            let x0 = rx0 as usize;
            let x1 = (rx1 as usize + 2).min(stride);
            let row = y.saturating_sub(y_base) * stride;
            let lo = row + x0;
            let hi = (row + x1).min(acc_i16.len());
            if let Some(slice) = acc_i16.get_mut(lo..hi) {
              slice.fill(0);
            }
            if let Some(slot) = self.rows.get_mut(y) {
              *slot = ROW_EMPTY;
            }
          }
        }
      } else {
        for y in self.min_y..=y_hi {
          let Some(&(rx0, rx1)) = self.rows.get(y) else {
            continue;
          };
          if rx0 == ROW_EMPTY.0 {
            continue;
          }
          let x0 = rx0 as usize;
          let x1 = (rx1 as usize + 2).min(stride); // +1 spill, +1 exclusive
          let lo = y * stride + x0;
          let hi = (y * stride + x1).min(self.acc.len());
          if let Some(slice) = self.acc.get_mut(lo..hi) {
            slice.fill(0.0);
          }
          if let Some(slot) = self.rows.get_mut(y) {
            *slot = ROW_EMPTY;
          }
        }
      }
    }
    self.min_y = usize::MAX;
    self.max_y = 0;
    self.i16_active = false;
    self.i16_runs = 0;
    self.y_base = 0;
  }

  /// Lowers the `i16` row window start to `new_base` (no-op if not lower),
  /// moving the stored rows up by `(y_base - new_base)` rows and zeroing the
  /// vacated prefix. Safe code only; all indices are bounds-checked.
  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
  #[cold]
  #[inline(never)]
  fn rebase_i16(&mut self, new_base: usize) {
    if new_base >= self.y_base {
      return;
    }
    if !self.i16_active || self.min_y > self.max_y || self.h == 0 {
      self.y_base = new_base;
      return;
    }
    let stride = self.stride();
    let need_i16 = stride.saturating_mul(self.h).saturating_add(1);
    let shift = (self.y_base - new_base).saturating_mul(stride);
    // Stored rows are `min_y..=max_y` (all `>= y_base`, `< h`), i.e. window
    // indices `< (max_y + 1 - y_base) * stride`, plus the trailing slack slot.
    let end = (self.max_y.min(self.h - 1) + 1).saturating_sub(self.y_base).saturating_mul(stride).saturating_add(1);
    if let Some(acc_i16) = self.acc.get_mut_i16(need_i16) {
      if end.saturating_add(shift) <= acc_i16.len() {
        acc_i16.copy_within(0..end, shift);
        if let Some(vacated) = acc_i16.get_mut(..shift.min(end)) {
          vacated.fill(0);
        }
        self.y_base = new_base;
      }
    }
  }

  pub fn fill_contours(&mut self, contours: &[Contour]) {
    self.fill_contours_translated(contours, 0.0, 0.0);
  }

  pub fn fill_contours_translated(&mut self, contours: &[Contour], tx: f32, ty: f32) {
    #[cfg(target_arch = "x86_64")]
    {
      if crate::simd::use_avx2() {
        // SAFETY: `crate::simd::use_avx2()` verifies AVX2 support via CPUID.
        // Only `avx2` (no `fma`) is enabled so IEEE-754 rounding is bit-exact.
        #[allow(unsafe_code)]
        unsafe {
          self.fill_contours_translated_avx2(contours, tx, ty);
        }
      } else {
        self.fill_contours_translated_f32(contours, tx, ty);
      }
      return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    self.fill_contours_translated_inner::<false>(contours, tx, ty);
  }

  #[cfg(target_arch = "x86_64")]
  #[target_feature(enable = "avx2")]
  fn fill_contours_translated_avx2(&mut self, contours: &[Contour], tx: f32, ty: f32) {
    self.fill_contours_translated_inner::<true>(contours, tx, ty);
  }

  #[inline(always)]
  fn fill_contours_translated_inner<const AVX2_ROUND: bool>(&mut self, contours: &[Contour], tx: f32, ty: f32) {
    let w = self.w;
    let h = self.h;
    if h == 0 || w >= (1 << 23) || h >= (1 << 23) || !(tx.is_finite() && ty.is_finite()) {
      return;
    }
    let stride = w + 1;
    #[allow(unused_variables)]
    let Some(need_acc) = stride.checked_mul(h).and_then(|n| n.checked_add(1)) else {
      return;
    };
    if self.rows.len() < h {
      return;
    }
    #[allow(unused_variables)]
    let wmax = w as f32;
    #[allow(unused_variables)]
    let hmax = h as f32;
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
    {
      #[cfg(target_arch = "x86_64")]
      let allow_i16 = AVX2_ROUND;
      #[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
      let allow_i16 = true;
      if allow_i16 {
        let total_pts: usize = contours.iter().map(|c| if c.points.len() >= 3 { c.points.len() } else { 0 }).sum();
        if total_pts == 0 {
          return;
        }
        if w >= 4 && w < (1 << 14) && h < (1 << 14) && (self.min_y > self.max_y || self.i16_active) {
          let existing_runs = if self.i16_active { self.i16_runs } else { 0 };
          let mut cached_ranges: [core::mem::MaybeUninit<Option<(f32, f32)>>; 128] = [const { core::mem::MaybeUninit::uninit() }; 128];
          let mut have_cached_ranges = false;
          // Lowest first deposited row over all contours (`0` once any contour is
          // clipped, since clipped contours track their own rows in `0..h`).
          #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
          let mut win_base = h;
          let new_runs = if existing_runs.saturating_add(total_pts / 2) <= MAX_I16_RUNS {
            total_pts / 2
          } else {
            // Fused SIMD pass: computes both contour in-bounds y-range and an exact
            // upper bound on monotone y-runs (`up_starts + 1 >= max_band_down_runs`),
            // plus O(1) per-contour y-band difference accumulation when total runs
            // across all contours exceed `MAX_I16_RUNS`, avoiding scalar `max_band_down_runs`
            // AND the second vertex walk.
            let can_cache = contours.len() <= 128;
            let mut total_up_runs = 0usize;
            let mut all_finite = true;
            let inv_h = 64.0 / hmax;
            let mut band_diff = [0i32; 65];
            let mut use_bands = false;
            for (ci, contour) in contours.iter().enumerate() {
              let pts = contour.points.as_slice();
              if pts.len() < 3 {
                if can_cache {
                  cached_ranges[ci].write(None);
                }
                continue;
              }
              let (range, y0, y1, finite, up_starts) = contour_inbounds_y_range_and_runs::<AVX2_ROUND>(pts, tx, ty, wmax - 1.0, hmax);
              if can_cache {
                cached_ranges[ci].write(range);
              }
              #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
              win_note(&mut win_base, range, h);
              if !finite {
                all_finite = false;
                break;
              }
              let r = up_starts + 1;
              if y1 > 0.0 && y0 < hmax {
                total_up_runs = total_up_runs.saturating_add(r);
                let b0 = (((y0 - 1.0).max(0.0) * inv_h) as usize).min(63);
                let b1 = ((((y1 + 1.0).min(hmax) * inv_h) as usize) + 1).min(63);
                let ri = r.min(i32::MAX as usize) as i32;
                band_diff[b0] = band_diff[b0].saturating_add(ri);
                band_diff[b1 + 1] = band_diff[b1 + 1].saturating_sub(ri);
                use_bands = true;
              }
            }
            if all_finite {
              have_cached_ranges = can_cache;
            }
            if all_finite && existing_runs.saturating_add(total_up_runs) <= MAX_I16_RUNS {
              total_up_runs
            } else if all_finite && use_bands {
              let mut cur = 0i32;
              let mut band_mx = 0i32;
              for &d in &band_diff[..64] {
                cur = cur.saturating_add(d);
                band_mx = band_mx.max(cur);
              }
              let band_runs = band_mx.max(0) as usize;
              if existing_runs.saturating_add(band_runs) <= MAX_I16_RUNS {
                band_runs
              } else {
                max_band_down_runs(contours, ty, h)
              }
            } else {
              max_band_down_runs(contours, ty, h)
            }
          };
          if existing_runs.saturating_add(new_runs) <= MAX_I16_RUNS {
            // Row window: pack this accumulation at the start of the buffer.
            #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
            {
              if contours.len() <= 128 && !have_cached_ranges {
                for (ci, contour) in contours.iter().enumerate() {
                  let pts = contour.points.as_slice();
                  let range = if pts.len() < 3 { None } else { contour_inbounds_y_range::<AVX2_ROUND>(pts, tx, ty, wmax - 1.0, hmax) };
                  cached_ranges[ci].write(range);
                  if pts.len() >= 3 {
                    win_note(&mut win_base, range, h);
                  }
                }
                have_cached_ranges = true;
              }
              // Without per-contour ranges (> 128 contours) keep absolute rows.
              let base = if have_cached_ranges { win_base.min(h - 1).saturating_sub(1) } else { 0 };
              if self.min_y > self.max_y {
                self.y_base = base;
              } else if base < self.y_base {
                self.rebase_i16(base);
              }
            }
            let y_base = self.y_base;
            if let Some(acc_i16) = self.acc.get_mut_i16(need_acc) {
              let acc_ptr_i16 = acc_i16.as_mut_ptr();
              let rows_ptr = self.rows.as_mut_ptr();
              let mut min_y = self.min_y;
              let mut max_y = self.max_y;
              // SAFETY: `w >= 4`, `w, h < 16384`, `rows_ptr` has `>= h` entries,
              // and `acc_ptr_i16` has `>= (w + 1) * h + 1` entries (`need_acc`).
              // `existing_runs + new_runs <= MAX_I16_RUNS = 125` guarantees
              // `|sum| <= 125 * 256 = 32000 < i16::MAX` for both inbounds and clipped contours.
              // When `have_cached_ranges` is true, `contours.len() <= 128` and every index
              // `0..contours.len()` was initialized in `cached_ranges`.
              #[allow(unsafe_code)]
              unsafe {
                for (ci, contour) in contours.iter().enumerate() {
                  let pts = contour.points.as_slice();
                  if pts.len() < 3 {
                    continue;
                  }
                  let inbounds = if have_cached_ranges {
                    cached_ranges[ci].assume_init()
                  } else {
                    contour_inbounds_y_range::<AVX2_ROUND>(pts, tx, ty, wmax - 1.0, hmax)
                  };
                  if let Some((y0, y1)) = inbounds {
                    if y1 > y0 {
                      let min_y_fp = (y0 * 256.0 + 0.5).to_int_unchecked::<i32>();
                      let max_y_fp = (y1 * 256.0 + 0.5).to_int_unchecked::<i32>();
                      let c_y0 = ((min_y_fp >> 8) as usize).min(h - 1);
                      let c_y1 = (((max_y_fp + 255) >> 8) as usize).min(h).saturating_sub(1);
                      min_y = min_y.min(c_y0);
                      max_y = max_y.max(c_y1);
                      #[cfg(target_arch = "aarch64")]
                      if tx == 0.0 && ty == 0.0 {
                        fill_contour_inbounds_i16::<false>(pts, 0.0, 0.0, acc_ptr_i16, rows_ptr, stride, h, y_base);
                      } else {
                        fill_contour_inbounds_i16::<true>(pts, tx, ty, acc_ptr_i16, rows_ptr, stride, h, y_base);
                      }
                      #[cfg(target_arch = "x86_64")]
                      if tx == 0.0 && ty == 0.0 {
                        fill_contour_inbounds_i16_avx2::<false>(pts, 0.0, 0.0, acc_ptr_i16, rows_ptr, stride, h);
                      } else {
                        fill_contour_inbounds_i16_avx2::<true>(pts, tx, ty, acc_ptr_i16, rows_ptr, stride, h);
                      }
                      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                      if tx == 0.0 && ty == 0.0 {
                        fill_contour_inbounds_i16_wasm::<false>(pts, 0.0, 0.0, acc_ptr_i16, rows_ptr, stride, h);
                      } else {
                        fill_contour_inbounds_i16_wasm::<true>(pts, tx, ty, acc_ptr_i16, rows_ptr, stride, h);
                      }
                      #[cfg(target_arch = "arm")]
                      if tx == 0.0 && ty == 0.0 {
                        fill_contour_inbounds_i16_arm32::<false>(pts, 0.0, 0.0, acc_ptr_i16, rows_ptr, stride, h, y_base);
                      } else {
                        fill_contour_inbounds_i16_arm32::<true>(pts, tx, ty, acc_ptr_i16, rows_ptr, stride, h, y_base);
                      }
                    }
                  } else {
                    fill_contour_clipped_i16(pts, tx, ty, acc_ptr_i16, rows_ptr, stride, w, h, wmax, hmax, &mut min_y, &mut max_y, y_base);
                  }
                }
              }
              self.min_y = min_y;
              self.max_y = max_y;
              self.i16_active = true;
              self.i16_runs = existing_runs + new_runs;
              return;
            }
          }
        }
        if self.i16_active {
          self.promote_i16_to_f32();
        }
      }
    }
    self.fill_contours_translated_f32(contours, tx, ty);
  }

  #[cold]
  #[inline(never)]
  fn fill_contours_translated_f32(&mut self, contours: &[Contour], tx: f32, ty: f32) {
    let w = self.w;
    let h = self.h;
    if h == 0 || w >= (1 << 23) || h >= (1 << 23) || !(tx.is_finite() && ty.is_finite()) {
      return;
    }
    let stride = w + 1;
    #[allow(unused_variables)]
    let Some(need_acc) = stride.checked_mul(h).and_then(|n| n.checked_add(1)) else {
      return;
    };
    if self.rows.len() < h {
      return;
    }
    #[allow(unused_variables)]
    let wmax = w as f32;
    #[allow(unused_variables)]
    let hmax = h as f32;
    let Some(acc_slice) = self.acc.get_mut(0..need_acc) else {
      return;
    };
    let rows_ptr = self.rows.as_mut_ptr();
    let acc_ptr = acc_slice.as_mut_ptr();
    let mut min_y = self.min_y;
    let mut max_y = self.max_y;
    // SAFETY: Validated once up front: `rows_ptr` has `>= h` entries, `acc_ptr`
    // has `>= (w + 1) * h + 1` entries, and `w, h < 2^23` (exact `f32`).
    // Every `y ∈ y_start..y_limit` satisfies `y < h`, so `rows_ptr.add(y)` is
    // in bounds and `acc_ptr.add(y * stride)` has `>= stride + 1 == w + 2`
    // writable floats (`0..=w+1`).
    #[allow(unsafe_code)]
    unsafe {
      for contour in contours {
        let pts = contour.points.as_slice();
        let Some(&first_pt) = pts.first() else {
          continue;
        };
        if pts.len() < 3 {
          continue;
        }
        if wmax >= 4.0 {
          if let Some((cy0, cy1)) = contour_inbounds_y_range::<false>(pts, tx, ty, wmax - 1.0, hmax) {
            if cy1 > cy0 {
              let c_y0 = (cy0.to_int_unchecked::<i32>() as usize).min(h - 1);
              let (c_y1_end, _) = ceil_clamped_nonneg(cy1);
              let c_y1 = c_y1_end.min(h).saturating_sub(1);
              min_y = min_y.min(c_y0);
              max_y = max_y.max(c_y1);
              fill_contour_inbounds::<false>(pts, tx, ty, acc_ptr, rows_ptr, stride, h);
            }
            continue;
          }
        }
        let f0x = first_pt.x + tx;
        let f0y = first_pt.y + ty;
        let f0_ok = f0x.is_finite() && f0y.is_finite();
        let mut px = f0x;
        let mut py = f0y;
        let mut prev_ok = f0_ok;
        let len = pts.len();
        for idx in 1..=len {
          let (nx, ny, cur_ok) = if let Some(&pt) = pts.get(idx) {
            let x = pt.x + tx;
            let y = pt.y + ty;
            (x, y, x.is_finite() && y.is_finite())
          } else {
            (f0x, f0y, f0_ok)
          };
          if prev_ok && cur_ok && (py - ny).abs() > 1e-9 {
            let (dir, p0x, p0y, p1x, p1y) = if py < ny { (1.0f32, px, py, nx, ny) } else { (-1.0f32, nx, ny, px, py) };
            if p0y < hmax && p1y > 0.0 {
              let y0c = if p0y > 0.0 { p0y } else { 0.0 };
              let y_start = y0c.to_int_unchecked::<i32>() as usize;
              let y1c = if p1y < hmax { p1y } else { hmax };
              let (y_end, _) = ceil_clamped_nonneg(y1c);
              let y_limit = y_end.min(h);
              if y_start < y_limit {
                min_y = min_y.min(y_start);
                max_y = max_y.max(y_limit - 1);
                let mut row_ptr = acc_ptr.add(y_start * stride);
                let mut meta_ptr = rows_ptr.add(y_start);
                if y_start + 1 == y_limit && p0y >= 0.0 && p1y <= hmax {
                  let dy = p1y - p0y;
                  draw_line_row_scalar::<false>(row_ptr, &mut *meta_ptr, p0x, p1x, dy * dir, wmax);
                } else if y_start + 2 == y_limit && p0y >= 0.0 && p1y <= hmax {
                  #[cfg(all(target_arch = "aarch64", feature = "std"))]
                  let dxdy = (p1x - p0x) * fast_recip_pos(p1y - p0y);
                  #[cfg(not(all(target_arch = "aarch64", feature = "std")))]
                  let dxdy = (p1x - p0x) / (p1y - p0y);
                  let y_mid = ((y_start + 1) as i32) as f32;
                  let dy0 = y_mid - p0y;
                  let x_mid = p0x + dxdy * dy0;
                  if dy0 > 0.0 {
                    draw_line_row_scalar::<false>(row_ptr, &mut *meta_ptr, p0x, x_mid, dy0 * dir, wmax);
                  }
                  let dy1 = p1y - y_mid;
                  if dy1 > 0.0 {
                    draw_line_row_scalar::<false>(row_ptr.add(stride), &mut *meta_ptr.add(1), x_mid, p1x, dy1 * dir, wmax);
                  }
                } else {
                  let dxdy = (p1x - p0x) / (p1y - p0y);
                  let mut x = p0x;
                  if p0y < 0.0 {
                    x -= p0y * dxdy;
                  }
                  let meta_end = rows_ptr.add(y_limit);
                  let mut yf = (y_start as i32) as f32;
                  let abs_dxdy = dxdy.abs();
                  if y_start + 2 < y_limit
                    && wmax >= 4.0
                    && p0y >= 0.0
                    && p1y <= hmax
                    && p0x >= 0.5
                    && p0x <= wmax - 1.0
                    && p1x >= 0.5
                    && p1x <= wmax - 1.0
                  {
                    let dy0 = (yf + 1.0) - p0y;
                    if dy0 > 0.0 {
                      let xnext = x + dxdy * dy0;
                      draw_line_row_scalar::<false>(row_ptr, &mut *meta_ptr, x, xnext, dy0 * dir, wmax);
                      x = xnext;
                    }
                    row_ptr = row_ptr.add(stride);
                    meta_ptr = meta_ptr.add(1);
                    let inner_end = meta_end.sub(1);
                    if abs_dxdy == 0.0 {
                      let x0floor = floor_nonneg_fast::<false>(x);
                      let x0i = x.to_int_unchecked::<i32>() as usize;
                      let x1i = x0i + usize::from(x > x0floor);
                      let x0i_u32 = x0i as u32;
                      let x1i_u32 = x1i as u32;
                      let xmf = clamp_0_hi(x - x0floor, 1.0);
                      let right = dir * xmf;
                      let left = dir - right;
                      while meta_ptr < inner_end {
                        (*meta_ptr).0 = (*meta_ptr).0.min(x0i_u32);
                        (*meta_ptr).1 = (*meta_ptr).1.max(x1i_u32);
                        let p0 = row_ptr.add(x0i);
                        *p0 += left;
                        *p0.add(1) += right;
                        row_ptr = row_ptr.add(stride);
                        meta_ptr = meta_ptr.add(1);
                      }
                    } else if abs_dxdy <= 1.0 {
                      let mut xm = x + 0.5 * dxdy;
                      while meta_ptr < inner_end {
                        // Drift guard: `xc ∈ [0.5, w - 1]` for any `w < 2^23`.
                        let xc = clamp_x(xm, 0.5, wmax - 1.0);
                        let xmf = floor_nonneg_fast::<false>(xc);
                        let xi = xc.to_int_unchecked::<i32>() as usize;
                        (*meta_ptr).0 = (*meta_ptr).0.min(xi as u32);
                        (*meta_ptr).1 = (*meta_ptr).1.max((xi + 1) as u32);
                        let right = dir * (xc - xmf);
                        let p0 = row_ptr.add(xi);
                        *p0 += dir - right;
                        *p0.add(1) += right;
                        xm += dxdy;
                        row_ptr = row_ptr.add(stride);
                        meta_ptr = meta_ptr.add(1);
                      }
                      x = xm - 0.5 * dxdy;
                    } else {
                      let s = 1.0 / abs_dxdy;
                      let half_s = 0.5 * s;
                      let ds = dir * s;
                      let pos = dxdy > 0.0;
                      while meta_ptr < inner_end {
                        // Drift guard: keeps `x0, x1 ∈ [0.5, w - 1]` for any `w, h < 2^23`.
                        let xnext = clamp_x(x + dxdy, 0.5, wmax - 1.0);
                        let (x0, x1) = if pos { (x, xnext) } else { (xnext, x) };
                        let x0floor = floor_nonneg_fast::<false>(x0);
                        let x0i = x0.to_int_unchecked::<i32>() as usize;
                        if x1 <= x0floor + 2.0 {
                          let x1i = x0i + 2;
                          (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
                          (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
                          let omt = (x0floor + 1.0) - x0;
                          let a0 = half_s * omt * omt;
                          let x1f = x1 - (x0floor + 1.0);
                          let am = half_s * x1f * x1f;
                          let p0 = row_ptr.add(x0i);
                          *p0 += dir * a0;
                          *p0.add(1) += dir * (1.0 - a0 - am);
                          *p0.add(2) += dir * am;
                        } else {
                          let (x1i, x1ceil) = ceil_clamped_nonneg(x1);
                          (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
                          (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
                          draw_line_row_wide_preinv(row_ptr, x0i, x1i, x0, x0floor, x1, x1ceil, dir, s, half_s, ds);
                        }
                        x = xnext;
                        row_ptr = row_ptr.add(stride);
                        meta_ptr = meta_ptr.add(1);
                      }
                    }
                    let y_last = ((y_limit - 1) as i32) as f32;
                    let dy_last = p1y - y_last;
                    if dy_last > 0.0 {
                      let xnext = x + dxdy * dy_last;
                      draw_line_row_scalar::<false>(row_ptr, &mut *meta_ptr, x, xnext, dy_last * dir, wmax);
                    }
                  } else {
                    while meta_ptr < meta_end {
                      let y_lo = if yf > p0y { yf } else { p0y };
                      let y_hi = if yf + 1.0 < p1y { yf + 1.0 } else { p1y };
                      let dy = y_hi - y_lo;
                      yf += 1.0;
                      if dy > 0.0 {
                        let xnext = x + dxdy * dy;
                        let d = dy * dir;
                        draw_line_row_scalar::<false>(row_ptr, &mut *meta_ptr, x, xnext, d, wmax);
                        x = xnext;
                      }
                      row_ptr = row_ptr.add(stride);
                      meta_ptr = meta_ptr.add(1);
                    }
                  }
                }
              }
            }
          }
          px = nx;
          py = ny;
          prev_ok = cur_ok;
        }
      }
    }
    self.min_y = min_y;
    self.max_y = max_y;
  }

  /// Returns `(row_len, data_len, row_cap, data_cap)`: both the exact final
  /// lengths (for zero-realloc exact allocation) and the incremental-growth
  /// capacities (for preserving cache admission and budget accounting).
  pub fn capture_sizes(&self) -> (usize, usize, usize, usize) {
    if self.min_y > self.max_y {
      return (0, 0, 0, 0);
    }
    let mut row_len = 0usize;
    let mut row_cap = 0usize;
    let mut data_len = 0usize;
    let mut data_cap = 0usize;
    for y in self.min_y..=self.max_y.min(self.h.saturating_sub(1)) {
      let Some(&(rx0, rx1)) = self.rows.get(y) else {
        continue;
      };
      if rx0 == ROW_EMPTY.0 {
        continue;
      }
      let x0 = (rx0 as usize).min(self.w.saturating_sub(1));
      let x1 = (rx1 as usize + 1).min(self.w);
      if x1 <= x0 {
        continue;
      }
      row_len += 1;
      if row_len > row_cap {
        row_cap = (row_cap.saturating_mul(2)).max(row_len).max(4);
      }
      data_len = data_len.saturating_add(x1 - x0);
      if data_len > data_cap {
        data_cap = (data_cap.saturating_mul(2)).max(data_len).max(8);
      }
    }
    (row_len, data_len, row_cap, data_cap)
  }

  /// Runs the per-row prefix sum over the touched bounding box and hands
  /// (row, first_column, coverage slice) to `f`. Coverage values 0..=255;
  /// columns outside the slice have zero coverage.
  pub fn sweep(&mut self, rule: FillRule, antialias: bool, mut f: impl FnMut(usize, usize, &[u8])) {
    self.sweep_dyn(rule, antialias, &mut f);
  }

  #[inline(never)]
  fn sweep_dyn(&mut self, rule: FillRule, antialias: bool, f: &mut dyn FnMut(usize, usize, &[u8])) {
    if self.min_y > self.max_y {
      return;
    }
    let stride = self.stride();
    // Split borrow: coverage scratch vs accumulation buffer.
    let mut cov = core::mem::take(&mut self.cov);
    if self.i16_active {
      let need_i16 = stride.saturating_mul(self.h).saturating_add(1);
      let y_base = self.y_base;
      if let Some(acc_i16) = self.acc.get_mut_i16(need_i16) {
        let acc_len = acc_i16.len();
        for y in self.min_y..=self.max_y.min(self.h.saturating_sub(1)) {
          let Some(&(rx0, rx1)) = self.rows.get(y) else {
            continue;
          };
          if rx0 == ROW_EMPTY.0 {
            continue;
          }
          let x0 = (rx0 as usize).min(self.w.saturating_sub(1));
          let x1 = (rx1 as usize + 1).min(self.w);
          if x1 <= x0 {
            continue;
          }
          let row = y.saturating_sub(y_base).saturating_mul(stride);
          let lo = row.saturating_add(x0);
          let clear_x1 = (rx1 as usize + 2).min(stride);
          let clear_hi = row.saturating_add(clear_x1).min(acc_len);
          let Some(acc_row) = acc_i16.get_mut(lo..clear_hi) else {
            continue;
          };
          let coverage_len = x1 - x0;
          let (row, spill) = acc_row.split_at_mut(coverage_len.min(acc_row.len()));
          let Some(cov_slice) = cov.get_mut(..row.len()) else {
            continue;
          };
          sweep_row_i16(row, cov_slice, rule, antialias);
          match spill {
            [] => {}
            [a] => *a = 0,
            [a, b] => {
              *a = 0;
              *b = 0;
            }
            _ => spill.fill(0),
          }
          let filled = cov_slice.len();
          f(y, x0, cov.get(..filled).unwrap_or(&[]));
          if let Some(slot) = self.rows.get_mut(y) {
            *slot = ROW_EMPTY;
          }
        }
      }
      self.cov = cov;
      self.min_y = usize::MAX;
      self.max_y = 0;
      self.i16_active = false;
      self.i16_runs = 0;
      return;
    }
    for y in self.min_y..=self.max_y.min(self.h.saturating_sub(1)) {
      let Some(&(rx0, rx1)) = self.rows.get(y) else {
        continue;
      };
      if rx0 == ROW_EMPTY.0 {
        continue;
      }
      let x0 = (rx0 as usize).min(self.w.saturating_sub(1));
      let x1 = (rx1 as usize + 1).min(self.w); // exclusive
      if x1 <= x0 {
        continue;
      }
      let lo = y.saturating_mul(stride).saturating_add(x0);
      let clear_x1 = (rx1 as usize + 2).min(stride);
      let clear_hi = y.saturating_mul(stride).saturating_add(clear_x1).min(self.acc.len());
      let Some(acc_row) = self.acc.get_mut(lo..clear_hi) else {
        continue;
      };
      let coverage_len = x1 - x0;
      let (row, spill) = acc_row.split_at_mut(coverage_len.min(acc_row.len()));
      let Some(cov_slice) = cov.get_mut(..row.len()) else {
        continue;
      };
      if matches!(rule, FillRule::NonZero) && antialias {
        #[cfg(target_arch = "x86_64")]
        if row.len() >= 16 && crate::simd::use_avx2() {
          // SAFETY: `crate::simd::use_avx2()` verifies AVX2 support via CPUID.
          // `cov_slice.len() == row.len()` (constructed via `cov.get_mut(..row.len())`).
          #[allow(unsafe_code)]
          unsafe {
            sweep_row_nz_aa_avx2(row, cov_slice);
          }
        } else if row.len() >= 8 {
          // SAFETY: SSE2 is architecturally mandatory on x86_64.
          #[allow(unsafe_code)]
          unsafe {
            sweep_row_nz_aa_sse2(row, cov_slice);
          }
        } else {
          sweep_row_nz_aa_scalar(row, cov_slice);
        }
        #[cfg(target_arch = "aarch64")]
        if row.len() >= 4 {
          // SAFETY: NEON is architecturally mandatory on aarch64.
          #[allow(unsafe_code)]
          unsafe {
            sweep_row_nz_aa_neon(row, cov_slice);
          }
        } else {
          sweep_row_nz_aa_scalar(row, cov_slice);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if row.len() >= 4 {
          // SAFETY: `target_feature = "simd128"` is statically verified by cfg.
          #[allow(unsafe_code)]
          unsafe {
            sweep_row_nz_aa_wasm(row, cov_slice);
          }
        } else {
          sweep_row_nz_aa_scalar(row, cov_slice);
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
        sweep_row_nz_aa_scalar(row, cov_slice);
      } else {
        let mut sum = 0.0f32;
        for (dst, src) in cov_slice.iter_mut().zip(row.iter_mut()) {
          let delta = *src;
          *src = 0.0;
          sum += delta;
          let c = match rule {
            FillRule::NonZero => sum.abs().min(1.0),
            FillRule::EvenOdd => {
              let m = sum.rem_euclid(2.0);
              if m > 1.0 {
                2.0 - m
              } else {
                m
              }
            }
          };
          *dst = if antialias {
            (c * 255.0 + 0.5) as u8
          } else if c >= 0.5 {
            255
          } else {
            0
          };
        }
      }
      match spill {
        [] => {}
        [a] => *a = 0.0,
        [a, b] => {
          *a = 0.0;
          *b = 0.0;
        }
        _ => spill.fill(0.0),
      }
      let filled = cov_slice.len();
      f(y, x0, cov.get(..filled).unwrap_or(&[]));
      if let Some(slot) = self.rows.get_mut(y) {
        *slot = ROW_EMPTY;
      }
    }
    self.cov = cov;
    self.min_y = usize::MAX;
    self.max_y = 0;
  }

  /// Zero-copy capture sweep: writes swept coverage bytes directly into
  /// `data_out` and records `(y, x0, len)` in `rows_out`, eliminating the
  /// intermediate `self.cov` write + `extend_from_slice` `memcpy` per row.
  pub fn sweep_into_cov(
    &mut self,
    rule: FillRule,
    antialias: bool,
    rows_out: &mut Vec<(u32, u32, u32)>,
    data_out: &mut Vec<u8>,
    mut f: impl FnMut(usize, usize, &[u8]),
  ) {
    self.sweep_into_cov_dyn(rule, antialias, rows_out, data_out, &mut f);
  }

  #[inline(never)]
  fn sweep_into_cov_dyn(
    &mut self,
    rule: FillRule,
    antialias: bool,
    rows_out: &mut Vec<(u32, u32, u32)>,
    data_out: &mut Vec<u8>,
    f: &mut dyn FnMut(usize, usize, &[u8]),
  ) {
    if self.min_y > self.max_y {
      return;
    }
    let stride = self.stride();
    if self.i16_active {
      let need_i16 = stride.saturating_mul(self.h).saturating_add(1);
      let y_base = self.y_base;
      if let Some(acc_i16) = self.acc.get_mut_i16(need_i16) {
        let acc_len = acc_i16.len();
        for y in self.min_y..=self.max_y.min(self.h.saturating_sub(1)) {
          let Some(&(rx0, rx1)) = self.rows.get(y) else {
            continue;
          };
          if rx0 == ROW_EMPTY.0 {
            continue;
          }
          let x0 = (rx0 as usize).min(self.w.saturating_sub(1));
          let x1 = (rx1 as usize + 1).min(self.w);
          if x1 <= x0 {
            continue;
          }
          let row = y.saturating_sub(y_base).saturating_mul(stride);
          let lo = row.saturating_add(x0);
          let clear_x1 = (rx1 as usize + 2).min(stride);
          let clear_hi = row.saturating_add(clear_x1).min(acc_len);
          let Some(acc_row) = acc_i16.get_mut(lo..clear_hi) else {
            continue;
          };
          let coverage_len = x1 - x0;
          let (row, spill) = acc_row.split_at_mut(coverage_len.min(acc_row.len()));
          let len = row.len();
          let base = data_out.len();
          data_out.reserve(len);
          // SAFETY: `data_out.reserve(len)` guarantees `[base, base + len)` is writable,
          // and every byte in `cov_slice` is written by `sweep_row_i16` before `set_len`.
          #[allow(unsafe_code)]
          unsafe {
            let cov_slice = core::slice::from_raw_parts_mut(data_out.as_mut_ptr().add(base), len);
            sweep_row_i16(row, cov_slice, rule, antialias);
            data_out.set_len(base + len);
          }
          match spill {
            [] => {}
            [a] => *a = 0,
            [a, b] => {
              *a = 0;
              *b = 0;
            }
            _ => spill.fill(0),
          }
          rows_out.push((y as u32, x0 as u32, len as u32));
          if let Some(cov_row) = data_out.get(base..base + len) {
            f(y, x0, cov_row);
          }
          if let Some(slot) = self.rows.get_mut(y) {
            *slot = ROW_EMPTY;
          }
        }
      }
      self.min_y = usize::MAX;
      self.max_y = 0;
      self.i16_active = false;
      self.i16_runs = 0;
      return;
    }
    for y in self.min_y..=self.max_y.min(self.h.saturating_sub(1)) {
      let Some(&(rx0, rx1)) = self.rows.get(y) else {
        continue;
      };
      if rx0 == ROW_EMPTY.0 {
        continue;
      }
      let x0 = (rx0 as usize).min(self.w.saturating_sub(1));
      let x1 = (rx1 as usize + 1).min(self.w);
      if x1 <= x0 {
        continue;
      }
      let lo = y.saturating_mul(stride).saturating_add(x0);
      let clear_x1 = (rx1 as usize + 2).min(stride);
      let clear_hi = y.saturating_mul(stride).saturating_add(clear_x1).min(self.acc.len());
      let Some(acc_row) = self.acc.get_mut(lo..clear_hi) else {
        continue;
      };
      let coverage_len = x1 - x0;
      let (row, spill) = acc_row.split_at_mut(coverage_len.min(acc_row.len()));
      let len = row.len();
      let base = data_out.len();
      data_out.reserve(len);
      // SAFETY: `data_out.reserve(len)` guarantees `[base, base + len)` is writable,
      // and every byte in `cov_slice` is written by the sweep before `set_len`.
      #[allow(unsafe_code)]
      unsafe {
        let cov_slice = core::slice::from_raw_parts_mut(data_out.as_mut_ptr().add(base), len);
        if matches!(rule, FillRule::NonZero) && antialias {
          #[cfg(target_arch = "x86_64")]
          if len >= 16 && crate::simd::use_avx2() {
            sweep_row_nz_aa_avx2(row, cov_slice);
          } else if len >= 8 {
            sweep_row_nz_aa_sse2(row, cov_slice);
          } else {
            sweep_row_nz_aa_scalar(row, cov_slice);
          }
          #[cfg(target_arch = "aarch64")]
          if len >= 4 {
            sweep_row_nz_aa_neon(row, cov_slice);
          } else {
            sweep_row_nz_aa_scalar(row, cov_slice);
          }
          #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
          if len >= 4 {
            sweep_row_nz_aa_wasm(row, cov_slice);
          } else {
            sweep_row_nz_aa_scalar(row, cov_slice);
          }
          #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
          sweep_row_nz_aa_scalar(row, cov_slice);
        } else {
          let mut sum = 0.0f32;
          for (dst, src) in cov_slice.iter_mut().zip(row.iter_mut()) {
            let delta = *src;
            *src = 0.0;
            sum += delta;
            let c = match rule {
              FillRule::NonZero => sum.abs().min(1.0),
              FillRule::EvenOdd => {
                let m = sum.rem_euclid(2.0);
                if m > 1.0 { 2.0 - m } else { m }
              }
            };
            *dst = if antialias {
              (c * 255.0 + 0.5) as u8
            } else if c >= 0.5 {
              255
            } else {
              0
            };
          }
        }
        data_out.set_len(base + len);
      }
      match spill {
        [] => {}
        [a] => *a = 0.0,
        [a, b] => {
          *a = 0.0;
          *b = 0.0;
        }
        _ => spill.fill(0.0),
      }
      rows_out.push((y as u32, x0 as u32, len as u32));
      if let Some(cov_row) = data_out.get(base..base + len) {
        f(y, x0, cov_row);
      }
      if let Some(slot) = self.rows.get_mut(y) {
        *slot = ROW_EMPTY;
      }
    }
    self.min_y = usize::MAX;
    self.max_y = 0;
  }

  /// Fused `(NonZero, antialias)` sweep + radial gradient fill (+ optional
  /// coverage capture) on ARM64: evaluates coverage and radial LUT blending in
  /// one NEON pass without writing/scanning `self.cov`. Returns `Some(bounds)`
  /// when handled, or `None` on non-finite/degenerate gradient transforms.
  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
  #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
  #[allow(clippy::too_many_arguments)]
  pub fn sweep_and_fill_radial_nz_aa<const TRACK_ROWS: bool, const CAPTURE: bool>(
    &mut self,
    pixels: &mut [u32],
    h: usize,
    lut: &[u32; 1024],
    lut_opaque: bool,
    inv_a: f32,
    inv_b: f32,
    inv_c: f32,
    inv_d: f32,
    inv_tx: f32,
    inv_ty: f32,
    sx: f32,
    sy: f32,
    inv_r: f32,
    rows_out: &mut Vec<(u32, u32, u32)>,
    data_out: &mut Vec<u8>,
    mut on_row: impl FnMut(usize, usize, usize),
  ) -> Option<(usize, usize, usize, usize)> {
    let on_row_dyn: Option<&mut dyn FnMut(usize, usize, usize)> = if TRACK_ROWS { Some(&mut on_row) } else { None };
    self.sweep_and_fill_radial_nz_aa_inner(
      pixels, h, lut, lut_opaque, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, sx, sy, inv_r, CAPTURE, rows_out, data_out, on_row_dyn,
    )
  }

  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
  #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn sweep_and_fill_radial_nz_aa_inner(
    &mut self,
    pixels: &mut [u32],
    h: usize,
    lut: &[u32; 1024],
    lut_opaque: bool,
    inv_a: f32,
    inv_b: f32,
    inv_c: f32,
    inv_d: f32,
    inv_tx: f32,
    inv_ty: f32,
    sx: f32,
    sy: f32,
    inv_r: f32,
    capture: bool,
    rows_out: &mut Vec<(u32, u32, u32)>,
    data_out: &mut Vec<u8>,
    on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
  ) -> Option<(usize, usize, usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if !self.i16_active || !crate::simd::use_avx2() {
      return None;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if !self.i16_active {
      return None;
    }
    if self.min_y > self.max_y || self.w == 0 || h == 0 {
      return Some((usize::MAX, 0, usize::MAX, 0));
    }
    let w = self.w;
    let h_lim = h.min(pixels.len() / w).min(self.h);
    if h_lim == 0 {
      return Some((usize::MAX, 0, usize::MAX, 0));
    }
    let k_scale = inv_r * 1023.0;
    if !(inv_r > 1e-15 && inv_r < 1e15 && k_scale < 1e12) {
      return None;
    }
    let bx = (inv_tx.abs() + sx.abs() + (w as f32) * inv_a.abs() + (h_lim as f32) * inv_c.abs()) * k_scale;
    let by = (inv_ty.abs() + sy.abs() + (w as f32) * inv_b.abs() + (h_lim as f32) * inv_d.abs()) * k_scale;
    if !(bx < 1e15 && by < 1e15) {
      return None;
    }
    let stride = self.stride();
    let y_start = self.min_y;
    let y_end = self.max_y.min(h_lim.saturating_sub(1));
    if y_start > y_end {
      self.reset();
      return Some((usize::MAX, 0, usize::MAX, 0));
    }
    #[cfg(target_arch = "x86_64")]
    let bounds = {
      let need_i16 = stride.saturating_mul(self.h).saturating_add(1);
      let acc_i16 = self.acc.get_mut_i16(need_i16)?;
      // SAFETY: `use_avx2()` verified above; `use_avx512()` verified before AVX-512 dispatch.
      #[allow(unsafe_code)]
      unsafe {
        if crate::simd::use_avx512() {
          sweep_and_fill_radial_rows_i16_avx512(
            acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, lut, lut_opaque, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, sx, sy, inv_r, capture, rows_out, data_out, on_row,
          )?
        } else {
          sweep_and_fill_radial_rows_i16_avx2(
            acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, lut, lut_opaque, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, sx, sy, inv_r, capture, rows_out, data_out, on_row,
          )?
        }
      }
    };
    #[cfg(target_arch = "aarch64")]
    let bounds = if self.i16_active {
      let need_i16 = stride.saturating_mul(self.h).saturating_add(1);
      let acc_i16 = self.acc.get_mut_i16(need_i16)?;
      // SAFETY: NEON is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        sweep_and_fill_radial_rows_i16_neon(
          acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, lut, lut_opaque, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, sx, sy, inv_r, capture, rows_out, data_out, on_row, self.y_base,
        )
      }
    } else {
      let acc_len = self.acc.len();
      let acc_slice = self.acc.get_mut(0..acc_len)?;
      // SAFETY: NEON is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        sweep_and_fill_radial_rows_neon(
          acc_slice, &mut self.rows, pixels, w, stride, y_start, y_end, lut, lut_opaque, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, sx, sy, inv_r, capture, rows_out, data_out, on_row,
        )
      }
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let bounds = {
      let need_i16 = stride.saturating_mul(self.h).saturating_add(1);
      let acc_i16 = self.acc.get_mut_i16(need_i16)?;
      // SAFETY: `target_feature = "simd128"` is statically verified by cfg.
      #[allow(unsafe_code)]
      unsafe {
        sweep_and_fill_radial_rows_i16_wasm(
          acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, lut, lut_opaque, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, sx, sy, inv_r, capture, rows_out, data_out, on_row,
        )?
      }
    };
    if self.max_y > y_end {
      self.min_y = y_end + 1;
      self.reset();
    } else {
      self.min_y = usize::MAX;
      self.max_y = 0;
      self.i16_active = false;
      self.i16_runs = 0;
    }
    Some(bounds)
  }

  /// Fused `(NonZero, antialias, !capture)` sweep + solid fill on ARM64 & AVX2 x86_64:
  /// evaluates coverage in SIMD registers and blends/stores directly into
  /// `pixels`, eliminating the `self.cov` memory round-trip. Returns dirty
  /// bounds `(min_x, max_x, min_y, max_y)`.
  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
  #[cfg_attr(any(target_arch = "wasm32", target_arch = "arm"), allow(dead_code))]
  #[allow(clippy::too_many_arguments)]
  pub fn sweep_and_fill_solid_nz_aa<const TRACK_ROWS: bool>(
    &mut self,
    pixels: &mut [u32],
    h: usize,
    sr: u32,
    sg: u32,
    sb: u32,
    sa: u32,
    mut on_row: impl FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    let mut dummy_rows = Vec::new();
    let mut dummy_data = Vec::new();
    let on_row_dyn: Option<&mut dyn FnMut(usize, usize, usize)> = if TRACK_ROWS { Some(&mut on_row) } else { None };
    self.sweep_and_fill_solid_nz_aa_impl(pixels, h, sr, sg, sb, sa, false, &mut dummy_rows, &mut dummy_data, on_row_dyn)
  }

  /// Fused `(NonZero, antialias, capture)` sweep + solid fill + coverage capture
  /// on ARM64, AVX2 x86_64, WASM SIMD128, and ARM32 NEON: writes swept coverage bytes directly into `data_out`
  /// while blending `pixels` in the same SIMD register pass (eliminating the
  /// second pass in `simd::fill_span_solid`).
  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
  #[cfg_attr(any(target_arch = "wasm32", target_arch = "arm"), allow(dead_code))]
  #[allow(clippy::too_many_arguments)]
  pub fn sweep_and_fill_and_capture_solid_nz_aa<const TRACK_ROWS: bool>(
    &mut self,
    pixels: &mut [u32],
    h: usize,
    sr: u32,
    sg: u32,
    sb: u32,
    sa: u32,
    rows_out: &mut Vec<(u32, u32, u32)>,
    data_out: &mut Vec<u8>,
    mut on_row: impl FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    let on_row_dyn: Option<&mut dyn FnMut(usize, usize, usize)> = if TRACK_ROWS { Some(&mut on_row) } else { None };
    self.sweep_and_fill_solid_nz_aa_impl(pixels, h, sr, sg, sb, sa, true, rows_out, data_out, on_row_dyn)
  }

  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
  #[cfg_attr(any(target_arch = "wasm32", target_arch = "arm"), allow(dead_code))]
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn sweep_and_fill_solid_nz_aa_impl(
    &mut self,
    pixels: &mut [u32],
    h: usize,
    sr: u32,
    sg: u32,
    sb: u32,
    sa: u32,
    capture: bool,
    rows_out: &mut Vec<(u32, u32, u32)>,
    data_out: &mut Vec<u8>,
    on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
  ) -> (usize, usize, usize, usize) {
    if self.min_y > self.max_y || self.w == 0 || h == 0 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let w = self.w;
    let h_lim = h.min(pixels.len() / w).min(self.h);
    if h_lim == 0 {
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let stride = self.stride();
    let y_start = self.min_y;
    let y_end = self.max_y.min(h_lim.saturating_sub(1));
    if y_start > y_end {
      self.reset();
      return (usize::MAX, 0, usize::MAX, 0);
    }
    let opaque = sa == 255;
    #[cfg(target_arch = "aarch64")]
    let bounds = if self.i16_active {
      let need_i16 = stride.saturating_mul(self.h).saturating_add(1);
      let Some(acc_i16) = self.acc.get_mut_i16(need_i16) else {
        return (usize::MAX, 0, usize::MAX, 0);
      };
      // SAFETY: NEON is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        match (opaque, capture) {
          (true, false) => sweep_and_fill_solid_rows_i16_neon::<true, false>(acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, rows_out, data_out, on_row, self.y_base),
          (false, false) => sweep_and_fill_solid_rows_i16_neon::<false, false>(acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, rows_out, data_out, on_row, self.y_base),
          (true, true) => sweep_and_fill_solid_rows_i16_neon::<true, true>(acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, rows_out, data_out, on_row, self.y_base),
          (false, true) => sweep_and_fill_solid_rows_i16_neon::<false, true>(acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, rows_out, data_out, on_row, self.y_base),
        }
      }
    } else {
      let acc_len = self.acc.len();
      let Some(acc_slice) = self.acc.get_mut(0..acc_len) else {
        return (usize::MAX, 0, usize::MAX, 0);
      };
      // SAFETY: NEON is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        sweep_and_fill_solid_rows_neon(acc_slice, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, opaque, capture, rows_out, data_out, on_row)
      }
    };
    #[cfg(target_arch = "x86_64")]
    let bounds = if self.i16_active {
      let need_i16 = stride.saturating_mul(self.h).saturating_add(1);
      let Some(acc_i16) = self.acc.get_mut_i16(need_i16) else {
        return (usize::MAX, 0, usize::MAX, 0);
      };
      // SAFETY: on x86_64 `i16_active` is only ever set by
      // `fill_contours_translated_inner::<true>` (`allow_i16 = AVX2_ROUND`), which is
      // reached only after `crate::simd::use_avx2()` returned true (:375); that result
      // is cached/deterministic, so AVX2 is present here. `crate::simd::use_avx512()`
      // additionally verifies AVX-512F/BW/DQ/VL before the AVX-512 kernel.
      #[allow(unsafe_code)]
      unsafe {
        if crate::simd::use_avx512() {
          if opaque {
            sweep_and_fill_solid_rows_i16_avx512::<true>(acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, capture, rows_out, data_out, on_row)
          } else {
            sweep_and_fill_solid_rows_i16_avx512::<false>(acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, capture, rows_out, data_out, on_row)
          }
        } else if opaque {
          sweep_and_fill_solid_rows_i16_avx2::<true>(acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, capture, rows_out, data_out, on_row)
        } else {
          sweep_and_fill_solid_rows_i16_avx2::<false>(acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, capture, rows_out, data_out, on_row)
        }
      }
    } else {
      let acc_len = self.acc.len();
      let Some(acc_slice) = self.acc.get_mut(0..acc_len) else {
        return (usize::MAX, 0, usize::MAX, 0);
      };
      if crate::simd::use_avx2() {
        // SAFETY: `crate::simd::use_avx2()` verified AVX2 via CPUID just above (this safe
        // fn no longer relies on callers gating; non-AVX2 CPUs take the scalar path).
        #[allow(unsafe_code)]
        unsafe {
          sweep_and_fill_solid_rows_avx2(acc_slice, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, opaque, capture, rows_out, data_out, on_row)
        }
      } else {
        sweep_and_fill_solid_rows_f32_scalar(acc_slice, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, opaque, capture, rows_out, data_out, on_row)
      }
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let bounds = if self.i16_active {
      let need_i16 = stride.saturating_mul(self.h).saturating_add(1);
      let Some(acc_i16) = self.acc.get_mut_i16(need_i16) else {
        return (usize::MAX, 0, usize::MAX, 0);
      };
      // SAFETY: `target_feature = "simd128"` is statically verified by cfg.
      #[allow(unsafe_code)]
      unsafe {
        if opaque {
          sweep_and_fill_solid_rows_i16_wasm::<true>(acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, capture, rows_out, data_out, on_row)
        } else {
          sweep_and_fill_solid_rows_i16_wasm::<false>(acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, capture, rows_out, data_out, on_row)
        }
      }
    } else {
      let acc_len = self.acc.len();
      let Some(acc_slice) = self.acc.get_mut(0..acc_len) else {
        return (usize::MAX, 0, usize::MAX, 0);
      };
      sweep_and_fill_solid_rows_f32_scalar(acc_slice, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, opaque, capture, rows_out, data_out, on_row)
    };
    #[cfg(target_arch = "arm")]
    let bounds = if self.i16_active {
      let need_i16 = stride.saturating_mul(self.h).saturating_add(1);
      let Some(acc_i16) = self.acc.get_mut_i16(need_i16) else {
        return (usize::MAX, 0, usize::MAX, 0);
      };
      if arm32_has_neon() {
        // SAFETY: `arm32_has_neon()` verified HWCAP_NEON via `getauxval(AT_HWCAP)` (or `target_feature = "neon"`).
        #[allow(unsafe_code)]
        unsafe {
          if opaque {
            sweep_and_fill_solid_rows_i16_arm32_neon::<true>(acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, capture, rows_out, data_out, on_row, self.y_base)
          } else {
            sweep_and_fill_solid_rows_i16_arm32_neon::<false>(acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, capture, rows_out, data_out, on_row, self.y_base)
          }
        }
      } else {
        sweep_and_fill_solid_rows_i16_scalar(acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, opaque, capture, rows_out, data_out, on_row, self.y_base)
      }
    } else {
      let acc_len = self.acc.len();
      let Some(acc_slice) = self.acc.get_mut(0..acc_len) else {
        return (usize::MAX, 0, usize::MAX, 0);
      };
      sweep_and_fill_solid_rows_f32_scalar(acc_slice, &mut self.rows, pixels, w, stride, y_start, y_end, sr, sg, sb, sa, opaque, capture, rows_out, data_out, on_row)
    };
    // If `self.max_y >= h_lim` (clipped rows), clear remaining touched rows.
    if self.max_y > y_end {
      self.min_y = y_end + 1;
      self.reset();
    } else {
      self.min_y = usize::MAX;
      self.max_y = 0;
      self.i16_active = false;
      self.i16_runs = 0;
    }
    bounds
  }

  /// Fused NonZero+AA `Q7.8` `i16` sweep + linear gradient fill (+ optional
  /// coverage capture) on ARM64: eliminates the `self.cov` round-trip, `count_eq_u8`,
  /// and per-row `linear_lut_fill` calls, and blasts pure vertical gradients
  /// (`dtx == 0.0`) as a uniform per-row solid fill.
  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
  #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn sweep_and_fill_linear_nz_aa<const TRACK_ROWS: bool, const CAPTURE: bool>(
    &mut self,
    pixels: &mut [u32],
    h: usize,
    lut: &[u32; 1024],
    lut_opaque: bool,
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
    rows_out: &mut Vec<(u32, u32, u32)>,
    data_out: &mut Vec<u8>,
    mut on_row: impl FnMut(usize, usize, usize),
  ) -> Option<(usize, usize, usize, usize)> {
    let on_row_dyn: Option<&mut dyn FnMut(usize, usize, usize)> = if TRACK_ROWS { Some(&mut on_row) } else { None };
    self.sweep_and_fill_linear_nz_aa_inner(
      pixels, h, lut, lut_opaque, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, sx, sy, dx, dy, inv_len_sq, CAPTURE, rows_out, data_out, on_row_dyn,
    )
  }

  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
  #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn sweep_and_fill_linear_nz_aa_inner(
    &mut self,
    pixels: &mut [u32],
    h: usize,
    lut: &[u32; 1024],
    lut_opaque: bool,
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
    capture: bool,
    rows_out: &mut Vec<(u32, u32, u32)>,
    data_out: &mut Vec<u8>,
    on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
  ) -> Option<(usize, usize, usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if !self.i16_active || !crate::simd::use_avx2() {
      return None;
    }
    #[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
    if !self.i16_active {
      return None;
    }
    if self.min_y > self.max_y || self.w == 0 || h == 0 {
      return Some((usize::MAX, 0, usize::MAX, 0));
    }
    let w = self.w;
    let h_lim = h.min(pixels.len() / w).min(self.h);
    if h_lim == 0 {
      return Some((usize::MAX, 0, usize::MAX, 0));
    }
    let dtx = (inv_a * dx + inv_b * dy) * inv_len_sq * 1023.0;
    let dty = (inv_c * dx + inv_d * dy) * inv_len_sq * 1023.0;
    let base_t0 = ((inv_a * 0.5 + inv_tx - sx) * dx + (inv_b * 0.5 + inv_ty - sy) * dy) * inv_len_sq * 1023.0;
    let max_t = base_t0.abs() + (w as f32) * dtx.abs() + (h_lim as f32) * dty.abs();
    if !(max_t < 1e15 && dtx.is_finite() && dty.is_finite() && base_t0.is_finite()) {
      return None;
    }
    let stride = self.stride();
    let y_start = self.min_y;
    let y_end = self.max_y.min(h_lim.saturating_sub(1));
    if y_start > y_end {
      self.reset();
      return Some((usize::MAX, 0, usize::MAX, 0));
    }
    let need_i16 = stride.saturating_mul(self.h).saturating_add(1);
    let acc_i16 = self.acc.get_mut_i16(need_i16)?;
    #[cfg(target_arch = "aarch64")]
    let bounds = {
      // SAFETY: NEON is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        sweep_and_fill_linear_rows_i16_neon(
          acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, lut, lut_opaque, base_t0, dtx, dty, capture, rows_out, data_out, on_row, self.y_base,
        )
      }
    };
    #[cfg(target_arch = "x86_64")]
    let bounds = {
      let dt_unscaled = (inv_a * dx + inv_b * dy) * inv_len_sq;
      let dty_unscaled = (inv_c * dx + inv_d * dy) * inv_len_sq;
      let base_unscaled = ((inv_a * 0.5 + inv_tx - sx) * dx + (inv_b * 0.5 + inv_ty - sy) * dy) * inv_len_sq;
      // SAFETY: `use_avx2()` verified above; `use_avx512()` verified before AVX-512 dispatch.
      #[allow(unsafe_code)]
      unsafe {
        if crate::simd::use_avx512() {
          sweep_and_fill_linear_rows_i16_avx512(
            acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, lut, lut_opaque, base_unscaled, dt_unscaled, dty_unscaled, capture, rows_out, data_out, on_row,
          )
        } else {
          sweep_and_fill_linear_rows_i16_avx2(
            acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, lut, lut_opaque, base_unscaled, dt_unscaled, dty_unscaled, capture, rows_out, data_out, on_row,
          )
        }
      }
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let bounds = {
      let dt_unscaled = (inv_a * dx + inv_b * dy) * inv_len_sq;
      let dty_unscaled = (inv_c * dx + inv_d * dy) * inv_len_sq;
      let base_unscaled = ((inv_a * 0.5 + inv_tx - sx) * dx + (inv_b * 0.5 + inv_ty - sy) * dy) * inv_len_sq;
      // SAFETY: `target_feature = "simd128"` is statically verified by cfg.
      #[allow(unsafe_code)]
      unsafe {
        sweep_and_fill_linear_rows_i16_wasm(
          acc_i16, &mut self.rows, pixels, w, stride, y_start, y_end, lut, lut_opaque, base_unscaled, dt_unscaled, dty_unscaled, capture, rows_out, data_out, on_row,
        )
      }
    };
    if self.max_y > y_end {
      self.min_y = y_end + 1;
      self.reset();
    } else {
      self.min_y = usize::MAX;
      self.max_y = 0;
      self.i16_active = false;
      self.i16_runs = 0;
    }
    Some(bounds)
  }
}

/// # Safety
/// Caller must guarantee AVX2 via CPUID; `Vec2` is `#[repr(C)] (f32, f32)`, and `rem >= 4` guarantees 8
/// readable f32s (32 bytes) at `p`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn contour_inbounds_y_range_avx2(pts: &[crate::math::Vec2], tx: f32, ty: f32, x_hi: f32, y_hi: f32) -> Option<(f32, f32)> {
  use core::arch::x86_64::{
    _mm256_add_ps, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_min_ps, _mm256_set1_ps, _mm256_setr_ps, _mm256_setzero_ps, _mm_add_ps, _mm_cvtss_f32,
    _mm_max_ps, _mm_min_ps, _mm_movehl_ps, _mm_shuffle_ps,
  };
  let len = pts.len();
  // SAFETY: Caller guarantees AVX2 via CPUID; `Vec2` is `#[repr(C)] (f32, f32)`,
  // and `rem >= 4` guarantees 8 readable f32s (32 bytes) at `p`.
  unsafe {
    let mut p = pts.as_ptr().cast::<f32>();
    let mut rem = len;
    let txty = _mm256_setr_ps(tx, ty, tx, ty, tx, ty, tx, ty);
    let mut min_v = _mm256_set1_ps(f32::INFINITY);
    let mut max_v = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut sum_v = _mm256_setzero_ps();
    if tx != 0.0 || ty != 0.0 {
      while rem >= 4 {
        let v = _mm256_add_ps(_mm256_loadu_ps(p), txty);
        sum_v = _mm256_add_ps(sum_v, v);
        min_v = _mm256_min_ps(min_v, v);
        max_v = _mm256_max_ps(max_v, v);
        p = p.add(8);
        rem -= 4;
      }
    } else {
      while rem >= 4 {
        let v = _mm256_loadu_ps(p);
        sum_v = _mm256_add_ps(sum_v, v);
        min_v = _mm256_min_ps(min_v, v);
        max_v = _mm256_max_ps(max_v, v);
        p = p.add(8);
        rem -= 4;
      }
    }
    let min128 = _mm_min_ps(_mm256_castps256_ps128(min_v), _mm256_extractf128_ps::<1>(min_v));
    let min64 = _mm_min_ps(min128, _mm_movehl_ps(min128, min128));
    let max128 = _mm_max_ps(_mm256_castps256_ps128(max_v), _mm256_extractf128_ps::<1>(max_v));
    let max64 = _mm_max_ps(max128, _mm_movehl_ps(max128, max128));
    let sum128 = _mm_add_ps(_mm256_castps256_ps128(sum_v), _mm256_extractf128_ps::<1>(sum_v));
    let sum64 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    let mut min_x = _mm_cvtss_f32(min64);
    let mut min_y = _mm_cvtss_f32(_mm_shuffle_ps::<1>(min64, min64));
    let mut max_x = _mm_cvtss_f32(max64);
    let mut max_y = _mm_cvtss_f32(_mm_shuffle_ps::<1>(max64, max64));
    let mut sum = _mm_cvtss_f32(sum64) + _mm_cvtss_f32(_mm_shuffle_ps::<1>(sum64, sum64));
    for &pt in &pts[len - rem..] {
      let x = pt.x + tx;
      let y = pt.y + ty;
      sum += x + y;
      if x < min_x {
        min_x = x;
      }
      if x > max_x {
        max_x = x;
      }
      if y < min_y {
        min_y = y;
      }
      if y > max_y {
        max_y = y;
      }
    }
    if sum.is_finite() && min_x >= 0.5 && max_x <= x_hi && min_y >= 0.0 && max_y <= y_hi {
      Some((min_y, max_y))
    } else {
      None
    }
  }
}

/// Checks whether all translated points in `pts` are finite and strictly inside
/// `[0.5, x_hi] × [0.0, y_hi]`, returning `Some((min_y, max_y))` when proven.
/// Uses a running finite sum to catch any `NaN`/`±Inf` in O(N) with zero branches.
#[inline(always)]
fn contour_inbounds_y_range<const AVX2: bool>(pts: &[crate::math::Vec2], tx: f32, ty: f32, x_hi: f32, y_hi: f32) -> Option<(f32, f32)> {
  #[cfg(target_arch = "x86_64")]
  {
    let len = pts.len();
    if AVX2 && len >= 4 {
      // SAFETY: `AVX2 == true` is only instantiated inside `fill_contours_translated_avx2`,
      // which verified AVX2 support via CPUID.
      #[allow(unsafe_code)]
      return unsafe { contour_inbounds_y_range_avx2(pts, tx, ty, x_hi, y_hi) };
    }
    #[cfg(target_feature = "sse2")]
    if len >= 2 {
      use core::arch::x86_64::{_mm_add_ps, _mm_cvtss_f32, _mm_loadu_ps, _mm_max_ps, _mm_min_ps, _mm_movehl_ps, _mm_set1_ps, _mm_setr_ps, _mm_setzero_ps, _mm_shuffle_ps};
      // SAFETY: SSE2 is guaranteed by `target_feature = "sse2"`; `Vec2` is
      // `#[repr(C)] (f32, f32)`, and `rem >= 2` guarantees 4 readable f32s at `p`.
      #[allow(unsafe_code)]
      unsafe {
        let mut p = pts.as_ptr().cast::<f32>();
        let mut rem = len;
        let txty = _mm_setr_ps(tx, ty, tx, ty);
        let mut min_v = _mm_set1_ps(f32::INFINITY);
        let mut max_v = _mm_set1_ps(f32::NEG_INFINITY);
        let mut sum_v = _mm_setzero_ps();
        if tx != 0.0 || ty != 0.0 {
          while rem >= 2 {
            let v = _mm_add_ps(_mm_loadu_ps(p), txty);
            sum_v = _mm_add_ps(sum_v, v);
            min_v = _mm_min_ps(min_v, v);
            max_v = _mm_max_ps(max_v, v);
            p = p.add(4);
            rem -= 2;
          }
        } else {
          while rem >= 2 {
            let v = _mm_loadu_ps(p);
            sum_v = _mm_add_ps(sum_v, v);
            min_v = _mm_min_ps(min_v, v);
            max_v = _mm_max_ps(max_v, v);
            p = p.add(4);
            rem -= 2;
          }
        }
        let min64 = _mm_min_ps(min_v, _mm_movehl_ps(min_v, min_v));
        let max64 = _mm_max_ps(max_v, _mm_movehl_ps(max_v, max_v));
        let sum64 = _mm_add_ps(sum_v, _mm_movehl_ps(sum_v, sum_v));
        let mut min_x = _mm_cvtss_f32(min64);
        let mut min_y = _mm_cvtss_f32(_mm_shuffle_ps::<1>(min64, min64));
        let mut max_x = _mm_cvtss_f32(max64);
        let mut max_y = _mm_cvtss_f32(_mm_shuffle_ps::<1>(max64, max64));
        let mut sum = _mm_cvtss_f32(sum64) + _mm_cvtss_f32(_mm_shuffle_ps::<1>(sum64, sum64));
        if rem != 0 {
          let pt = pts[len - 1];
          let x = pt.x + tx;
          let y = pt.y + ty;
          sum += x + y;
          if x < min_x {
            min_x = x;
          }
          if x > max_x {
            max_x = x;
          }
          if y < min_y {
            min_y = y;
          }
          if y > max_y {
            max_y = y;
          }
        }
        return if sum.is_finite() && min_x >= 0.5 && max_x <= x_hi && min_y >= 0.0 && max_y <= y_hi {
          Some((min_y, max_y))
        } else {
          None
        };
      }
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    use core::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld2q_f32, vmaxq_f32, vmaxvq_f32, vminq_f32, vminvq_f32};
    let len = pts.len();
    if len >= 4 {
      // SAFETY: NEON is mandatory on aarch64; `Vec2` is `#[repr(C)] (f32, f32)`.
      #[allow(unsafe_code)]
      unsafe {
        let mut p = pts.as_ptr().cast::<f32>();
        let mut rem = len;
        let txv = vdupq_n_f32(tx);
        let tyv = vdupq_n_f32(ty);
        let mut min_xv = vdupq_n_f32(f32::INFINITY);
        let mut max_xv = vdupq_n_f32(f32::NEG_INFINITY);
        let mut min_yv = vdupq_n_f32(f32::INFINITY);
        let mut max_yv = vdupq_n_f32(f32::NEG_INFINITY);
        let mut sum_v = vdupq_n_f32(0.0);
        let do_tx = tx != 0.0 || ty != 0.0;
        while rem >= 4 {
          let xy = vld2q_f32(p);
          let xv = if do_tx { vaddq_f32(xy.0, txv) } else { xy.0 };
          let yv = if do_tx { vaddq_f32(xy.1, tyv) } else { xy.1 };
          sum_v = vaddq_f32(sum_v, vaddq_f32(xv, yv));
          min_xv = vminq_f32(min_xv, xv);
          max_xv = vmaxq_f32(max_xv, xv);
          min_yv = vminq_f32(min_yv, yv);
          max_yv = vmaxq_f32(max_yv, yv);
          p = p.add(8);
          rem -= 4;
        }
        let mut min_x = vminvq_f32(min_xv);
        let mut max_x = vmaxvq_f32(max_xv);
        let mut min_y = vminvq_f32(min_yv);
        let mut max_y = vmaxvq_f32(max_yv);
        let mut sum = {
          let mut lanes = [0.0f32; 4];
          core::arch::aarch64::vst1q_f32(lanes.as_mut_ptr(), sum_v);
          lanes[0] + lanes[1] + lanes[2] + lanes[3]
        };
        for &pt in &pts[len - rem..] {
          let x = pt.x + tx;
          let y = pt.y + ty;
          sum += x + y;
          if x < min_x {
            min_x = x;
          }
          if x > max_x {
            max_x = x;
          }
          if y < min_y {
            min_y = y;
          }
          if y > max_y {
            max_y = y;
          }
        }
        return if sum.is_finite() && min_x >= 0.5 && max_x <= x_hi && min_y >= 0.0 && max_y <= y_hi {
          Some((min_y, max_y))
        } else {
          None
        };
      }
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane, f32x4_pmax, f32x4_pmin, f32x4_splat, v128_load};
    let len = pts.len();
    if len >= 4 {
      // SAFETY: `target_feature = "simd128"` is statically verified by cfg;
      // `Vec2` is `#[repr(C)] (f32, f32)`, and `rem >= 2` guarantees 4 readable f32s (16 bytes) at `p`.
      #[allow(unsafe_code)]
      unsafe {
        let mut p = pts.as_ptr().cast::<f32>();
        let mut rem = len;
        let txty = f32x4(tx, ty, tx, ty);
        let mut min_v = f32x4_splat(f32::INFINITY);
        let mut max_v = f32x4_splat(f32::NEG_INFINITY);
        let mut sum_v = f32x4_splat(0.0);
        if tx != 0.0 || ty != 0.0 {
          while rem >= 4 {
            let v0 = f32x4_add(v128_load(p.cast()), txty);
            let v1 = f32x4_add(v128_load(p.add(4).cast()), txty);
            sum_v = f32x4_add(sum_v, f32x4_add(v0, v1));
            min_v = f32x4_pmin(min_v, f32x4_pmin(v0, v1));
            max_v = f32x4_pmax(max_v, f32x4_pmax(v0, v1));
            p = p.add(8);
            rem -= 4;
          }
          if rem >= 2 {
            let v = f32x4_add(v128_load(p.cast()), txty);
            sum_v = f32x4_add(sum_v, v);
            min_v = f32x4_pmin(min_v, v);
            max_v = f32x4_pmax(max_v, v);
            rem -= 2;
          }
        } else {
          while rem >= 4 {
            let v0 = v128_load(p.cast());
            let v1 = v128_load(p.add(4).cast());
            sum_v = f32x4_add(sum_v, f32x4_add(v0, v1));
            min_v = f32x4_pmin(min_v, f32x4_pmin(v0, v1));
            max_v = f32x4_pmax(max_v, f32x4_pmax(v0, v1));
            p = p.add(8);
            rem -= 4;
          }
          if rem >= 2 {
            let v = v128_load(p.cast());
            sum_v = f32x4_add(sum_v, v);
            min_v = f32x4_pmin(min_v, v);
            max_v = f32x4_pmax(max_v, v);
            rem -= 2;
          }
        }
        let mut min_x = f32x4_extract_lane::<0>(min_v).min(f32x4_extract_lane::<2>(min_v));
        let mut min_y = f32x4_extract_lane::<1>(min_v).min(f32x4_extract_lane::<3>(min_v));
        let mut max_x = f32x4_extract_lane::<0>(max_v).max(f32x4_extract_lane::<2>(max_v));
        let mut max_y = f32x4_extract_lane::<1>(max_v).max(f32x4_extract_lane::<3>(max_v));
        let mut sum = f32x4_extract_lane::<0>(sum_v) + f32x4_extract_lane::<1>(sum_v) + f32x4_extract_lane::<2>(sum_v) + f32x4_extract_lane::<3>(sum_v);
        if rem != 0 {
          let pt = pts[len - 1];
          let x = pt.x + tx;
          let y = pt.y + ty;
          sum += x + y;
          if x < min_x {
            min_x = x;
          }
          if x > max_x {
            max_x = x;
          }
          if y < min_y {
            min_y = y;
          }
          if y > max_y {
            max_y = y;
          }
        }
        return if sum.is_finite() && min_x >= 0.5 && max_x <= x_hi && min_y >= 0.0 && max_y <= y_hi {
          Some((min_y, max_y))
        } else {
          None
        };
      }
    }
  }
  let mut min_x = f32::INFINITY;
  let mut max_x = f32::NEG_INFINITY;
  let mut min_y = f32::INFINITY;
  let mut max_y = f32::NEG_INFINITY;
  let mut sum = 0.0f32;
  for &p in pts {
    let x = p.x + tx;
    let y = p.y + ty;
    sum += x + y;
    if x < min_x {
      min_x = x;
    }
    if x > max_x {
      max_x = x;
    }
    if y < min_y {
      min_y = y;
    }
    if y > max_y {
      max_y = y;
    }
  }
  if sum.is_finite() && min_x >= 0.5 && max_x <= x_hi && min_y >= 0.0 && max_y <= y_hi {
    Some((min_y, max_y))
  } else {
    None
  }
}

/// # Safety
/// Caller must guarantee AVX2 via CPUID, `len >= 4`, `Vec2` is `#[repr(C)] (f32, f32)`, and `rem >= 4`
/// guarantees 8 readable f32s (32 bytes) at `p`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn contour_inbounds_y_range_and_runs_avx2(pts: &[crate::math::Vec2], tx: f32, ty: f32, x_hi: f32, y_hi: f32) -> (Option<(f32, f32)>, f32, f32, bool, usize) {
  use core::arch::x86_64::{
    _mm256_add_ps, _mm256_alignr_epi8, _mm256_castps256_ps128, _mm256_castps_si256, _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_extractf128_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_min_ps,
    _mm256_movemask_ps, _mm256_permute2f128_ps, _mm256_set1_ps, _mm256_setr_ps, _mm256_setzero_ps, _mm_add_ps, _mm_cvtss_f32, _mm_max_ps, _mm_min_ps, _mm_movehl_ps, _mm_shuffle_ps, _CMP_GT_OQ,
  };
  let len = pts.len();
  // SAFETY: Caller guarantees AVX2 via CPUID, `len >= 4`, `Vec2` is `#[repr(C)] (f32, f32)`,
  // and `rem >= 4` guarantees 8 readable f32s (32 bytes) at `p`.
  unsafe {
    let mut p = pts.as_ptr().cast::<f32>();
    let mut rem = len;
    let txty = _mm256_setr_ps(tx, ty, tx, ty, tx, ty, tx, ty);
    let mut min_v = _mm256_set1_ps(f32::INFINITY);
    let mut max_v = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut sum_v = _mm256_setzero_ps();
    let last_y = pts[len - 1].y + ty;
    let prev_last_y = pts[len - 2].y + ty;
    let mut prev_gt_bit = u32::from(last_y > prev_last_y);
    let mut prev_v = _mm256_setr_ps(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, last_y);
    let mut up_starts = 0usize;
    let do_tx = tx != 0.0 || ty != 0.0;
    if do_tx {
      while rem >= 4 {
        let v = _mm256_add_ps(_mm256_loadu_ps(p), txty);
        sum_v = _mm256_add_ps(sum_v, v);
        min_v = _mm256_min_ps(min_v, v);
        max_v = _mm256_max_ps(max_v, v);
        let mid = _mm256_permute2f128_ps::<0x21>(prev_v, v);
        let v_prev = _mm256_castsi256_ps(_mm256_alignr_epi8::<8>(_mm256_castps_si256(v), _mm256_castps_si256(mid)));
        let m = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v, v_prev)) & 0xAA) as u32;
        let prev_m = (m << 2) | (prev_gt_bit << 1);
        up_starts += (m & !prev_m).count_ones() as usize;
        prev_gt_bit = m >> 7;
        prev_v = v;
        p = p.add(8);
        rem -= 4;
      }
    } else {
      while rem >= 4 {
        let v = _mm256_loadu_ps(p);
        sum_v = _mm256_add_ps(sum_v, v);
        min_v = _mm256_min_ps(min_v, v);
        max_v = _mm256_max_ps(max_v, v);
        let mid = _mm256_permute2f128_ps::<0x21>(prev_v, v);
        let v_prev = _mm256_castsi256_ps(_mm256_alignr_epi8::<8>(_mm256_castps_si256(v), _mm256_castps_si256(mid)));
        let m = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v, v_prev)) & 0xAA) as u32;
        let prev_m = (m << 2) | (prev_gt_bit << 1);
        up_starts += (m & !prev_m).count_ones() as usize;
        prev_gt_bit = m >> 7;
        prev_v = v;
        p = p.add(8);
        rem -= 4;
      }
    }
    let min128 = _mm_min_ps(_mm256_castps256_ps128(min_v), _mm256_extractf128_ps::<1>(min_v));
    let min64 = _mm_min_ps(min128, _mm_movehl_ps(min128, min128));
    let max128 = _mm_max_ps(_mm256_castps256_ps128(max_v), _mm256_extractf128_ps::<1>(max_v));
    let max64 = _mm_max_ps(max128, _mm_movehl_ps(max128, max128));
    let sum128 = _mm_add_ps(_mm256_castps256_ps128(sum_v), _mm256_extractf128_ps::<1>(sum_v));
    let sum64 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    let mut min_x = _mm_cvtss_f32(min64);
    let mut min_y = _mm_cvtss_f32(_mm_shuffle_ps::<1>(min64, min64));
    let mut max_x = _mm_cvtss_f32(max64);
    let mut max_y = _mm_cvtss_f32(_mm_shuffle_ps::<1>(max64, max64));
    let mut sum = _mm_cvtss_f32(sum64) + _mm_cvtss_f32(_mm_shuffle_ps::<1>(sum64, sum64));
    if rem != 0 {
      let mut prev_y = pts[len - rem - 1].y + ty;
      for &pt in &pts[len - rem..] {
        let x = pt.x + tx;
        let y = pt.y + ty;
        sum += x + y;
        if x < min_x {
          min_x = x;
        }
        if x > max_x {
          max_x = x;
        }
        if y < min_y {
          min_y = y;
        }
        if y > max_y {
          max_y = y;
        }
        let gt = y > prev_y;
        up_starts += usize::from(gt && prev_gt_bit == 0);
        prev_gt_bit = u32::from(gt);
        prev_y = y;
      }
    }
    let finite = sum.is_finite();
    let range = if finite && min_x >= 0.5 && max_x <= x_hi && min_y >= 0.0 && max_y <= y_hi {
      Some((min_y, max_y))
    } else {
      None
    };
    (range, min_y, max_y, finite, up_starts)
  }
}

/// Fused SIMD pass computing both `contour_inbounds_y_range` AND `up_starts`
/// (an exact upper bound on cyclic downward/upward y-monotone runs), returning
/// `(inbounds_y_range, min_y, max_y, all_finite, up_starts)`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
#[inline(always)]
fn contour_inbounds_y_range_and_runs<const AVX2: bool>(pts: &[crate::math::Vec2], tx: f32, ty: f32, x_hi: f32, y_hi: f32) -> (Option<(f32, f32)>, f32, f32, bool, usize) {
  let len = pts.len();
  #[cfg(target_arch = "x86_64")]
  if AVX2 && len >= 4 {
    // SAFETY: `AVX2 == true` is only instantiated inside `fill_contours_translated_avx2`,
    // which verified AVX2 support via CPUID, and `len >= 4`.
    #[allow(unsafe_code)]
    return unsafe { contour_inbounds_y_range_and_runs_avx2(pts, tx, ty, x_hi, y_hi) };
  }
  #[cfg(target_arch = "aarch64")]
  if len >= 4 {
    use core::arch::aarch64::{
      vaddq_f32, vaddvq_u32, vbicq_u32, vcgtq_f32, vdupq_n_f32, vdupq_n_u32, vextq_f32, vextq_u32, vgetq_lane_f32, vgetq_lane_u32, vld2q_f32, vmaxq_f32, vmaxvq_f32, vminq_f32, vminvq_f32,
      vst1q_f32, vsubq_u32,
    };
    // SAFETY: NEON is mandatory on aarch64; `len >= 4` and `Vec2` is `#[repr(C)] (f32, f32)`.
    #[allow(unsafe_code)]
    unsafe {
      let mut p = pts.as_ptr().cast::<f32>();
      let mut rem = len;
      let txv = vdupq_n_f32(tx);
      let tyv = vdupq_n_f32(ty);
      let mut min_xv = vdupq_n_f32(f32::INFINITY);
      let mut max_xv = vdupq_n_f32(f32::NEG_INFINITY);
      let mut min_yv = vdupq_n_f32(f32::INFINITY);
      let mut max_yv = vdupq_n_f32(f32::NEG_INFINITY);
      let mut sum_v = vdupq_n_f32(0.0);
      let last_y = pts[len - 1].y + ty;
      let prev_last_y = pts[len - 2].y + ty;
      let mut prev_y_v = vdupq_n_f32(last_y);
      let mut prev_gt_v = vdupq_n_u32(if last_y > prev_last_y { u32::MAX } else { 0 });
      let mut runs_v = vdupq_n_u32(0);
      let do_tx = tx != 0.0 || ty != 0.0;
      while rem >= 4 {
        let xy = vld2q_f32(p);
        let xv = if do_tx { vaddq_f32(xy.0, txv) } else { xy.0 };
        let yv = if do_tx { vaddq_f32(xy.1, tyv) } else { xy.1 };
        sum_v = vaddq_f32(sum_v, vaddq_f32(xv, yv));
        min_xv = vminq_f32(min_xv, xv);
        max_xv = vmaxq_f32(max_xv, xv);
        min_yv = vminq_f32(min_yv, yv);
        max_yv = vmaxq_f32(max_yv, yv);
        let y_prev = vextq_f32::<3>(prev_y_v, yv);
        let gt = vcgtq_f32(yv, y_prev);
        let gt_prev = vextq_u32::<3>(prev_gt_v, gt);
        runs_v = vsubq_u32(runs_v, vbicq_u32(gt, gt_prev));
        prev_y_v = yv;
        prev_gt_v = gt;
        p = p.add(8);
        rem -= 4;
      }
      let mut min_x = vminvq_f32(min_xv);
      let mut max_x = vmaxvq_f32(max_xv);
      let mut min_y = vminvq_f32(min_yv);
      let mut max_y = vmaxvq_f32(max_yv);
      let mut sum = {
        let mut lanes = [0.0f32; 4];
        vst1q_f32(lanes.as_mut_ptr(), sum_v);
        lanes[0] + lanes[1] + lanes[2] + lanes[3]
      };
      let mut up_starts = vaddvq_u32(runs_v) as usize;
      if rem != 0 {
        let mut prev_y = vgetq_lane_f32::<3>(prev_y_v);
        let mut prev_gt = vgetq_lane_u32::<3>(prev_gt_v) != 0;
        for &pt in &pts[len - rem..] {
          let x = pt.x + tx;
          let y = pt.y + ty;
          sum += x + y;
          if x < min_x {
            min_x = x;
          }
          if x > max_x {
            max_x = x;
          }
          if y < min_y {
            min_y = y;
          }
          if y > max_y {
            max_y = y;
          }
          let gt = y > prev_y;
          up_starts += usize::from(gt && !prev_gt);
          prev_gt = gt;
          prev_y = y;
        }
      }
      let finite = sum.is_finite();
      let range = if finite && min_x >= 0.5 && max_x <= x_hi && min_y >= 0.0 && max_y <= y_hi {
        Some((min_y, max_y))
      } else {
        None
      };
      return (range, min_y, max_y, finite, up_starts);
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  if len >= 4 {
    use core::arch::wasm32::{
      f32x4, f32x4_add, f32x4_extract_lane, f32x4_gt, f32x4_pmax, f32x4_pmin, f32x4_splat, i32x4_extract_lane, i32x4_shuffle, i32x4_splat, i32x4_sub, v128_andnot, v128_load,
    };
    // SAFETY: `target_feature = "simd128"` is statically verified by cfg; `len >= 4`,
    // `Vec2` is `#[repr(C)] (f32, f32)`, and `rem >= 4` guarantees 8 readable f32s (32 bytes) at `p`.
    #[allow(unsafe_code)]
    unsafe {
      let mut p = pts.as_ptr().cast::<f32>();
      let mut rem = len;
      let txty = f32x4(tx, ty, tx, ty);
      let mut min_v = f32x4_splat(f32::INFINITY);
      let mut max_v = f32x4_splat(f32::NEG_INFINITY);
      let mut sum_v = f32x4_splat(0.0);
      let last_y = pts[len - 1].y + ty;
      let prev_last_y = pts[len - 2].y + ty;
      let mut prev_y_v = f32x4_splat(last_y);
      let mut prev_gt_v = i32x4_splat(if last_y > prev_last_y { -1 } else { 0 });
      let mut runs_v = i32x4_splat(0);
      let do_tx = tx != 0.0 || ty != 0.0;
      while rem >= 4 {
        let mut v0 = v128_load(p.cast());
        let mut v1 = v128_load(p.add(4).cast());
        if do_tx {
          v0 = f32x4_add(v0, txty);
          v1 = f32x4_add(v1, txty);
        }
        sum_v = f32x4_add(sum_v, f32x4_add(v0, v1));
        min_v = f32x4_pmin(min_v, f32x4_pmin(v0, v1));
        max_v = f32x4_pmax(max_v, f32x4_pmax(v0, v1));
        let yv = i32x4_shuffle::<1, 3, 5, 7>(v0, v1);
        let y_prev = i32x4_shuffle::<3, 4, 5, 6>(prev_y_v, yv);
        let gt = f32x4_gt(yv, y_prev);
        let gt_prev = i32x4_shuffle::<3, 4, 5, 6>(prev_gt_v, gt);
        runs_v = i32x4_sub(runs_v, v128_andnot(gt, gt_prev));
        prev_y_v = yv;
        prev_gt_v = gt;
        p = p.add(8);
        rem -= 4;
      }
      let mut min_x = f32x4_extract_lane::<0>(min_v).min(f32x4_extract_lane::<2>(min_v));
      let mut min_y = f32x4_extract_lane::<1>(min_v).min(f32x4_extract_lane::<3>(min_v));
      let mut max_x = f32x4_extract_lane::<0>(max_v).max(f32x4_extract_lane::<2>(max_v));
      let mut max_y = f32x4_extract_lane::<1>(max_v).max(f32x4_extract_lane::<3>(max_v));
      let mut sum = f32x4_extract_lane::<0>(sum_v) + f32x4_extract_lane::<1>(sum_v) + f32x4_extract_lane::<2>(sum_v) + f32x4_extract_lane::<3>(sum_v);
      let mut up_starts = (i32x4_extract_lane::<0>(runs_v)
        + i32x4_extract_lane::<1>(runs_v)
        + i32x4_extract_lane::<2>(runs_v)
        + i32x4_extract_lane::<3>(runs_v)) as usize;
      if rem != 0 {
        let mut prev_y = f32x4_extract_lane::<3>(prev_y_v);
        let mut prev_gt = i32x4_extract_lane::<3>(prev_gt_v) != 0;
        for &pt in &pts[len - rem..] {
          let x = pt.x + tx;
          let y = pt.y + ty;
          sum += x + y;
          if x < min_x {
            min_x = x;
          }
          if x > max_x {
            max_x = x;
          }
          if y < min_y {
            min_y = y;
          }
          if y > max_y {
            max_y = y;
          }
          let gt = y > prev_y;
          up_starts += usize::from(gt && !prev_gt);
          prev_gt = gt;
          prev_y = y;
        }
      }
      let finite = sum.is_finite();
      let range = if finite && min_x >= 0.5 && max_x <= x_hi && min_y >= 0.0 && max_y <= y_hi {
        Some((min_y, max_y))
      } else {
        None
      };
      return (range, min_y, max_y, finite, up_starts);
    }
  }
  let mut min_x = f32::INFINITY;
  let mut max_x = f32::NEG_INFINITY;
  let mut min_y = f32::INFINITY;
  let mut max_y = f32::NEG_INFINITY;
  let mut sum = 0.0f32;
  let mut prev_y = pts[len - 1].y + ty;
  let mut prev_gt = prev_y > (pts[len - 2].y + ty);
  let mut up_starts = 0usize;
  for &p in pts {
    let x = p.x + tx;
    let y = p.y + ty;
    sum += x + y;
    if x < min_x {
      min_x = x;
    }
    if x > max_x {
      max_x = x;
    }
    if y < min_y {
      min_y = y;
    }
    if y > max_y {
      max_y = y;
    }
    let gt = y > prev_y;
    up_starts += usize::from(gt && !prev_gt);
    prev_gt = gt;
    prev_y = y;
  }
  let finite = sum.is_finite();
  let range = if finite && min_x >= 0.5 && max_x <= x_hi && min_y >= 0.0 && max_y <= y_hi {
    Some((min_y, max_y))
  } else {
    None
  };
  (range, min_y, max_y, finite, up_starts)
}

/// In-bounds single-row edge deposition (`x, xnext ∈ [0.5, w - 1.0]`): zero
/// clamping, zero `xm > xmf` branch, exact winding conservation + seam-exact.
///
/// # Safety
/// Caller must guarantee `0.5 <= x, xnext <= w - 1.0 < 2^23`, so all written indices stay strictly within
/// `0..=w < stride`.
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn draw_line_row_inbounds<const AVX2_ROUND: bool>(row_ptr: *mut f32, row_meta: &mut (u32, u32), x: f32, xnext: f32, d: f32) {
  // SAFETY: Caller guarantees `0.5 <= x, xnext <= w - 1.0 < 2^23`, so all
  // written indices stay strictly within `0..=w < stride`.
  unsafe {
    if (x - xnext).abs() <= 1.0 {
      let xm = 0.5 * (x + xnext);
      let xmf = floor_nonneg_fast::<AVX2_ROUND>(xm);
      let xi = xm.to_int_unchecked::<i32>() as usize;
      row_meta.0 = row_meta.0.min(xi as u32);
      row_meta.1 = row_meta.1.max((xi + 1) as u32);
      let right = d * (xm - xmf);
      let p0 = row_ptr.add(xi);
      *p0 += d - right;
      *p0.add(1) += right;
      return;
    }
    let (x0, x1) = if x < xnext { (x, xnext) } else { (xnext, x) };
    let x0floor = floor_nonneg_fast::<AVX2_ROUND>(x0);
    let x0i = x0.to_int_unchecked::<i32>() as usize;
    if x1 <= x0floor + 2.0 {
      let x1i = x0i + 2;
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      #[cfg(all(target_arch = "aarch64", feature = "std"))]
      let half_s = 0.5 * fast_recip_pos(x1 - x0);
      #[cfg(not(all(target_arch = "aarch64", feature = "std")))]
      let half_s = 0.5 / (x1 - x0);
      let omt = (x0floor + 1.0) - x0;
      let a0 = half_s * omt * omt;
      let x1f = x1 - (x0floor + 1.0);
      let am = half_s * x1f * x1f;
      let p0 = row_ptr.add(x0i);
      *p0 += d * a0;
      *p0.add(1) += d * (1.0 - a0 - am);
      *p0.add(2) += d * am;
    } else {
      let (x1i, x1ceil) = ceil_clamped_nonneg(x1);
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      draw_line_row_wide(row_ptr, x0i, x1i, x0, x0floor, x1, x1ceil, d);
    }
  }
}

/// Fast pipelined 24-bit reciprocal (`frecpe` + 2 Newton `frecps` steps) for
/// strictly positive finite `dx > 0` on ARM64 (full `f32` precision, 4× throughput).
#[cfg(all(target_arch = "aarch64", feature = "std"))]
#[inline(always)]
fn fast_recip_pos_24(dx: f32) -> f32 {
  use core::arch::aarch64::{vrecpes_f32, vrecpss_f32};
  // SAFETY: NEON FP reciprocal estimate/step are architecturally mandatory on aarch64.
  #[allow(unsafe_code)]
  unsafe {
    let e0 = vrecpes_f32(dx);
    let e1 = e0 * vrecpss_f32(dx, e0);
    e1 * vrecpss_f32(dx, e1)
  }
}

/// Specialized in-bounds contour rasterization (`pts` proven finite and inside
/// `[0.5, w - 1.0] × [0.0, h]`): eliminates per-vertex finite checks, viewport
/// clamps, and bounds checks, and vectorizes steep multi-row edges 4-wide on ARM64.
/// Outlined on `aarch64` so it gets its own clean register allocation with zero
/// stack spills; kept `inline(always)` on `x86_64` so it inherits AVX2 `target_feature`.
///
/// # Safety
/// Caller must guarantee `len >= 3`, all points are finite in `[0.5, w-1] × [0, h]`, `rows_ptr` has `>= h`
/// entries, and `acc_ptr` has `>= stride * h + 1` entries. Every interpolated column is passed through
/// `clamp_x(.., 0.5, x_hi)` so the `draw_line_row_inbounds*` precondition `0.5 <= x <= w - 1` holds for all
/// `w, h`.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn fill_contour_inbounds<const AVX2_ROUND: bool>(
  pts: &[crate::math::Vec2],
  tx: f32,
  ty: f32,
  acc_ptr: *mut f32,
  rows_ptr: *mut (u32, u32),
  stride: usize,
  h: usize,
) {
  let len = pts.len();
  // `stride == w + 1` with `4 <= w < 2^23`, so `x_hi == w - 1.0` exactly.
  let x_hi = stride.saturating_sub(2) as f32;
  // SAFETY: Caller guarantees `len >= 3`, all points are finite in `[0.5, w-1] × [0, h]`,
  // `rows_ptr` has `>= h` entries, and `acc_ptr` has `>= stride * h + 1` entries.
  // Every interpolated column is passed through `clamp_x(.., 0.5, x_hi)` so the
  // `draw_line_row_inbounds*` precondition `0.5 <= x <= w - 1` holds for all `w, h`.
  unsafe {
    let base_pt = pts.as_ptr();
    let f0 = *base_pt;
    let f0x = f0.x + tx;
    let f0y = f0.y + ty;
    let mut px = f0x;
    let mut py = f0y;
    for idx in 1..=len {
      let (nx, ny) = if idx < len {
        let pt = *base_pt.add(idx);
        (pt.x + tx, pt.y + ty)
      } else {
        (f0x, f0y)
      };
      let dy_raw = ny - py;
      let dy_tot = dy_raw.abs();
      if dy_tot > 1e-9 {
        #[cfg(target_arch = "aarch64")]
        let (dir, p0x, p0y, p1x, p1y) = {
          let down = dy_raw > 0.0;
          (
            if down { 1.0f32 } else { -1.0f32 },
            if down { px } else { nx },
            if down { py } else { ny },
            if down { nx } else { px },
            if down { ny } else { py },
          )
        };
        #[cfg(not(target_arch = "aarch64"))]
        let (dir, p0x, p0y, p1x, p1y) = if dy_raw > 0.0 {
          (1.0f32, px, py, nx, ny)
        } else {
          (-1.0f32, nx, ny, px, py)
        };
        let y_start = p0y.to_int_unchecked::<i32>() as usize;
        if y_start < h {
          let y_mid1 = ((y_start + 1) as i32) as f32;
          let mut row_ptr = acc_ptr.add(y_start * stride);
          let mut meta_ptr = rows_ptr.add(y_start);
          if p1y <= y_mid1 {
            draw_line_row_inbounds::<AVX2_ROUND>(row_ptr, &mut *meta_ptr, p0x, p1x, dy_tot * dir);
          } else if p1y <= y_mid1 + 1.0 && y_start + 1 < h {
            #[cfg(all(target_arch = "aarch64", feature = "std"))]
            let dxdy = (p1x - p0x) * fast_recip_pos(dy_tot);
            #[cfg(not(all(target_arch = "aarch64", feature = "std")))]
            let dxdy = (p1x - p0x) / dy_tot;
            let dy0 = y_mid1 - p0y;
            let x_mid = clamp_x(p0x + dxdy * dy0, 0.5, x_hi);
            if dy0 > 0.0 {
              draw_line_row_inbounds::<AVX2_ROUND>(row_ptr, &mut *meta_ptr, p0x, x_mid, dy0 * dir);
            }
            let dy1 = p1y - y_mid1;
            if dy1 > 0.0 {
              draw_line_row_inbounds::<AVX2_ROUND>(row_ptr.add(stride), &mut *meta_ptr.add(1), x_mid, p1x, dy1 * dir);
            }
          } else {
            let (y_end, _) = ceil_clamped_nonneg(p1y);
            let y_limit = y_end.min(h);
            #[cfg(all(target_arch = "aarch64", feature = "std"))]
            let dxdy = (p1x - p0x) * fast_recip_pos_24(dy_tot);
            #[cfg(not(all(target_arch = "aarch64", feature = "std")))]
            let dxdy = (p1x - p0x) / dy_tot;
            let dy0 = y_mid1 - p0y;
            let mut x = p0x;
            if dy0 > 0.0 {
              let xnext = clamp_x(x + dxdy * dy0, 0.5, x_hi);
              draw_line_row_inbounds::<AVX2_ROUND>(row_ptr, &mut *meta_ptr, x, xnext, dy0 * dir);
              x = xnext;
            }
            if y_start + 1 < y_limit {
              row_ptr = row_ptr.add(stride);
              meta_ptr = meta_ptr.add(1);
              let inner_end = rows_ptr.add(y_limit - 1);
              let abs_dxdy = dxdy.abs();
              if abs_dxdy == 0.0 {
                let x0floor = floor_nonneg_fast::<AVX2_ROUND>(x);
                let x0i = x.to_int_unchecked::<i32>() as usize;
                let x0i_u32 = x0i as u32;
                let x1i_u32 = (x0i + 1) as u32;
                let right = dir * (x - x0floor);
                let left = dir - right;
                #[cfg(target_arch = "aarch64")]
                {
                  use core::arch::aarch64::{vadd_f32, vld1_f32, vst1_f32};
                  let lr_arr = [left, right];
                  let lr_v = vld1_f32(lr_arr.as_ptr());
                  while meta_ptr < inner_end {
                    (*meta_ptr).0 = (*meta_ptr).0.min(x0i_u32);
                    (*meta_ptr).1 = (*meta_ptr).1.max(x1i_u32);
                    let p0 = row_ptr.add(x0i);
                    vst1_f32(p0, vadd_f32(vld1_f32(p0), lr_v));
                    row_ptr = row_ptr.add(stride);
                    meta_ptr = meta_ptr.add(1);
                  }
                }
                #[cfg(not(target_arch = "aarch64"))]
                while meta_ptr < inner_end {
                  (*meta_ptr).0 = (*meta_ptr).0.min(x0i_u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max(x1i_u32);
                  let p0 = row_ptr.add(x0i);
                  *p0 += left;
                  *p0.add(1) += right;
                  row_ptr = row_ptr.add(stride);
                  meta_ptr = meta_ptr.add(1);
                }
              } else if abs_dxdy <= 1.0 {
                let mut xm = x + 0.5 * dxdy;
                #[cfg(target_arch = "aarch64")]
                {
                  use core::arch::aarch64::{
                    vadd_f32, vaddq_f32, vcvtq_s32_f32, vdupq_n_f32, vget_high_f32, vget_low_f32, vgetq_lane_s32, vld1_f32, vld1q_f32, vmaxq_f32, vminq_f32, vmulq_f32, vrndmq_f32, vst1_f32, vsubq_f32,
                    vzip1q_f32, vzip2q_f32,
                  };
                  let inner_rows = inner_end.offset_from(meta_ptr) as usize;
                  if inner_rows >= 4 {
                    let step4 = vdupq_n_f32(4.0 * dxdy);
                    let dir_v = vdupq_n_f32(dir);
                    let lo_v = vdupq_n_f32(0.5);
                    let hi_v = vdupq_n_f32(x_hi);
                    let xm_init = [xm, xm + dxdy, xm + 2.0 * dxdy, xm + 3.0 * dxdy];
                    let mut xm_v = vld1q_f32(xm_init.as_ptr());
                    let mut rem4 = inner_rows >> 2;
                    while rem4 > 0 {
                      // Drift guard (identity in range): clamp lanes into `[0.5, w - 1]`.
                      let xc_v = vminq_f32(vmaxq_f32(xm_v, lo_v), hi_v);
                      let xmf_v = vrndmq_f32(xc_v);
                      let xi_v = vcvtq_s32_f32(xmf_v);
                      let r_v = vmulq_f32(dir_v, vsubq_f32(xc_v, xmf_v));
                      let l_v = vsubq_f32(dir_v, r_v);
                      let lr01 = vzip1q_f32(l_v, r_v);
                      let lr23 = vzip2q_f32(l_v, r_v);

                      let xi0 = vgetq_lane_s32::<0>(xi_v) as usize;
                      (*meta_ptr).0 = (*meta_ptr).0.min(xi0 as u32);
                      (*meta_ptr).1 = (*meta_ptr).1.max((xi0 + 1) as u32);
                      let p0 = row_ptr.add(xi0);
                      vst1_f32(p0, vadd_f32(vld1_f32(p0), vget_low_f32(lr01)));

                      let xi1 = vgetq_lane_s32::<1>(xi_v) as usize;
                      let mp1 = meta_ptr.add(1);
                      (*mp1).0 = (*mp1).0.min(xi1 as u32);
                      (*mp1).1 = (*mp1).1.max((xi1 + 1) as u32);
                      let p1 = row_ptr.add(stride + xi1);
                      vst1_f32(p1, vadd_f32(vld1_f32(p1), vget_high_f32(lr01)));

                      let xi2 = vgetq_lane_s32::<2>(xi_v) as usize;
                      let mp2 = meta_ptr.add(2);
                      (*mp2).0 = (*mp2).0.min(xi2 as u32);
                      (*mp2).1 = (*mp2).1.max((xi2 + 1) as u32);
                      let p2 = row_ptr.add(stride * 2 + xi2);
                      vst1_f32(p2, vadd_f32(vld1_f32(p2), vget_low_f32(lr23)));

                      let xi3 = vgetq_lane_s32::<3>(xi_v) as usize;
                      let mp3 = meta_ptr.add(3);
                      (*mp3).0 = (*mp3).0.min(xi3 as u32);
                      (*mp3).1 = (*mp3).1.max((xi3 + 1) as u32);
                      let p3 = row_ptr.add(stride * 3 + xi3);
                      vst1_f32(p3, vadd_f32(vld1_f32(p3), vget_high_f32(lr23)));

                      row_ptr = row_ptr.add(stride * 4);
                      meta_ptr = meta_ptr.add(4);
                      xm_v = vaddq_f32(xm_v, step4);
                      rem4 -= 1;
                    }
                    xm += ((inner_rows & !3) as f32) * dxdy;
                  }
                }
                while meta_ptr < inner_end {
                  // Drift guard: `xc ∈ [0.5, w - 1]` for any `w < 2^23`.
                  let xc = clamp_x(xm, 0.5, x_hi);
                  let xmf = floor_nonneg_fast::<AVX2_ROUND>(xc);
                  let xi = xc.to_int_unchecked::<i32>() as usize;
                  (*meta_ptr).0 = (*meta_ptr).0.min(xi as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max((xi + 1) as u32);
                  let right = dir * (xc - xmf);
                  let p0 = row_ptr.add(xi);
                  *p0 += dir - right;
                  *p0.add(1) += right;
                  xm += dxdy;
                  row_ptr = row_ptr.add(stride);
                  meta_ptr = meta_ptr.add(1);
                }
                x = clamp_x(xm - 0.5 * dxdy, 0.5, x_hi);
              } else {
                #[cfg(all(target_arch = "aarch64", feature = "std"))]
                let s = fast_recip_pos_24(abs_dxdy);
                #[cfg(not(all(target_arch = "aarch64", feature = "std")))]
                let s = 1.0 / abs_dxdy;
                let half_s = 0.5 * s;
                let ds = dir * s;
                let pos = dxdy > 0.0;
                while meta_ptr < inner_end {
                  // Drift guard: keeps `x0, x1 ∈ [0.5, w - 1]` for any `w, h < 2^23`.
                  let xnext = clamp_x(x + dxdy, 0.5, x_hi);
                  let (x0, x1) = if pos { (x, xnext) } else { (xnext, x) };
                  let x0floor = floor_nonneg_fast::<AVX2_ROUND>(x0);
                  let x0i = x0.to_int_unchecked::<i32>() as usize;
                  if x1 <= x0floor + 2.0 {
                    let x1i = x0i + 2;
                    (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
                    (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
                    let omt = (x0floor + 1.0) - x0;
                    let a0 = half_s * omt * omt;
                    let x1f = x1 - (x0floor + 1.0);
                    let am = half_s * x1f * x1f;
                    let p0 = row_ptr.add(x0i);
                    *p0 += dir * a0;
                    *p0.add(1) += dir * (1.0 - a0 - am);
                    *p0.add(2) += dir * am;
                  } else {
                    let (x1i, x1ceil) = ceil_clamped_nonneg(x1);
                    (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
                    (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
                    draw_line_row_wide_preinv(row_ptr, x0i, x1i, x0, x0floor, x1, x1ceil, dir, s, half_s, ds);
                  }
                  x = xnext;
                  row_ptr = row_ptr.add(stride);
                  meta_ptr = meta_ptr.add(1);
                }
              }
              let y_last = ((y_limit - 1) as i32) as f32;
              let dy_last = p1y - y_last;
              if dy_last > 0.0 {
                let xnext = clamp_x(x + dxdy * dy_last, 0.5, x_hi);
                draw_line_row_inbounds::<AVX2_ROUND>(row_ptr, &mut *meta_ptr, x, xnext, dy_last * dir);
              }
            }
          }
        }
      }
      px = nx;
      py = ny;
    }
  }
}

/// Outlined 3+-column trapezoid deposit with pre-inverted slope (`s = 1 / |dxdy|`),
/// avoiding per-row `fdiv` inside shallow multi-row interior loops.
///
/// # Safety
/// Caller must guarantee `x0i + 2 < x1i <= w` and `row_ptr` has `w + 2` slots.
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn draw_line_row_wide_preinv(row_ptr: *mut f32, x0i: usize, x1i: usize, x0: f32, x0floor: f32, x1: f32, x1ceil: f32, d: f32, s: f32, half_s: f32, ds: f32) {
  let x0f = x0 - x0floor;
  let omt = 1.0 - x0f;
  let a0 = half_s * omt * omt;
  let x1f = x1 - x1ceil + 1.0;
  let am = half_s * x1f * x1f;
  // SAFETY: Caller guarantees `x0i + 2 < x1i <= w` and `row_ptr` has `w + 2` slots.
  unsafe {
    *row_ptr.add(x0i) += d * a0;
    let a1 = s * (1.5 - x0f);
    *row_ptr.add(x0i + 1) += d * (a1 - a0);
    let mut c = x0i + 2;
    let mid_end = x1i - 1;
    #[cfg(target_arch = "aarch64")]
    {
      use core::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vst1q_f32};
      let dsv = vdupq_n_f32(ds);
      while c + 8 <= mid_end {
        let p = row_ptr.add(c);
        let a = vld1q_f32(p);
        let b = vld1q_f32(p.add(4));
        vst1q_f32(p, vaddq_f32(a, dsv));
        vst1q_f32(p.add(4), vaddq_f32(b, dsv));
        c += 8;
      }
      if c + 4 <= mid_end {
        let p = row_ptr.add(c);
        vst1q_f32(p, vaddq_f32(vld1q_f32(p), dsv));
        c += 4;
      }
    }
    while c < mid_end {
      *row_ptr.add(c) += ds;
      c += 1;
    }
    let a2 = a1 + ((x1i - x0i - 3) as i32) as f32 * s;
    *row_ptr.add(mid_end) += d * (1.0 - a2 - am);
    *row_ptr.add(x1i) += d * am;
  }
}

/// Outlined 3+-column trapezoid deposit so LLVM doesn't hoist auto-vectorized
/// middle-loop pointers or spill callee-saved registers in the hot 1–2-column
/// scanline loop of `Rasterizer::fill_contours_translated`.
///
/// # Safety
/// Caller must guarantee `x0i + 2 < x1i <= w` and `row_ptr` has `w + 2` slots.
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn draw_line_row_wide(row_ptr: *mut f32, x0i: usize, x1i: usize, x0: f32, x0floor: f32, x1: f32, x1ceil: f32, d: f32) {
  #[cfg(all(target_arch = "aarch64", feature = "std"))]
  let s = fast_recip_pos_24(x1 - x0);
  #[cfg(not(all(target_arch = "aarch64", feature = "std")))]
  let s = 1.0 / (x1 - x0);
  let x0f = x0 - x0floor;
  let a0 = 0.5 * s * (1.0 - x0f) * (1.0 - x0f);
  let x1f = x1 - x1ceil + 1.0;
  let am = 0.5 * s * x1f * x1f;
  // SAFETY: Caller guarantees `x0i + 2 < x1i <= w` and `row_ptr` has `w + 2` slots.
  unsafe {
    *row_ptr.add(x0i) += d * a0;
    let a1 = s * (1.5 - x0f);
    *row_ptr.add(x0i + 1) += d * (a1 - a0);
    let ds = d * s;
    let mut c = x0i + 2;
    let mid_end = x1i - 1;
    #[cfg(target_arch = "aarch64")]
    {
      use core::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vst1q_f32};
      let dsv = vdupq_n_f32(ds);
      while c + 8 <= mid_end {
        let p = row_ptr.add(c);
        let a = vld1q_f32(p);
        let b = vld1q_f32(p.add(4));
        vst1q_f32(p, vaddq_f32(a, dsv));
        vst1q_f32(p.add(4), vaddq_f32(b, dsv));
        c += 8;
      }
      if c + 4 <= mid_end {
        let p = row_ptr.add(c);
        vst1q_f32(p, vaddq_f32(vld1q_f32(p), dsv));
        c += 4;
      }
    }
    while c < mid_end {
      *row_ptr.add(c) += ds;
      c += 1;
    }
    let a2 = a1 + ((x1i - x0i - 3) as i32) as f32 * s;
    *row_ptr.add(mid_end) += d * (1.0 - a2 - am);
    *row_ptr.add(x1i) += d * am;
  }
}

/// Exact `c.floor()` for `c` already proven finite and in `[0.0, 2^23]`.
///
/// # Safety
/// `c` must be finite and in `[0.0, 2^23]`; if `AVX2_ROUND`, the CPU must support AVX2 (implies SSE4.1).
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn floor_nonneg_fast<const AVX2_ROUND: bool>(c: f32) -> f32 {
  #[cfg(all(target_arch = "aarch64", feature = "std"))]
  {
    let _ = AVX2_ROUND;
    c.floor()
  }
  #[cfg(not(all(target_arch = "aarch64", feature = "std")))]
  {
    #[cfg(target_arch = "x86_64")]
    if AVX2_ROUND {
      #[cfg(feature = "std")]
      {
        return c.floor();
      }
      #[cfg(not(feature = "std"))]
      {
        use core::arch::x86_64::{_mm_cvtss_f32, _mm_floor_ss, _mm_set_ss};
        // SAFETY: SSE4.1 is implied by AVX2 (`AVX2_ROUND == true`).
        return unsafe {
          let v = _mm_set_ss(c);
          _mm_cvtss_f32(_mm_floor_ss(v, v))
        };
      }
    }
    // SAFETY: Caller guarantees `c` is finite and in `[0.0, 2^23]`.
    (unsafe { c.to_int_unchecked::<i32>() }) as f32
  }
}

/// Fast pipelined reciprocal (`~16-bit` accuracy via ARM64 `frecpe` + 1 Newton
/// step `frecps`) for strictly positive finite `dx > 0`.
#[cfg(all(target_arch = "aarch64", feature = "std"))]
#[inline(always)]
fn fast_recip_pos(dx: f32) -> f32 {
  use core::arch::aarch64::{vrecpes_f32, vrecpss_f32};
  // SAFETY: NEON FP reciprocal estimate/step are architecturally mandatory on aarch64.
  #[allow(unsafe_code)]
  unsafe {
    let e = vrecpes_f32(dx);
    e * vrecpss_f32(dx, e)
  }
}

/// # Safety
/// `x0`, `x1`, and `xm` are finite in `[0.0, wmax] < 2^23`, and caller must guarantee `row_ptr` has `w + 2`
/// writable floats (`0..=w+1`).
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn draw_line_row_scalar<const AVX2_ROUND: bool>(row_ptr: *mut f32, row_meta: &mut (u32, u32), x: f32, xnext: f32, d: f32, wmax: f32) {
  let (x0_raw, x1_raw) = if x < xnext { (x, xnext) } else { (xnext, x) };
  let x0 = clamp_0_hi(x0_raw, wmax);
  let x1 = clamp_0_hi(x1_raw, wmax);
  // SAFETY: `x0`, `x1`, and `xm` are finite in `[0.0, wmax] < 2^23`, and caller
  // guarantees `row_ptr` has `w + 2` writable floats (`0..=w+1`).
  unsafe {
    if x1 - x0 <= 1.0 {
      // Midpoint 2-slot deposition: matches `CellRaster` for `|dx| <= 1 px`,
      // exact winding conservation + exact seam cancellation, zero division.
      let xm = clamp_0_hi(0.5 * (x + xnext), wmax);
      let xmf = floor_nonneg_fast::<AVX2_ROUND>(xm);
      let xi = xm.to_int_unchecked::<i32>() as usize;
      let x1i = xi + usize::from(xm > xmf);
      row_meta.0 = row_meta.0.min(xi as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      let right = d * (xm - xmf);
      let p0 = row_ptr.add(xi);
      *p0 += d - right;
      *p0.add(1) += right;
      return;
    }
    let x0floor = floor_nonneg_fast::<AVX2_ROUND>(x0);
    let x0i = x0.to_int_unchecked::<i32>() as usize;
    if x1 <= x0floor + 2.0 {
      let x1i = x0i + 2;
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      #[cfg(all(target_arch = "aarch64", feature = "std"))]
      let half_s = 0.5 * fast_recip_pos(x1 - x0);
      #[cfg(not(all(target_arch = "aarch64", feature = "std")))]
      let half_s = 0.5 / (x1 - x0);
      let omt = (x0floor + 1.0) - x0;
      let a0 = half_s * omt * omt;
      let x1f = x1 - (x0floor + 1.0);
      let am = half_s * x1f * x1f;
      let p0 = row_ptr.add(x0i);
      *p0 += d * a0;
      *p0.add(1) += d * (1.0 - a0 - am);
      *p0.add(2) += d * am;
    } else {
      let (x1i, x1ceil) = {
        #[cfg(target_arch = "x86_64")]
        if AVX2_ROUND {
          #[cfg(feature = "std")]
          let cv = x1.ceil();
          #[cfg(not(feature = "std"))]
          let cv = {
            use core::arch::x86_64::{_mm_ceil_ss, _mm_cvtss_f32, _mm_set_ss};
            let v = _mm_set_ss(x1);
            _mm_cvtss_f32(_mm_ceil_ss(v, v))
          };
          (cv.to_int_unchecked::<i32>() as usize, cv)
        } else {
          ceil_clamped_nonneg(x1)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
          ceil_clamped_nonneg(x1)
        }
      };
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      draw_line_row_wide(row_ptr, x0i, x1i, x0, x0floor, x1, x1ceil, d);
    }
  }
}

#[inline(always)]
fn sweep_row_nz_aa_scalar(row: &mut [f32], cov: &mut [u8]) {
  let mut sum = 0.0f32;
  for (dst, src) in cov.iter_mut().zip(row.iter_mut()) {
    let delta = *src;
    *src = 0.0;
    sum += delta;
    let a = sum.abs();
    let c = if a < 1.0 { a } else { 1.0 };
    // SAFETY: `a = sum.abs()` is non-negative for all non-NaN floats, and
    // `if a < 1.0 { a } else { 1.0 }` maps NaN/+Inf/>=1.0 to 1.0, so `c` is
    // finite in `[0.0, 1.0]` and `c * 255.0 + 0.5` is in `[0.5, 255.5]`.
    #[allow(unsafe_code)]
    let q = unsafe { (c * 255.0 + 0.5).to_int_unchecked::<i32>() };
    *dst = q as u8;
  }
}

/// 4-wide NEON NonZero+AA row sweep with fast zero-delta interior skipping.
/// Uses separate `vmulq_f32` + `vaddq_f32` (no FMA) to stay bit-exact with
/// `sweep_row_nz_aa_scalar`.
///
/// # Safety
/// NEON (architecturally mandatory on aarch64). Bounds are derived from the slices (`n =
/// row.len().min(cov.len())`), so there is no other precondition.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn sweep_row_nz_aa_neon(row: &mut [f32], cov: &mut [u8]) {
  use core::arch::aarch64::{
    vabsq_f32, vaddq_f32, vcombine_u16, vcvtq_u32_f32, vdupq_laneq_f32, vdupq_n_f32, vextq_f32, vfmaq_f32, vget_lane_u32, vgetq_lane_f32, vld1q_f32, vminq_f32, vmovn_u16, vmovn_u32,
    vreinterpret_u32_u8, vst1q_f32,
  };
  let n = row.len().min(cov.len());
  let row_ptr = row.as_mut_ptr();
  let cov_ptr = cov.as_mut_ptr();
  let zero = vdupq_n_f32(0.0);
  let one = vdupq_n_f32(1.0);
  let scale = vdupq_n_f32(255.0);
  let half = vdupq_n_f32(0.5);
  let mut sum_v = zero;
  let mut cur_cov4 = 0u32;
  let mut i = 0usize;
  // SAFETY: `i + 4 <= n <= row.len().min(cov.len())` throughout the loop.
  unsafe {
    while i + 4 <= n {
      let p = row_ptr.add(i);
      let w0 = p.cast::<u64>().read_unaligned();
      let w1 = p.add(2).cast::<u64>().read_unaligned();
      if (w0 | w1) == 0 {
        cov_ptr.add(i).cast::<u32>().write_unaligned(cur_cov4);
        i += 4;
        continue;
      }
      let d = vld1q_f32(p);
      vst1q_f32(p, zero);
      let t1 = vaddq_f32(d, vextq_f32::<3>(zero, d));
      let t2 = vaddq_f32(t1, vextq_f32::<2>(zero, t1));
      let sv = vaddq_f32(sum_v, t2);
      sum_v = vdupq_laneq_f32::<3>(sv);
      let c = vminq_f32(vabsq_f32(sv), one);
      let q = vcvtq_u32_f32(vfmaq_f32(half, c, scale));
      let q16 = vmovn_u32(q);
      let q8 = vmovn_u16(vcombine_u16(q16, q16));
      let packed = vget_lane_u32::<0>(vreinterpret_u32_u8(q8));
      cov_ptr.add(i).cast::<u32>().write_unaligned(packed);
      cur_cov4 = (packed >> 24).wrapping_mul(0x0101_0101);
      i += 4;
    }
    let mut sum = vgetq_lane_f32::<3>(sum_v);
    while i < n {
      let p = row_ptr.add(i);
      let delta = *p;
      *p = 0.0;
      sum += delta;
      let a = sum.abs();
      let c = if a < 1.0 { a } else { 1.0 };
      *cov_ptr.add(i) = (c * 255.0 + 0.5).to_int_unchecked::<i32>() as u8;
      i += 1;
    }
  }
}

/// Hoisted per-shape fused NonZero+AA NEON sweep + radial gradient fill (+ optional
/// coverage capture) on ARM64: sweeps `acc` directly into radial LUT blends without
/// writing or scanning `self.cov`, clips transparent outer radial regions per-row
/// in pre-scaled `f32`, and blends AA edges in NEON (zero scalar edge `.sqrt()`).
///
/// # Safety
/// NEON (architecturally mandatory on aarch64). That is the only precondition: every `rows`/`acc`/`pixels`
/// bound (incl. `stride == w + 1`) is validated by the hoisted header guard, which returns early otherwise.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
#[cold]
unsafe fn sweep_and_fill_radial_rows_neon(
  acc: &mut [f32],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  lut: &[u32; 1024],
  opaque_lut: bool,
  inv_a: f32,
  inv_b: f32,
  inv_c: f32,
  inv_d: f32,
  inv_tx: f32,
  inv_ty: f32,
  sx: f32,
  sy: f32,
  inv_r: f32,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
) -> (usize, usize, usize, usize) {
  use core::arch::aarch64::{
    uint32x4_t, uint8x16_t, vabsq_f32, vaddq_f32, vcombine_u16, vcombine_u64, vcreate_u64, vcvtnq_u32_f32, vcvtq_u32_f32, vdupq_laneq_f32, vdupq_n_f32, vdupq_n_u16, vdupq_n_u32, vextq_f32,
    vfmaq_f32, vget_lane_u32, vget_lane_u64, vget_low_u8, vgetq_lane_f32, vld1q_f32, vld1q_u32, vld1q_u8, vmaxvq_u32, vminq_f32, vmovn_u16, vmovn_u32,
    vmulq_f32, vmull_high_u8, vmull_u8, vorrq_u32, vqaddq_u8, vqtbl1q_u8, vreinterpret_u32_u8, vreinterpretq_u32_f32, vreinterpretq_u8_u32, vreinterpretq_u8_u64, vrshrn_high_n_u16, vrshrn_n_u16,
    vrsraq_n_u16, vsqrtq_f32, vst1q_f32, vst1q_u8,
  };
  let rows_len = rows.len();
  let acc_len = acc.len();
  let px_len = pixels.len();
  if y_end >= rows_len || stride != w + 1 || (y_end + 1).saturating_mul(w) > px_len || (y_end + 1).saturating_mul(stride) > acc_len {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let k_scale = inv_r * 1023.0;
  let sda = inv_a * k_scale;
  let sdb = inv_b * k_scale;
  let sdc = inv_c * k_scale;
  let sdd = inv_d * k_scale;
  let base_sx0 = (inv_a * 0.5 + inv_tx - sx) * k_scale;
  let base_sy0 = (inv_b * 0.5 + inv_ty - sy) * k_scale;
  let db_zero = inv_b == 0.0;
  let outer_zero = lut[1023] == 0;
  let (_first_vary, last_vary) = crate::simd::radial_lut_flat_bounds(lut);
  let a_sq = sda * sda + sdb * sdb;
  let inv_a_sq = if a_sq > 1e-12 { 1.0 / a_sq } else { 0.0 };
  let r_safe = (last_vary as f32) + 1.5;
  let r_safe_sq = r_safe * r_safe;

  let zero = vdupq_n_f32(0.0);
  let one = vdupq_n_f32(1.0);
  let scale255 = vdupq_n_f32(255.0);
  let half = vdupq_n_f32(0.5);
  let max_sv = vdupq_n_f32(1023.0);
  let sdav = vdupq_n_f32(sda);
  let sdbv = vdupq_n_f32(sdb);
  let step4_x = vdupq_n_f32(4.0 * sda);
  let step4_y = vdupq_n_f32(4.0 * sdb);
  let lanes_arr = [0.0f32, 1.0, 2.0, 3.0];
  let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  let cov_idx: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
  // SAFETY: `lanes_arr: [f32; 4]` and `alpha_idx`/`cov_idx: [u8; 16]` are live locals, exactly the 16 bytes each
  // `vld1q_*` reads (AArch64 `vld1q` is an unaligned read); NEON is mandatory on aarch64.
  let (lanes, aidx, idx_tbl) = unsafe { (vld1q_f32(lanes_arr.as_ptr()), vld1q_u8(alpha_idx.as_ptr()), vld1q_u8(cov_idx.as_ptr())) };

  /// # Safety
  /// caller must guarantee `dp` addresses the required writable pixels of the current row span and every
  /// `idx` lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each
  /// `lut_ptr.add(lane)` reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
  #[inline]
  #[target_feature(enable = "neon")]
  unsafe fn over_4(d: uint8x16_t, s: uint8x16_t, aidx: uint8x16_t) -> uint8x16_t {
    let sa = vqtbl1q_u8(s, aidx);
    let c255 = vdupq_n_u16(255);
    let p_lo = vmull_u8(vget_low_u8(d), vget_low_u8(sa));
    let p_hi = vmull_high_u8(d, sa);
    let sub = core::arch::aarch64::vaddhn_high_u16(core::arch::aarch64::vaddhn_u16(p_lo, c255), p_hi, c255);
    vqaddq_u8(s, core::arch::aarch64::vsubq_u8(d, sub))
  }

  /// # Safety
  /// caller must guarantee `dp` addresses the required writable pixels of the current row span and every
  /// `idx` lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each
  /// `lut_ptr.add(lane)` reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
  #[inline]
  #[target_feature(enable = "neon")]
  unsafe fn blend_full_4(lut_ptr: *const u32, idx: uint32x4_t, dp: *mut u8, aidx: uint8x16_t, opaque: bool) {
    let k = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx)));
    // SAFETY: caller guarantees `dp` addresses the required writable pixels of the current row span and every `idx`
    // lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each `lut_ptr.add(lane)`
    // reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
    unsafe {
      let p0 = *lut_ptr.add((k & 0xffff) as usize);
      let p1 = *lut_ptr.add(((k >> 16) & 0xffff) as usize);
      let p2 = *lut_ptr.add(((k >> 32) & 0xffff) as usize);
      let p3 = *lut_ptr.add((k >> 48) as usize);
      if !opaque && (p0 | p1 | p2 | p3) == 0 {
        return;
      }
      let lo = u64::from(p0) | (u64::from(p1) << 32);
      let hi = u64::from(p2) | (u64::from(p3) << 32);
      if opaque || (p0 & p1 & p2 & p3) >= 0xff00_0000 {
        let wp = dp.cast::<u64>();
        wp.write_unaligned(lo);
        wp.add(1).write_unaligned(hi);
        return;
      }
      let sv = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
      let dv = vld1q_u8(dp);
      vst1q_u8(dp, over_4(dv, sv, aidx));
    }
  }

  /// # Safety
  /// caller must guarantee `dp` addresses the required writable pixels of the current row span and every
  /// `idx` lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each
  /// `lut_ptr.add(lane)` reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
  #[inline]
  #[target_feature(enable = "neon")]
  unsafe fn blend_full_8(lut_ptr: *const u32, idx0: uint32x4_t, idx1: uint32x4_t, dp: *mut u8, aidx: uint8x16_t, opaque: bool) {
    let k0 = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx0)));
    let k1 = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx1)));
    // SAFETY: caller guarantees `dp` addresses the required writable pixels of the current row span and every `idx`
    // lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each `lut_ptr.add(lane)`
    // reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
    unsafe {
      let p0 = *lut_ptr.add((k0 & 0xffff) as usize);
      let p1 = *lut_ptr.add(((k0 >> 16) & 0xffff) as usize);
      let p2 = *lut_ptr.add(((k0 >> 32) & 0xffff) as usize);
      let p3 = *lut_ptr.add((k0 >> 48) as usize);
      let p4 = *lut_ptr.add((k1 & 0xffff) as usize);
      let p5 = *lut_ptr.add(((k1 >> 16) & 0xffff) as usize);
      let p6 = *lut_ptr.add(((k1 >> 32) & 0xffff) as usize);
      let p7 = *lut_ptr.add((k1 >> 48) as usize);
      let lo0 = u64::from(p0) | (u64::from(p1) << 32);
      let hi0 = u64::from(p2) | (u64::from(p3) << 32);
      let lo1 = u64::from(p4) | (u64::from(p5) << 32);
      let hi1 = u64::from(p6) | (u64::from(p7) << 32);
      if !opaque && (lo0 | hi0 | lo1 | hi1) == 0 {
        return;
      }
      if opaque || ((lo0 & hi0 & lo1 & hi1) & 0xff00_0000_ff00_0000) == 0xff00_0000_ff00_0000 {
        let wp = dp.cast::<u64>();
        wp.write_unaligned(lo0);
        wp.add(1).write_unaligned(hi0);
        wp.add(2).write_unaligned(lo1);
        wp.add(3).write_unaligned(hi1);
        return;
      }
      let sv0 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo0), vcreate_u64(hi0)));
      let sv1 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo1), vcreate_u64(hi1)));
      let dv0 = vld1q_u8(dp);
      let dv1 = vld1q_u8(dp.add(16));
      vst1q_u8(dp, over_4(dv0, sv0, aidx));
      vst1q_u8(dp.add(16), over_4(dv1, sv1, aidx));
    }
  }

  /// # Safety
  /// caller must guarantee `dp` addresses the required writable pixels of the current row span and every
  /// `idx` lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each
  /// `lut_ptr.add(lane)` reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
  #[inline]
  #[target_feature(enable = "neon")]
  unsafe fn blend_cov_4(lut_ptr: *const u32, idx: uint32x4_t, cov4: u32, dp: *mut u8, aidx: uint8x16_t, idx_tbl: uint8x16_t) {
    let k = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx)));
    // SAFETY: caller guarantees `dp` addresses the required writable pixels of the current row span and every `idx`
    // lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each `lut_ptr.add(lane)`
    // reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
    unsafe {
      let p0 = *lut_ptr.add((k & 0xffff) as usize);
      let p1 = *lut_ptr.add(((k >> 16) & 0xffff) as usize);
      let p2 = *lut_ptr.add(((k >> 32) & 0xffff) as usize);
      let p3 = *lut_ptr.add((k >> 48) as usize);
      if (p0 | p1 | p2 | p3) == 0 {
        return;
      }
      let lo = u64::from(p0) | (u64::from(p1) << 32);
      let hi = u64::from(p2) | (u64::from(p3) << 32);
      let sv_raw = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
      let cov16 = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(cov4)), idx_tbl);
      let pl = vmull_u8(vget_low_u8(sv_raw), vget_low_u8(cov16));
      let ph = vmull_high_u8(sv_raw, cov16);
      let s_lo = vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(pl, pl));
      let sv = vrshrn_high_n_u16::<8>(s_lo, vrsraq_n_u16::<8>(ph, ph));
      let dv = vld1q_u8(dp);
      vst1q_u8(dp, over_4(dv, sv, aidx));
    }
  }

  let lut_ptr = lut.as_ptr();
  let rows_ptr = rows.as_mut_ptr();
  let acc_base_ptr = acc.as_mut_ptr();
  let px_base_ptr = pixels.as_mut_ptr();
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;

  for y in y_start..=y_end {
    // SAFETY: `y_start <= y <= y_end < rows.len()` (header guard), and `rows_ptr` is the only live pointer derived
    // from `rows`.
    let (rx0, rx1) = unsafe { *rows_ptr.add(y) };
    if rx0 == ROW_EMPTY.0 {
      continue;
    }
    // SAFETY: `y <= y_end < rows.len()` (header guard); exclusive access through `rows_ptr`.
    unsafe {
      *rows_ptr.add(y) = ROW_EMPTY;
    }
    let x0 = (rx0 as usize).min(w - 1);
    let x1 = (rx1 as usize + 1).min(w);
    if x1 <= x0 {
      continue;
    }
    let n = x1 - x0;
    let row_base_acc = y * stride;
    let clear_x1 = (rx1 as usize + 2).min(stride);
    let yf = (y as i32) as f32 + 0.5;
    let row_sx0 = base_sx0 + sdc * yf;
    let row_sy0 = base_sy0 + sdd * yf;

    // Row-level transparent outer radial skip when `!capture`: just clear `acc` and skip!
    let (clip_lo, clip_hi) = if outer_zero && inv_a_sq > 0.0 {
      let cross = row_sx0 * sdb - row_sy0 * sda;
      let g_min = (cross * cross) * inv_a_sq;
      if g_min >= r_safe_sq {
        if !capture {
          // SAFETY: `x0 < clear_x1 <= stride` and `y <= y_end` with `(y_end + 1) * stride <= acc.len()`; the zeroing loop
          // writes exactly `clear_x1 - x0` slots from `acc_base_ptr + y*stride + x0` (unaligned AArch64 stores).
          unsafe {
            let mut p = acc_base_ptr.add(row_base_acc + x0);
            let mut rem = clear_x1 - x0;
            while rem >= 4 {
              vst1q_f32(p, zero);
              p = p.add(4);
              rem -= 4;
            }
            while rem > 0 {
              *p = 0.0;
              p = p.add(1);
              rem -= 1;
            }
          }
          continue;
        }
        (n, n)
      } else {
        let b_lin = row_sx0 * sda + row_sy0 * sdb;
        let x_star = -b_lin * inv_a_sq;
        let half_w = ((r_safe_sq - g_min) * inv_a_sq).sqrt();
        let x0_f = (x0 as i32) as f32;
        let n_f = (n as i32) as f32;
        let rel_lo = (x_star - half_w) - x0_f;
        let rel_hi = (x_star + half_w) - x0_f;
        if rel_hi < -1.0 || rel_lo > n_f {
          if !capture {
            // SAFETY: `x0 < clear_x1 <= stride` and `y <= y_end` with `(y_end + 1) * stride <= acc.len()`; the zeroing loop
            // writes exactly `clear_x1 - x0` slots from `acc_base_ptr + y*stride + x0` (unaligned AArch64 stores).
            unsafe {
              let mut p = acc_base_ptr.add(row_base_acc + x0);
              let mut rem = clear_x1 - x0;
              while rem >= 4 {
                vst1q_f32(p, zero);
                p = p.add(4);
                rem -= 4;
              }
              while rem > 0 {
                *p = 0.0;
                p = p.add(1);
                rem -= 1;
              }
            }
            continue;
          }
          (n, n)
        } else {
          let ilo = if rel_lo > 1.0 { (rel_lo.floor() - 1.0).min(n_f) as usize } else { 0 };
          let ihi = if rel_hi < n_f - 1.0 { (rel_hi.ceil() + 1.0).max(0.0).min(n_f) as usize } else { n };
          (ilo, ihi)
        }
      }
    } else {
      (0, n)
    };

    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }

    let cov_ptr = if capture {
      let base = data_out.len();
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` just ran, so `capacity >= len + n` and `as_mut_ptr().add(len)` stays inside the
      // allocation; `cov_ptr` is only written at `[0, n)` before `set_len`, and `data_out` is not touched in between.
      unsafe { data_out.as_mut_ptr().add(base) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: header guard gives `(y_end + 1) * stride <= acc.len()` and `stride == w + 1`; with `y <= y_end` and
    // `x0 < x1 <= w`, the row span `[y*stride + x0, y*stride + x1]` is in bounds.
    let row_ptr = unsafe { acc_base_ptr.add(row_base_acc + x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { px_base_ptr.add(y * w + x0) };
    let sy_sq = vdupq_n_f32(row_sy0 * row_sy0);
    let mut sum_v = zero;
    let mut cur_cov = 0u8;
    let mut i = 0usize;

    // SAFETY: every access is `row_ptr`/`dst_ptr`/`cov_ptr` at offsets `[i, i + K)` with `i + K <= n` (vector steps)
    // or `i < n` (scalar tail), each pointer valid for `n` elements (see above); LUT indices are clamped to
    // `0..=1023`; NEON is architecturally mandatory on aarch64.
    unsafe {
      while i + 4 <= n {
        let p = row_ptr.add(i);
        let d = vld1q_f32(p);
        if vmaxvq_u32(vreinterpretq_u32_f32(d)) == 0 {
          if cur_cov == 255 {
            // Fast full-coverage radial interior run: advance in 8-pixel zero-delta chunks!
            let in_clip = i + 4 > clip_lo && i < clip_hi;
            if in_clip {
              let col_f = ((x0 + i) as i32) as f32;
              let sx_v = vfmaq_f32(vdupq_n_f32(row_sx0 + col_f * sda), lanes, sdav);
              let sq = if db_zero {
                vsqrtq_f32(vfmaq_f32(sy_sq, sx_v, sx_v))
              } else {
                let sy_v = vfmaq_f32(vdupq_n_f32(row_sy0 + col_f * sdb), lanes, sdbv);
                vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_v, sy_v), sx_v, sx_v))
              };
              let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
              blend_full_4(lut_ptr, idx, dst_ptr.add(i).cast::<u8>(), aidx, opaque_lut);
            }
            if capture {
              cov_ptr.add(i).cast::<u32>().write_unaligned(u32::MAX);
            }
            i += 4;
            if i + 8 <= n {
              let col_f = ((x0 + i) as i32) as f32;
              let mut sx0 = vfmaq_f32(vdupq_n_f32(row_sx0 + col_f * sda), lanes, sdav);
              let mut sx1 = vaddq_f32(sx0, step4_x);
              let step8_x = vdupq_n_f32(8.0 * sda);
              let mut sy0 = vfmaq_f32(vdupq_n_f32(row_sy0 + col_f * sdb), lanes, sdbv);
              let mut sy1 = vaddq_f32(sy0, step4_y);
              let step8_y = vdupq_n_f32(8.0 * sdb);
              while i + 8 <= n {
                let q = row_ptr.add(i).cast::<u32>();
                if vmaxvq_u32(vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4)))) != 0 {
                  break;
                }
                if i + 8 > clip_lo && i < clip_hi {
                  let (sq0, sq1) = if db_zero {
                    (vsqrtq_f32(vfmaq_f32(sy_sq, sx0, sx0)), vsqrtq_f32(vfmaq_f32(sy_sq, sx1, sx1)))
                  } else {
                    (vsqrtq_f32(vfmaq_f32(vmulq_f32(sy0, sy0), sx0, sx0)), vsqrtq_f32(vfmaq_f32(vmulq_f32(sy1, sy1), sx1, sx1)))
                  };
                  let idx0 = vcvtnq_u32_f32(vminq_f32(sq0, max_sv));
                  let idx1 = vcvtnq_u32_f32(vminq_f32(sq1, max_sv));
                  blend_full_8(lut_ptr, idx0, idx1, dst_ptr.add(i).cast::<u8>(), aidx, opaque_lut);
                }
                if capture {
                  cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
                }
                sx0 = vaddq_f32(sx0, step8_x);
                sx1 = vaddq_f32(sx1, step8_x);
                if !db_zero {
                  sy0 = vaddq_f32(sy0, step8_y);
                  sy1 = vaddq_f32(sy1, step8_y);
                }
                i += 8;
              }
            }
            continue;
          } else if cur_cov == 0 {
            if capture {
              cov_ptr.add(i).cast::<u32>().write_unaligned(0);
            }
            i += 4;
            while i + 16 <= n {
              let q = row_ptr.add(i).cast::<u32>();
              let z = vorrq_u32(
                vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4))),
                vorrq_u32(vld1q_u32(q.add(8)), vld1q_u32(q.add(12))),
              );
              if vmaxvq_u32(z) != 0 {
                break;
              }
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(0);
                cov_ptr.add(i + 8).cast::<u64>().write_unaligned(0);
              }
              i += 16;
            }
            continue;
          } else {
            let cov4 = u32::from(cur_cov).wrapping_mul(0x0101_0101);
            if capture {
              cov_ptr.add(i).cast::<u32>().write_unaligned(cov4);
            }
            if i + 4 > clip_lo && i < clip_hi {
              let col_f = ((x0 + i) as i32) as f32;
              let sx_v = vfmaq_f32(vdupq_n_f32(row_sx0 + col_f * sda), lanes, sdav);
              let sq = if db_zero {
                vsqrtq_f32(vfmaq_f32(sy_sq, sx_v, sx_v))
              } else {
                let sy_v = vfmaq_f32(vdupq_n_f32(row_sy0 + col_f * sdb), lanes, sdbv);
                vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_v, sy_v), sx_v, sx_v))
              };
              let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
              blend_cov_4(lut_ptr, idx, cov4, dst_ptr.add(i).cast::<u8>(), aidx, idx_tbl);
            }
            i += 4;
            continue;
          }
        }
        vst1q_f32(p, zero);
        let t1 = vaddq_f32(d, vextq_f32::<3>(zero, d));
        let t2 = vaddq_f32(t1, vextq_f32::<2>(zero, t1));
        let sv = vaddq_f32(sum_v, t2);
        sum_v = vdupq_laneq_f32::<3>(sv);
        let c = vminq_f32(vabsq_f32(sv), one);
        let q = vcvtq_u32_f32(vfmaq_f32(half, c, scale255));
        let q16 = vmovn_u32(q);
        let q8 = vmovn_u16(vcombine_u16(q16, q16));
        let packed = vget_lane_u32::<0>(vreinterpret_u32_u8(q8));
        if capture {
          cov_ptr.add(i).cast::<u32>().write_unaligned(packed);
        }
        cur_cov = (packed >> 24) as u8;
        if packed != 0 && i + 4 > clip_lo && i < clip_hi {
          let col_f = ((x0 + i) as i32) as f32;
          let sx_v = vfmaq_f32(vdupq_n_f32(row_sx0 + col_f * sda), lanes, sdav);
          let sq = if db_zero {
            vsqrtq_f32(vfmaq_f32(sy_sq, sx_v, sx_v))
          } else {
            let sy_v = vfmaq_f32(vdupq_n_f32(row_sy0 + col_f * sdb), lanes, sdbv);
            vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_v, sy_v), sx_v, sx_v))
          };
          let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
          if packed == u32::MAX {
            blend_full_4(lut_ptr, idx, dst_ptr.add(i).cast::<u8>(), aidx, opaque_lut);
          } else {
            blend_cov_4(lut_ptr, idx, packed, dst_ptr.add(i).cast::<u8>(), aidx, idx_tbl);
          }
        }
        i += 4;
      }
      let mut sum = vgetq_lane_f32::<3>(sum_v);
      while i < n {
        let p = row_ptr.add(i);
        let delta = *p;
        *p = 0.0;
        sum += delta;
        let a = sum.abs();
        let c = if a < 1.0 { a } else { 1.0 };
        let cov = (c * 255.0 + 0.5).to_int_unchecked::<i32>() as u32;
        if capture {
          *cov_ptr.add(i) = cov as u8;
        }
        if cov != 0 && i >= clip_lo && i < clip_hi {
          let xf = ((x0 + i) as i32) as f32;
          let sxx = row_sx0 + xf * sda;
          let syy = row_sy0 + xf * sdb;
          let sq = (sxx * sxx + syy * syy).sqrt().min(1023.0);
          let idx = (sq + 0.5).to_int_unchecked::<i32>() as usize;
          let src = *lut_ptr.add(idx & 1023);
          let dp = dst_ptr.add(i);
          if cov == 255 {
            if opaque_lut {
              *dp = src;
            } else if src != 0 {
              let sa = src >> 24;
              if sa == 255 {
                *dp = src;
              } else {
                *dp = crate::simd::blend_over_premult_swar(*dp, src & 0x00ff_00ff, src & 0xff00_ff00, 256 - sa);
              }
            }
          } else if (src >> 24) != 0 {
            let s_rb = crate::simd::div255_round_pair(src & 0x00ff_00ff, cov);
            let s_ga_hi = crate::simd::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, cov);
            *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - (s_ga_hi >> 24));
          }
        }
        i += 1;
      }
    }

    if capture {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    if x1 < clear_x1 {
      // SAFETY: `x1 < clear_x1 <= stride`, so the spill slots `y*stride + x1` (and `+ 1` only when `< clear_x1`) lie
      // inside row `y` of the guarded accumulator.
      unsafe {
        let sp = acc_base_ptr.add(row_base_acc + x1);
        *sp = 0.0;
        if x1 + 1 < clear_x1 {
          *sp.add(1) = 0.0;
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

/// Inline helper for rare uniform partial-coverage 4-pixel spans (`0 < cur_cov < 255`)
/// inside `sweep_and_fill_solid_rows*_neon`: keeping this inline eliminates `bl` calls
/// inside the hot row loop (preventing AAPCS64 Q-register + GPR spilling across every row).
///
/// # Safety
/// Caller must guarantee `dp` points to 4 writable `u32` pixels (16 bytes), NEON is mandatory on aarch64,
/// and `1 <= ca <= 255` so `256 - ca` fits in `u8`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn fill_uniform_partial_4_neon<const OPAQUE: bool>(dp: *mut u32, cur_cov: u8, rb_src: u32, ga_src: u32, sa: u32) {
  use core::arch::aarch64::{
    vdupq_n_u32, vdupq_n_u8, vget_low_u8, vld1q_u8, vmull_high_u8, vmull_u8, vqaddq_u8, vreinterpretq_u8_u32, vshrn_high_n_u16, vshrn_n_u16, vst1q_u8,
  };
  let ca = if OPAQUE { u32::from(cur_cov) } else { crate::simd::div255_round_u8(u32::from(cur_cov), sa) };
  if ca != 0 {
    let packed = crate::simd::div255_round_pair(rb_src, ca) | crate::simd::div255_round_pair_hi(ga_src, ca);
    // SAFETY: Caller guarantees `dp` points to 4 writable `u32` pixels (16 bytes), NEON is mandatory on aarch64, and `1 <= ca <= 255` so `256 - ca` fits in `u8`.
    unsafe {
      let src16 = vreinterpretq_u8_u32(vdupq_n_u32(packed));
      let inv8 = vdupq_n_u8((256 - ca.min(255)) as u8);
      let dp8 = dp.cast::<u8>();
      let d0 = vld1q_u8(dp8);
      let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), vget_low_u8(inv8))), vmull_high_u8(d0, inv8));
      vst1q_u8(dp8, vqaddq_u8(src16, a0));
    }
  }
}

/// # Safety
/// Caller must guarantee `dp` points to 8 writable `u32` pixels (32 bytes), NEON is mandatory on aarch64,
/// and `1 <= ca <= 255` so `256 - ca` fits in `u8`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn fill_uniform_partial_8_neon<const OPAQUE: bool>(dp: *mut u32, cur_cov: u8, rb_src: u32, ga_src: u32, sa: u32) {
  use core::arch::aarch64::{
    vdupq_n_u32, vdupq_n_u8, vget_low_u8, vld1q_u8, vmull_high_u8, vmull_u8, vqaddq_u8, vreinterpretq_u8_u32, vshrn_high_n_u16, vshrn_n_u16, vst1q_u8,
  };
  let ca = if OPAQUE { u32::from(cur_cov) } else { crate::simd::div255_round_u8(u32::from(cur_cov), sa) };
  if ca != 0 {
    let packed = crate::simd::div255_round_pair(rb_src, ca) | crate::simd::div255_round_pair_hi(ga_src, ca);
    // SAFETY: Caller guarantees `dp` points to 8 writable `u32` pixels (32 bytes), NEON is mandatory on aarch64, and `1 <= ca <= 255` so `256 - ca` fits in `u8`.
    unsafe {
      let src16 = vreinterpretq_u8_u32(vdupq_n_u32(packed));
      let inv8 = vdupq_n_u8((256 - ca.min(255)) as u8);
      let inv8_lo = vget_low_u8(inv8);
      let dp8 = dp.cast::<u8>();
      let d0 = vld1q_u8(dp8);
      let d1 = vld1q_u8(dp8.add(16));
      let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), inv8_lo)), vmull_high_u8(d0, inv8));
      let a1 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d1), inv8_lo)), vmull_high_u8(d1, inv8));
      vst1q_u8(dp8, vqaddq_u8(src16, a0));
      vst1q_u8(dp8.add(16), vqaddq_u8(src16, a1));
    }
  }
}

/// Hoisted per-shape fused NonZero+AA NEON sweep + solid fill (+ optional
/// coverage capture) on ARM64: sets up all NEON color/shuffle constants ONCE
/// per shape instead of once per scanline, eliminating 100–320 per-row function
/// calls + callee-saved `d8..d15` register spills, and uses 16-float (64-byte
/// cache-line) NEON zero-delta scanning (`vorrq` + `vmaxvq`) for opaque & empty runs.
///
/// # Safety
/// NEON (architecturally mandatory on aarch64). That is the only precondition: every `rows`/`acc`/`pixels`
/// bound (incl. `stride == w + 1`) is validated by the hoisted header guard, which returns early otherwise.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
#[cold]
unsafe fn sweep_and_fill_solid_rows_neon(
  acc: &mut [f32],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  opaque: bool,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
) -> (usize, usize, usize, usize) {
  use core::arch::aarch64::{
    vabsq_f32, vaddq_f32, vcombine_u16, vcombine_u8, vcvtq_u32_f32, vdup_n_u8, vdupq_laneq_f32, vdupq_n_f32, vdupq_n_u32, vdupq_n_u8, vextq_f32, vfmaq_f32, vget_high_u8, vget_lane_u32,
    vget_low_u8, vgetq_lane_f32, vld1q_f32, vld1q_u32, vld1q_u8, vmaxvq_u32, vminq_f32, vmlsl_u8, vmovn_u16, vmovn_u32, vmull_high_u8, vmull_u8, vorrq_u32, vqaddq_u8,
    vqtbl1q_u8, vreinterpret_u32_u8, vreinterpretq_u32_f32, vreinterpretq_u8_u32, vrshrn_n_u16, vrsraq_n_u16, vshll_n_u8, vshrn_high_n_u16, vshrn_n_u16, vst1q_f32, vst1q_u32, vst1q_u8,
  };
  let sa = sa.min(255);
  let rows_len = rows.len();
  let acc_len = acc.len();
  let px_len = pixels.len();
  if y_end >= rows_len || stride != w + 1 || (y_end + 1).saturating_mul(w) > px_len || (y_end + 1).saturating_mul(stride) > acc_len {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  if !opaque && sa == 0 && !capture {
    for y in y_start..=y_end {
      let (rx0, rx1) = rows[y];
      if rx0 == ROW_EMPTY.0 {
        continue;
      }
      rows[y] = ROW_EMPTY;
      let x0 = (rx0 as usize).min(w - 1);
      let clear_x1 = (rx1 as usize + 2).min(stride);
      if x0 < clear_x1 {
        acc[y * stride + x0..y * stride + clear_x1].fill(0.0);
      }
    }
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let zero = vdupq_n_f32(0.0);
  let one = vdupq_n_f32(1.0);
  let scale = vdupq_n_f32(255.0);
  let half = vdupq_n_f32(0.5);
  let solid_u32 = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let solid_vec = vdupq_n_u32(solid_u32);
  let rgba_src16 = vreinterpretq_u8_u32(solid_vec);
  let rgba_src_lo = vget_low_u8(rgba_src16);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let idx_arr: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
  // SAFETY: the source is a live local `[u8; 16]`, exactly the 16 bytes `vld1q_u8` reads (unaligned OK on
  // AArch64); NEON is mandatory on aarch64.
  let idx_tbl = unsafe { vld1q_u8(idx_arr.as_ptr()) };
  let (full_premul, full_inv8, sa8) = if opaque {
    (rgba_src16, vdupq_n_u8(0), vdup_n_u8(255))
  } else {
    let s_r_full = (sr * sa + 127) / 255;
    let s_g_full = (sg * sa + 127) / 255;
    let s_b_full = (sb * sa + 127) / 255;
    (
      vreinterpretq_u8_u32(vdupq_n_u32(crate::pixel::pack_premultiplied_rgba(s_r_full, s_g_full, s_b_full, sa))),
      vdupq_n_u8((256 - sa.max(1)) as u8),
      vdup_n_u8(sa as u8),
    )
  };
  let full_inv8_lo = vget_low_u8(full_inv8);
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let rows_ptr = rows.as_mut_ptr();
  let acc_base_ptr = acc.as_mut_ptr();
  let px_base_ptr = pixels.as_mut_ptr();

  for y in y_start..=y_end {
    // SAFETY: `y <= y_end < rows_len`, `(y_end + 1) * w <= px_len`, and `(y_end + 1) * stride <= acc_len`.
    let (rx0, rx1) = unsafe { *rows_ptr.add(y) };
    if rx0 == ROW_EMPTY.0 {
      continue;
    }
    // SAFETY: `y <= y_end < rows_len`.
    unsafe {
      *rows_ptr.add(y) = ROW_EMPTY;
    }
    let x0 = (rx0 as usize).min(w - 1);
    let x1 = (rx1 as usize + 1).min(w);
    if x1 <= x0 {
      continue;
    }
    let n = x1 - x0;
    let row_base_acc = y * stride;
    let clear_x1 = (rx1 as usize + 2).min(stride);
    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }

    let cov_ptr = if capture {
      let base = data_out.len();
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` guarantees `[base, base + n)` is writable.
      unsafe { data_out.as_mut_ptr().add(base) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: `row_base_acc + x0 + n <= (y + 1) * stride <= acc_len`,
    // `y * w + x0 + n <= (y + 1) * w <= px_len`, and `clear_x1 <= stride`.
    let row_ptr = unsafe { acc_base_ptr.add(row_base_acc + x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { px_base_ptr.add(y * w + x0) };
    let mut sum_v = zero;
    let mut cur_cov = 0u8;
    let mut i = 0usize;

    // SAFETY: `i + 4 <= n` inside the SIMD loop, and when `capture` is true `cov_ptr` has `n` writable bytes.
    unsafe {
      while i + 4 <= n {
        let p = row_ptr.add(i);
        let d = vld1q_f32(p);
        if vmaxvq_u32(vreinterpretq_u32_f32(d)) == 0 {
          if cur_cov == 255 {
            if opaque {
              vst1q_u32(dst_ptr.add(i), solid_vec);
              if capture {
                cov_ptr.add(i).cast::<u32>().write_unaligned(u32::MAX);
              }
              i += 4;
              // 16-float (1 cache line) NEON zero-delta scan + 4×16B opaque blast.
              while i + 16 <= n {
                let q = row_ptr.add(i).cast::<u32>();
                let z = vorrq_u32(
                  vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4))),
                  vorrq_u32(vld1q_u32(q.add(8)), vld1q_u32(q.add(12))),
                );
                if vmaxvq_u32(z) != 0 {
                  break;
                }
                let dp = dst_ptr.add(i);
                vst1q_u32(dp, solid_vec);
                vst1q_u32(dp.add(4), solid_vec);
                vst1q_u32(dp.add(8), solid_vec);
                vst1q_u32(dp.add(12), solid_vec);
                if capture {
                  cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
                  cov_ptr.add(i + 8).cast::<u64>().write_unaligned(u64::MAX);
                }
                i += 16;
              }
              while i + 8 <= n {
                let q = row_ptr.add(i).cast::<u32>();
                if vmaxvq_u32(vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4)))) != 0 {
                  break;
                }
                vst1q_u32(dst_ptr.add(i), solid_vec);
                vst1q_u32(dst_ptr.add(i + 4), solid_vec);
                if capture {
                  cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
                }
                i += 8;
              }
              continue;
            } else {
              if capture {
                cov_ptr.add(i).cast::<u32>().write_unaligned(u32::MAX);
              }
              let dp = dst_ptr.add(i).cast::<u8>();
              let d0 = vld1q_u8(dp);
              let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), full_inv8_lo)), vmull_high_u8(d0, full_inv8));
              vst1q_u8(dp, vqaddq_u8(full_premul, a0));
              i += 4;
              while i + 8 <= n {
                let q = row_ptr.add(i).cast::<u32>();
                if vmaxvq_u32(vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4)))) != 0 {
                  break;
                }
                let dp8 = dst_ptr.add(i).cast::<u8>();
                let da = vld1q_u8(dp8);
                let db = vld1q_u8(dp8.add(16));
                let aa = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(da), full_inv8_lo)), vmull_high_u8(da, full_inv8));
                let ab = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(db), full_inv8_lo)), vmull_high_u8(db, full_inv8));
                vst1q_u8(dp8, vqaddq_u8(full_premul, aa));
                vst1q_u8(dp8.add(16), vqaddq_u8(full_premul, ab));
                if capture {
                  cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
                }
                i += 8;
              }
              continue;
            }
          } else if cur_cov == 0 {
            if capture {
              cov_ptr.add(i).cast::<u32>().write_unaligned(0);
            }
            i += 4;
            while i + 16 <= n {
              let q = row_ptr.add(i).cast::<u32>();
              let z = vorrq_u32(
                vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4))),
                vorrq_u32(vld1q_u32(q.add(8)), vld1q_u32(q.add(12))),
              );
              if vmaxvq_u32(z) != 0 {
                break;
              }
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(0);
                cov_ptr.add(i + 8).cast::<u64>().write_unaligned(0);
              }
              i += 16;
            }
            while i + 8 <= n {
              let q = row_ptr.add(i).cast::<u32>();
              if vmaxvq_u32(vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4)))) != 0 {
                break;
              }
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(0);
              }
              i += 8;
            }
            continue;
          } else {
            if capture {
              cov_ptr.add(i).cast::<u32>().write_unaligned(u32::from(cur_cov).wrapping_mul(0x0101_0101));
            }
            if opaque {
              fill_uniform_partial_4_neon::<true>(dst_ptr.add(i), cur_cov, rb_src, ga_src, sa);
            } else {
              fill_uniform_partial_4_neon::<false>(dst_ptr.add(i), cur_cov, rb_src, ga_src, sa);
            }
          }
          i += 4;
          continue;
        }
        vst1q_f32(p, zero);
        let t1 = vaddq_f32(d, vextq_f32::<3>(zero, d));
        let t2 = vaddq_f32(t1, vextq_f32::<2>(zero, t1));
        let sv = vaddq_f32(sum_v, t2);
        sum_v = vdupq_laneq_f32::<3>(sv);
        let c = vminq_f32(vabsq_f32(sv), one);
        let q = vcvtq_u32_f32(vfmaq_f32(half, c, scale));
        let q16 = vmovn_u32(q);
        let q8 = vmovn_u16(vcombine_u16(q16, q16));
        let packed = vget_lane_u32::<0>(vreinterpret_u32_u8(q8));
        if capture {
          cov_ptr.add(i).cast::<u32>().write_unaligned(packed);
        }
        cur_cov = (packed >> 24) as u8;
        if packed != 0 {
          let dp = dst_ptr.add(i);
          if packed == u32::MAX {
            if opaque {
              vst1q_u32(dp, solid_vec);
            } else {
              let dv = vld1q_u8(dp.cast::<u8>());
              let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(dv), full_inv8_lo)), vmull_high_u8(dv, full_inv8));
              vst1q_u8(dp.cast::<u8>(), vqaddq_u8(full_premul, a0));
            }
          } else {
            let eff8 = if opaque {
              q8
            } else {
              let p = vmull_u8(q8, sa8);
              vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(p, p))
            };
            let ca16 = vqtbl1q_u8(vcombine_u8(eff8, eff8), idx_tbl);
            let ca_lo = vget_low_u8(ca16);
            let ca_hi = vget_high_u8(ca16);
            let sp_lo_16 = vmull_u8(rgba_src_lo, ca_lo);
            let sp_hi_16 = vmull_u8(rgba_src_lo, ca_hi);
            let s_lo = vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(sp_lo_16, sp_lo_16));
            let s_hi = vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(sp_hi_16, sp_hi_16));
            let src_premul = vcombine_u8(s_lo, s_hi);
            let dv = vld1q_u8(dp.cast::<u8>());
            let d_lo = vget_low_u8(dv);
            let d_hi = vget_high_u8(dv);
            let scaled_lo = vmlsl_u8(vshll_n_u8::<8>(d_lo), d_lo, ca_lo);
            let scaled_hi = vmlsl_u8(vshll_n_u8::<8>(d_hi), d_hi, ca_hi);
            let dst_scaled = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(scaled_lo), scaled_hi);
            vst1q_u8(dp.cast::<u8>(), vqaddq_u8(src_premul, dst_scaled));
          }
        }
        i += 4;
      }
      let mut sum = vgetq_lane_f32::<3>(sum_v);
      while i < n {
        let p = row_ptr.add(i);
        let delta = *p;
        *p = 0.0;
        sum += delta;
        let a = sum.abs();
        let c = if a < 1.0 { a } else { 1.0 };
        let cov = (c * 255.0 + 0.5).to_int_unchecked::<i32>() as u32;
        if capture {
          *cov_ptr.add(i) = cov as u8;
        }
        if cov != 0 {
          let dp = dst_ptr.add(i);
          if opaque {
            if cov == 255 {
              *dp = solid_u32;
            } else {
              let s_rb = crate::simd::div255_round_pair(rb_src, cov);
              let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, cov);
              *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - cov);
            }
          } else {
            let ca = crate::simd::div255_round_u8(cov, sa);
            if ca != 0 {
              let s_rb = crate::simd::div255_round_pair(rb_src, ca);
              let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
              *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - ca);
            }
          }
        }
        i += 1;
      }
    }

    if capture {
      // SAFETY: every byte in `0..n` was initialized above.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    // Clear trailing spill slots (`x1..clear_x1`, guaranteed `<= 2` floats since
    // `x1 = (rx1 + 1).min(w)` and `clear_x1 = (rx1 + 2).min(w + 2)`). Unrolled
    // so LLVM never lowers it to `bl memset@plt` (which would clobber every
    // caller-saved GPR and NEON register on every scanline!).
    if x1 < clear_x1 {
      // SAFETY: `row_base_acc + x1 < row_base_acc + clear_x1 <= (y + 1) * stride <= acc_len`.
      unsafe {
        let sp = acc_base_ptr.add(row_base_acc + x1);
        *sp = 0.0;
        if x1 + 1 < clear_x1 {
          *sp.add(1) = 0.0;
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

/// Hoisted per-shape fused NonZero+AA AVX2 sweep + solid fill (+ optional
/// coverage capture) on x86_64: evaluates coverage in 8-wide AVX2 registers and
/// blends/stores directly into `pixels`, eliminating the `self.cov` round-trip.
/// Uses NO FMA and left-to-right `sum` accumulation for bit-exact parity.
///
/// # Safety
/// The CPU must support `avx2` (callers check `crate::simd::use_avx2()`/`use_avx512()`). That is the only
/// precondition: every `rows`/`acc`/`pixels` bound (incl. `stride == w + 1`) is validated by the hoisted
/// header guard, which returns early otherwise.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
#[cold]
unsafe fn sweep_and_fill_solid_rows_avx2(
  acc: &mut [f32],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  opaque: bool,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
) -> (usize, usize, usize, usize) {
  use core::arch::x86_64::{
    __m256i, _mm256_add_epi16, _mm256_add_ps, _mm256_and_ps, _mm256_castps_si256, _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cvtepu8_epi16, _mm256_cvttps_epi32,
    _mm256_extracti128_si256, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_min_ps, _mm256_mul_ps, _mm256_mullo_epi16, _mm256_or_si256, _mm256_packus_epi16, _mm256_permute4x64_epi64,
    _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setr_epi16, _mm256_setr_ps, _mm256_setzero_ps, _mm256_srli_epi16, _mm256_storeu_ps, _mm256_storeu_si256, _mm256_sub_epi16,
    _mm256_testz_si256, _mm_cvtsi128_si64, _mm_packus_epi16, _mm_packus_epi32, _mm_setr_epi8, _mm_shuffle_epi8,
  };
  let zero_f = _mm256_setzero_ps();
  let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
  let one = _mm256_set1_ps(1.0);
  let v255 = _mm256_set1_ps(255.0);
  let vhalf = _mm256_set1_ps(0.5);
  let c127 = _mm256_set1_epi16(127);
  let c1 = _mm256_set1_epi16(1);
  let c256 = _mm256_set1_epi16(256);
  let solid_u32 = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let solid_vec = _mm256_set1_epi32(solid_u32 as i32);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let src_rgba_u16 = _mm256_setr_epi16(
    sr as i16, sg as i16, sb as i16, 255, sr as i16, sg as i16, sb as i16, 255, sr as i16, sg as i16, sb as i16, 255, sr as i16, sg as i16, sb as i16, 255,
  );
  let sa_u16 = _mm256_set1_epi16(sa as i16);
  let (full_premul_u16, full_inv1_u16) = if opaque {
    (src_rgba_u16, _mm256_set1_epi16(0))
  } else {
    let s_r_full = ((sr * sa + 127) / 255) as i16;
    let s_g_full = ((sg * sa + 127) / 255) as i16;
    let s_b_full = ((sb * sa + 127) / 255) as i16;
    (
      _mm256_setr_epi16(
        s_r_full, s_g_full, s_b_full, sa as i16, s_r_full, s_g_full, s_b_full, sa as i16, s_r_full, s_g_full, s_b_full, sa as i16, s_r_full, s_g_full, s_b_full, sa as i16,
      ),
      _mm256_set1_epi16((256 - sa) as i16),
    )
  };
  let splat_lo_shuf = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
  let splat_hi_shuf = _mm_setr_epi8(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);

  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let rows_len = rows.len();
  let acc_len = acc.len();
  let px_len = pixels.len();
  if y_end >= rows_len || stride != w + 1 || (y_end + 1).saturating_mul(w) > px_len || (y_end + 1).saturating_mul(stride) > acc_len {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let rows_ptr = rows.as_mut_ptr();
  let acc_base_ptr = acc.as_mut_ptr();
  let px_base_ptr = pixels.as_mut_ptr();

  /// # Safety
  /// caller must guarantee 8 readable+writable `u32` pixels at `dp` (unaligned load/store) and AVX2
  /// (enclosing `#[target_feature]`).
  #[inline]
  #[target_feature(enable = "avx2")]
  unsafe fn blend_uniform_8_avx2(dp: *mut u32, s16: __m256i, inv1: __m256i) {
    use core::arch::x86_64::{
      _mm256_add_epi16, _mm256_castsi256_si128, _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_mullo_epi16, _mm256_packus_epi16, _mm256_permute4x64_epi64,
      _mm256_srli_epi16, _mm256_storeu_si256,
    };
    // SAFETY: caller guarantees 8 readable+writable `u32` pixels at `dp` (unaligned load/store) and AVX2 (enclosing
    // `#[target_feature]`).
    let dv = unsafe { _mm256_loadu_si256(dp.cast()) };
    let d_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(dv));
    let d_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(dv));
    let r_lo = _mm256_add_epi16(s16, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_lo, inv1)));
    let r_hi = _mm256_add_epi16(s16, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_hi, inv1)));
    let out = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(r_lo, r_hi));
    // SAFETY: caller guarantees 8 readable+writable `u32` pixels at `dp` (unaligned load/store) and AVX2 (enclosing
    // `#[target_feature]`).
    unsafe { _mm256_storeu_si256(dp.cast(), out) };
  }

  for y in y_start..=y_end {
    // SAFETY: `y <= y_end < rows_len`.
    let (rx0, rx1) = unsafe { *rows_ptr.add(y) };
    if rx0 == ROW_EMPTY.0 {
      continue;
    }
    // SAFETY: `y <= y_end < rows.len()` (header guard); exclusive access through `rows_ptr`.
    unsafe {
      *rows_ptr.add(y) = ROW_EMPTY;
    }
    let x0 = (rx0 as usize).min(w - 1);
    let x1 = (rx1 as usize + 1).min(w);
    if x1 <= x0 {
      continue;
    }
    let n = x1 - x0;
    let row_base_acc = y * stride;
    let clear_x1 = (rx1 as usize + 2).min(stride);
    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }

    let cov_ptr = if capture {
      let base = data_out.len();
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` just ran, so `capacity >= len + n` and `as_mut_ptr().add(len)` stays inside the
      // allocation; `cov_ptr` is only written at `[0, n)` before `set_len`, and `data_out` is not touched in between.
      unsafe { data_out.as_mut_ptr().add(base) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: header guard gives `(y_end + 1) * stride <= acc.len()` and `stride == w + 1`; with `y <= y_end` and
    // `x0 < x1 <= w`, the row span `[y*stride + x0, y*stride + x1]` is in bounds.
    let row_ptr = unsafe { acc_base_ptr.add(row_base_acc + x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { px_base_ptr.add(y * w + x0) };
    let mut sum = 0.0f32;
    let mut cur_cov = 0u8;
    let mut i = 0usize;

    // SAFETY: every access is `row_ptr`/`dst_ptr`/`cov_ptr` at offsets `[i, i + K)` with `i + K <= n` (vector steps)
    // or `i < n` (scalar tail), each pointer valid for `n` elements (see above); LUT indices are clamped to
    // `0..=1023`; AVX2/AVX-512 was verified by the caller (see this fn's `# Safety`).
    unsafe {
      while i + 8 <= n {
        let p = row_ptr.add(i);
        let v = _mm256_loadu_ps(p);
        let vi = _mm256_castps_si256(v);
        if _mm256_testz_si256(vi, vi) != 0 {
          sum += 0.0;
          if cur_cov == 255 {
            if opaque {
              _mm256_storeu_si256(dst_ptr.add(i).cast(), solid_vec);
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
              }
              i += 8;
              while i + 32 <= n {
                let q = row_ptr.add(i);
                let z0 = _mm256_or_si256(_mm256_castps_si256(_mm256_loadu_ps(q)), _mm256_castps_si256(_mm256_loadu_ps(q.add(8))));
                let z1 = _mm256_or_si256(_mm256_castps_si256(_mm256_loadu_ps(q.add(16))), _mm256_castps_si256(_mm256_loadu_ps(q.add(24))));
                let z = _mm256_or_si256(z0, z1);
                if _mm256_testz_si256(z, z) == 0 {
                  break;
                }
                let dp = dst_ptr.add(i);
                _mm256_storeu_si256(dp.cast(), solid_vec);
                _mm256_storeu_si256(dp.add(8).cast(), solid_vec);
                _mm256_storeu_si256(dp.add(16).cast(), solid_vec);
                _mm256_storeu_si256(dp.add(24).cast(), solid_vec);
                if capture {
                  cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
                  cov_ptr.add(i + 8).cast::<u64>().write_unaligned(u64::MAX);
                  cov_ptr.add(i + 16).cast::<u64>().write_unaligned(u64::MAX);
                  cov_ptr.add(i + 24).cast::<u64>().write_unaligned(u64::MAX);
                }
                i += 32;
              }
              while i + 16 <= n {
                let q = row_ptr.add(i);
                let z = _mm256_or_si256(_mm256_castps_si256(_mm256_loadu_ps(q)), _mm256_castps_si256(_mm256_loadu_ps(q.add(8))));
                if _mm256_testz_si256(z, z) == 0 {
                  break;
                }
                let dp = dst_ptr.add(i);
                _mm256_storeu_si256(dp.cast(), solid_vec);
                _mm256_storeu_si256(dp.add(8).cast(), solid_vec);
                if capture {
                  cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
                  cov_ptr.add(i + 8).cast::<u64>().write_unaligned(u64::MAX);
                }
                i += 16;
              }
              continue;
            } else {
              blend_uniform_8_avx2(dst_ptr.add(i), full_premul_u16, full_inv1_u16);
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
              }
              i += 8;
              while i + 16 <= n {
                let q = row_ptr.add(i);
                let z = _mm256_or_si256(_mm256_castps_si256(_mm256_loadu_ps(q)), _mm256_castps_si256(_mm256_loadu_ps(q.add(8))));
                if _mm256_testz_si256(z, z) == 0 {
                  break;
                }
                blend_uniform_8_avx2(dst_ptr.add(i), full_premul_u16, full_inv1_u16);
                blend_uniform_8_avx2(dst_ptr.add(i + 8), full_premul_u16, full_inv1_u16);
                if capture {
                  cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
                  cov_ptr.add(i + 8).cast::<u64>().write_unaligned(u64::MAX);
                }
                i += 16;
              }
              continue;
            }
          } else if cur_cov == 0 {
            if capture {
              cov_ptr.add(i).cast::<u64>().write_unaligned(0);
            }
            i += 8;
            while i + 32 <= n {
              let q = row_ptr.add(i);
              let z0 = _mm256_or_si256(_mm256_castps_si256(_mm256_loadu_ps(q)), _mm256_castps_si256(_mm256_loadu_ps(q.add(8))));
              let z1 = _mm256_or_si256(_mm256_castps_si256(_mm256_loadu_ps(q.add(16))), _mm256_castps_si256(_mm256_loadu_ps(q.add(24))));
              let z = _mm256_or_si256(z0, z1);
              if _mm256_testz_si256(z, z) == 0 {
                break;
              }
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(0);
                cov_ptr.add(i + 8).cast::<u64>().write_unaligned(0);
                cov_ptr.add(i + 16).cast::<u64>().write_unaligned(0);
                cov_ptr.add(i + 24).cast::<u64>().write_unaligned(0);
              }
              i += 32;
            }
            while i + 16 <= n {
              let q = row_ptr.add(i);
              let z = _mm256_or_si256(_mm256_castps_si256(_mm256_loadu_ps(q)), _mm256_castps_si256(_mm256_loadu_ps(q.add(8))));
              if _mm256_testz_si256(z, z) == 0 {
                break;
              }
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(0);
                cov_ptr.add(i + 8).cast::<u64>().write_unaligned(0);
              }
              i += 16;
            }
            continue;
          } else {
            if capture {
              cov_ptr.add(i).cast::<u64>().write_unaligned(u64::from(cur_cov).wrapping_mul(0x0101_0101_0101_0101));
            }
            let ca = if opaque { u32::from(cur_cov) } else { crate::simd::div255_round_u8(u32::from(cur_cov), sa) };
            if ca != 0 {
              let s_r = crate::simd::div255_round_u8(sr, ca) as i16;
              let s_g = crate::simd::div255_round_u8(sg, ca) as i16;
              let s_b = crate::simd::div255_round_u8(sb, ca) as i16;
              let s16 = _mm256_setr_epi16(s_r, s_g, s_b, ca as i16, s_r, s_g, s_b, ca as i16, s_r, s_g, s_b, ca as i16, s_r, s_g, s_b, ca as i16);
              let inv1 = _mm256_set1_epi16((256 - ca) as i16);
              blend_uniform_8_avx2(dst_ptr.add(i), s16, inv1);
            }
          }
          i += 8;
          continue;
        }
        let d = p.cast::<[f32; 8]>().read_unaligned();
        _mm256_storeu_ps(p, zero_f);
        let s0 = sum + d[0];
        let s1 = s0 + d[1];
        let s2 = s1 + d[2];
        let s3 = s2 + d[3];
        let s4 = s3 + d[4];
        let s5 = s4 + d[5];
        let s6 = s5 + d[6];
        let s7 = s6 + d[7];
        sum = s7;
        let sv = _mm256_setr_ps(s0, s1, s2, s3, s4, s5, s6, s7);
        let a = _mm256_and_ps(sv, abs_mask);
        let c = _mm256_min_ps(a, one);
        let q = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(c, v255), vhalf));
        let p16 = _mm_packus_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
        let p8 = _mm_packus_epi16(p16, p16);
        let packed = _mm_cvtsi128_si64(p8) as u64;
        if capture {
          cov_ptr.add(i).cast::<u64>().write_unaligned(packed);
        }
        cur_cov = (packed >> 56) as u8;
        if packed != 0 {
          let dp = dst_ptr.add(i);
          if packed == u64::MAX {
            if opaque {
              _mm256_storeu_si256(dp.cast(), solid_vec);
            } else {
              blend_uniform_8_avx2(dp, full_premul_u16, full_inv1_u16);
            }
          } else {
            let ca_lo_b = _mm_shuffle_epi8(p8, splat_lo_shuf);
            let ca_hi_b = _mm_shuffle_epi8(p8, splat_hi_shuf);
            let mut ca_lo = _mm256_cvtepu8_epi16(ca_lo_b);
            let mut ca_hi = _mm256_cvtepu8_epi16(ca_hi_b);
            if !opaque {
              let tl = _mm256_add_epi16(_mm256_mullo_epi16(ca_lo, sa_u16), c127);
              ca_lo = _mm256_srli_epi16::<8>(_mm256_add_epi16(_mm256_add_epi16(tl, _mm256_srli_epi16::<8>(tl)), c1));
              let th = _mm256_add_epi16(_mm256_mullo_epi16(ca_hi, sa_u16), c127);
              ca_hi = _mm256_srli_epi16::<8>(_mm256_add_epi16(_mm256_add_epi16(th, _mm256_srli_epi16::<8>(th)), c1));
            }
            let sl = _mm256_add_epi16(_mm256_mullo_epi16(src_rgba_u16, ca_lo), c127);
            let src_lo = _mm256_srli_epi16::<8>(_mm256_add_epi16(_mm256_add_epi16(sl, _mm256_srli_epi16::<8>(sl)), c1));
            let sh = _mm256_add_epi16(_mm256_mullo_epi16(src_rgba_u16, ca_hi), c127);
            let src_hi = _mm256_srli_epi16::<8>(_mm256_add_epi16(_mm256_add_epi16(sh, _mm256_srli_epi16::<8>(sh)), c1));
            let dv = _mm256_loadu_si256(dp.cast());
            let d_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(dv));
            let d_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(dv));
            let inv_lo = _mm256_sub_epi16(c256, ca_lo);
            let inv_hi = _mm256_sub_epi16(c256, ca_hi);
            let r_lo = _mm256_add_epi16(src_lo, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_lo, inv_lo)));
            let r_hi = _mm256_add_epi16(src_hi, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_hi, inv_hi)));
            let out = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(r_lo, r_hi));
            _mm256_storeu_si256(dp.cast(), out);
          }
        }
        i += 8;
      }
      while i < n {
        let p = row_ptr.add(i);
        let delta = *p;
        *p = 0.0;
        sum += delta;
        let a = sum.abs();
        let c = if a < 1.0 { a } else { 1.0 };
        let cov = (c * 255.0 + 0.5).to_int_unchecked::<i32>() as u32;
        if capture {
          *cov_ptr.add(i) = cov as u8;
        }
        if cov != 0 {
          let dp = dst_ptr.add(i);
          if opaque {
            if cov == 255 {
              *dp = solid_u32;
            } else {
              let s_rb = crate::simd::div255_round_pair(rb_src, cov);
              let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, cov);
              *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - cov);
            }
          } else {
            let ca = crate::simd::div255_round_u8(cov, sa);
            if ca != 0 {
              let s_rb = crate::simd::div255_round_pair(rb_src, ca);
              let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
              *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - ca);
            }
          }
        }
        i += 1;
      }
    }

    if capture {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    if x1 < clear_x1 {
      // SAFETY: `x1 < clear_x1 <= stride`, so the spill slots `y*stride + x1` (and `+ 1` only when `< clear_x1`) lie
      // inside row `y` of the guarded accumulator.
      unsafe {
        let sp = acc_base_ptr.add(row_base_acc + x1);
        *sp = 0.0;
        if x1 + 1 < clear_x1 {
          *sp.add(1) = 0.0;
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

/// 4-wide SSE2 NonZero+AA row sweep with fast zero-delta interior skipping.
/// Runs on all x86_64 CPUs (and on 8..15px rows where AVX2 call/vzeroupper
/// overhead isn't warranted). Bit-exact with `sweep_row_nz_aa_scalar`.
///
/// # Safety
/// The CPU must support `sse2` (callers check `crate::simd::use_avx2()`/`use_avx512()`). Bounds are derived
/// from the slices (`n = row.len().min(cov.len())`), so there is no other precondition.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[allow(unsafe_code)]
unsafe fn sweep_row_nz_aa_sse2(row: &mut [f32], cov: &mut [u8]) {
  use core::arch::x86_64::{
    _mm_add_ps, _mm_and_ps, _mm_castsi128_ps, _mm_cvtsi128_si32, _mm_cvttps_epi32, _mm_min_ps, _mm_mul_ps, _mm_packs_epi32, _mm_packus_epi16, _mm_set1_epi32, _mm_set1_ps, _mm_setr_ps,
    _mm_setzero_ps, _mm_storeu_ps,
  };
  let n = row.len().min(cov.len());
  let row_ptr = row.as_mut_ptr();
  let cov_ptr = cov.as_mut_ptr();
  let mut sum = 0.0f32;
  let mut cur_cov4 = 0u32;
  let mut i = 0usize;
  // SAFETY: SSE2 is architecturally mandatory on x86_64. All pointer accesses
  // are within `0..n` where `n = row.len().min(cov.len())`.
  unsafe {
    let zero_f = _mm_setzero_ps();
    let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
    let one = _mm_set1_ps(1.0);
    let v255 = _mm_set1_ps(255.0);
    let vhalf = _mm_set1_ps(0.5);
    while i + 4 <= n {
      let rp = row_ptr.add(i);
      let [lo, hi] = rp.cast::<[u64; 2]>().read_unaligned();
      if (lo | hi) == 0 {
        sum += 0.0;
        cov_ptr.add(i).cast::<u32>().write_unaligned(cur_cov4);
      } else {
        let d = rp.cast::<[f32; 4]>().read_unaligned();
        _mm_storeu_ps(rp, zero_f);
        let s0 = sum + d[0];
        let s1 = s0 + d[1];
        let s2 = s1 + d[2];
        let s3 = s2 + d[3];
        sum = s3;
        let sv = _mm_setr_ps(s0, s1, s2, s3);
        let a = _mm_and_ps(sv, abs_mask);
        // `minps(a, 1.0)` returns 1.0 on NaN, guaranteeing finite `[0.0, 1.0]`.
        let c = _mm_min_ps(a, one);
        let q = _mm_cvttps_epi32(_mm_add_ps(_mm_mul_ps(c, v255), vhalf));
        // `q` lanes are in `0..=255`, so signed `_mm_packs_epi32` is exact.
        let p16 = _mm_packs_epi32(q, q);
        let p8 = _mm_packus_epi16(p16, p16);
        let packed = _mm_cvtsi128_si32(p8) as u32;
        cov_ptr.add(i).cast::<u32>().write_unaligned(packed);
        cur_cov4 = (packed >> 24).wrapping_mul(0x0101_0101);
      }
      i += 4;
    }
    while i < n {
      let rp = row_ptr.add(i);
      let delta = *rp;
      *rp = 0.0;
      sum += delta;
      let a = sum.abs();
      let c = if a < 1.0 { a } else { 1.0 };
      *cov_ptr.add(i) = (c * 255.0 + 0.5).to_int_unchecked::<i32>() as u8;
      i += 1;
    }
  }
}

/// 8-wide AVX2 NonZero+AA row sweep with fast zero-delta interior skipping.
/// Uses NO FMA and accumulates `sum` strictly left-to-right for 100% bit-exact
/// IEEE-754 parity with `sweep_row_nz_aa_scalar`.
///
/// # Safety
/// The CPU must support `avx2` (callers check `crate::simd::use_avx2()`/`use_avx512()`). Bounds are derived
/// from the slices (`n = row.len().min(cov.len())`), so there is no other precondition.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn sweep_row_nz_aa_avx2(row: &mut [f32], cov: &mut [u8]) {
  use core::arch::x86_64::{
    _mm256_add_ps, _mm256_and_ps, _mm256_castps_si256, _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cvttps_epi32, _mm256_extracti128_si256,
    _mm256_loadu_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setr_ps, _mm256_setzero_ps, _mm256_storeu_ps, _mm256_testz_si256,
    _mm_cvtsi128_si64, _mm_packus_epi16, _mm_packus_epi32,
  };
  let n = row.len().min(cov.len());
  let row_ptr = row.as_mut_ptr();
  let cov_ptr = cov.as_mut_ptr();
  let mut sum = 0.0f32;
  let mut cur_cov8 = 0u64;
  let mut i = 0usize;
  // SAFETY: Caller guarantees AVX2 via CPUID. All pointer accesses are within
  // `0..n` where `n = row.len().min(cov.len())`.
  unsafe {
    let zero_f = _mm256_setzero_ps();
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let one = _mm256_set1_ps(1.0);
    let v255 = _mm256_set1_ps(255.0);
    let vhalf = _mm256_set1_ps(0.5);
    while i + 8 <= n {
      let rp = row_ptr.add(i);
      let v = _mm256_loadu_ps(rp);
      let vi = _mm256_castps_si256(v);
      if _mm256_testz_si256(vi, vi) != 0 {
        // All 8 deltas are +0.0 (bitwise zero): row memory is already clear,
        // `sum + 0.0` canonicalizes -0.0 -> +0.0, and coverage is unchanged.
        sum += 0.0;
        cov_ptr.add(i).cast::<u64>().write_unaligned(cur_cov8);
      } else {
        let d = rp.cast::<[f32; 8]>().read_unaligned();
        _mm256_storeu_ps(rp, zero_f);
        let s0 = sum + d[0];
        let s1 = s0 + d[1];
        let s2 = s1 + d[2];
        let s3 = s2 + d[3];
        let s4 = s3 + d[4];
        let s5 = s4 + d[5];
        let s6 = s5 + d[6];
        let s7 = s6 + d[7];
        sum = s7;
        let sv = _mm256_setr_ps(s0, s1, s2, s3, s4, s5, s6, s7);
        let a = _mm256_and_ps(sv, abs_mask);
        // `vminps(a, 1.0)` returns 1.0 on NaN (matching `if a < 1.0 { a } else { 1.0 }`),
        // guaranteeing finite `[0.0, 1.0]` before `* 255.0 + 0.5` and `cvttps_epi32`.
        let c = _mm256_min_ps(a, one);
        let q = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(c, v255), vhalf));
        let p16 = _mm_packus_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
        let p8 = _mm_packus_epi16(p16, p16);
        let packed = _mm_cvtsi128_si64(p8) as u64;
        cov_ptr.add(i).cast::<u64>().write_unaligned(packed);
        cur_cov8 = (packed >> 56).wrapping_mul(0x0101_0101_0101_0101);
      }
      i += 8;
    }
    while i < n {
      let rp = row_ptr.add(i);
      let delta = *rp;
      *rp = 0.0;
      sum += delta;
      let a = sum.abs();
      let c = if a < 1.0 { a } else { 1.0 };
      *cov_ptr.add(i) = (c * 255.0 + 0.5).to_int_unchecked::<i32>() as u8;
      i += 1;
    }
  }
}

/// Sweeps a `Q7.8` `i16` accumulator row into `cov`, zeroing the row in-place.
#[inline(always)]
fn sweep_row_i16(row: &mut [i16], cov: &mut [u8], rule: FillRule, antialias: bool) {
  if matches!(rule, FillRule::NonZero) && antialias {
    #[cfg(target_arch = "aarch64")]
    if row.len() >= 8 {
      // SAFETY: NEON is architecturally mandatory on aarch64.
      #[allow(unsafe_code)]
      unsafe {
        sweep_row_nz_aa_i16_neon(row, cov);
      }
      return;
    }
    #[cfg(target_arch = "x86_64")]
    if row.len() >= 32 && crate::simd::use_avx512() {
      // SAFETY: `crate::simd::use_avx512()` verifies AVX-512F/BW/DQ/VL via CPUID.
      #[allow(unsafe_code)]
      unsafe {
        sweep_row_nz_aa_i16_avx512(row, cov);
      }
      return;
    }
    #[cfg(target_arch = "x86_64")]
    if row.len() >= 16 && crate::simd::use_avx2() {
      // SAFETY: `crate::simd::use_avx2()` verifies AVX2 support via CPUID.
      #[allow(unsafe_code)]
      unsafe {
        sweep_row_nz_aa_i16_avx2(row, cov);
      }
      return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if row.len() >= 8 {
      // SAFETY: `target_feature = "simd128"` is statically verified by cfg.
      #[allow(unsafe_code)]
      unsafe {
        sweep_row_nz_aa_i16_wasm(row, cov);
      }
      return;
    }
    #[cfg(target_arch = "arm")]
    if row.len() >= 8 && arm32_has_neon() {
      // SAFETY: `arm32_has_neon()` verified HWCAP_NEON via `getauxval(AT_HWCAP)` (or `target_feature = "neon"`).
      #[allow(unsafe_code)]
      unsafe {
        sweep_row_nz_aa_i16_arm32_neon(row, cov);
      }
      return;
    }
    let mut sum = 0i32;
    for (dst, src) in cov.iter_mut().zip(row.iter_mut()) {
      let delta = *src as i32;
      *src = 0;
      sum += delta;
      *dst = sum.abs().min(255) as u8;
    }
    return;
  }
  let mut sum = 0i32;
  for (dst, src) in cov.iter_mut().zip(row.iter_mut()) {
    let delta = *src as i32;
    *src = 0;
    sum += delta;
    let a = match rule {
      FillRule::NonZero => sum.abs().min(256),
      FillRule::EvenOdd => {
        let m = sum & 511;
        if m > 256 { 512 - m } else { m }
      }
    };
    *dst = if antialias {
      a.min(255) as u8
    } else if a >= 128 {
      255
    } else {
      0
    };
  }
}

/// 8-wide NEON `Q7.8` `i16` NonZero+AA row sweep with fast zero-delta interior skipping.
///
/// # Safety
/// NEON (architecturally mandatory on aarch64). Bounds are derived from the slices (`n =
/// row.len().min(cov.len())`), so there is no other precondition.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn sweep_row_nz_aa_i16_neon(row: &mut [i16], cov: &mut [u8]) {
  use core::arch::aarch64::{
    vabsq_s16, vaddq_s16, vdupq_laneq_s16, vdupq_n_s16, vextq_s16, vget_lane_u64, vgetq_lane_s16, vld1q_s16, vmaxvq_u32, vqmovun_s16, vreinterpret_u64_u8, vreinterpretq_u32_s16, vst1q_s16,
  };
  let n = row.len().min(cov.len());
  let row_ptr = row.as_mut_ptr();
  let cov_ptr = cov.as_mut_ptr();
  let zero = vdupq_n_s16(0);
  let mut sum_v = zero;
  let mut cur_cov8 = 0u64;
  let mut i = 0usize;
  // SAFETY: `i + 8 <= n <= row.len().min(cov.len())` throughout the loop.
  unsafe {
    while i + 8 <= n {
      let p = row_ptr.add(i);
      let d = vld1q_s16(p);
      if vmaxvq_u32(vreinterpretq_u32_s16(d)) == 0 {
        cov_ptr.add(i).cast::<u64>().write_unaligned(cur_cov8);
        i += 8;
        continue;
      }
      vst1q_s16(p, zero);
      let t1 = vaddq_s16(d, vextq_s16::<7>(zero, d));
      let t2 = vaddq_s16(t1, vextq_s16::<6>(zero, t1));
      let t3 = vaddq_s16(t2, vextq_s16::<4>(zero, t2));
      let sv = vaddq_s16(sum_v, t3);
      sum_v = vdupq_laneq_s16::<7>(sv);
      let q8 = vqmovun_s16(vabsq_s16(sv));
      let packed = vget_lane_u64::<0>(vreinterpret_u64_u8(q8));
      cov_ptr.add(i).cast::<u64>().write_unaligned(packed);
      cur_cov8 = (packed >> 56).wrapping_mul(0x0101_0101_0101_0101);
      i += 8;
    }
    let mut sum = vgetq_lane_s16::<7>(sum_v) as i32;
    while i < n {
      let p = row_ptr.add(i);
      let delta = *p as i32;
      *p = 0;
      sum += delta;
      *cov_ptr.add(i) = sum.abs().min(255) as u8;
      i += 1;
    }
  }
}

/// Outlined 4+-column `Q7.8` `i16` trapezoid deposit with 8-wide pure-integer
/// NEON middle loop, exact conservation (`sum_slots == ±d_abs`), and exact seam
/// cancellation. Zero `.clamp()` panic paths.
///
/// # Safety
/// Caller must guarantee `x0i + 2 < x1i <= w`, `row_ptr` has `w + 2` slots, and `d_abs ∈ 1..=256`, `0 <= a0
/// <= a1 <= 1.0`, `0 <= am <= 1.0`. NEON (architecturally mandatory on aarch64).
#[cfg(target_arch = "aarch64")]
#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn draw_line_row_wide_i16_preinv(
  row_ptr: *mut i16,
  x0i: usize,
  x1i: usize,
  x0: f32,
  x0floor: f32,
  x1: f32,
  x1ceil: f32,
  d_abs: i32,
  down: bool,
  s: f32,
  half_s: f32,
) {
  use core::arch::aarch64::{
    vaddq_s16, vaddq_s32, vcombine_s16, vdupq_n_s16, vdupq_n_s32, vextq_s16, vgetq_lane_s16, vld1q_s16, vld1q_s32, vminq_s16, vshrn_n_s32, vst1q_s16, vsubq_s16,
  };
  let d_f = d_abs as f32;
  let x0f = x0 - x0floor;
  let omt = 1.0 - x0f;
  let a0 = half_s * omt * omt;
  let x1f = x1 - x1ceil + 1.0;
  let am = half_s * x1f * x1f;
  let a1 = s * (1.5 - x0f);
  let sign_mask = if down { 0i32 } else { -1i32 };
  #[inline(always)]
  fn apply_sign(mag: i32, sign_mask: i32) -> i16 {
    ((mag ^ sign_mask) - sign_mask) as i16
  }
  // SAFETY: Caller guarantees `x0i + 2 < x1i <= w`, `row_ptr` has `w + 2` slots,
  // and `d_abs ∈ 1..=256`, `0 <= a0 <= a1 <= 1.0`, `0 <= am <= 1.0`.
  unsafe {
    let q0 = (d_f * a0 + 0.5).to_int_unchecked::<i32>().max(0).min(d_abs);
    let mut acc_q16 = (d_f * a1 * 65536.0 + 32768.0).to_int_unchecked::<i32>();
    let q1 = (acc_q16 >> 16).max(q0).min(d_abs);
    acc_q16 = acc_q16.max(q1 << 16);
    let ds_q16 = (d_f * s * 65536.0 + 0.5).to_int_unchecked::<i32>().max(0);
    let mid_end = x1i - 1;
    let p0 = row_ptr.add(x0i);
    *p0 = (*p0).wrapping_add(apply_sign(q0, sign_mask));
    let p1 = row_ptr.add(x0i + 1);
    *p1 = (*p1).wrapping_add(apply_sign(q1 - q0, sign_mask));
    let mut c = x0i + 2;
    let mut q_prev = q1;
    if c + 8 <= mid_end {
      let ds8 = vdupq_n_s32(ds_q16 * 8);
      let lo_init = [acc_q16 + ds_q16, acc_q16 + 2 * ds_q16, acc_q16 + 3 * ds_q16, acc_q16 + 4 * ds_q16];
      let hi_init = [acc_q16 + 5 * ds_q16, acc_q16 + 6 * ds_q16, acc_q16 + 7 * ds_q16, acc_q16 + 8 * ds_q16];
      let mut a_lo = vld1q_s32(lo_init.as_ptr());
      let mut a_hi = vld1q_s32(hi_init.as_ptr());
      let d_abs_v = vdupq_n_s16(d_abs as i16);
      let mut prev_v = vdupq_n_s16(q_prev as i16);
      if down {
        while c + 8 <= mid_end {
          let q8 = vminq_s16(vcombine_s16(vshrn_n_s32::<16>(a_lo), vshrn_n_s32::<16>(a_hi)), d_abs_v);
          let deltas = vsubq_s16(q8, vextq_s16::<7>(prev_v, q8));
          let p = row_ptr.add(c);
          vst1q_s16(p, vaddq_s16(vld1q_s16(p), deltas));
          prev_v = q8;
          a_lo = vaddq_s32(a_lo, ds8);
          a_hi = vaddq_s32(a_hi, ds8);
          acc_q16 += ds_q16 * 8;
          c += 8;
        }
      } else {
        while c + 8 <= mid_end {
          let q8 = vminq_s16(vcombine_s16(vshrn_n_s32::<16>(a_lo), vshrn_n_s32::<16>(a_hi)), d_abs_v);
          let deltas = vsubq_s16(q8, vextq_s16::<7>(prev_v, q8));
          let p = row_ptr.add(c);
          vst1q_s16(p, vsubq_s16(vld1q_s16(p), deltas));
          prev_v = q8;
          a_lo = vaddq_s32(a_lo, ds8);
          a_hi = vaddq_s32(a_hi, ds8);
          acc_q16 += ds_q16 * 8;
          c += 8;
        }
      }
      q_prev = vgetq_lane_s16::<7>(prev_v) as i32;
    }
    while c < mid_end {
      acc_q16 += ds_q16;
      let q_cur = (acc_q16 >> 16).max(q_prev).min(d_abs);
      let pc = row_ptr.add(c);
      *pc = (*pc).wrapping_add(apply_sign(q_cur - q_prev, sign_mask));
      q_prev = q_cur;
      c += 1;
    }
    let q_last = (d_f * (1.0 - am) + 0.5).to_int_unchecked::<i32>().max(q_prev).min(d_abs);
    let pm = row_ptr.add(mid_end);
    *pm = (*pm).wrapping_add(apply_sign(q_last - q_prev, sign_mask));
    let pe = row_ptr.add(x1i);
    *pe = (*pe).wrapping_add(apply_sign(d_abs - q_last, sign_mask));
  }
}

/// # Safety
/// `x` must be finite and within `i32` range.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn round_nonneg_i32(x: f32) -> i32 {
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: Caller guarantees `x` is finite and within `i32` range; NEON is mandatory on aarch64.
    unsafe { core::arch::aarch64::vcvtas_s32_f32(x) }
  }
  #[cfg(not(target_arch = "aarch64"))]
  {
    // SAFETY: Caller guarantees `x` is finite and within `i32` range.
    unsafe { (x + 0.5).to_int_unchecked::<i32>() }
  }
}

/// Outlined `|x - xnext| > 1.0` single-row `Q7.8` `i16` deposition so the hot
/// 1-2-slot midpoint path stays compact in `fill_contour_inbounds_i16`.
///
/// # Safety
/// Caller must guarantee `0.5 <= x, xnext <= w - 1.0 < 16384`, and on x86_64 AVX2 is verified.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
#[cold]
#[inline(never)]
#[allow(unsafe_code)]
unsafe fn draw_line_row_inbounds_i16_gt1(row_ptr: *mut i16, row_meta: &mut (u32, u32), x: f32, xnext: f32, d_abs: i32, sign_mask: i32) {
  // SAFETY: Caller guarantees `0.5 <= x, xnext <= w - 1.0 < 16384`, and on x86_64 AVX2 is verified.
  unsafe {
    let (x0, x1) = if x < xnext { (x, xnext) } else { (xnext, x) };
    let x0floor = floor_nonneg_fast::<false>(x0);
    let x0i = x0.to_int_unchecked::<i32>() as usize;
    if x1 <= x0floor + 2.0 {
      let x1i = x0i + 2;
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      #[cfg(all(target_arch = "aarch64", feature = "std"))]
      let half_s = 0.5 * fast_recip_pos(x1 - x0);
      #[cfg(not(all(target_arch = "aarch64", feature = "std")))]
      let half_s = 0.5 / (x1 - x0);
      let omt = (x0floor + 1.0) - x0;
      let a0 = half_s * omt * omt;
      let x1f = x1 - (x0floor + 1.0);
      let am = half_s * x1f * x1f;
      let d_f = d_abs as f32;
      let q0 = round_nonneg_i32(d_f * a0).max(0).min(d_abs);
      let q2 = round_nonneg_i32(d_f * am).max(0).min(d_abs - q0);
      let q1 = d_abs - q0 - q2;
      let p0 = row_ptr.add(x0i);
      *p0 = (*p0).wrapping_add(((q0 ^ sign_mask) - sign_mask) as i16);
      *p0.add(1) = (*p0.add(1)).wrapping_add(((q1 ^ sign_mask) - sign_mask) as i16);
      *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
    } else if x1 <= x0floor + 3.0 {
      let x1i = x0i + 3;
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      #[cfg(all(target_arch = "aarch64", feature = "std"))]
      let s = fast_recip_pos_24(x1 - x0);
      #[cfg(not(all(target_arch = "aarch64", feature = "std")))]
      let s = 1.0 / (x1 - x0);
      let half_s = 0.5 * s;
      let x0f = x0 - x0floor;
      let omt = 1.0 - x0f;
      let a0 = half_s * omt * omt;
      let a1 = s * (1.5 - x0f);
      let x1f = x1 - (x0floor + 2.0);
      let am = half_s * x1f * x1f;
      let d_f = d_abs as f32;
      let q0 = round_nonneg_i32(d_f * a0).max(0).min(d_abs);
      let q1 = round_nonneg_i32(d_f * a1).max(q0).min(d_abs);
      let q3 = round_nonneg_i32(d_f * am).max(0).min(d_abs - q1);
      let q2 = d_abs - q1 - q3;
      let p0 = row_ptr.add(x0i);
      *p0 = (*p0).wrapping_add(((q0 ^ sign_mask) - sign_mask) as i16);
      *p0.add(1) = (*p0.add(1)).wrapping_add((((q1 - q0) ^ sign_mask) - sign_mask) as i16);
      *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
      *p0.add(3) = (*p0.add(3)).wrapping_add(((q3 ^ sign_mask) - sign_mask) as i16);
    } else {
      let (x1i, x1ceil) = ceil_clamped_nonneg(x1);
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      #[cfg(all(target_arch = "aarch64", feature = "std"))]
      let s = fast_recip_pos_24(x1 - x0);
      #[cfg(not(all(target_arch = "aarch64", feature = "std")))]
      let s = 1.0 / (x1 - x0);
      #[cfg(target_arch = "aarch64")]
      draw_line_row_wide_i16_preinv(row_ptr, x0i, x1i, x0, x0floor, x1, x1ceil, d_abs, sign_mask == 0, s, 0.5 * s);
      #[cfg(target_arch = "x86_64")]
      draw_line_row_wide_i16_preinv_avx2(row_ptr, x0i, x1i, x0, x0floor, x1, x1ceil, d_abs, sign_mask == 0, s, 0.5 * s);
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      draw_line_row_wide_i16_preinv_wasm(row_ptr, x0i, x1i, x0, x0floor, x1, x1ceil, d_abs, sign_mask == 0, s, 0.5 * s);
      #[cfg(target_arch = "arm")]
      draw_line_row_wide_i16_preinv_arm32(row_ptr, x0i, x1i, x0, x0floor, x1, x1ceil, d_abs, sign_mask == 0, s, 0.5 * s);
    }
  }
}

/// Emits two 16-bit RMW adds on x86_64 instead of LLVM's SLP-vectorized 32-bit
/// `vmovd`/`vpinsrw`/`vpaddw`/`vmovd` sequence, avoiding GPR->XMM domain crossings
/// and 15-cycle partial store-to-load forwarding stalls when consecutive edges
/// deposit into adjacent columns `x` and `x+1`.
///
/// # Safety
/// Caller must guarantee `p0` and `p0.add(1)` are valid, writable `i16` slots. `add` modifies flags, so
/// `preserves_flags` is intentionally omitted.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn add_i16_pair_x86(p0: *mut i16, left: i16, right: i16) {
  // SAFETY: Caller guarantees `p0` and `p0.add(1)` are valid, writable `i16` slots.
  // `add` modifies flags, so `preserves_flags` is intentionally omitted.
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: same two i16 read-modify-writes (wrapping).
  unsafe {
    p0.write(p0.read().wrapping_add(left));
    p0.add(1).write(p0.add(1).read().wrapping_add(right));
  }
  #[cfg(not(miri))]
  unsafe {
    core::arch::asm!(
      "add word ptr [{p}], {l:x}",
      "add word ptr [{p} + 2], {r:x}",
      p = in(reg) p0,
      l = in(reg) left,
      r = in(reg) right,
      options(nostack),
    );
  }
}

/// Exact `(c.ceil() as usize, c.ceil())` using 2-instruction `vroundss` + `vcvttss2si`
/// for finite `c ∈ [0.0, 2^23]` on x86_64 AVX2 (implies SSE4.1).
///
/// # Safety
/// Caller verified AVX2 (implies SSE4.1) and `c` is finite in `[0.0, 2^23]`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn ceil_clamped_nonneg_avx2(c: f32) -> (usize, f32) {
  use core::arch::x86_64::{_mm_ceil_ss, _mm_cvtss_f32, _mm_set_ss};
  // SAFETY: Caller verified AVX2 (implies SSE4.1) and `c` is finite in `[0.0, 2^23]`.
  unsafe {
    let v = _mm_set_ss(c);
    let cf = _mm_cvtss_f32(_mm_ceil_ss(v, v));
    (cf.to_int_unchecked::<i32>() as usize, cf)
  }
}

/// In-bounds single-row `Q7.8` `i16` deposition when `|x - xnext| <= 1.0` is
/// already mathematically proven (e.g. top/bottom partial rows of steep edges):
/// zero `fabd`, zero `fcmp`, zero cold `bl` call site.
///
/// # Safety
/// Caller must guarantee `0.5 <= x, xnext <= w - 1.0 < 16384` and `|x - xnext| <= 1.0`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn draw_line_row_inbounds_i16_le1(row_ptr: *mut i16, row_meta: &mut (u32, u32), x: f32, xnext: f32, d_abs: i32, sign_mask: i32) {
  // SAFETY: Caller guarantees `0.5 <= x, xnext <= w - 1.0 < 16384` and `|x - xnext| <= 1.0`.
  unsafe {
    let xm_fp = round_nonneg_i32((x + xnext) * 128.0);
    let xi = (xm_fp >> 8) as usize;
    let frac = xm_fp & 255;
    row_meta.0 = row_meta.0.min(xi as u32);
    row_meta.1 = row_meta.1.max((xi + 1) as u32);
    let r_mag = (d_abs * frac + 128) >> 8;
    let l_mag = d_abs - r_mag;
    let p0 = row_ptr.add(xi);
    let l_val = ((l_mag ^ sign_mask) - sign_mask) as i16;
    let r_val = ((r_mag ^ sign_mask) - sign_mask) as i16;
    #[cfg(target_arch = "x86_64")]
    add_i16_pair_x86(p0, l_val, r_val);
    #[cfg(not(target_arch = "x86_64"))]
    {
      *p0 = (*p0).wrapping_add(l_val);
      *p0.add(1) = (*p0.add(1)).wrapping_add(r_val);
    }
  }
}

/// Outlined `x1 > x0floor + 2.0` (4+ slot) AVX2 single-row `Q7.8` `i16` deposition.
///
/// # Safety
/// Caller must guarantee `0.5 <= x0 < x1 <= w - 1.0 < 16384`, `x1 > x0floor + 2.0`, `x0i == x0floor as
/// usize`, and AVX2 is verified via CPUID.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn draw_line_row_inbounds_i16_gt2_avx2(row_ptr: *mut i16, row_meta: &mut (u32, u32), x0: f32, x1: f32, x0floor: f32, x0i: usize, d_abs: i32, sign_mask: i32) {
  // SAFETY: Caller guarantees `0.5 <= x0 < x1 <= w - 1.0 < 16384`, `x1 > x0floor + 2.0`,
  // `x0i == x0floor as usize`, and AVX2 is verified via CPUID.
  unsafe {
    if x1 <= x0floor + 3.0 {
      let x1i = x0i + 3;
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      let s = 1.0 / (x1 - x0);
      let half_s = 0.5 * s;
      let x0f = x0 - x0floor;
      let omt = 1.0 - x0f;
      let a0 = half_s * omt * omt;
      let a1 = s * (1.5 - x0f);
      let x1f = x1 - (x0floor + 2.0);
      let am = half_s * x1f * x1f;
      let d_f = d_abs as f32;
      let q0 = round_nonneg_i32(d_f * a0).max(0).min(d_abs);
      let q1 = round_nonneg_i32(d_f * a1).max(q0).min(d_abs);
      let q3 = round_nonneg_i32(d_f * am).max(0).min(d_abs - q1);
      let q2 = d_abs - q1 - q3;
      let p0 = row_ptr.add(x0i);
      add_i16_pair_x86(p0, ((q0 ^ sign_mask) - sign_mask) as i16, (((q1 - q0) ^ sign_mask) - sign_mask) as i16);
      add_i16_pair_x86(p0.add(2), ((q2 ^ sign_mask) - sign_mask) as i16, ((q3 ^ sign_mask) - sign_mask) as i16);
    } else {
      let (x1i, x1ceil) = ceil_clamped_nonneg_avx2(x1);
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      let s = 1.0 / (x1 - x0);
      draw_line_row_wide_i16_preinv_avx2(row_ptr, x0i, x1i, x0, x0floor, x1, x1ceil, d_abs, sign_mask == 0, s, 0.5 * s);
    }
  }
}

/// AVX2 in-bounds single-row `Q7.8` `i16` edge deposition (`x, xnext ∈ [0.5, w - 1.0]`,
/// `d_abs ∈ 1..=256`): handles both 2-slot (`|dx| <= 1.0`) and 3-slot (`x1 <= x0floor + 2.0`)
/// inline without spilling XMM registers or emitting `vzeroupper`, outlining only 4+ slots.
///
/// # Safety
/// Caller must guarantee `0.5 <= x, xnext <= w - 1.0 < 16384`, and AVX2 is verified via CPUID.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn draw_line_row_inbounds_i16_avx2(row_ptr: *mut i16, row_meta: &mut (u32, u32), x: f32, xnext: f32, d_abs: i32, sign_mask: i32) {
  // SAFETY: Caller guarantees `0.5 <= x, xnext <= w - 1.0 < 16384`, and AVX2 is verified via CPUID.
  unsafe {
    if (x - xnext).abs() <= 1.0 {
      draw_line_row_inbounds_i16_le1(row_ptr, row_meta, x, xnext, d_abs, sign_mask);
      return;
    }
    let (x0, x1) = if x < xnext { (x, xnext) } else { (xnext, x) };
    let x0floor = floor_nonneg_fast::<true>(x0);
    let x0i = x0.to_int_unchecked::<i32>() as usize;
    if x1 <= x0floor + 2.0 {
      let x1i = x0i + 2;
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      let half_s = 0.5 / (x1 - x0);
      let omt = (x0floor + 1.0) - x0;
      let a0 = half_s * omt * omt;
      let x1f = x1 - (x0floor + 1.0);
      let am = half_s * x1f * x1f;
      let d_f = d_abs as f32;
      // `|x1 - x0| > 1.0` => `half_s < 0.5`, `omt, x1f ∈ (0, 1]`, `a0 + am <= 0.5` => `q0, q2 >= 0` and `q0 + q2 <= d_abs`.
      let q0 = round_nonneg_i32(d_f * a0);
      let q2 = round_nonneg_i32(d_f * am);
      let q1 = d_abs - q0 - q2;
      let p0 = row_ptr.add(x0i);
      add_i16_pair_x86(p0, ((q0 ^ sign_mask) - sign_mask) as i16, ((q1 ^ sign_mask) - sign_mask) as i16);
      *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
      return;
    }
    draw_line_row_inbounds_i16_gt2_avx2(row_ptr, row_meta, x0, x1, x0floor, x0i, d_abs, sign_mask);
  }
}

/// Outlined `x1 > x0floor + 2.0` (4+ slot) ARM64 single-row `Q7.8` `i16` deposition.
///
/// # Safety
/// Caller must guarantee `0.5 <= x0 < x1 <= w - 1.0 < 16384`, `x1 > x0floor + 2.0`, and `x0i == x0floor as
/// usize`. NEON (architecturally mandatory on aarch64).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn draw_line_row_inbounds_i16_gt2_neon(
  row_ptr: *mut i16,
  row_meta: &mut (u32, u32),
  x0: f32,
  x1: f32,
  x0floor: f32,
  x0i: usize,
  d_abs: i32,
  sign_mask: i32,
) {
  // SAFETY: Caller guarantees `0.5 <= x0 < x1 <= w - 1.0 < 16384`, `x1 > x0floor + 2.0`,
  // and `x0i == x0floor as usize`.
  unsafe {
    if x1 <= x0floor + 3.0 {
      let x1i = x0i + 3;
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      #[cfg(feature = "std")]
      let s = fast_recip_pos_24(x1 - x0);
      #[cfg(not(feature = "std"))]
      let s = 1.0 / (x1 - x0);
      let half_s = 0.5 * s;
      let x0f = x0 - x0floor;
      let omt = 1.0 - x0f;
      let a0 = half_s * omt * omt;
      let a1 = s * (1.5 - x0f);
      let x1f = x1 - (x0floor + 2.0);
      let am = half_s * x1f * x1f;
      let d_f = d_abs as f32;
      let q0 = round_nonneg_i32(d_f * a0).max(0).min(d_abs);
      let q1 = round_nonneg_i32(d_f * a1).max(q0).min(d_abs);
      let q3 = round_nonneg_i32(d_f * am).max(0).min(d_abs - q1);
      let q2 = d_abs - q1 - q3;
      let p0 = row_ptr.add(x0i);
      *p0 = (*p0).wrapping_add(((q0 ^ sign_mask) - sign_mask) as i16);
      *p0.add(1) = (*p0.add(1)).wrapping_add((((q1 - q0) ^ sign_mask) - sign_mask) as i16);
      *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
      *p0.add(3) = (*p0.add(3)).wrapping_add(((q3 ^ sign_mask) - sign_mask) as i16);
    } else {
      let (x1i, x1ceil) = ceil_clamped_nonneg(x1);
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      #[cfg(feature = "std")]
      let s = fast_recip_pos_24(x1 - x0);
      #[cfg(not(feature = "std"))]
      let s = 1.0 / (x1 - x0);
      draw_line_row_wide_i16_preinv(row_ptr, x0i, x1i, x0, x0floor, x1, x1ceil, d_abs, sign_mask == 0, s, 0.5 * s);
    }
  }
}

/// In-bounds single-row `Q7.8` `i16` edge deposition on ARM64 (`x, xnext ∈ [0.5, w - 1.0]`,
/// `d_abs ∈ 1..=256`): handles both 2-slot (`|dx| <= 1.0`) and 3-slot (`x1 <= x0floor + 2.0`)
/// inline (eliminating cold `bl` calls on shallow 3-slot edges at 64px/320px/720px),
/// outlining only 4+ slots to `draw_line_row_inbounds_i16_gt2_neon`.
///
/// # Safety
/// Caller must guarantee `0.5 <= x, xnext <= w - 1.0 < 16384`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn draw_line_row_inbounds_i16(row_ptr: *mut i16, row_meta: &mut (u32, u32), x: f32, xnext: f32, d_abs: i32, sign_mask: i32) {
  // SAFETY: Caller guarantees `0.5 <= x, xnext <= w - 1.0 < 16384`.
  unsafe {
    if (x - xnext).abs() <= 1.0 {
      draw_line_row_inbounds_i16_le1(row_ptr, row_meta, x, xnext, d_abs, sign_mask);
      return;
    }
    let (x0, x1) = if x < xnext { (x, xnext) } else { (xnext, x) };
    let x0floor = floor_nonneg_fast::<false>(x0);
    let x0i = x0.to_int_unchecked::<i32>() as usize;
    if x1 <= x0floor + 2.0 {
      let x1i = x0i + 2;
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      #[cfg(feature = "std")]
      let half_s = 0.5 * fast_recip_pos(x1 - x0);
      #[cfg(not(feature = "std"))]
      let half_s = 0.5 / (x1 - x0);
      let omt = (x0floor + 1.0) - x0;
      let a0 = half_s * omt * omt;
      let x1f = x1 - (x0floor + 1.0);
      let am = half_s * x1f * x1f;
      let d_f = d_abs as f32;
      let q0 = round_nonneg_i32(d_f * a0).max(0).min(d_abs);
      let q2 = round_nonneg_i32(d_f * am).max(0).min(d_abs - q0);
      let q1 = d_abs - q0 - q2;
      let p0 = row_ptr.add(x0i);
      *p0 = (*p0).wrapping_add(((q0 ^ sign_mask) - sign_mask) as i16);
      *p0.add(1) = (*p0.add(1)).wrapping_add(((q1 ^ sign_mask) - sign_mask) as i16);
      *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
      return;
    }
    draw_line_row_inbounds_i16_gt2_neon(row_ptr, row_meta, x0, x1, x0floor, x0i, d_abs, sign_mask);
  }
}

/// Clipped single-row `Q7.8` `i16` deposition: clamps `x, xnext` to `[0.0, wmax]`
/// and guarantees every write stays strictly inside `0..=w` (`stride = w + 1`).
///
/// # Safety
/// `0.0 <= x0 <= x1 <= wmax < 16384`; all writes proven inside `0..=w` (`stride = w + 1`).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
#[inline(always)]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn draw_line_row_clipped_i16(row_ptr: *mut i16, row_meta: &mut (u32, u32), x: f32, xnext: f32, d_abs: i32, sign_mask: i32, w: usize, wmax: f32) {
  let (x0_raw, x1_raw) = if x < xnext { (x, xnext) } else { (xnext, x) };
  let x0 = clamp_0_hi(x0_raw, wmax);
  let x1 = clamp_0_hi(x1_raw, wmax);
  if x0 >= wmax {
    let wu = w as u32;
    row_meta.0 = row_meta.0.min(wu);
    row_meta.1 = row_meta.1.max(wu);
    return;
  }
  // SAFETY: `0.0 <= x0 <= x1 <= wmax < 16384`; all writes proven inside `0..=w` (`stride = w + 1`).
  unsafe {
    if x1 - x0 <= 1.0 {
      let xm = clamp_0_hi(0.5 * (x + xnext), wmax);
      if xm >= wmax {
        let wu = w as u32;
        row_meta.0 = row_meta.0.min(wu);
        row_meta.1 = row_meta.1.max(wu);
        return;
      }
      let xm_fp = (xm * 256.0 + 0.5).to_int_unchecked::<i32>();
      let xi = (xm_fp >> 8) as usize;
      if xi >= w {
        let wu = w as u32;
        row_meta.0 = row_meta.0.min(wu);
        row_meta.1 = row_meta.1.max(wu);
        return;
      }
      let frac = xm_fp & 255;
      row_meta.0 = row_meta.0.min(xi as u32);
      row_meta.1 = row_meta.1.max((xi + 1) as u32);
      let r_mag = (d_abs * frac + 128) >> 8;
      let l_mag = d_abs - r_mag;
      let p0 = row_ptr.add(xi);
      *p0 = (*p0).wrapping_add(((l_mag ^ sign_mask) - sign_mask) as i16);
      *p0.add(1) = (*p0.add(1)).wrapping_add(((r_mag ^ sign_mask) - sign_mask) as i16);
      return;
    }
    draw_line_row_inbounds_i16_gt1(row_ptr, row_meta, x0, x1, d_abs, sign_mask);
  }
}

/// Outlined `Q7.8` `i16` clipped contour rasterizer: keeps edge-touching
/// and partially off-canvas contours (e.g. full-bleed backgrounds, edge-touching
/// stickers) in `i16` mode without falling back to `f32`, preserving exact vertical
/// telescoping and zero-overflow invariants.
///
/// # Safety
/// Caller must guarantee `len >= 3`, `w >= 4`, `w, h < 16384`, `rows_ptr` has `>= h` entries, and `acc_ptr`
/// has `>= stride * h + 1` entries.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn fill_contour_clipped_i16(
  pts: &[crate::math::Vec2],
  tx: f32,
  ty: f32,
  acc_ptr: *mut i16,
  rows_ptr: *mut (u32, u32),
  stride: usize,
  w: usize,
  h: usize,
  wmax: f32,
  hmax: f32,
  min_y: &mut usize,
  max_y: &mut usize,
  y_base: usize,
) {
  let len = pts.len();
  // SAFETY: Caller guarantees `len >= 3`, `w >= 4`, `w, h < 16384`, `rows_ptr` has `>= h`
  // entries, and `acc_ptr` has `>= stride * h + 1` entries.
  unsafe {
    let base_pt = pts.as_ptr();
    let f0 = *base_pt;
    let f0x = f0.x + tx;
    let f0y = f0.y + ty;
    let f0_ok = f0x.is_finite() && f0y.is_finite();
    let mut px = f0x;
    let mut py = f0y;
    let mut prev_ok = f0_ok;
    let h_fp = (h as i32) << 8;
    let wu = w as u32;
    for idx in 1..=len {
      let (nx, ny, cur_ok) = if idx < len {
        let pt = *base_pt.add(idx);
        let x = pt.x + tx;
        let y = pt.y + ty;
        (x, y, x.is_finite() && y.is_finite())
      } else {
        (f0x, f0y, f0_ok)
      };
      if prev_ok && cur_ok && (py - ny).abs() > 1e-9 {
        let down = py < ny;
        let sign_mask = if down { 0i32 } else { -1i32 };
        let (p0x, p0y, p1x, p1y) = if down { (px, py, nx, ny) } else { (nx, ny, px, py) };
        if p0y < hmax && p1y > 0.0 {
          let (c0x, y0_fp, c1x, y1_fp) = if p0y >= 0.0 && p1y <= hmax {
            (
              p0x,
              (p0y * 256.0 + 0.5).to_int_unchecked::<i32>().max(0).min(h_fp),
              p1x,
              (p1y * 256.0 + 0.5).to_int_unchecked::<i32>().max(0).min(h_fp),
            )
          } else {
            let dxdy = (p1x - p0x) / (p1y - p0y);
            let (c0x, y0_fp) = if p0y < 0.0 {
              (p0x - p0y * dxdy, 0i32)
            } else {
              (p0x, (p0y * 256.0 + 0.5).to_int_unchecked::<i32>().max(0).min(h_fp))
            };
            let (c1x, y1_fp) = if p1y > hmax {
              (p0x + (hmax - p0y) * dxdy, h_fp)
            } else {
              (p1x, (p1y * 256.0 + 0.5).to_int_unchecked::<i32>().max(0).min(h_fp))
            };
            (c0x, y0_fp, c1x, y1_fp)
          };
          if y1_fp > y0_fp {
            let y_start = (y0_fp >> 8) as usize;
            let y_end = (((y1_fp + 255) >> 8) as usize).min(h);
            if y_start < y_end {
              *min_y = (*min_y).min(y_start);
              *max_y = (*max_y).max(y_end - 1);
              let mut row_ptr = acc_ptr.add(y_start.saturating_sub(y_base) * stride);
              let mut meta_ptr = rows_ptr.add(y_start);
              let y_mid1_fp = ((y_start + 1) as i32) << 8;
              if c0x >= wmax && c1x >= wmax {
                // Fast vertical right-clipped edge: only widens row bounds to `w`
                // so left-entering interiors sweep all the way to the right canvas edge.
                let meta_end = rows_ptr.add(y_end);
                while meta_ptr < meta_end {
                  (*meta_ptr).0 = (*meta_ptr).0.min(wu);
                  (*meta_ptr).1 = (*meta_ptr).1.max(wu);
                  meta_ptr = meta_ptr.add(1);
                }
              } else if y1_fp <= y_mid1_fp {
                draw_line_row_clipped_i16(row_ptr, &mut *meta_ptr, c0x, c1x, y1_fp - y0_fp, sign_mask, w, wmax);
              } else if c0x <= 0.0 && c1x <= 0.0 {
                // Fast vertical left-clipped edge: deposits only at column 0.
                let dy0_fp = y_mid1_fp - y0_fp;
                (*meta_ptr).0 = 0;
                *row_ptr = (*row_ptr).wrapping_add(((dy0_fp ^ sign_mask) - sign_mask) as i16);
                row_ptr = row_ptr.add(stride);
                meta_ptr = meta_ptr.add(1);
                let inner_end = rows_ptr.add(y_end - 1);
                let full_d = ((256 ^ sign_mask) - sign_mask) as i16;
                while meta_ptr < inner_end {
                  (*meta_ptr).0 = 0;
                  *row_ptr = (*row_ptr).wrapping_add(full_d);
                  row_ptr = row_ptr.add(stride);
                  meta_ptr = meta_ptr.add(1);
                }
                let dy_last_fp = y1_fp - (((y_end - 1) as i32) << 8);
                if dy_last_fp > 0 {
                  (*meta_ptr).0 = 0;
                  *row_ptr = (*row_ptr).wrapping_add(((dy_last_fp ^ sign_mask) - sign_mask) as i16);
                }
              } else if y1_fp <= y_mid1_fp + 256 {
                let dy0_fp = y_mid1_fp - y0_fp;
                let dy1_fp = y1_fp - y_mid1_fp;
                let x_mid = c0x + (c1x - c0x) * ((dy0_fp as f32) / ((y1_fp - y0_fp) as f32));
                draw_line_row_clipped_i16(row_ptr, &mut *meta_ptr, c0x, x_mid, dy0_fp, sign_mask, w, wmax);
                draw_line_row_clipped_i16(row_ptr.add(stride), &mut *meta_ptr.add(1), x_mid, c1x, dy1_fp, sign_mask, w, wmax);
              } else {
                let dy_tot = (y1_fp - y0_fp) as usize;
                let scale_256 = if dy_tot <= 2048 {
                  // SAFETY: `y1_fp > y0_fp` and `dy_tot <= 2048 < INV_DY_FP_256.len()`.
                  *INV_DY_FP_256.get_unchecked(dy_tot)
                } else {
                  256.0 / ((y1_fp - y0_fp) as f32)
                };
                let dxdy = (c1x - c0x) * scale_256;
                let dy0_fp = y_mid1_fp - y0_fp;
                let mut x = c0x + dxdy * ((dy0_fp as f32) * (1.0 / 256.0));
                draw_line_row_clipped_i16(row_ptr, &mut *meta_ptr, c0x, x, dy0_fp, sign_mask, w, wmax);
                row_ptr = row_ptr.add(stride);
                meta_ptr = meta_ptr.add(1);
                let inner_end = rows_ptr.add(y_end - 1);
                while meta_ptr < inner_end {
                  let xnext = x + dxdy;
                  draw_line_row_clipped_i16(row_ptr, &mut *meta_ptr, x, xnext, 256, sign_mask, w, wmax);
                  x = xnext;
                  row_ptr = row_ptr.add(stride);
                  meta_ptr = meta_ptr.add(1);
                }
                let dy_last_fp = y1_fp - (((y_end - 1) as i32) << 8);
                if dy_last_fp > 0 {
                  draw_line_row_clipped_i16(row_ptr, &mut *meta_ptr, x, c1x, dy_last_fp, sign_mask, w, wmax);
                }
              }
            }
          }
        }
      }
      px = nx;
      py = ny;
      prev_ok = cur_ok;
    }
  }
}

/// Outlined `Q7.8` `i16` in-bounds contour rasterizer on ARM64: quantizes each
/// vertex `y` once to exact `Q23.8` integer sub-rows (so edge `dy_fp` telescopes
/// identically to `0` around every closed contour), skips 4-vertex horizontal runs
/// via NEON `vld2q_f32` + `vcvtaq_s32_f32`, fast-paths pure vertical edges before
/// `INV_DY_FP_256` lookup, and runs a branchless zero-FP `Q16.16` integer DDA for steep edges.
/// Kept fully inline on ARM64 (31 GPRs + 32 SIMD regs — zero spilling!).
///
/// # Safety
/// Caller must guarantee `len >= 3`, all points are finite in `[0.5, w-1] × [0, h]`, `w, h < 16384`,
/// `rows_ptr` has `>= h` entries, and `acc_ptr` has `>= stride * h + 1` entries. Every non-horizontal edge
/// satisfies `0 <= p0y_fp < p1y_fp <= h << 8`, so `y_start < y_end <= h` and `dy_last_fp = p1y_fp - ((y_end
/// - 1) << 8)` is strictly in `1..=256`.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn fill_contour_inbounds_i16<const HAS_TX: bool>(
  pts: &[crate::math::Vec2],
  tx: f32,
  ty: f32,
  acc_ptr: *mut i16,
  rows_ptr: *mut (u32, u32),
  stride: usize,
  _h: usize,
  y_base: usize,
) {
  // `stride == w + 1`, so `x_hi == w - 1.0` exactly (`w < 16384`); drift-guard bound.
  let x_hi = stride.saturating_sub(2) as f32;
  use core::arch::aarch64::{
    vaddq_f32, vcvtaq_s32_f32, vcvtas_s32_f32, vdupq_n_f32, vdupq_n_s32, veorq_s32, vget_lane_u64, vget_low_u32, vgetq_lane_f32, vld2q_f32, vmulq_f32, vpmaxq_u32, vreinterpret_u64_u32,
    vreinterpretq_u32_s32,
  };
  let len = pts.len();
  // SAFETY: Caller guarantees `len >= 3`, all points are finite in `[0.5, w-1] × [0, h]`,
  // `w, h < 16384`, `rows_ptr` has `>= h` entries, and `acc_ptr` has `>= stride * h + 1` entries.
  // Every non-horizontal edge satisfies `0 <= p0y_fp < p1y_fp <= h << 8`, so `y_start < y_end <= h`
  // and `dy_last_fp = p1y_fp - ((y_end - 1) << 8)` is strictly in `1..=256`.
  unsafe {
    let base_pt = pts.as_ptr();
    let f0 = *base_pt;
    let f0x = if HAS_TX { f0.x + tx } else { f0.x };
    let f0y = if HAS_TX { f0.y + ty } else { f0.y };
    let f0y_fp = vcvtas_s32_f32(f0y * 256.0);
    let mut px = f0x;
    let mut py_fp = f0y_fp;
    let mut p_cur = base_pt.add(1);
    let p_end = base_pt.add(len);
    loop {
      let (nx, ny_fp, done) = if p_cur < p_end {
        let pt = *p_cur;
        p_cur = p_cur.add(1);
        let x = if HAS_TX { pt.x + tx } else { pt.x };
        let y = if HAS_TX { pt.y + ty } else { pt.y };
        (x, vcvtas_s32_f32(y * 256.0), false)
      } else {
        (f0x, f0y_fp, true)
      };
      let dy_raw = ny_fp - py_fp;
      if dy_raw != 0 {
        let down = dy_raw > 0;
        let sign_mask = dy_raw >> 31;
        let p0x = if down { px } else { nx };
        let p0y_fp = if down { py_fp } else { ny_fp };
        let p1x = if down { nx } else { px };
        let p1y_fp = if down { ny_fp } else { py_fp };
        let y_start = (p0y_fp >> 8) as usize;
        let y_mid1_fp = ((y_start + 1) as i32) << 8;
        let mut row_ptr = acc_ptr.add(y_start.saturating_sub(y_base) * stride);
        let mut meta_ptr = rows_ptr.add(y_start);
        if p1y_fp <= y_mid1_fp {
          draw_line_row_inbounds_i16(row_ptr, &mut *meta_ptr, p0x, p1x, p1y_fp - p0y_fp, sign_mask);
        } else if p1y_fp <= y_mid1_fp + 256 {
          let dy0_fp = y_mid1_fp - p0y_fp;
          let dy1_fp = p1y_fp - y_mid1_fp;
          let dy_tot = (p1y_fp - p0y_fp) as usize;
          // SAFETY: `p0y_fp >= 0`, `y_start = p0y_fp >> 8`, `y_mid1_fp = (y_start + 1) << 8`,
          // so `1 <= dy0_fp <= 256`; `y_mid1_fp < p1y_fp <= y_mid1_fp + 256`, so `1 <= dy1_fp <= 256`
          // and `2 <= dy_tot <= 512 < INV_DY_FP.len()`.
          let inv_dy = *INV_DY_FP.get_unchecked(dy_tot);
          let dx = p1x - p0x;
          let x_mid = clamp_x(p0x + dx * ((dy0_fp as f32) * inv_dy), 0.5, x_hi);
          if dx.abs() <= 1.0 {
            draw_line_row_inbounds_i16_le1(row_ptr, &mut *meta_ptr, p0x, x_mid, dy0_fp, sign_mask);
            draw_line_row_inbounds_i16_le1(row_ptr.add(stride), &mut *meta_ptr.add(1), x_mid, p1x, dy1_fp, sign_mask);
          } else {
            draw_line_row_inbounds_i16(row_ptr, &mut *meta_ptr, p0x, x_mid, dy0_fp, sign_mask);
            draw_line_row_inbounds_i16(row_ptr.add(stride), &mut *meta_ptr.add(1), x_mid, p1x, dy1_fp, sign_mask);
          }
        } else {
          let y_end = ((p1y_fp + 255) >> 8) as usize;
          let dy0_fp = y_mid1_fp - p0y_fp;
          let dy_last_fp = p1y_fp - (((y_end - 1) as i32) << 8);
          let inner_end = rows_ptr.add(y_end - 1);
          if p0x == p1x {
            // Pure vertical edge: compute column & fractional split once for top, interior, and bottom rows.
            use core::arch::aarch64::{
              uint32x4x2_t, vadd_s16, vdup_n_u32, vdupq_n_u32, vset_lane_u32, vld2q_u32, vmaxq_u32, vminq_u32, vreinterpret_s16_u32, vreinterpret_u32_s16, vget_lane_u32, vst2q_u32,
            };
            let xm_fp = vcvtas_s32_f32(p0x * 256.0);
            let xi = (xm_fp >> 8) as usize;
            let frac = xm_fp & 255;
            let xi_u32 = xi as u32;
            let xi1_u32 = (xi + 1) as u32;

            (*meta_ptr).0 = (*meta_ptr).0.min(xi_u32);
            (*meta_ptr).1 = (*meta_ptr).1.max(xi1_u32);
            let r0 = (dy0_fp * frac + 128) >> 8;
            let l0 = dy0_fp - r0;
            let pt0 = row_ptr.add(xi);
            *pt0 = (*pt0).wrapping_add(((l0 ^ sign_mask) - sign_mask) as i16);
            *pt0.add(1) = (*pt0.add(1)).wrapping_add(((r0 ^ sign_mask) - sign_mask) as i16);
            row_ptr = row_ptr.add(stride);
            meta_ptr = meta_ptr.add(1);

            let left = (((256 - frac) ^ sign_mask) - sign_mask) as i16;
            let right = ((frac ^ sign_mask) - sign_mask) as i16;
            let lr_pair = (left as u16 as u32) | ((right as u16 as u32) << 16);
            let lr_d = vreinterpret_s16_u32(vdup_n_u32(lr_pair));
            let zero_d = vdup_n_u32(0);
            let inner_rows = inner_end.offset_from(meta_ptr) as usize;
            if inner_rows >= 4 {
              let xi_v = vdupq_n_u32(xi_u32);
              let xi1_v = vdupq_n_u32(xi1_u32);
              let mut rem4 = inner_rows >> 2;
              while rem4 > 0 {
                let mm = vld2q_u32(meta_ptr.cast::<u32>());
                vst2q_u32(meta_ptr.cast::<u32>(), uint32x4x2_t(vminq_u32(mm.0, xi_v), vmaxq_u32(mm.1, xi1_v)));
                let p0 = row_ptr.add(xi).cast::<u32>();
                let p1 = row_ptr.add(stride + xi).cast::<u32>();
                let c01 = vset_lane_u32::<1>(p1.read_unaligned(), vset_lane_u32::<0>(p0.read_unaligned(), zero_d));
                let s01 = vreinterpret_u32_s16(vadd_s16(vreinterpret_s16_u32(c01), lr_d));
                p0.write_unaligned(vget_lane_u32::<0>(s01));
                p1.write_unaligned(vget_lane_u32::<1>(s01));
                let p2 = row_ptr.add(stride * 2 + xi).cast::<u32>();
                let p3 = row_ptr.add(stride * 3 + xi).cast::<u32>();
                let c23 = vset_lane_u32::<1>(p3.read_unaligned(), vset_lane_u32::<0>(p2.read_unaligned(), zero_d));
                let s23 = vreinterpret_u32_s16(vadd_s16(vreinterpret_s16_u32(c23), lr_d));
                p2.write_unaligned(vget_lane_u32::<0>(s23));
                p3.write_unaligned(vget_lane_u32::<1>(s23));
                row_ptr = row_ptr.add(stride * 4);
                meta_ptr = meta_ptr.add(4);
                rem4 -= 1;
              }
            }
            while meta_ptr < inner_end {
              (*meta_ptr).0 = (*meta_ptr).0.min(xi_u32);
              (*meta_ptr).1 = (*meta_ptr).1.max(xi1_u32);
              let p0 = row_ptr.add(xi).cast::<u32>();
              let s0 = vreinterpret_u32_s16(vadd_s16(vreinterpret_s16_u32(vset_lane_u32::<0>(p0.read_unaligned(), zero_d)), lr_d));
              p0.write_unaligned(vget_lane_u32::<0>(s0));
              row_ptr = row_ptr.add(stride);
              meta_ptr = meta_ptr.add(1);
            }

            (*meta_ptr).0 = (*meta_ptr).0.min(xi_u32);
            (*meta_ptr).1 = (*meta_ptr).1.max(xi1_u32);
            let rl = (dy_last_fp * frac + 128) >> 8;
            let ll = dy_last_fp - rl;
            let pl = row_ptr.add(xi);
            *pl = (*pl).wrapping_add(((ll ^ sign_mask) - sign_mask) as i16);
            *pl.add(1) = (*pl.add(1)).wrapping_add(((rl ^ sign_mask) - sign_mask) as i16);
          } else {
            let dy_tot_i32 = p1y_fp - p0y_fp;
            let dy_tot = dy_tot_i32 as usize;
            let scale_256 = if dy_tot <= 2048 {
              // SAFETY: `p1y_fp > p0y_fp` and `dy_tot <= 2048 < INV_DY_FP_256.len()`.
              *INV_DY_FP_256.get_unchecked(dy_tot)
            } else {
              256.0 / (dy_tot_i32 as f32)
            };
            let dxdy = (p1x - p0x) * scale_256;
            let mut x = clamp_x(p0x + dxdy * ((dy0_fp as f32) * (1.0 / 256.0)), 0.5, x_hi);
            let abs_dxdy = dxdy.abs();
            if abs_dxdy <= 1.0 {
              draw_line_row_inbounds_i16_le1(row_ptr, &mut *meta_ptr, p0x, x, dy0_fp, sign_mask);
              row_ptr = row_ptr.add(stride);
              meta_ptr = meta_ptr.add(1);
              // 4-wide NEON integer Q16.16 steep interior DDA: vectorized `meta_ptr`
              // (`ld2`/`umin`/`umax`/`st2`) + single 32-bit `ld1`/`add.4h`/`st1` per row.
              use core::arch::aarch64::{
                uint32x4x2_t, vadd_s16, vaddq_s32, vaddq_u32, vandq_s32, vdup_n_s16, vdup_n_u32, vdupq_n_u32, vget_lane_u64, vset_lane_u32, vld1q_s32, vld2q_u32, vmaxq_u32, vminq_u32, vmovn_s32,
                vmovn_u32, vneg_s16, vreinterpret_s16_u32, vreinterpret_u32_s16, vreinterpret_u64_u16, vreinterpretq_u32_s32, vshrq_n_s32, vget_lane_u32, vst2q_u32, vsub_s16, vzip1_s16, vzip2_s16,
              };
              let mut xm_q16 = vcvtas_s32_f32((x + 0.5 * dxdy) * 65536.0);
              let dxdy_q16 = vcvtas_s32_f32(dxdy * 65536.0);
              let inner_rows = inner_end.offset_from(meta_ptr) as usize;
              let zero_d = vdup_n_u32(0);
              if inner_rows >= 4 {
                let step4 = vdupq_n_s32(dxdy_q16.wrapping_mul(4));
                let c128 = vdupq_n_s32(128);
                let c255 = vdupq_n_s32(255);
                let c256_4 = vdup_n_s16(256);
                let one_u = vdupq_n_u32(1);
                let init = [
                  xm_q16,
                  xm_q16.wrapping_add(dxdy_q16),
                  xm_q16.wrapping_add(dxdy_q16.wrapping_mul(2)),
                  xm_q16.wrapping_add(dxdy_q16.wrapping_mul(3)),
                ];
                let mut xm_v = vld1q_s32(init.as_ptr());
                let mut rem4 = inner_rows >> 2;
                // Hoist loop-invariant `down` outside the 4-row loop so LLVM avoids
                // computing both signs + `bsl` selects on every iteration.
                if down {
                  while rem4 > 0 {
                    let xm_r = vaddq_s32(xm_v, c128);
                    let xi_v = vshrq_n_s32::<16>(xm_r);
                    let xi_u = vreinterpretq_u32_s32(xi_v);
                    let mm = vld2q_u32(meta_ptr.cast::<u32>());
                    vst2q_u32(meta_ptr.cast::<u32>(), uint32x4x2_t(vminq_u32(mm.0, xi_u), vmaxq_u32(mm.1, vaddq_u32(xi_u, one_u))));
                    let frac4 = vmovn_s32(vandq_s32(vshrq_n_s32::<8>(xm_r), c255));
                    let l4 = vsub_s16(c256_4, frac4);
                    let lr01 = vzip1_s16(l4, frac4);
                    let lr23 = vzip2_s16(l4, frac4);

                    let xi_k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(xi_u)));
                    let xi0 = (xi_k & 0xffff) as usize;
                    let xi1 = ((xi_k >> 16) & 0xffff) as usize;
                    let p0 = row_ptr.add(xi0).cast::<u32>();
                    let p1 = row_ptr.add(stride + xi1).cast::<u32>();
                    let cur01 = vset_lane_u32::<1>(p1.read_unaligned(), vset_lane_u32::<0>(p0.read_unaligned(), zero_d));
                    let sum01 = vreinterpret_u32_s16(vadd_s16(vreinterpret_s16_u32(cur01), lr01));
                    p0.write_unaligned(vget_lane_u32::<0>(sum01));
                    p1.write_unaligned(vget_lane_u32::<1>(sum01));

                    let xi2 = ((xi_k >> 32) & 0xffff) as usize;
                    let xi3 = (xi_k >> 48) as usize;
                    let p2 = row_ptr.add(stride * 2 + xi2).cast::<u32>();
                    let p3 = row_ptr.add(stride * 3 + xi3).cast::<u32>();
                    let cur23 = vset_lane_u32::<1>(p3.read_unaligned(), vset_lane_u32::<0>(p2.read_unaligned(), zero_d));
                    let sum23 = vreinterpret_u32_s16(vadd_s16(vreinterpret_s16_u32(cur23), lr23));
                    p2.write_unaligned(vget_lane_u32::<0>(sum23));
                    p3.write_unaligned(vget_lane_u32::<1>(sum23));

                    row_ptr = row_ptr.add(stride * 4);
                    meta_ptr = meta_ptr.add(4);
                    xm_v = vaddq_s32(xm_v, step4);
                    rem4 -= 1;
                  }
                } else {
                  while rem4 > 0 {
                    let xm_r = vaddq_s32(xm_v, c128);
                    let xi_v = vshrq_n_s32::<16>(xm_r);
                    let xi_u = vreinterpretq_u32_s32(xi_v);
                    let mm = vld2q_u32(meta_ptr.cast::<u32>());
                    vst2q_u32(meta_ptr.cast::<u32>(), uint32x4x2_t(vminq_u32(mm.0, xi_u), vmaxq_u32(mm.1, vaddq_u32(xi_u, one_u))));
                    let frac4 = vmovn_s32(vandq_s32(vshrq_n_s32::<8>(xm_r), c255));
                    let l4 = vsub_s16(frac4, c256_4);
                    let r4 = vneg_s16(frac4);
                    let lr01 = vzip1_s16(l4, r4);
                    let lr23 = vzip2_s16(l4, r4);

                    let xi_k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(xi_u)));
                    let xi0 = (xi_k & 0xffff) as usize;
                    let xi1 = ((xi_k >> 16) & 0xffff) as usize;
                    let p0 = row_ptr.add(xi0).cast::<u32>();
                    let p1 = row_ptr.add(stride + xi1).cast::<u32>();
                    let cur01 = vset_lane_u32::<1>(p1.read_unaligned(), vset_lane_u32::<0>(p0.read_unaligned(), zero_d));
                    let sum01 = vreinterpret_u32_s16(vadd_s16(vreinterpret_s16_u32(cur01), lr01));
                    p0.write_unaligned(vget_lane_u32::<0>(sum01));
                    p1.write_unaligned(vget_lane_u32::<1>(sum01));

                    let xi2 = ((xi_k >> 32) & 0xffff) as usize;
                    let xi3 = (xi_k >> 48) as usize;
                    let p2 = row_ptr.add(stride * 2 + xi2).cast::<u32>();
                    let p3 = row_ptr.add(stride * 3 + xi3).cast::<u32>();
                    let cur23 = vset_lane_u32::<1>(p3.read_unaligned(), vset_lane_u32::<0>(p2.read_unaligned(), zero_d));
                    let sum23 = vreinterpret_u32_s16(vadd_s16(vreinterpret_s16_u32(cur23), lr23));
                    p2.write_unaligned(vget_lane_u32::<0>(sum23));
                    p3.write_unaligned(vget_lane_u32::<1>(sum23));

                    row_ptr = row_ptr.add(stride * 4);
                    meta_ptr = meta_ptr.add(4);
                    xm_v = vaddq_s32(xm_v, step4);
                    rem4 -= 1;
                  }
                }
                xm_q16 = xm_q16.wrapping_add(((inner_rows & !3) as i32).wrapping_mul(dxdy_q16));
              }
              if down {
                while meta_ptr < inner_end {
                  let xm_r = xm_q16 + 128;
                  let xi = (xm_r >> 16) as usize;
                  let frac = (xm_r >> 8) & 255;
                  (*meta_ptr).0 = (*meta_ptr).0.min(xi as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max((xi + 1) as u32);
                  let p0 = row_ptr.add(xi);
                  *p0 = (*p0).wrapping_add((256 - frac) as i16);
                  *p0.add(1) = (*p0.add(1)).wrapping_add(frac as i16);
                  xm_q16 += dxdy_q16;
                  row_ptr = row_ptr.add(stride);
                  meta_ptr = meta_ptr.add(1);
                }
              } else {
                while meta_ptr < inner_end {
                  let xm_r = xm_q16 + 128;
                  let xi = (xm_r >> 16) as usize;
                  let frac = (xm_r >> 8) & 255;
                  (*meta_ptr).0 = (*meta_ptr).0.min(xi as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max((xi + 1) as u32);
                  let p0 = row_ptr.add(xi);
                  *p0 = (*p0).wrapping_add((frac - 256) as i16);
                  *p0.add(1) = (*p0.add(1)).wrapping_sub(frac as i16);
                  xm_q16 += dxdy_q16;
                  row_ptr = row_ptr.add(stride);
                  meta_ptr = meta_ptr.add(1);
                }
              }
              let x_last = ((xm_q16 - (dxdy_q16 >> 1)) as f32) * (1.0 / 65536.0);
              draw_line_row_inbounds_i16_le1(row_ptr, &mut *meta_ptr, clamp_x(x_last, 0.5, x_hi), p1x, dy_last_fp, sign_mask);
            } else {
              draw_line_row_inbounds_i16(row_ptr, &mut *meta_ptr, p0x, x, dy0_fp, sign_mask);
              row_ptr = row_ptr.add(stride);
              meta_ptr = meta_ptr.add(1);
              #[cfg(feature = "std")]
              let s = fast_recip_pos_24(abs_dxdy);
              #[cfg(not(feature = "std"))]
              let s = 1.0 / abs_dxdy;
              let half_s = 0.5 * s;
              let pos = dxdy > 0.0;
              while meta_ptr < inner_end {
                // Drift guard: keeps `x0, x1 ∈ [0.5, w - 1]` for any `w, h`.
                let xnext = clamp_x(x + dxdy, 0.5, x_hi);
                let (x0, x1) = if pos { (x, xnext) } else { (xnext, x) };
                let x0floor = floor_nonneg_fast::<false>(x0);
                let x0i = x0.to_int_unchecked::<i32>() as usize;
                if x1 <= x0floor + 2.0 {
                  let x1i = x0i + 2;
                  (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
                  let omt = (x0floor + 1.0) - x0;
                  let a0 = half_s * omt * omt;
                  let x1f = x1 - (x0floor + 1.0);
                  let am = half_s * x1f * x1f;
                  let q0 = vcvtas_s32_f32(256.0 * a0).max(0).min(256);
                  let q2 = vcvtas_s32_f32(256.0 * am).max(0).min(256 - q0);
                  let q1 = 256 - q0 - q2;
                  let p0 = row_ptr.add(x0i);
                  *p0 = (*p0).wrapping_add(((q0 ^ sign_mask) - sign_mask) as i16);
                  *p0.add(1) = (*p0.add(1)).wrapping_add(((q1 ^ sign_mask) - sign_mask) as i16);
                  *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
                } else if x1 <= x0floor + 3.0 {
                  let x1i = x0i + 3;
                  (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
                  let x0f = x0 - x0floor;
                  let omt = 1.0 - x0f;
                  let a0 = half_s * omt * omt;
                  let a1 = s * (1.5 - x0f);
                  let x1f = x1 - (x0floor + 2.0);
                  let am = half_s * x1f * x1f;
                  let q0 = vcvtas_s32_f32(256.0 * a0).max(0).min(256);
                  let q1 = vcvtas_s32_f32(256.0 * a1).max(q0).min(256);
                  let q3 = vcvtas_s32_f32(256.0 * am).max(0).min(256 - q1);
                  let q2 = 256 - q1 - q3;
                  let p0 = row_ptr.add(x0i);
                  *p0 = (*p0).wrapping_add(((q0 ^ sign_mask) - sign_mask) as i16);
                  *p0.add(1) = (*p0.add(1)).wrapping_add((((q1 - q0) ^ sign_mask) - sign_mask) as i16);
                  *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
                  *p0.add(3) = (*p0.add(3)).wrapping_add(((q3 ^ sign_mask) - sign_mask) as i16);
                } else {
                  let (x1i, x1ceil) = ceil_clamped_nonneg(x1);
                  (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
                  draw_line_row_wide_i16_preinv(row_ptr, x0i, x1i, x0, x0floor, x1, x1ceil, 256, down, s, half_s);
                }
                x = xnext;
                row_ptr = row_ptr.add(stride);
                meta_ptr = meta_ptr.add(1);
              }
              draw_line_row_inbounds_i16(row_ptr, &mut *meta_ptr, x, p1x, dy_last_fp, sign_mask);
            }
          }
        }
      } else if !done && p_cur.add(4) <= p_end {
        // Horizontal-run NEON skip: skips 4 consecutive `dy_raw == 0` edges per iteration.
        let c256_f = vdupq_n_f32(256.0);
        let tx_v = if HAS_TX { vdupq_n_f32(tx) } else { vdupq_n_f32(0.0) };
        let ty_v = if HAS_TX { vdupq_n_f32(ty) } else { vdupq_n_f32(0.0) };
        let py_v = vdupq_n_s32(py_fp);
        px = nx;
        while p_cur.add(4) <= p_end {
          let pts4 = vld2q_f32(p_cur.cast::<f32>());
          let ys = if HAS_TX { vaddq_f32(pts4.1, ty_v) } else { pts4.1 };
          let ny4 = vcvtaq_s32_f32(vmulq_f32(ys, c256_f));
          let diff = vreinterpretq_u32_s32(veorq_s32(ny4, py_v));
          if vget_lane_u64::<0>(vreinterpret_u64_u32(vget_low_u32(vpmaxq_u32(diff, diff)))) != 0 {
            break;
          }
          let xs = if HAS_TX { vaddq_f32(pts4.0, tx_v) } else { pts4.0 };
          px = vgetq_lane_f32::<3>(xs);
          p_cur = p_cur.add(4);
        }
        continue;
      }
      if done {
        break;
      }
      px = nx;
      py_fp = ny_fp;
    }
  }
}

/// Hoisted per-shape 8-wide NEON `Q7.8` `i16` sweep + solid fill (+ optional
/// coverage capture) on ARM64: 64-pixel & 32-pixel NEON `vld1q_u32` + `vorrq`
/// zero-delta coalescing (opaque 256B/128B blasts, translucent 32px/16px blends,
/// and 64px/32px empty skips), single-load 8-pixel `vld1q_s16` check, and
/// hoisted `idx_hi`/`c255` AA blending.
///
/// # Safety
/// NEON (architecturally mandatory on aarch64). That is the only precondition: every `rows`/`acc`/`pixels`
/// bound (incl. `stride == w + 1`) is validated by the hoisted header guard, which returns early otherwise.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn sweep_and_fill_solid_rows_i16_neon<const OPAQUE: bool, const CAPTURE: bool>(
  acc: &mut [i16],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
  y_base: usize,
) -> (usize, usize, usize, usize) {
  use core::arch::aarch64::{
    uint16x8_t, uint32x4_t, uint8x16_t, uint8x8_t, vabsq_s16, vadd_s16, vaddhn_high_u16, vaddhn_u16, vaddq_s16, vcombine_s16, vcombine_u8, vdup_n_s16, vdup_n_u8, vdupq_laneq_s16, vdupq_n_s16,
    vdupq_n_u16, vdupq_n_u32, vdupq_n_u8, vext_s16, vextq_s16, vget_high_u8, vget_lane_s16, vget_lane_u32, vget_lane_u64, vget_low_s16, vget_low_u32, vget_low_u8, vgetq_lane_s16, vld1_s16,
    vld1q_s16, vld1q_u32, vld1q_u8, vmull_high_u8, vmull_u8, vorrq_u32, vpmaxq_u32, vqaddq_u8, vqmovun_s16, vqtbl1q_u8, vreinterpret_u32_u8, vreinterpret_u64_s16, vreinterpret_u64_u32,
    vreinterpret_u64_u8, vreinterpretq_u32_s16, vreinterpretq_u8_u32, vrshrn_n_u16, vrsraq_n_u16, vshrn_high_n_u16, vshrn_n_u16, vst1_s16, vst1q_s16, vst1q_u32, vst1q_u8, vsubq_u8,
  };
  let sa = sa.min(255);
  let rows_len = rows.len();
  let acc_len = acc.len();
  let px_len = pixels.len();
  if y_end >= rows_len || stride != w + 1 || (y_end + 1).saturating_mul(w) > px_len || (y_end + 1).saturating_mul(stride) > acc_len {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  if !OPAQUE && sa == 0 && !CAPTURE {
    for y in y_start..=y_end {
      let (rx0, rx1) = rows[y];
      if rx0 == ROW_EMPTY.0 {
        continue;
      }
      rows[y] = ROW_EMPTY;
      let x0 = (rx0 as usize).min(w - 1);
      let clear_x1 = (rx1 as usize + 2).min(stride);
      if x0 < clear_x1 {
        acc[y.saturating_sub(y_base) * stride + x0..y.saturating_sub(y_base) * stride + clear_x1].fill(0);
      }
    }
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let zero_s16 = vdupq_n_s16(0);
  let zero_u8 = vdupq_n_u8(0);
  let all255_u8 = vdupq_n_u8(255);
  let c255_u16 = vdupq_n_u16(255);
  let solid_u32 = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let solid_vec = vdupq_n_u32(solid_u32);
  let rgba_src16 = vreinterpretq_u8_u32(solid_vec);
  let rgba_src_lo = vget_low_u8(rgba_src16);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let idx_lo_arr: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
  let idx_hi_arr: [u8; 16] = [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7];
  // SAFETY: the source is a live local `[u8; 16]`, exactly the 16 bytes `vld1q_u8` reads (unaligned OK on
  // AArch64); NEON is mandatory on aarch64.
  let idx_lo = unsafe { vld1q_u8(idx_lo_arr.as_ptr()) };
  // SAFETY: the source is a live local `[u8; 16]`, exactly the 16 bytes `vld1q_u8` reads (unaligned OK on
  // AArch64); NEON is mandatory on aarch64.
  let idx_hi = unsafe { vld1q_u8(idx_hi_arr.as_ptr()) };
  let (full_premul, full_inv8, sa8) = if OPAQUE {
    (rgba_src16, vdupq_n_u8(0), vdup_n_u8(255))
  } else {
    let s_r_full = (sr * sa + 127) / 255;
    let s_g_full = (sg * sa + 127) / 255;
    let s_b_full = (sb * sa + 127) / 255;
    (
      vreinterpretq_u8_u32(vdupq_n_u32(crate::pixel::pack_premultiplied_rgba(s_r_full, s_g_full, s_b_full, sa))),
      vdupq_n_u8((256 - sa.max(1)) as u8),
      vdup_n_u8(sa as u8),
    )
  };
  let full_inv8_lo = vget_low_u8(full_inv8);

  /// # Safety
  /// Caller must guarantee 64 writable bytes (16 RGBA pixels) at `dp`. NEON (architecturally mandatory on
  /// aarch64).
  #[inline]
  #[target_feature(enable = "neon")]
  unsafe fn is_zero_u32x4(v: uint32x4_t) -> bool {
    // Single 2-cycle `umaxp v.4s, v.4s, v.4s` + `fmov x, d` (no `ext` instruction).
    vget_lane_u64::<0>(vreinterpret_u64_u32(vget_low_u32(vpmaxq_u32(v, v)))) == 0
  }

  /// # Safety
  /// Caller must guarantee 64 writable bytes (16 RGBA pixels) at `dp`. NEON (architecturally mandatory on
  /// aarch64).
  #[inline]
  #[target_feature(enable = "neon")]
  unsafe fn blend_full_16_neon(dp: *mut u8, full_premul: uint8x16_t, full_inv8_lo: uint8x8_t, full_inv8: uint8x16_t) {
    // SAFETY: Caller guarantees 64 writable bytes (16 RGBA pixels) at `dp`.
    unsafe {
      let d0 = vld1q_u8(dp);
      let d1 = vld1q_u8(dp.add(16));
      let d2 = vld1q_u8(dp.add(32));
      let d3 = vld1q_u8(dp.add(48));
      let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), full_inv8_lo)), vmull_high_u8(d0, full_inv8));
      let a1 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d1), full_inv8_lo)), vmull_high_u8(d1, full_inv8));
      let a2 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d2), full_inv8_lo)), vmull_high_u8(d2, full_inv8));
      let a3 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d3), full_inv8_lo)), vmull_high_u8(d3, full_inv8));
      vst1q_u8(dp, vqaddq_u8(full_premul, a0));
      vst1q_u8(dp.add(16), vqaddq_u8(full_premul, a1));
      vst1q_u8(dp.add(32), vqaddq_u8(full_premul, a2));
      vst1q_u8(dp.add(48), vqaddq_u8(full_premul, a3));
    }
  }

  /// # Safety
  /// caller must guarantee 4 readable+writable `u32` pixels (16 bytes) at `dp` (unaligned AArch64
  /// `vld1q_u8`/`vst1q_u8`); NEON is mandatory on aarch64.
  #[inline]
  #[target_feature(enable = "neon")]
  unsafe fn blend_aa_4(dp: *mut u32, eff16: uint8x16_t, idx: uint8x16_t, rgba_src_lo: uint8x8_t, c255: uint16x8_t) {
    let ca16 = vqtbl1q_u8(eff16, idx);
    let ca_lo = vget_low_u8(ca16);
    let ca_hi = vget_high_u8(ca16);
    let sp_lo_16 = vmull_u8(rgba_src_lo, ca_lo);
    let sp_hi_16 = vmull_u8(rgba_src_lo, ca_hi);
    let s_lo = vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(sp_lo_16, sp_lo_16));
    let s_hi = vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(sp_hi_16, sp_hi_16));
    let src_premul = vcombine_u8(s_lo, s_hi);
    // SAFETY: caller guarantees 4 readable+writable `u32` pixels (16 bytes) at `dp` (unaligned AArch64
    // `vld1q_u8`/`vst1q_u8`); NEON is mandatory on aarch64.
    unsafe {
      let dp8 = dp.cast::<u8>();
      let dv = vld1q_u8(dp8);
      let sub_lo = vaddhn_u16(vmull_u8(vget_low_u8(dv), ca_lo), c255);
      let sub = vaddhn_high_u16(sub_lo, vmull_high_u8(dv, ca16), c255);
      vst1q_u8(dp8, vqaddq_u8(src_premul, vsubq_u8(dv, sub)));
    }
  }

  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let rows_ptr = rows.as_mut_ptr();
  let acc_base_ptr = acc.as_mut_ptr();
  let px_base_ptr = pixels.as_mut_ptr();

  for y in y_start..=y_end {
    // SAFETY: `y_start <= y <= y_end < rows.len()` (header guard), and `rows_ptr` is the only live pointer derived
    // from `rows`.
    let (rx0, rx1) = unsafe { *rows_ptr.add(y) };
    if rx0 == ROW_EMPTY.0 {
      continue;
    }
    // SAFETY: `y <= y_end < rows.len()` (header guard); exclusive access through `rows_ptr`.
    unsafe {
      *rows_ptr.add(y) = ROW_EMPTY;
    }
    let x0 = (rx0 as usize).min(w - 1);
    let x1 = (rx1 as usize + 1).min(w);
    if x1 <= x0 {
      continue;
    }
    let n = x1 - x0;
    let row_base_acc = y.saturating_sub(y_base) * stride;
    let clear_x1 = (rx1 as usize + 2).min(stride);
    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }

    let cov_ptr = if CAPTURE {
      let base = data_out.len();
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` just ran, so `capacity >= len + n` and `as_mut_ptr().add(len)` stays inside the
      // allocation; `cov_ptr` is only written at `[0, n)` before `set_len`, and `data_out` is not touched in between.
      unsafe { data_out.as_mut_ptr().add(base) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: header guard gives `(y_end + 1) * stride <= acc.len()` and `stride == w + 1`; with `y <= y_end` and
    // `x0 < x1 <= w`, the row span `[y*stride + x0, y*stride + x1]` is in bounds.
    let row_ptr = unsafe { acc_base_ptr.add(row_base_acc + x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { px_base_ptr.add(y * w + x0) };
    let mut sum_v = zero_s16;
    let mut cur_cov = 0u8;
    let mut i = 0usize;

    // SAFETY: every access is `row_ptr`/`dst_ptr`/`cov_ptr` at offsets `[i, i + K)` with `i + K <= n` (vector steps)
    // or `i < n` (scalar tail), each pointer valid for `n` elements (see above); LUT indices are clamped to
    // `0..=1023`; NEON is architecturally mandatory on aarch64.
    unsafe {
      while i + 8 <= n {
        let p = row_ptr.add(i);
        let d = vld1q_s16(p);
        if is_zero_u32x4(vreinterpretq_u32_s16(d)) {
          if cur_cov == 255 {
            if OPAQUE {
              let dp = dst_ptr.add(i);
              vst1q_u32(dp, solid_vec);
              vst1q_u32(dp.add(4), solid_vec);
              if CAPTURE {
                cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
              }
              i += 8;
              // 64-pixel (128B delta load -> 256B = 4 cache-line RGBA blast) NEON coalescing.
              while i + 64 <= n {
                let q = row_ptr.add(i).cast::<u32>();
                let z01 = vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4)));
                let z23 = vorrq_u32(vld1q_u32(q.add(8)), vld1q_u32(q.add(12)));
                let z45 = vorrq_u32(vld1q_u32(q.add(16)), vld1q_u32(q.add(20)));
                let z67 = vorrq_u32(vld1q_u32(q.add(24)), vld1q_u32(q.add(28)));
                let z = vorrq_u32(vorrq_u32(z01, z23), vorrq_u32(z45, z67));
                if !is_zero_u32x4(z) {
                  break;
                }
                let dp64 = dst_ptr.add(i);
                vst1q_u32(dp64, solid_vec);
                vst1q_u32(dp64.add(4), solid_vec);
                vst1q_u32(dp64.add(8), solid_vec);
                vst1q_u32(dp64.add(12), solid_vec);
                vst1q_u32(dp64.add(16), solid_vec);
                vst1q_u32(dp64.add(20), solid_vec);
                vst1q_u32(dp64.add(24), solid_vec);
                vst1q_u32(dp64.add(28), solid_vec);
                vst1q_u32(dp64.add(32), solid_vec);
                vst1q_u32(dp64.add(36), solid_vec);
                vst1q_u32(dp64.add(40), solid_vec);
                vst1q_u32(dp64.add(44), solid_vec);
                vst1q_u32(dp64.add(48), solid_vec);
                vst1q_u32(dp64.add(52), solid_vec);
                vst1q_u32(dp64.add(56), solid_vec);
                vst1q_u32(dp64.add(60), solid_vec);
                if CAPTURE {
                  let cp = cov_ptr.add(i);
                  vst1q_u8(cp, all255_u8);
                  vst1q_u8(cp.add(16), all255_u8);
                  vst1q_u8(cp.add(32), all255_u8);
                  vst1q_u8(cp.add(48), all255_u8);
                }
                i += 64;
              }
              // 32-pixel (64B = 1 cache line delta load -> 128B RGBA blast) NEON coalescing.
              let mut broke_nonzero = false;
              while i + 32 <= n {
                let q = row_ptr.add(i).cast::<u32>();
                let z_lo = vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4)));
                let z_hi = vorrq_u32(vld1q_u32(q.add(8)), vld1q_u32(q.add(12)));
                if is_zero_u32x4(vorrq_u32(z_lo, z_hi)) {
                  let dp32 = dst_ptr.add(i);
                  vst1q_u32(dp32, solid_vec);
                  vst1q_u32(dp32.add(4), solid_vec);
                  vst1q_u32(dp32.add(8), solid_vec);
                  vst1q_u32(dp32.add(12), solid_vec);
                  vst1q_u32(dp32.add(16), solid_vec);
                  vst1q_u32(dp32.add(20), solid_vec);
                  vst1q_u32(dp32.add(24), solid_vec);
                  vst1q_u32(dp32.add(28), solid_vec);
                  if CAPTURE {
                    vst1q_u8(cov_ptr.add(i), all255_u8);
                    vst1q_u8(cov_ptr.add(i + 16), all255_u8);
                  }
                  i += 32;
                } else {
                  if is_zero_u32x4(z_lo) {
                    let dp16 = dst_ptr.add(i);
                    vst1q_u32(dp16, solid_vec);
                    vst1q_u32(dp16.add(4), solid_vec);
                    vst1q_u32(dp16.add(8), solid_vec);
                    vst1q_u32(dp16.add(12), solid_vec);
                    if CAPTURE {
                      vst1q_u8(cov_ptr.add(i), all255_u8);
                    }
                    i += 16;
                  }
                  broke_nonzero = true;
                  break;
                }
              }
              if !broke_nonzero && i + 16 <= n {
                let q = row_ptr.add(i).cast::<u32>();
                if is_zero_u32x4(vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4)))) {
                  let dp16 = dst_ptr.add(i);
                  vst1q_u32(dp16, solid_vec);
                  vst1q_u32(dp16.add(4), solid_vec);
                  vst1q_u32(dp16.add(8), solid_vec);
                  vst1q_u32(dp16.add(12), solid_vec);
                  if CAPTURE {
                    vst1q_u8(cov_ptr.add(i), all255_u8);
                  }
                  i += 16;
                }
              }
              continue;
            } else {
              if CAPTURE {
                cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
              }
              let dp8 = dst_ptr.add(i).cast::<u8>();
              let da = vld1q_u8(dp8);
              let db = vld1q_u8(dp8.add(16));
              let aa = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(da), full_inv8_lo)), vmull_high_u8(da, full_inv8));
              let ab = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(db), full_inv8_lo)), vmull_high_u8(db, full_inv8));
              vst1q_u8(dp8, vqaddq_u8(full_premul, aa));
              vst1q_u8(dp8.add(16), vqaddq_u8(full_premul, ab));
              i += 8;
              // 32-pixel (64B = 1 cache line) NEON translucent coalescing.
              let mut broke_nonzero = false;
              while i + 32 <= n {
                let q = row_ptr.add(i).cast::<u32>();
                let z_lo = vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4)));
                let z_hi = vorrq_u32(vld1q_u32(q.add(8)), vld1q_u32(q.add(12)));
                if is_zero_u32x4(vorrq_u32(z_lo, z_hi)) {
                  let dp32 = dst_ptr.add(i).cast::<u8>();
                  blend_full_16_neon(dp32, full_premul, full_inv8_lo, full_inv8);
                  blend_full_16_neon(dp32.add(64), full_premul, full_inv8_lo, full_inv8);
                  if CAPTURE {
                    vst1q_u8(cov_ptr.add(i), all255_u8);
                    vst1q_u8(cov_ptr.add(i + 16), all255_u8);
                  }
                  i += 32;
                } else {
                  if is_zero_u32x4(z_lo) {
                    blend_full_16_neon(dst_ptr.add(i).cast::<u8>(), full_premul, full_inv8_lo, full_inv8);
                    if CAPTURE {
                      vst1q_u8(cov_ptr.add(i), all255_u8);
                    }
                    i += 16;
                  }
                  broke_nonzero = true;
                  break;
                }
              }
              if !broke_nonzero && i + 16 <= n {
                let q = row_ptr.add(i).cast::<u32>();
                if is_zero_u32x4(vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4)))) {
                  blend_full_16_neon(dst_ptr.add(i).cast::<u8>(), full_premul, full_inv8_lo, full_inv8);
                  if CAPTURE {
                    vst1q_u8(cov_ptr.add(i), all255_u8);
                  }
                  i += 16;
                }
              }
              continue;
            }
          } else if cur_cov == 0 {
            if CAPTURE {
              cov_ptr.add(i).cast::<u64>().write_unaligned(0);
            }
            i += 8;
            while i + 64 <= n {
              let q = row_ptr.add(i).cast::<u32>();
              let z01 = vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4)));
              let z23 = vorrq_u32(vld1q_u32(q.add(8)), vld1q_u32(q.add(12)));
              let z45 = vorrq_u32(vld1q_u32(q.add(16)), vld1q_u32(q.add(20)));
              let z67 = vorrq_u32(vld1q_u32(q.add(24)), vld1q_u32(q.add(28)));
              if !is_zero_u32x4(vorrq_u32(vorrq_u32(z01, z23), vorrq_u32(z45, z67))) {
                break;
              }
              if CAPTURE {
                let cp = cov_ptr.add(i);
                vst1q_u8(cp, zero_u8);
                vst1q_u8(cp.add(16), zero_u8);
                vst1q_u8(cp.add(32), zero_u8);
                vst1q_u8(cp.add(48), zero_u8);
              }
              i += 64;
            }
            while i + 32 <= n {
              let q = row_ptr.add(i).cast::<u32>();
              let z_lo = vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4)));
              let z_hi = vorrq_u32(vld1q_u32(q.add(8)), vld1q_u32(q.add(12)));
              if !is_zero_u32x4(vorrq_u32(z_lo, z_hi)) {
                if is_zero_u32x4(z_lo) {
                  if CAPTURE {
                    vst1q_u8(cov_ptr.add(i), zero_u8);
                  }
                  i += 16;
                }
                break;
              }
              if CAPTURE {
                vst1q_u8(cov_ptr.add(i), zero_u8);
                vst1q_u8(cov_ptr.add(i + 16), zero_u8);
              }
              i += 32;
            }
            while i + 16 <= n {
              let q = row_ptr.add(i).cast::<u32>();
              if !is_zero_u32x4(vorrq_u32(vld1q_u32(q), vld1q_u32(q.add(4)))) {
                break;
              }
              if CAPTURE {
                vst1q_u8(cov_ptr.add(i), zero_u8);
              }
              i += 16;
            }
            continue;
          } else {
            if CAPTURE {
              cov_ptr.add(i).cast::<u64>().write_unaligned(u64::from(cur_cov).wrapping_mul(0x0101_0101_0101_0101));
            }
            fill_uniform_partial_8_neon::<OPAQUE>(dst_ptr.add(i), cur_cov, rb_src, ga_src, sa);
            i += 8;
            continue;
          }
        }
        vst1q_s16(p, zero_s16);
        let t1 = vaddq_s16(d, vextq_s16::<7>(zero_s16, d));
        let t2 = vaddq_s16(t1, vextq_s16::<6>(zero_s16, t1));
        let t3 = vaddq_s16(t2, vextq_s16::<4>(zero_s16, t2));
        let sv = vaddq_s16(sum_v, t3);
        sum_v = vdupq_laneq_s16::<7>(sv);
        let q8 = vqmovun_s16(vabsq_s16(sv));
        let packed8 = vget_lane_u64::<0>(vreinterpret_u64_u8(q8));
        if CAPTURE {
          cov_ptr.add(i).cast::<u64>().write_unaligned(packed8);
        }
        cur_cov = (packed8 >> 56) as u8;
        if packed8 != 0 {
          let dp = dst_ptr.add(i);
          if packed8 == u64::MAX {
            if OPAQUE {
              vst1q_u32(dp, solid_vec);
              vst1q_u32(dp.add(4), solid_vec);
            } else {
              let dp8 = dp.cast::<u8>();
              let da = vld1q_u8(dp8);
              let db = vld1q_u8(dp8.add(16));
              let aa = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(da), full_inv8_lo)), vmull_high_u8(da, full_inv8));
              let ab = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(db), full_inv8_lo)), vmull_high_u8(db, full_inv8));
              vst1q_u8(dp8, vqaddq_u8(full_premul, aa));
              vst1q_u8(dp8.add(16), vqaddq_u8(full_premul, ab));
            }
          } else {
            let eff8 = if OPAQUE {
              q8
            } else {
              let p = vmull_u8(q8, sa8);
              vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(p, p))
            };
            let eff16 = vcombine_u8(eff8, eff8);
            let packed_lo = packed8 as u32;
            if packed_lo == u32::MAX {
              if OPAQUE {
                vst1q_u32(dp, solid_vec);
              } else {
                let dp8 = dp.cast::<u8>();
                let dv = vld1q_u8(dp8);
                let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(dv), full_inv8_lo)), vmull_high_u8(dv, full_inv8));
                vst1q_u8(dp8, vqaddq_u8(full_premul, a0));
              }
            } else if packed_lo != 0 {
              blend_aa_4(dp, eff16, idx_lo, rgba_src_lo, c255_u16);
            }
            let packed_hi = (packed8 >> 32) as u32;
            if packed_hi == u32::MAX {
              if OPAQUE {
                vst1q_u32(dp.add(4), solid_vec);
              } else {
                let dp8 = dp.add(4).cast::<u8>();
                let dv = vld1q_u8(dp8);
                let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(dv), full_inv8_lo)), vmull_high_u8(dv, full_inv8));
                vst1q_u8(dp8, vqaddq_u8(full_premul, a0));
              }
            } else if packed_hi != 0 {
              blend_aa_4(dp.add(4), eff16, idx_hi, rgba_src_lo, c255_u16);
            }
          }
        }
        i += 8;
      }
      let mut sum = vgetq_lane_s16::<7>(sum_v) as i32;
      if i + 4 <= n {
        let p = row_ptr.add(i);
        let d4 = vld1_s16(p);
        if vget_lane_u64::<0>(vreinterpret_u64_s16(d4)) == 0 {
          if CAPTURE {
            cov_ptr.add(i).cast::<u32>().write_unaligned(u32::from(cur_cov).wrapping_mul(0x0101_0101));
          }
          if cur_cov == 255 {
            let dp = dst_ptr.add(i);
            if OPAQUE {
              vst1q_u32(dp, solid_vec);
            } else {
              let dp8 = dp.cast::<u8>();
              let dv = vld1q_u8(dp8);
              let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(dv), full_inv8_lo)), vmull_high_u8(dv, full_inv8));
              vst1q_u8(dp8, vqaddq_u8(full_premul, a0));
            }
          } else if cur_cov != 0 {
            fill_uniform_partial_4_neon::<OPAQUE>(dst_ptr.add(i), cur_cov, rb_src, ga_src, sa);
          }
        } else {
          let zero4 = vdup_n_s16(0);
          vst1_s16(p, zero4);
          let t1 = vadd_s16(d4, vext_s16::<3>(zero4, d4));
          let t2 = vadd_s16(t1, vext_s16::<2>(zero4, t1));
          let sv4 = vadd_s16(vget_low_s16(sum_v), t2);
          sum = vget_lane_s16::<3>(sv4) as i32;
          let q8 = vqmovun_s16(vabsq_s16(vcombine_s16(sv4, sv4)));
          let p4 = vget_lane_u32::<0>(vreinterpret_u32_u8(q8));
          if CAPTURE {
            cov_ptr.add(i).cast::<u32>().write_unaligned(p4);
          }
          if p4 != 0 {
            let dp = dst_ptr.add(i);
            if p4 == u32::MAX {
              if OPAQUE {
                vst1q_u32(dp, solid_vec);
              } else {
                let dp8 = dp.cast::<u8>();
                let dv = vld1q_u8(dp8);
                let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(dv), full_inv8_lo)), vmull_high_u8(dv, full_inv8));
                vst1q_u8(dp8, vqaddq_u8(full_premul, a0));
              }
            } else {
              let eff8 = if OPAQUE {
                q8
              } else {
                let pr = vmull_u8(q8, sa8);
                vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(pr, pr))
              };
              blend_aa_4(dp, vcombine_u8(eff8, eff8), idx_lo, rgba_src_lo, c255_u16);
            }
          }
        }
        i += 4;
      }
      while i < n {
        let p = row_ptr.add(i);
        let delta = *p as i32;
        *p = 0;
        sum += delta;
        let cov = sum.abs().min(255) as u32;
        if CAPTURE {
          *cov_ptr.add(i) = cov as u8;
        }
        if cov != 0 {
          let dp = dst_ptr.add(i);
          if OPAQUE {
            if cov == 255 {
              *dp = solid_u32;
            } else {
              let s_rb = crate::simd::div255_round_pair(rb_src, cov);
              let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, cov);
              *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - cov);
            }
          } else {
            let ca = crate::simd::div255_round_u8(cov, sa);
            if ca != 0 {
              let s_rb = crate::simd::div255_round_pair(rb_src, ca);
              let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
              *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - ca);
            }
          }
        }
        i += 1;
      }
    }

    if CAPTURE {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    if x1 < clear_x1 {
      // SAFETY: `x1 < clear_x1 <= stride`, so the spill slots `y*stride + x1` (and `+ 1` only when `< clear_x1`) lie
      // inside row `y` of the guarded accumulator.
      unsafe {
        let sp = acc_base_ptr.add(row_base_acc + x1);
        *sp = 0;
        if x1 + 1 < clear_x1 {
          *sp.add(1) = 0;
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

/// Hoisted per-shape 8-wide NEON `Q7.8` `i16` sweep + radial gradient fill (+
/// optional coverage capture) on ARM64: natively pairs 8-pixel `i16` zero-delta
/// scans with 8-pixel pre-scaled `vsqrtq_f32` + `vcvtnq_u32_f32` + zero-STLF
/// LUT gather/blend.
///
/// # Safety
/// NEON (architecturally mandatory on aarch64). That is the only precondition: every `rows`/`acc`/`pixels`
/// bound (incl. `stride == w + 1`) is validated by the hoisted header guard, which returns early otherwise.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn sweep_and_fill_radial_rows_i16_neon(
  acc: &mut [i16],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  lut: &[u32; 1024],
  opaque_lut: bool,
  inv_a: f32,
  inv_b: f32,
  inv_c: f32,
  inv_d: f32,
  inv_tx: f32,
  inv_ty: f32,
  sx: f32,
  sy: f32,
  inv_r: f32,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
  y_base: usize,
) -> (usize, usize, usize, usize) {
  use core::arch::aarch64::{
    uint32x4_t, uint8x16_t, vabsq_s16, vadd_s16, vaddq_f32, vaddq_s16, vcombine_s16, vcombine_u64, vcreate_u64, vcvtnq_u32_f32, vdup_n_s16, vdupq_laneq_s16, vdupq_n_f32, vdupq_n_s16, vdupq_n_u16,
    vdupq_n_u32, vdupq_n_u8, vext_s16, vextq_s16, vfmaq_f32, vget_lane_s16, vget_lane_u32, vget_lane_u64, vget_low_s16, vget_low_u8, vgetq_lane_s16, vld1_s16, vld1q_f32, vld1q_s16,
    vld1q_u8, vminq_f32, vmulq_f32, vmull_high_u8, vmull_u8, vqaddq_u8, vqmovun_s16, vqtbl1q_u8, vreinterpret_u32_u8, vreinterpret_u64_s16,
    vreinterpret_u64_u8, vreinterpretq_u8_u32, vreinterpretq_u8_u64, vrshrn_high_n_u16, vrshrn_n_u16, vrsraq_n_u16, vshrn_high_n_u16, vshrn_n_u16, vsqrtq_f32, vst1_s16, vst1q_s16, vst1q_u32,
    vst1q_u8,
  };
  let rows_len = rows.len();
  let acc_len = acc.len();
  let px_len = pixels.len();
  if y_end >= rows_len || stride != w + 1 || (y_end + 1).saturating_mul(w) > px_len || (y_end + 1).saturating_mul(stride) > acc_len {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let k_scale = inv_r * 1023.0;
  let sda = inv_a * k_scale;
  let sdb = inv_b * k_scale;
  let sdc = inv_c * k_scale;
  let sdd = inv_d * k_scale;
  let base_sx0 = (inv_a * 0.5 + inv_tx - sx) * k_scale;
  let base_sy0 = (inv_b * 0.5 + inv_ty - sy) * k_scale;
  let db_zero = inv_b == 0.0;
  let outer_zero = lut[1023] == 0;
  let (_first_vary, last_vary) = crate::simd::radial_lut_flat_bounds(lut);
  let a_sq = sda * sda + sdb * sdb;
  let inv_a_sq = if a_sq > 1e-12 { 1.0 / a_sq } else { 0.0 };
  let r_safe = (last_vary as f32) + 1.5;
  let r_safe_sq = r_safe * r_safe;
  let smooth_step = if w < 128 || y_end.saturating_sub(y_start) < 16 {
    1
  } else {
    crate::simd::radial_lut_smooth_step(lut, a_sq.sqrt())
  };

  let zero_s16 = vdupq_n_s16(0);
  let zero_u8 = vdupq_n_u8(0);
  // Opaque zero vector prevents LLVM LoopIdiomRecognize from turning the cold
  // transparent-row clear loop into `bl memset@plt` (which would spill all 128-bit
  // hoisted NEON constants across every scanline!).
  let clear_zero_s16 = core::hint::black_box(zero_s16);
  let max_sv = vdupq_n_f32(1023.0);
  let sdav = vdupq_n_f32(sda);
  let sdbv = vdupq_n_f32(sdb);
  let step4_x = vdupq_n_f32(4.0 * sda);
  let step4_y = vdupq_n_f32(4.0 * sdb);
  let step8_x = vdupq_n_f32(8.0 * sda);
  let step8_y = vdupq_n_f32(8.0 * sdb);
  let lanes_arr = [0.0f32, 1.0, 2.0, 3.0];
  let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  let cov_idx: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
  // SAFETY: `lanes_arr: [f32; 4]` and `alpha_idx`/`cov_idx: [u8; 16]` are live locals, exactly the 16 bytes each
  // `vld1q_*` reads (AArch64 `vld1q` is an unaligned read); NEON is mandatory on aarch64.
  let (lanes, aidx, idx_tbl) = unsafe { (vld1q_f32(lanes_arr.as_ptr()), vld1q_u8(alpha_idx.as_ptr()), vld1q_u8(cov_idx.as_ptr())) };

  /// # Safety
  /// caller must guarantee `dp` addresses the required writable pixels of the current row span and every
  /// `idx` lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each
  /// `lut_ptr.add(lane)` reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
  #[inline]
  #[target_feature(enable = "neon")]
  unsafe fn over_4(d: uint8x16_t, s: uint8x16_t, aidx: uint8x16_t) -> uint8x16_t {
    let sa = vqtbl1q_u8(s, aidx);
    let c255 = vdupq_n_u16(255);
    let p_lo = vmull_u8(vget_low_u8(d), vget_low_u8(sa));
    let p_hi = vmull_high_u8(d, sa);
    let sub = core::arch::aarch64::vaddhn_high_u16(core::arch::aarch64::vaddhn_u16(p_lo, c255), p_hi, c255);
    vqaddq_u8(s, core::arch::aarch64::vsubq_u8(d, sub))
  }

  /// # Safety
  /// caller must guarantee `dp` addresses the required writable pixels of the current row span and every
  /// `idx` lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each
  /// `lut_ptr.add(lane)` reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
  #[inline]
  #[target_feature(enable = "neon")]
  unsafe fn blend_full_4(opaque: bool, lut_ptr: *const u32, idx: uint32x4_t, dp: *mut u8, aidx: uint8x16_t) {
    let k = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx)));
    // SAFETY: caller guarantees `dp` addresses the required writable pixels of the current row span and every `idx`
    // lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each `lut_ptr.add(lane)`
    // reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
    unsafe {
      let p0 = *lut_ptr.add((k & 0xffff) as usize);
      let p1 = *lut_ptr.add(((k >> 16) & 0xffff) as usize);
      let p2 = *lut_ptr.add(((k >> 32) & 0xffff) as usize);
      let p3 = *lut_ptr.add((k >> 48) as usize);
      if !opaque && (p0 | p1 | p2 | p3) == 0 {
        return;
      }
      let lo = u64::from(p0) | (u64::from(p1) << 32);
      let hi = u64::from(p2) | (u64::from(p3) << 32);
      if opaque || (p0 & p1 & p2 & p3) >= 0xff00_0000 {
        let wp = dp.cast::<u64>();
        wp.write_unaligned(lo);
        wp.add(1).write_unaligned(hi);
        return;
      }
      let sv = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
      let dv = vld1q_u8(dp);
      vst1q_u8(dp, over_4(dv, sv, aidx));
    }
  }

  /// # Safety
  /// caller must guarantee `dp` addresses the required writable pixels of the current row span and every
  /// `idx` lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each
  /// `lut_ptr.add(lane)` reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
  #[inline]
  #[target_feature(enable = "neon")]
  unsafe fn blend_full_8(opaque: bool, lut_ptr: *const u32, idx0: uint32x4_t, idx1: uint32x4_t, dp: *mut u8, aidx: uint8x16_t) {
    let k0 = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx0)));
    let k1 = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx1)));
    // SAFETY: caller guarantees `dp` addresses the required writable pixels of the current row span and every `idx`
    // lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each `lut_ptr.add(lane)`
    // reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
    unsafe {
      let p0 = *lut_ptr.add((k0 & 0xffff) as usize);
      let p1 = *lut_ptr.add(((k0 >> 16) & 0xffff) as usize);
      let p2 = *lut_ptr.add(((k0 >> 32) & 0xffff) as usize);
      let p3 = *lut_ptr.add((k0 >> 48) as usize);
      let p4 = *lut_ptr.add((k1 & 0xffff) as usize);
      let p5 = *lut_ptr.add(((k1 >> 16) & 0xffff) as usize);
      let p6 = *lut_ptr.add(((k1 >> 32) & 0xffff) as usize);
      let p7 = *lut_ptr.add((k1 >> 48) as usize);
      let lo0 = u64::from(p0) | (u64::from(p1) << 32);
      let hi0 = u64::from(p2) | (u64::from(p3) << 32);
      let lo1 = u64::from(p4) | (u64::from(p5) << 32);
      let hi1 = u64::from(p6) | (u64::from(p7) << 32);
      if !opaque && (lo0 | hi0 | lo1 | hi1) == 0 {
        return;
      }
      if opaque || ((lo0 & hi0 & lo1 & hi1) & 0xff00_0000_ff00_0000) == 0xff00_0000_ff00_0000 {
        let wp = dp.cast::<u64>();
        wp.write_unaligned(lo0);
        wp.add(1).write_unaligned(hi0);
        wp.add(2).write_unaligned(lo1);
        wp.add(3).write_unaligned(hi1);
        return;
      }
      let sv0 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo0), vcreate_u64(hi0)));
      let sv1 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo1), vcreate_u64(hi1)));
      let dv0 = vld1q_u8(dp);
      let dv1 = vld1q_u8(dp.add(16));
      vst1q_u8(dp, over_4(dv0, sv0, aidx));
      vst1q_u8(dp.add(16), over_4(dv1, sv1, aidx));
    }
  }

  /// # Safety
  /// caller must guarantee `dp` addresses the required writable pixels of the current row span and every
  /// `idx` lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each
  /// `lut_ptr.add(lane)` reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
  #[inline]
  #[target_feature(enable = "neon")]
  unsafe fn blend_cov_4(lut_ptr: *const u32, idx: uint32x4_t, cov4: u32, dp: *mut u8, aidx: uint8x16_t, idx_tbl: uint8x16_t) {
    let k = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx)));
    // SAFETY: caller guarantees `dp` addresses the required writable pixels of the current row span and every `idx`
    // lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each `lut_ptr.add(lane)`
    // reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
    unsafe {
      let p0 = *lut_ptr.add((k & 0xffff) as usize);
      let p1 = *lut_ptr.add(((k >> 16) & 0xffff) as usize);
      let p2 = *lut_ptr.add(((k >> 32) & 0xffff) as usize);
      let p3 = *lut_ptr.add((k >> 48) as usize);
      if (p0 | p1 | p2 | p3) == 0 {
        return;
      }
      let lo = u64::from(p0) | (u64::from(p1) << 32);
      let hi = u64::from(p2) | (u64::from(p3) << 32);
      let sv_raw = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
      let cov16 = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(cov4)), idx_tbl);
      let pl = vmull_u8(vget_low_u8(sv_raw), vget_low_u8(cov16));
      let ph = vmull_high_u8(sv_raw, cov16);
      let s_lo = vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(pl, pl));
      let sv = vrshrn_high_n_u16::<8>(s_lo, vrsraq_n_u16::<8>(ph, ph));
      let dv = vld1q_u8(dp);
      vst1q_u8(dp, over_4(dv, sv, aidx));
    }
  }

  let lut_ptr = lut.as_ptr();
  let rows_ptr = rows.as_mut_ptr();
  let acc_base_ptr = acc.as_mut_ptr();
  let px_base_ptr = pixels.as_mut_ptr();
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;

  for y in y_start..=y_end {
    // SAFETY: `y_start <= y <= y_end < rows.len()` (header guard), and `rows_ptr` is the only live pointer derived
    // from `rows`.
    let (rx0, rx1) = unsafe { *rows_ptr.add(y) };
    if rx0 == ROW_EMPTY.0 {
      continue;
    }
    // SAFETY: `y <= y_end < rows.len()` (header guard); exclusive access through `rows_ptr`.
    unsafe {
      *rows_ptr.add(y) = ROW_EMPTY;
    }
    let x0 = (rx0 as usize).min(w - 1);
    let x1 = (rx1 as usize + 1).min(w);
    if x1 <= x0 {
      continue;
    }
    let n = x1 - x0;
    let row_base_acc = y.saturating_sub(y_base) * stride;
    let clear_x1 = (rx1 as usize + 2).min(stride);
    let yf = (y as i32) as f32 + 0.5;
    let row_sx0 = base_sx0 + sdc * yf;
    let row_sy0 = base_sy0 + sdd * yf;

    let (clip_lo, clip_hi) = if outer_zero && inv_a_sq > 0.0 {
      let cross = row_sx0 * sdb - row_sy0 * sda;
      let g_min = (cross * cross) * inv_a_sq;
      if g_min >= r_safe_sq {
        if !capture {
          // SAFETY: `x0 < clear_x1 <= stride` and `y <= y_end` with `(y_end + 1) * stride <= acc.len()`; the zeroing loop
          // writes exactly `clear_x1 - x0` slots from `acc_base_ptr + y*stride + x0` (unaligned AArch64 stores).
          unsafe {
            let mut p = acc_base_ptr.add(row_base_acc + x0);
            let mut rem = clear_x1 - x0;
            while rem >= 8 {
              vst1q_s16(p, clear_zero_s16);
              p = p.add(8);
              rem -= 8;
            }
            if rem >= 4 {
              p.cast::<u64>().write_unaligned(0);
              p = p.add(4);
              rem -= 4;
            }
            if rem >= 2 {
              p.cast::<u32>().write_unaligned(0);
              p = p.add(2);
              rem -= 2;
            }
            if rem != 0 {
              *p = 0;
            }
          }
          continue;
        }
        (n, n)
      } else {
        let b_lin = row_sx0 * sda + row_sy0 * sdb;
        let x_star = -b_lin * inv_a_sq;
        let half_w = ((r_safe_sq - g_min) * inv_a_sq).sqrt();
        let x0_f = (x0 as i32) as f32;
        let n_f = (n as i32) as f32;
        let rel_lo = (x_star - half_w) - x0_f;
        let rel_hi = (x_star + half_w) - x0_f;
        if rel_hi < -1.0 || rel_lo > n_f {
          if !capture {
            // SAFETY: `x0 < clear_x1 <= stride` and `y <= y_end` with `(y_end + 1) * stride <= acc.len()`; the zeroing loop
            // writes exactly `clear_x1 - x0` slots from `acc_base_ptr + y*stride + x0` (unaligned AArch64 stores).
            unsafe {
              let mut p = acc_base_ptr.add(row_base_acc + x0);
              let mut rem = clear_x1 - x0;
              while rem >= 8 {
                vst1q_s16(p, clear_zero_s16);
                p = p.add(8);
                rem -= 8;
              }
              if rem >= 4 {
                p.cast::<u64>().write_unaligned(0);
                p = p.add(4);
                rem -= 4;
              }
              if rem >= 2 {
                p.cast::<u32>().write_unaligned(0);
                p = p.add(2);
                rem -= 2;
              }
              if rem != 0 {
                *p = 0;
              }
            }
            continue;
          }
          (n, n)
        } else {
          let ilo = if rel_lo > 1.0 { (rel_lo.floor() - 1.0).min(n_f) as usize } else { 0 };
          let ihi = if rel_hi < n_f - 1.0 { (rel_hi.ceil() + 1.0).max(0.0).min(n_f) as usize } else { n };
          (ilo, ihi)
        }
      }
    } else {
      (0, n)
    };

    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }

    let cov_ptr = if capture {
      let base = data_out.len();
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` just ran, so `capacity >= len + n` and `as_mut_ptr().add(len)` stays inside the
      // allocation; `cov_ptr` is only written at `[0, n)` before `set_len`, and `data_out` is not touched in between.
      unsafe { data_out.as_mut_ptr().add(base) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: header guard gives `(y_end + 1) * stride <= acc.len()` and `stride == w + 1`; with `y <= y_end` and
    // `x0 < x1 <= w`, the row span `[y*stride + x0, y*stride + x1]` is in bounds.
    let row_ptr = unsafe { acc_base_ptr.add(row_base_acc + x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { px_base_ptr.add(y * w + x0) };
    let sy_sq = vdupq_n_f32(row_sy0 * row_sy0);
    let mut sum_v = zero_s16;
    let mut cur_cov = 0u8;
    let mut i = 0usize;

    // SAFETY: every access is `row_ptr`/`dst_ptr`/`cov_ptr` at offsets `[i, i + K)` with `i + K <= n` (vector steps)
    // or `i < n` (scalar tail), each pointer valid for `n` elements (see above); LUT indices are clamped to
    // `0..=1023`; NEON is architecturally mandatory on aarch64.
    unsafe {
      while i + 8 <= n {
        let p = row_ptr.add(i);
        let p64 = p.cast::<u64>();
        if (p64.read_unaligned() | p64.add(1).read_unaligned()) == 0 {
          if cur_cov == 255 {
            if i + 8 <= clip_lo || i >= clip_hi {
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
              }
              i += 8;
              continue;
            }
            if smooth_step == 16 && i + 64 <= n {
              let q0 = row_ptr.add(i).cast::<u64>();
              let rest56 = (q0.add(2).read_unaligned() | q0.add(3).read_unaligned())
                | (q0.add(4).read_unaligned() | q0.add(5).read_unaligned())
                | (q0.add(6).read_unaligned() | q0.add(7).read_unaligned())
                | (q0.add(8).read_unaligned() | q0.add(9).read_unaligned())
                | (q0.add(10).read_unaligned() | q0.add(11).read_unaligned())
                | (q0.add(12).read_unaligned() | q0.add(13).read_unaligned())
                | (q0.add(14).read_unaligned() | q0.add(15).read_unaligned());
              if rest56 == 0 {
                let col_f = ((x0 + i) as i32) as f32;
                let mid16_arr = [7.5f32, 23.5, 39.5, 55.5];
                let mid16 = vld1q_f32(mid16_arr.as_ptr());
                let mut sx_k = vfmaq_f32(vdupq_n_f32(row_sx0 + col_f * sda), mid16, sdav);
                let step64_x = vdupq_n_f32(64.0 * sda);
                let mut sy_k = vfmaq_f32(vdupq_n_f32(row_sy0 + col_f * sdb), mid16, sdbv);
                let step64_y = vdupq_n_f32(64.0 * sdb);
                loop {
                  let sq = if db_zero {
                    vsqrtq_f32(vfmaq_f32(sy_sq, sx_k, sx_k))
                  } else {
                    vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_k, sy_k), sx_k, sx_k))
                  };
                  let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
                  let k = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx)));
                  let ps = [
                    *lut_ptr.add((k & 0xffff) as usize),
                    *lut_ptr.add(((k >> 16) & 0xffff) as usize),
                    *lut_ptr.add(((k >> 32) & 0xffff) as usize),
                    *lut_ptr.add((k >> 48) as usize),
                  ];
                  let dp = dst_ptr.add(i);
                  if opaque_lut {
                    for (bi, &px) in ps.iter().enumerate() {
                      let v = vdupq_n_u32(px);
                      let dst16 = dp.add(bi * 16);
                      vst1q_u32(dst16, v);
                      vst1q_u32(dst16.add(4), v);
                      vst1q_u32(dst16.add(8), v);
                      vst1q_u32(dst16.add(12), v);
                    }
                  } else if (ps[0] | ps[1] | ps[2] | ps[3]) != 0 {
                    if (ps[0] & ps[1] & ps[2] & ps[3]) >= 0xff00_0000 {
                      for (bi, &px) in ps.iter().enumerate() {
                        let v = vdupq_n_u32(px);
                        let dst16 = dp.add(bi * 16);
                        vst1q_u32(dst16, v);
                        vst1q_u32(dst16.add(4), v);
                        vst1q_u32(dst16.add(8), v);
                        vst1q_u32(dst16.add(12), v);
                      }
                    } else {
                      for (bi, &px) in ps.iter().enumerate() {
                        let sa = px >> 24;
                        if sa == 0 {
                          continue;
                        }
                        let dst16 = dp.add(bi * 16);
                        let sv = vdupq_n_u32(px);
                        if sa == 255 {
                          vst1q_u32(dst16, sv);
                          vst1q_u32(dst16.add(4), sv);
                          vst1q_u32(dst16.add(8), sv);
                          vst1q_u32(dst16.add(12), sv);
                        } else {
                          let src16 = vreinterpretq_u8_u32(sv);
                          let inv8 = vdupq_n_u8((256 - sa) as u8);
                          let inv8_lo = vget_low_u8(inv8);
                          let dp8 = dst16.cast::<u8>();
                          let d0 = vld1q_u8(dp8);
                          let d1 = vld1q_u8(dp8.add(16));
                          let d2 = vld1q_u8(dp8.add(32));
                          let d3 = vld1q_u8(dp8.add(48));
                          let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), inv8_lo)), vmull_high_u8(d0, inv8));
                          let a1 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d1), inv8_lo)), vmull_high_u8(d1, inv8));
                          let a2 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d2), inv8_lo)), vmull_high_u8(d2, inv8));
                          let a3 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d3), inv8_lo)), vmull_high_u8(d3, inv8));
                          vst1q_u8(dp8, vqaddq_u8(src16, a0));
                          vst1q_u8(dp8.add(16), vqaddq_u8(src16, a1));
                          vst1q_u8(dp8.add(32), vqaddq_u8(src16, a2));
                          vst1q_u8(dp8.add(48), vqaddq_u8(src16, a3));
                        }
                      }
                    }
                  }
                  if capture {
                    let all255 = vdupq_n_u8(255);
                    vst1q_u8(cov_ptr.add(i), all255);
                    vst1q_u8(cov_ptr.add(i + 16), all255);
                    vst1q_u8(cov_ptr.add(i + 32), all255);
                    vst1q_u8(cov_ptr.add(i + 48), all255);
                  }
                  i += 64;
                  if i + 64 > n || i >= clip_hi {
                    break;
                  }
                  let q = row_ptr.add(i).cast::<u64>();
                  let z = (q.read_unaligned() | q.add(1).read_unaligned())
                    | (q.add(2).read_unaligned() | q.add(3).read_unaligned())
                    | (q.add(4).read_unaligned() | q.add(5).read_unaligned())
                    | (q.add(6).read_unaligned() | q.add(7).read_unaligned())
                    | (q.add(8).read_unaligned() | q.add(9).read_unaligned())
                    | (q.add(10).read_unaligned() | q.add(11).read_unaligned())
                    | (q.add(12).read_unaligned() | q.add(13).read_unaligned())
                    | (q.add(14).read_unaligned() | q.add(15).read_unaligned());
                  if z != 0 {
                    break;
                  }
                  sx_k = vaddq_f32(sx_k, step64_x);
                  if !db_zero {
                    sy_k = vaddq_f32(sy_k, step64_y);
                  }
                }
                continue;
              }
            }
            if smooth_step >= 8 && i + 32 <= n {
              let q0 = row_ptr.add(i).cast::<u64>();
              let rest24 = (q0.add(2).read_unaligned() | q0.add(3).read_unaligned())
                | (q0.add(4).read_unaligned() | q0.add(5).read_unaligned())
                | (q0.add(6).read_unaligned() | q0.add(7).read_unaligned());
              if rest24 == 0 {
                let col_f = ((x0 + i) as i32) as f32;
                let mid8_arr = [3.5f32, 11.5, 19.5, 27.5];
                let mid8 = vld1q_f32(mid8_arr.as_ptr());
                let mut sx_k = vfmaq_f32(vdupq_n_f32(row_sx0 + col_f * sda), mid8, sdav);
                let step32_x = vdupq_n_f32(32.0 * sda);
                let mut sy_k = vfmaq_f32(vdupq_n_f32(row_sy0 + col_f * sdb), mid8, sdbv);
                let step32_y = vdupq_n_f32(32.0 * sdb);
                loop {
                  let sq = if db_zero {
                    vsqrtq_f32(vfmaq_f32(sy_sq, sx_k, sx_k))
                  } else {
                    vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_k, sy_k), sx_k, sx_k))
                  };
                  let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
                  let k = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx)));
                  let ps = [
                    *lut_ptr.add((k & 0xffff) as usize),
                    *lut_ptr.add(((k >> 16) & 0xffff) as usize),
                    *lut_ptr.add(((k >> 32) & 0xffff) as usize),
                    *lut_ptr.add((k >> 48) as usize),
                  ];
                  let dp = dst_ptr.add(i);
                  if opaque_lut {
                    for (bi, &px) in ps.iter().enumerate() {
                      let v = vdupq_n_u32(px);
                      vst1q_u32(dp.add(bi * 8), v);
                      vst1q_u32(dp.add(bi * 8 + 4), v);
                    }
                  } else if (ps[0] | ps[1] | ps[2] | ps[3]) != 0 {
                    if (ps[0] & ps[1] & ps[2] & ps[3]) >= 0xff00_0000 {
                      for (bi, &px) in ps.iter().enumerate() {
                        let v = vdupq_n_u32(px);
                        vst1q_u32(dp.add(bi * 8), v);
                        vst1q_u32(dp.add(bi * 8 + 4), v);
                      }
                    } else {
                      for (bi, &px) in ps.iter().enumerate() {
                        let sa = px >> 24;
                        if sa == 0 {
                          continue;
                        }
                        let dst8 = dp.add(bi * 8);
                        let sv = vdupq_n_u32(px);
                        if sa == 255 {
                          vst1q_u32(dst8, sv);
                          vst1q_u32(dst8.add(4), sv);
                        } else {
                          let src16 = vreinterpretq_u8_u32(sv);
                          let inv8 = vdupq_n_u8((256 - sa) as u8);
                          let inv8_lo = vget_low_u8(inv8);
                          let dp8 = dst8.cast::<u8>();
                          let d0 = vld1q_u8(dp8);
                          let d1 = vld1q_u8(dp8.add(16));
                          let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), inv8_lo)), vmull_high_u8(d0, inv8));
                          let a1 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d1), inv8_lo)), vmull_high_u8(d1, inv8));
                          vst1q_u8(dp8, vqaddq_u8(src16, a0));
                          vst1q_u8(dp8.add(16), vqaddq_u8(src16, a1));
                        }
                      }
                    }
                  }
                  if capture {
                    let all255 = vdupq_n_u8(255);
                    vst1q_u8(cov_ptr.add(i), all255);
                    vst1q_u8(cov_ptr.add(i + 16), all255);
                  }
                  i += 32;
                  if i + 32 > n || i >= clip_hi {
                    break;
                  }
                  let q = row_ptr.add(i).cast::<u64>();
                  let z = (q.read_unaligned() | q.add(1).read_unaligned())
                    | (q.add(2).read_unaligned() | q.add(3).read_unaligned())
                    | (q.add(4).read_unaligned() | q.add(5).read_unaligned())
                    | (q.add(6).read_unaligned() | q.add(7).read_unaligned());
                  if z != 0 {
                    break;
                  }
                  sx_k = vaddq_f32(sx_k, step32_x);
                  if !db_zero {
                    sy_k = vaddq_f32(sy_k, step32_y);
                  }
                }
                continue;
              }
            }
            if smooth_step >= 4 && i + 16 <= n {
              let q0 = row_ptr.add(i).cast::<u64>();
              if (q0.add(2).read_unaligned() | q0.add(3).read_unaligned()) == 0 {
                let col_f = ((x0 + i) as i32) as f32;
                let mid4_arr = [1.5f32, 5.5, 9.5, 13.5];
                let mid4 = vld1q_f32(mid4_arr.as_ptr());
                let mut sx_k = vfmaq_f32(vdupq_n_f32(row_sx0 + col_f * sda), mid4, sdav);
                let step16_x = vdupq_n_f32(16.0 * sda);
                let mut sy_k = vfmaq_f32(vdupq_n_f32(row_sy0 + col_f * sdb), mid4, sdbv);
                let step16_y = vdupq_n_f32(16.0 * sdb);
                loop {
                  let sq = if db_zero {
                    vsqrtq_f32(vfmaq_f32(sy_sq, sx_k, sx_k))
                  } else {
                    vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_k, sy_k), sx_k, sx_k))
                  };
                  let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
                  let k = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx)));
                  let ps = [
                    *lut_ptr.add((k & 0xffff) as usize),
                    *lut_ptr.add(((k >> 16) & 0xffff) as usize),
                    *lut_ptr.add(((k >> 32) & 0xffff) as usize),
                    *lut_ptr.add((k >> 48) as usize),
                  ];
                  let dp = dst_ptr.add(i);
                  if opaque_lut {
                    for (bi, &px) in ps.iter().enumerate() {
                      vst1q_u32(dp.add(bi * 4), vdupq_n_u32(px));
                    }
                  } else if (ps[0] | ps[1] | ps[2] | ps[3]) != 0 {
                    if (ps[0] & ps[1] & ps[2] & ps[3]) >= 0xff00_0000 {
                      for (bi, &px) in ps.iter().enumerate() {
                        vst1q_u32(dp.add(bi * 4), vdupq_n_u32(px));
                      }
                    } else {
                      for (bi, &px) in ps.iter().enumerate() {
                        let sa = px >> 24;
                        if sa == 0 {
                          continue;
                        }
                        let dst4 = dp.add(bi * 4);
                        let sv = vdupq_n_u32(px);
                        if sa == 255 {
                          vst1q_u32(dst4, sv);
                        } else {
                          let src16 = vreinterpretq_u8_u32(sv);
                          let inv8 = vdupq_n_u8((256 - sa) as u8);
                          let dp8 = dst4.cast::<u8>();
                          let d0 = vld1q_u8(dp8);
                          let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), vget_low_u8(inv8))), vmull_high_u8(d0, inv8));
                          vst1q_u8(dp8, vqaddq_u8(src16, a0));
                        }
                      }
                    }
                  }
                  if capture {
                    vst1q_u8(cov_ptr.add(i), vdupq_n_u8(255));
                  }
                  i += 16;
                  if i + 16 > n || i >= clip_hi {
                    break;
                  }
                  let q = row_ptr.add(i).cast::<u64>();
                  if ((q.read_unaligned() | q.add(1).read_unaligned()) | (q.add(2).read_unaligned() | q.add(3).read_unaligned())) != 0 {
                    break;
                  }
                  sx_k = vaddq_f32(sx_k, step16_x);
                  if !db_zero {
                    sy_k = vaddq_f32(sy_k, step16_y);
                  }
                }
                continue;
              }
            }
            let col_f = ((x0 + i) as i32) as f32;
            if smooth_step >= 2 {
              let mid2_arr = [0.5f32, 2.5, 4.5, 6.5];
              let mid2 = vld1q_f32(mid2_arr.as_ptr());
              let mut sx_k = vfmaq_f32(vdupq_n_f32(row_sx0 + col_f * sda), mid2, sdav);
              let mut sy_k = vfmaq_f32(vdupq_n_f32(row_sy0 + col_f * sdb), mid2, sdbv);
              loop {
                let sq = if db_zero {
                  vsqrtq_f32(vfmaq_f32(sy_sq, sx_k, sx_k))
                } else {
                  vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_k, sy_k), sx_k, sx_k))
                };
                let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
                let k = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx)));
                let p0 = *lut_ptr.add((k & 0xffff) as usize);
                let p1 = *lut_ptr.add(((k >> 16) & 0xffff) as usize);
                let p2 = *lut_ptr.add(((k >> 32) & 0xffff) as usize);
                let p3 = *lut_ptr.add((k >> 48) as usize);
                let dp = dst_ptr.add(i);
                if opaque_lut {
                  let wp = dp.cast::<u64>();
                  wp.write_unaligned(u64::from(p0) | (u64::from(p0) << 32));
                  wp.add(1).write_unaligned(u64::from(p1) | (u64::from(p1) << 32));
                  wp.add(2).write_unaligned(u64::from(p2) | (u64::from(p2) << 32));
                  wp.add(3).write_unaligned(u64::from(p3) | (u64::from(p3) << 32));
                } else if (p0 | p1 | p2 | p3) != 0 {
                  let lo0 = u64::from(p0) | (u64::from(p0) << 32);
                  let hi0 = u64::from(p1) | (u64::from(p1) << 32);
                  let lo1 = u64::from(p2) | (u64::from(p2) << 32);
                  let hi1 = u64::from(p3) | (u64::from(p3) << 32);
                  if (p0 & p1 & p2 & p3) >= 0xff00_0000 {
                    let wp = dp.cast::<u64>();
                    wp.write_unaligned(lo0);
                    wp.add(1).write_unaligned(hi0);
                    wp.add(2).write_unaligned(lo1);
                    wp.add(3).write_unaligned(hi1);
                  } else {
                    let sv0 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo0), vcreate_u64(hi0)));
                    let sv1 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo1), vcreate_u64(hi1)));
                    let dp8 = dp.cast::<u8>();
                    let dv0 = vld1q_u8(dp8);
                    let dv1 = vld1q_u8(dp8.add(16));
                    vst1q_u8(dp8, over_4(dv0, sv0, aidx));
                    vst1q_u8(dp8.add(16), over_4(dv1, sv1, aidx));
                  }
                }
                if capture {
                  cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
                }
                i += 8;
                if i + 8 > n || i >= clip_hi {
                  break;
                }
                let q = row_ptr.add(i).cast::<u64>();
                if (q.read_unaligned() | q.add(1).read_unaligned()) != 0 {
                  break;
                }
                sx_k = vaddq_f32(sx_k, step8_x);
                if !db_zero {
                  sy_k = vaddq_f32(sy_k, step8_y);
                }
              }
              continue;
            }
            let mut sx0 = vfmaq_f32(vdupq_n_f32(row_sx0 + col_f * sda), lanes, sdav);
            let mut sx1 = vaddq_f32(sx0, step4_x);
            let mut sy0 = vfmaq_f32(vdupq_n_f32(row_sy0 + col_f * sdb), lanes, sdbv);
            let mut sy1 = vaddq_f32(sy0, step4_y);
            loop {
              let (sq0, sq1) = if db_zero {
                (vsqrtq_f32(vfmaq_f32(sy_sq, sx0, sx0)), vsqrtq_f32(vfmaq_f32(sy_sq, sx1, sx1)))
              } else {
                (vsqrtq_f32(vfmaq_f32(vmulq_f32(sy0, sy0), sx0, sx0)), vsqrtq_f32(vfmaq_f32(vmulq_f32(sy1, sy1), sx1, sx1)))
              };
              let idx0 = vcvtnq_u32_f32(vminq_f32(sq0, max_sv));
              let idx1 = vcvtnq_u32_f32(vminq_f32(sq1, max_sv));
              blend_full_8(opaque_lut, lut_ptr, idx0, idx1, dst_ptr.add(i).cast::<u8>(), aidx);
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
              }
              i += 8;
              if i + 8 > n || i >= clip_hi {
                break;
              }
              let q = row_ptr.add(i).cast::<u64>();
              if (q.read_unaligned() | q.add(1).read_unaligned()) != 0 {
                break;
              }
              sx0 = vaddq_f32(sx0, step8_x);
              sx1 = vaddq_f32(sx1, step8_x);
              if !db_zero {
                sy0 = vaddq_f32(sy0, step8_y);
                sy1 = vaddq_f32(sy1, step8_y);
              }
            }
            continue;
          } else if cur_cov == 0 {
            if capture {
              cov_ptr.add(i).cast::<u64>().write_unaligned(0);
            }
            i += 8;
            while i + 32 <= n {
              let q = row_ptr.add(i).cast::<u64>();
              let z = (q.read_unaligned() | q.add(1).read_unaligned())
                | (q.add(2).read_unaligned() | q.add(3).read_unaligned())
                | (q.add(4).read_unaligned() | q.add(5).read_unaligned())
                | (q.add(6).read_unaligned() | q.add(7).read_unaligned());
              if z != 0 {
                break;
              }
              if capture {
                vst1q_u8(cov_ptr.add(i), zero_u8);
                vst1q_u8(cov_ptr.add(i + 16), zero_u8);
              }
              i += 32;
            }
            continue;
          } else {
            let cov4 = u32::from(cur_cov).wrapping_mul(0x0101_0101);
            if capture {
              cov_ptr.add(i).cast::<u64>().write_unaligned(u64::from(cur_cov).wrapping_mul(0x0101_0101_0101_0101));
            }
            if i + 8 > clip_lo && i < clip_hi {
              let col_f = ((x0 + i) as i32) as f32;
              let sx0 = vfmaq_f32(vdupq_n_f32(row_sx0 + col_f * sda), lanes, sdav);
              let sx1 = vaddq_f32(sx0, step4_x);
              let (sq0, sq1) = if db_zero {
                (vsqrtq_f32(vfmaq_f32(sy_sq, sx0, sx0)), vsqrtq_f32(vfmaq_f32(sy_sq, sx1, sx1)))
              } else {
                let sy0 = vfmaq_f32(vdupq_n_f32(row_sy0 + col_f * sdb), lanes, sdbv);
                let sy1 = vaddq_f32(sy0, step4_y);
                (vsqrtq_f32(vfmaq_f32(vmulq_f32(sy0, sy0), sx0, sx0)), vsqrtq_f32(vfmaq_f32(vmulq_f32(sy1, sy1), sx1, sx1)))
              };
              let idx0 = vcvtnq_u32_f32(vminq_f32(sq0, max_sv));
              let idx1 = vcvtnq_u32_f32(vminq_f32(sq1, max_sv));
              let dp = dst_ptr.add(i).cast::<u8>();
              blend_cov_4(lut_ptr, idx0, cov4, dp, aidx, idx_tbl);
              blend_cov_4(lut_ptr, idx1, cov4, dp.add(16), aidx, idx_tbl);
            }
            i += 8;
            continue;
          }
        }
        let d = vld1q_s16(p);
        vst1q_s16(p, zero_s16);
        let t1 = vaddq_s16(d, vextq_s16::<7>(zero_s16, d));
        let t2 = vaddq_s16(t1, vextq_s16::<6>(zero_s16, t1));
        let t3 = vaddq_s16(t2, vextq_s16::<4>(zero_s16, t2));
        let sv = vaddq_s16(sum_v, t3);
        sum_v = vdupq_laneq_s16::<7>(sv);
        let q8 = vqmovun_s16(vabsq_s16(sv));
        let packed8 = vget_lane_u64::<0>(vreinterpret_u64_u8(q8));
        if capture {
          cov_ptr.add(i).cast::<u64>().write_unaligned(packed8);
        }
        cur_cov = (packed8 >> 56) as u8;
        if packed8 != 0 && i + 8 > clip_lo && i < clip_hi {
          let dp = dst_ptr.add(i).cast::<u8>();
          if packed8 == u64::MAX {
            let col_f = ((x0 + i) as i32) as f32;
            let sx0 = vfmaq_f32(vdupq_n_f32(row_sx0 + col_f * sda), lanes, sdav);
            let sx1 = vaddq_f32(sx0, step4_x);
            let (sq0, sq1) = if db_zero {
              (vsqrtq_f32(vfmaq_f32(sy_sq, sx0, sx0)), vsqrtq_f32(vfmaq_f32(sy_sq, sx1, sx1)))
            } else {
              let sy0 = vfmaq_f32(vdupq_n_f32(row_sy0 + col_f * sdb), lanes, sdbv);
              let sy1 = vaddq_f32(sy0, step4_y);
              (vsqrtq_f32(vfmaq_f32(vmulq_f32(sy0, sy0), sx0, sx0)), vsqrtq_f32(vfmaq_f32(vmulq_f32(sy1, sy1), sx1, sx1)))
            };
            let idx0 = vcvtnq_u32_f32(vminq_f32(sq0, max_sv));
            let idx1 = vcvtnq_u32_f32(vminq_f32(sq1, max_sv));
            blend_full_8(opaque_lut, lut_ptr, idx0, idx1, dp, aidx);
          } else {
            let packed_lo = packed8 as u32;
            if packed_lo != 0 && i + 4 > clip_lo {
              let col_f = ((x0 + i) as i32) as f32;
              let sx0 = vfmaq_f32(vdupq_n_f32(row_sx0 + col_f * sda), lanes, sdav);
              let sq0 = if db_zero {
                vsqrtq_f32(vfmaq_f32(sy_sq, sx0, sx0))
              } else {
                let sy0 = vfmaq_f32(vdupq_n_f32(row_sy0 + col_f * sdb), lanes, sdbv);
                vsqrtq_f32(vfmaq_f32(vmulq_f32(sy0, sy0), sx0, sx0))
              };
              let idx0 = vcvtnq_u32_f32(vminq_f32(sq0, max_sv));
              if packed_lo == u32::MAX {
                blend_full_4(opaque_lut, lut_ptr, idx0, dp, aidx);
              } else {
                blend_cov_4(lut_ptr, idx0, packed_lo, dp, aidx, idx_tbl);
              }
            }
            let packed_hi = (packed8 >> 32) as u32;
            if packed_hi != 0 && i + 4 < clip_hi {
              let col_f = ((x0 + i + 4) as i32) as f32;
              let sx1 = vfmaq_f32(vdupq_n_f32(row_sx0 + col_f * sda), lanes, sdav);
              let sq1 = if db_zero {
                vsqrtq_f32(vfmaq_f32(sy_sq, sx1, sx1))
              } else {
                let sy1 = vfmaq_f32(vdupq_n_f32(row_sy0 + col_f * sdb), lanes, sdbv);
                vsqrtq_f32(vfmaq_f32(vmulq_f32(sy1, sy1), sx1, sx1))
              };
              let idx1 = vcvtnq_u32_f32(vminq_f32(sq1, max_sv));
              if packed_hi == u32::MAX {
                blend_full_4(opaque_lut, lut_ptr, idx1, dp.add(16), aidx);
              } else {
                blend_cov_4(lut_ptr, idx1, packed_hi, dp.add(16), aidx, idx_tbl);
              }
            }
          }
        }
        i += 8;
      }
      let mut sum = vgetq_lane_s16::<7>(sum_v) as i32;
      if i + 4 <= n {
        let p = row_ptr.add(i);
        let d4 = vld1_s16(p);
        let packed4 = if vget_lane_u64::<0>(vreinterpret_u64_s16(d4)) == 0 {
          u32::from(cur_cov).wrapping_mul(0x0101_0101)
        } else {
          let zero4 = vdup_n_s16(0);
          vst1_s16(p, zero4);
          let t1 = vadd_s16(d4, vext_s16::<3>(zero4, d4));
          let t2 = vadd_s16(t1, vext_s16::<2>(zero4, t1));
          let sv4 = vadd_s16(vget_low_s16(sum_v), t2);
          sum = vget_lane_s16::<3>(sv4) as i32;
          let q8 = vqmovun_s16(vabsq_s16(vcombine_s16(sv4, sv4)));
          vget_lane_u32::<0>(vreinterpret_u32_u8(q8))
        };
        if capture {
          cov_ptr.add(i).cast::<u32>().write_unaligned(packed4);
        }
        if packed4 != 0 && i + 4 > clip_lo && i < clip_hi {
          let col_f = ((x0 + i) as i32) as f32;
          let sx0 = vfmaq_f32(vdupq_n_f32(row_sx0 + col_f * sda), lanes, sdav);
          let sq0 = if db_zero {
            vsqrtq_f32(vfmaq_f32(sy_sq, sx0, sx0))
          } else {
            let sy0 = vfmaq_f32(vdupq_n_f32(row_sy0 + col_f * sdb), lanes, sdbv);
            vsqrtq_f32(vfmaq_f32(vmulq_f32(sy0, sy0), sx0, sx0))
          };
          let idx0 = vcvtnq_u32_f32(vminq_f32(sq0, max_sv));
          let dp = dst_ptr.add(i).cast::<u8>();
          if packed4 == u32::MAX {
            blend_full_4(opaque_lut, lut_ptr, idx0, dp, aidx);
          } else {
            blend_cov_4(lut_ptr, idx0, packed4, dp, aidx, idx_tbl);
          }
        }
        i += 4;
      }
      while i < n {
        let p = row_ptr.add(i);
        let delta = *p as i32;
        *p = 0;
        sum += delta;
        let cov = sum.abs().min(255) as u32;
        if capture {
          *cov_ptr.add(i) = cov as u8;
        }
        if cov != 0 && i >= clip_lo && i < clip_hi {
          let xf = ((x0 + i) as i32) as f32;
          let sxx = row_sx0 + xf * sda;
          let syy = row_sy0 + xf * sdb;
          let sq = (sxx * sxx + syy * syy).sqrt().min(1023.0);
          let idx = (sq + 0.5).to_int_unchecked::<i32>() as usize;
          let src = *lut_ptr.add(idx & 1023);
          let dp = dst_ptr.add(i);
          if cov == 255 {
            if opaque_lut {
              *dp = src;
            } else if src != 0 {
              let sa = src >> 24;
              if sa == 255 {
                *dp = src;
              } else {
                *dp = crate::simd::blend_over_premult_swar(*dp, src & 0x00ff_00ff, src & 0xff00_ff00, 256 - sa);
              }
            }
          } else if (src >> 24) != 0 {
            let s_rb = crate::simd::div255_round_pair(src & 0x00ff_00ff, cov);
            let s_ga_hi = crate::simd::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, cov);
            *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - (s_ga_hi >> 24));
          }
        }
        i += 1;
      }
    }

    if capture {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    if x1 < clear_x1 {
      // SAFETY: `x1 < clear_x1 <= stride`, so the spill slots `y*stride + x1` (and `+ 1` only when `< clear_x1`) lie
      // inside row `y` of the guarded accumulator.
      unsafe {
        let sp = acc_base_ptr.add(row_base_acc + x1);
        *sp = 0;
        if x1 + 1 < clear_x1 {
          *sp.add(1) = 0;
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

/// Hoisted per-shape 8-wide NEON `Q7.8` `i16` sweep + linear gradient fill (+
/// optional coverage capture) on ARM64: eliminates `self.cov` round-trip,
/// `count_eq_u8`, and per-row `linear_lut_fill` calls, and handles pure vertical
/// gradients (`dtx == 0.0`) with zero per-pixel LUT gathers.
///
/// # Safety
/// NEON (architecturally mandatory on aarch64). That is the only precondition: every `rows`/`acc`/`pixels`
/// bound (incl. `stride == w + 1`) is validated by the hoisted header guard, which returns early otherwise.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn sweep_and_fill_linear_rows_i16_neon(
  acc: &mut [i16],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  lut: &[u32; 1024],
  opaque_lut: bool,
  base_t0: f32,
  dtx: f32,
  dty: f32,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
  y_base: usize,
) -> (usize, usize, usize, usize) {
  use core::arch::aarch64::{
    uint32x4_t, uint8x16_t, vabsq_s16, vadd_s16, vaddq_f32, vaddq_s16, vcombine_s16, vcombine_u64, vcreate_u64, vcvtnq_u32_f32, vdup_n_s16, vdupq_laneq_s16, vdupq_n_f32, vdupq_n_s16, vdupq_n_u32,
    vdupq_n_u8, vext_s16, vextq_s16, vfmaq_f32, vget_lane_s16, vget_lane_u32, vget_lane_u64, vget_low_s16, vget_low_u8, vgetq_lane_s16, vld1_s16, vld1q_f32, vld1q_s16, vld1q_u8,
    vmaxq_f32, vminq_f32, vmull_high_u8, vmull_u8, vqaddq_u8, vqmovun_s16, vqtbl1q_u8, vreinterpret_u32_u8, vreinterpret_u64_s16, vreinterpret_u64_u8, vreinterpretq_u8_u32, vreinterpretq_u8_u64,
    vrshrn_high_n_u16, vrshrn_n_u16, vrsraq_n_u16, vst1_s16, vst1q_s16, vst1q_u32, vst1q_u8,
  };
  let rows_len = rows.len();
  let acc_len = acc.len();
  let px_len = pixels.len();
  if y_end >= rows_len || stride != w + 1 || (y_end + 1).saturating_mul(w) > px_len || (y_end + 1).saturating_mul(stride) > acc_len {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let lut_ptr = lut.as_ptr();
  let zero_s16 = vdupq_n_s16(0);
  let zero_u8 = vdupq_n_u8(0);
  let all255_u8 = vdupq_n_u8(255);
  let zero_f = vdupq_n_f32(0.0);
  let max_sv = vdupq_n_f32(1023.0);
  let lanes_arr = [0.0f32, 1.0, 2.0, 3.0];
  let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  let cov_idx: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
  // SAFETY: `lanes_arr: [f32; 4]` and `alpha_idx`/`cov_idx: [u8; 16]` are live locals, exactly the 16 bytes each
  // `vld1q_*` reads (AArch64 `vld1q` is an unaligned read); NEON is mandatory on aarch64.
  let (lanes, aidx, idx_tbl) = unsafe { (vld1q_f32(lanes_arr.as_ptr()), vld1q_u8(alpha_idx.as_ptr()), vld1q_u8(cov_idx.as_ptr())) };
  let dtxv = vdupq_n_f32(dtx);
  let step4 = vdupq_n_f32(4.0 * dtx);
  let step8 = vdupq_n_f32(8.0 * dtx);
  let step16 = vdupq_n_f32(16.0 * dtx);
  let step32 = vdupq_n_f32(32.0 * dtx);
  let dtx_zero = dtx == 0.0;

  /// # Safety
  /// register-only NEON arithmetic (no memory access); NEON is mandatory on aarch64.
  #[inline(always)]
  #[allow(unsafe_code)]
  unsafe fn over_packed_4(dv: uint8x16_t, sv: uint8x16_t, aidx: uint8x16_t) -> uint8x16_t {
    // SAFETY: register-only NEON arithmetic (no memory access); NEON is mandatory on aarch64.
    unsafe {
      let sa = vqtbl1q_u8(sv, aidx);
      let c255 = core::arch::aarch64::vdupq_n_u16(255);
      let p_lo = core::arch::aarch64::vmull_u8(vget_low_u8(dv), vget_low_u8(sa));
      let p_hi = core::arch::aarch64::vmull_high_u8(dv, sa);
      let sub = core::arch::aarch64::vaddhn_high_u16(core::arch::aarch64::vaddhn_u16(p_lo, c255), p_hi, c255);
      vqaddq_u8(sv, core::arch::aarch64::vsubq_u8(dv, sub))
    }
  }

  /// # Safety
  /// caller must guarantee `dp` addresses the required writable pixels of the current row span and every
  /// `idx` lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each
  /// `lut_ptr.add(lane)` reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
  #[inline(always)]
  #[allow(unsafe_code)]
  unsafe fn gather4_write(lut_ptr: *const u32, idx: uint32x4_t, dp: *mut u32) {
    // SAFETY: caller guarantees `dp` addresses the required writable pixels of the current row span and every `idx`
    // lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each `lut_ptr.add(lane)`
    // reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
    unsafe {
      let k = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx)));
      let p0 = *lut_ptr.add((k & 0xffff) as usize);
      let p1 = *lut_ptr.add(((k >> 16) & 0xffff) as usize);
      let p2 = *lut_ptr.add(((k >> 32) & 0xffff) as usize);
      let p3 = *lut_ptr.add((k >> 48) as usize);
      let wp = dp.cast::<u64>();
      wp.write_unaligned(u64::from(p0) | (u64::from(p1) << 32));
      wp.add(1).write_unaligned(u64::from(p2) | (u64::from(p3) << 32));
    }
  }

  /// # Safety
  /// caller must guarantee `dp` addresses the required writable pixels of the current row span and every
  /// `idx` lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each
  /// `lut_ptr.add(lane)` reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
  #[inline(always)]
  #[allow(unsafe_code)]
  unsafe fn gather4_blend(lut_ptr: *const u32, idx: uint32x4_t, dp: *mut u32, aidx: uint8x16_t) {
    // SAFETY: caller guarantees `dp` addresses the required writable pixels of the current row span and every `idx`
    // lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each `lut_ptr.add(lane)`
    // reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
    unsafe {
      let k = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx)));
      let p0 = *lut_ptr.add((k & 0xffff) as usize);
      let p1 = *lut_ptr.add(((k >> 16) & 0xffff) as usize);
      let p2 = *lut_ptr.add(((k >> 32) & 0xffff) as usize);
      let p3 = *lut_ptr.add((k >> 48) as usize);
      if (p0 | p1 | p2 | p3) == 0 {
        return;
      }
      let lo = u64::from(p0) | (u64::from(p1) << 32);
      let hi = u64::from(p2) | (u64::from(p3) << 32);
      if (p0 & p1 & p2 & p3) >= 0xff00_0000 {
        let wp = dp.cast::<u64>();
        wp.write_unaligned(lo);
        wp.add(1).write_unaligned(hi);
        return;
      }
      let sv = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
      let dp8 = dp.cast::<u8>();
      vst1q_u8(dp8, over_packed_4(vld1q_u8(dp8), sv, aidx));
    }
  }

  /// # Safety
  /// caller must guarantee `dp` addresses the required writable pixels of the current row span and every
  /// `idx` lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each
  /// `lut_ptr.add(lane)` reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
  #[inline(always)]
  #[allow(unsafe_code)]
  unsafe fn gather4_blend_cov(lut_ptr: *const u32, idx: uint32x4_t, cov4: u32, dp: *mut u32, aidx: uint8x16_t, idx_tbl: uint8x16_t) {
    // SAFETY: caller guarantees `dp` addresses the required writable pixels of the current row span and every `idx`
    // lane is `<= 1023` (`vcvtnq_u32_f32(vminq_f32(.., 1023.0))`; NaN/negative → 0), so each `lut_ptr.add(lane)`
    // reads the 1024-entry LUT in bounds; NEON is mandatory on aarch64.
    unsafe {
      let k = vget_lane_u64::<0>(core::arch::aarch64::vreinterpret_u64_u16(core::arch::aarch64::vmovn_u32(idx)));
      let p0 = *lut_ptr.add((k & 0xffff) as usize);
      let p1 = *lut_ptr.add(((k >> 16) & 0xffff) as usize);
      let p2 = *lut_ptr.add(((k >> 32) & 0xffff) as usize);
      let p3 = *lut_ptr.add((k >> 48) as usize);
      if (p0 | p1 | p2 | p3) == 0 {
        return;
      }
      let lo = u64::from(p0) | (u64::from(p1) << 32);
      let hi = u64::from(p2) | (u64::from(p3) << 32);
      let sv_raw = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
      let cov16 = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(cov4)), idx_tbl);
      let prod_lo = vmull_u8(vget_low_u8(sv_raw), vget_low_u8(cov16));
      let s_lo = vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(prod_lo, prod_lo));
      let prod_hi = vmull_high_u8(sv_raw, cov16);
      let sv = vrshrn_high_n_u16::<8>(s_lo, vrsraq_n_u16::<8>(prod_hi, prod_hi));
      let dp8 = dp.cast::<u8>();
      vst1q_u8(dp8, over_packed_4(vld1q_u8(dp8), sv, aidx));
    }
  }

  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let rows_ptr = rows.as_mut_ptr();
  let acc_base_ptr = acc.as_mut_ptr();
  let px_base_ptr = pixels.as_mut_ptr();

  for y in y_start..=y_end {
    // SAFETY: `y_start <= y <= y_end < rows.len()` (header guard), and `rows_ptr` is the only live pointer derived
    // from `rows`.
    let (rx0, rx1) = unsafe { *rows_ptr.add(y) };
    if rx0 == ROW_EMPTY.0 {
      continue;
    }
    // SAFETY: `y <= y_end < rows.len()` (header guard); exclusive access through `rows_ptr`.
    unsafe {
      *rows_ptr.add(y) = ROW_EMPTY;
    }
    let x0 = (rx0 as usize).min(w - 1);
    let x1 = (rx1 as usize + 1).min(w);
    if x1 <= x0 {
      continue;
    }
    let n = x1 - x0;
    let row_base_acc = y.saturating_sub(y_base) * stride;
    let clear_x1 = (rx1 as usize + 2).min(stride);
    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }

    let cov_ptr = if capture {
      let base = data_out.len();
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` just ran, so `capacity >= len + n` and `as_mut_ptr().add(len)` stays inside the
      // allocation; `cov_ptr` is only written at `[0, n)` before `set_len`, and `data_out` is not touched in between.
      unsafe { data_out.as_mut_ptr().add(base) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: header guard gives `(y_end + 1) * stride <= acc.len()` and `stride == w + 1`; with `y <= y_end` and
    // `x0 < x1 <= w`, the row span `[y*stride + x0, y*stride + x1]` is in bounds.
    let row_ptr = unsafe { acc_base_ptr.add(row_base_acc + x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { px_base_ptr.add(y * w + x0) };
    let row_t = base_t0 + ((y as i32) as f32 + 0.5) * dty;
    let mut sum_v = zero_s16;
    let mut cur_cov = 0u8;
    let mut i = 0usize;

    // SAFETY: every access is `row_ptr`/`dst_ptr`/`cov_ptr` at offsets `[i, i + K)` with `i + K <= n` (vector steps)
    // or `i < n` (scalar tail), each pointer valid for `n` elements (see above); LUT indices are clamped to
    // `0..=1023`; NEON is architecturally mandatory on aarch64.
    unsafe {
      if dtx_zero {
        // Pure vertical linear gradient: single constant LUT pixel for the entire row!
        let idx = (row_t.max(0.0).min(1023.0) + 0.5).to_int_unchecked::<u32>() as usize;
        let row_px = *lut_ptr.add(idx);
        let row_vec = vdupq_n_u32(row_px);
        let row_u8 = vreinterpretq_u8_u32(row_vec);
        let row_opaque = opaque_lut || (row_px >= 0xff00_0000);
        let row_zero = row_px == 0;
        while i + 8 <= n {
          let p = row_ptr.add(i);
          let p64 = p.cast::<u64>();
          if (p64.read_unaligned() | p64.add(1).read_unaligned()) == 0 {
            if cur_cov == 255 {
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
              }
              if !row_zero {
                let dp = dst_ptr.add(i);
                if row_opaque {
                  vst1q_u32(dp, row_vec);
                  vst1q_u32(dp.add(4), row_vec);
                } else {
                  let dp8 = dp.cast::<u8>();
                  vst1q_u8(dp8, over_packed_4(vld1q_u8(dp8), row_u8, aidx));
                  vst1q_u8(dp8.add(16), over_packed_4(vld1q_u8(dp8.add(16)), row_u8, aidx));
                }
              }
              i += 8;
              while row_opaque && i + 32 <= n {
                let q = row_ptr.add(i).cast::<u64>();
                let z = (q.read_unaligned() | q.add(1).read_unaligned())
                  | (q.add(2).read_unaligned() | q.add(3).read_unaligned())
                  | (q.add(4).read_unaligned() | q.add(5).read_unaligned())
                  | (q.add(6).read_unaligned() | q.add(7).read_unaligned());
                if z != 0 {
                  break;
                }
                if !row_zero {
                  let dp32 = dst_ptr.add(i);
                  vst1q_u32(dp32, row_vec);
                  vst1q_u32(dp32.add(4), row_vec);
                  vst1q_u32(dp32.add(8), row_vec);
                  vst1q_u32(dp32.add(12), row_vec);
                  vst1q_u32(dp32.add(16), row_vec);
                  vst1q_u32(dp32.add(20), row_vec);
                  vst1q_u32(dp32.add(24), row_vec);
                  vst1q_u32(dp32.add(28), row_vec);
                }
                if capture {
                  vst1q_u8(cov_ptr.add(i), all255_u8);
                  vst1q_u8(cov_ptr.add(i + 16), all255_u8);
                }
                i += 32;
              }
              continue;
            } else if cur_cov == 0 {
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(0);
              }
              i += 8;
              continue;
            } else {
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(u64::from(cur_cov).wrapping_mul(0x0101_0101_0101_0101));
              }
              if !row_zero {
                let cov4 = u32::from(cur_cov).wrapping_mul(0x0101_0101);
                let cov16 = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(cov4)), idx_tbl);
                let prod_lo = vmull_u8(vget_low_u8(row_u8), vget_low_u8(cov16));
                let s_lo = vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(prod_lo, prod_lo));
                let prod_hi = vmull_high_u8(row_u8, cov16);
                let sv = vrshrn_high_n_u16::<8>(s_lo, vrsraq_n_u16::<8>(prod_hi, prod_hi));
                let dp8 = dst_ptr.add(i).cast::<u8>();
                vst1q_u8(dp8, over_packed_4(vld1q_u8(dp8), sv, aidx));
                vst1q_u8(dp8.add(16), over_packed_4(vld1q_u8(dp8.add(16)), sv, aidx));
              }
              i += 8;
              continue;
            }
          }
          let d = vld1q_s16(p);
          vst1q_s16(p, zero_s16);
          let t1 = vaddq_s16(d, vextq_s16::<7>(zero_s16, d));
          let t2 = vaddq_s16(t1, vextq_s16::<6>(zero_s16, t1));
          let t3 = vaddq_s16(t2, vextq_s16::<4>(zero_s16, t2));
          let sv = vaddq_s16(sum_v, t3);
          sum_v = vdupq_laneq_s16::<7>(sv);
          let q8 = vqmovun_s16(vabsq_s16(sv));
          let packed8 = vget_lane_u64::<0>(vreinterpret_u64_u8(q8));
          if capture {
            cov_ptr.add(i).cast::<u64>().write_unaligned(packed8);
          }
          cur_cov = (packed8 >> 56) as u8;
          if packed8 != 0 && !row_zero {
            let dp = dst_ptr.add(i);
            let c0 = packed8 as u32;
            if c0 == u32::MAX {
              if row_opaque {
                vst1q_u32(dp, row_vec);
              } else {
                let dp8 = dp.cast::<u8>();
                vst1q_u8(dp8, over_packed_4(vld1q_u8(dp8), row_u8, aidx));
              }
            } else if c0 != 0 {
              let cov16 = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(c0)), idx_tbl);
              let prod_lo = vmull_u8(vget_low_u8(row_u8), vget_low_u8(cov16));
              let s_lo = vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(prod_lo, prod_lo));
              let prod_hi = vmull_high_u8(row_u8, cov16);
              let sc = vrshrn_high_n_u16::<8>(s_lo, vrsraq_n_u16::<8>(prod_hi, prod_hi));
              let dp8 = dp.cast::<u8>();
              vst1q_u8(dp8, over_packed_4(vld1q_u8(dp8), sc, aidx));
            }
            let c1 = (packed8 >> 32) as u32;
            if c1 == u32::MAX {
              if row_opaque {
                vst1q_u32(dp.add(4), row_vec);
              } else {
                let dp8 = dp.add(4).cast::<u8>();
                vst1q_u8(dp8, over_packed_4(vld1q_u8(dp8), row_u8, aidx));
              }
            } else if c1 != 0 {
              let cov16 = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(c1)), idx_tbl);
              let prod_lo = vmull_u8(vget_low_u8(row_u8), vget_low_u8(cov16));
              let s_lo = vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(prod_lo, prod_lo));
              let prod_hi = vmull_high_u8(row_u8, cov16);
              let sc = vrshrn_high_n_u16::<8>(s_lo, vrsraq_n_u16::<8>(prod_hi, prod_hi));
              let dp8 = dp.add(4).cast::<u8>();
              vst1q_u8(dp8, over_packed_4(vld1q_u8(dp8), sc, aidx));
            }
          }
          i += 8;
        }
      } else {
        let mut st0 = vfmaq_f32(vdupq_n_f32(row_t + ((x0 as i32) as f32) * dtx), lanes, dtxv);
        let mut st1 = vaddq_f32(st0, step4);
        while i + 8 <= n {
          let p = row_ptr.add(i);
          let p64 = p.cast::<u64>();
          if (p64.read_unaligned() | p64.add(1).read_unaligned()) == 0 {
            if cur_cov == 0 {
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(0);
              }
              i += 8;
              st0 = vaddq_f32(st0, step8);
              st1 = vaddq_f32(st1, step8);
              while i + 32 <= n {
                let q = row_ptr.add(i).cast::<u64>();
                let z = (q.read_unaligned() | q.add(1).read_unaligned())
                  | (q.add(2).read_unaligned() | q.add(3).read_unaligned())
                  | (q.add(4).read_unaligned() | q.add(5).read_unaligned())
                  | (q.add(6).read_unaligned() | q.add(7).read_unaligned());
                if z != 0 {
                  break;
                }
                if capture {
                  vst1q_u8(cov_ptr.add(i), zero_u8);
                  vst1q_u8(cov_ptr.add(i + 16), zero_u8);
                }
                i += 32;
                st0 = vaddq_f32(st0, step32);
                st1 = vaddq_f32(st1, step32);
              }
              while i + 16 <= n {
                let q = row_ptr.add(i).cast::<u64>();
                if ((q.read_unaligned() | q.add(1).read_unaligned()) | (q.add(2).read_unaligned() | q.add(3).read_unaligned())) != 0 {
                  break;
                }
                if capture {
                  vst1q_u8(cov_ptr.add(i), zero_u8);
                }
                i += 16;
                st0 = vaddq_f32(st0, step16);
                st1 = vaddq_f32(st1, step16);
              }
              continue;
            }
            let idx0 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_f), max_sv));
            let idx1 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st1, zero_f), max_sv));
            let dp = dst_ptr.add(i);
            if cur_cov == 255 {
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
              }
              if opaque_lut {
                gather4_write(lut_ptr, idx0, dp);
                gather4_write(lut_ptr, idx1, dp.add(4));
              } else {
                gather4_blend(lut_ptr, idx0, dp, aidx);
                gather4_blend(lut_ptr, idx1, dp.add(4), aidx);
              }
            } else {
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(u64::from(cur_cov).wrapping_mul(0x0101_0101_0101_0101));
              }
              let cov4 = u32::from(cur_cov).wrapping_mul(0x0101_0101);
              gather4_blend_cov(lut_ptr, idx0, cov4, dp, aidx, idx_tbl);
              gather4_blend_cov(lut_ptr, idx1, cov4, dp.add(4), aidx, idx_tbl);
            }
            i += 8;
            st0 = vaddq_f32(st0, step8);
            st1 = vaddq_f32(st1, step8);
            continue;
          }
          let d = vld1q_s16(p);
          vst1q_s16(p, zero_s16);
          let t1 = vaddq_s16(d, vextq_s16::<7>(zero_s16, d));
          let t2 = vaddq_s16(t1, vextq_s16::<6>(zero_s16, t1));
          let t3 = vaddq_s16(t2, vextq_s16::<4>(zero_s16, t2));
          let sv = vaddq_s16(sum_v, t3);
          sum_v = vdupq_laneq_s16::<7>(sv);
          let q8 = vqmovun_s16(vabsq_s16(sv));
          let packed8 = vget_lane_u64::<0>(vreinterpret_u64_u8(q8));
          if capture {
            cov_ptr.add(i).cast::<u64>().write_unaligned(packed8);
          }
          cur_cov = (packed8 >> 56) as u8;
          if packed8 != 0 {
            let dp = dst_ptr.add(i);
            if packed8 == u64::MAX {
              let idx0 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_f), max_sv));
              let idx1 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st1, zero_f), max_sv));
              if opaque_lut {
                gather4_write(lut_ptr, idx0, dp);
                gather4_write(lut_ptr, idx1, dp.add(4));
              } else {
                gather4_blend(lut_ptr, idx0, dp, aidx);
                gather4_blend(lut_ptr, idx1, dp.add(4), aidx);
              }
            } else {
              let c0 = packed8 as u32;
              if c0 != 0 {
                let idx0 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_f), max_sv));
                if c0 == u32::MAX {
                  if opaque_lut {
                    gather4_write(lut_ptr, idx0, dp);
                  } else {
                    gather4_blend(lut_ptr, idx0, dp, aidx);
                  }
                } else {
                  gather4_blend_cov(lut_ptr, idx0, c0, dp, aidx, idx_tbl);
                }
              }
              let c1 = (packed8 >> 32) as u32;
              if c1 != 0 {
                let idx1 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st1, zero_f), max_sv));
                if c1 == u32::MAX {
                  if opaque_lut {
                    gather4_write(lut_ptr, idx1, dp.add(4));
                  } else {
                    gather4_blend(lut_ptr, idx1, dp.add(4), aidx);
                  }
                } else {
                  gather4_blend_cov(lut_ptr, idx1, c1, dp.add(4), aidx, idx_tbl);
                }
              }
            }
          }
          i += 8;
          st0 = vaddq_f32(st0, step8);
          st1 = vaddq_f32(st1, step8);
        }
      }

      let mut sum = vgetq_lane_s16::<7>(sum_v) as i32;
      if i + 4 <= n {
        let p = row_ptr.add(i);
        let d4 = vld1_s16(p);
        let p4 = if vget_lane_u64::<0>(vreinterpret_u64_s16(d4)) == 0 {
          u32::from(cur_cov).wrapping_mul(0x0101_0101)
        } else {
          let zero4 = vdup_n_s16(0);
          vst1_s16(p, zero4);
          let t1 = vadd_s16(d4, vext_s16::<3>(zero4, d4));
          let t2 = vadd_s16(t1, vext_s16::<2>(zero4, t1));
          let sv4 = vadd_s16(vget_low_s16(sum_v), t2);
          sum = vget_lane_s16::<3>(sv4) as i32;
          let q8 = vqmovun_s16(vabsq_s16(vcombine_s16(sv4, sv4)));
          vget_lane_u32::<0>(vreinterpret_u32_u8(q8))
        };
        if capture {
          cov_ptr.add(i).cast::<u32>().write_unaligned(p4);
        }
        if p4 != 0 {
          let st = vfmaq_f32(vdupq_n_f32(row_t + (((x0 + i) as i32) as f32) * dtx), lanes, dtxv);
          let idx0 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st, zero_f), max_sv));
          let dp = dst_ptr.add(i);
          if p4 == u32::MAX {
            if opaque_lut {
              gather4_write(lut_ptr, idx0, dp);
            } else {
              gather4_blend(lut_ptr, idx0, dp, aidx);
            }
          } else {
            gather4_blend_cov(lut_ptr, idx0, p4, dp, aidx, idx_tbl);
          }
        }
        i += 4;
      }
      while i < n {
        let p = row_ptr.add(i);
        let delta = *p as i32;
        *p = 0;
        sum += delta;
        let cov = sum.abs().min(255) as u32;
        if capture {
          *cov_ptr.add(i) = cov as u8;
        }
        if cov != 0 {
          let t_val = (row_t + (((x0 + i) as i32) as f32) * dtx).max(0.0).min(1023.0);
          let idx = (t_val + 0.5).to_int_unchecked::<u32>() as usize;
          let src = *lut_ptr.add(idx);
          let dp = dst_ptr.add(i);
          if cov == 255 {
            if opaque_lut || src >= 0xff00_0000 {
              *dp = src;
            } else if src != 0 {
              let sa = src >> 24;
              *dp = crate::simd::blend_over_premult_swar(*dp, src & 0x00ff_00ff, src & 0xff00_ff00, 256 - sa);
            }
          } else if (src >> 24) != 0 {
            let s_rb = crate::simd::div255_round_pair(src & 0x00ff_00ff, cov);
            let s_ga_hi = crate::simd::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, cov);
            *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - (s_ga_hi >> 24));
          }
        }
        i += 1;
      }
    }

    if capture {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    if x1 < clear_x1 {
      // SAFETY: `x1 < clear_x1 <= stride`, so the spill slots `y*stride + x1` (and `+ 1` only when `< clear_x1`) lie
      // inside row `y` of the guarded accumulator.
      unsafe {
        let sp = acc_base_ptr.add(row_base_acc + x1);
        *sp = 0;
        if x1 + 1 < clear_x1 {
          *sp.add(1) = 0;
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

/// AVX2 wide-row `Q7.8` `i16` edge deposition (`x1i > x0i + 3`), staying strictly
/// 128-bit XMM (zero YMM state, zero `vzeroupper`, zero nested calls/stack spills)
/// with a 4-wide SSE2/SSSE3 middle loop.
///
/// # Safety
/// Caller must guarantee `x0i + 2 < x1i <= w`, `row_ptr` has `w + 2` slots, `d_abs ∈ 1..=256`, and AVX2 is
/// verified via CPUID.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn draw_line_row_wide_i16_preinv_avx2(
  row_ptr: *mut i16,
  x0i: usize,
  x1i: usize,
  x0: f32,
  x0floor: f32,
  x1: f32,
  x1ceil: f32,
  d_abs: i32,
  down: bool,
  s: f32,
  half_s: f32,
) {
  let d_f = d_abs as f32;
  let x0f = x0 - x0floor;
  let omt = 1.0 - x0f;
  let a0 = half_s * omt * omt;
  let x1f = x1 - x1ceil + 1.0;
  let am = half_s * x1f * x1f;
  let a1 = s * (1.5 - x0f);
  let sign_mask = if down { 0i32 } else { -1i32 };
  #[inline(always)]
  fn apply_sign(mag: i32, sign_mask: i32) -> i16 {
    ((mag ^ sign_mask) - sign_mask) as i16
  }
  // SAFETY: Caller guarantees `x0i + 2 < x1i <= w`, `row_ptr` has `w + 2` slots,
  // `d_abs ∈ 1..=256`, and AVX2 is verified via CPUID.
  unsafe {
    let q0 = (d_f * a0 + 0.5).to_int_unchecked::<i32>().max(0).min(d_abs);
    let mut acc_q16 = (d_f * a1 * 65536.0 + 32768.0).to_int_unchecked::<i32>();
    let q1 = (acc_q16 >> 16).max(q0).min(d_abs);
    acc_q16 = acc_q16.max(q1 << 16);
    let ds_q16 = (d_f * s * 65536.0 + 0.5).to_int_unchecked::<i32>().max(0);
    let mid_end = x1i - 1;
    add_i16_pair_x86(row_ptr.add(x0i), apply_sign(q0, sign_mask), apply_sign(q1 - q0, sign_mask));
    let mut c = x0i + 2;
    let mut q_prev = q1;
    if c + 4 <= mid_end {
      use core::arch::x86_64::{
        _mm_add_epi16, _mm_add_epi32, _mm_alignr_epi8, _mm_extract_epi16, _mm_loadl_epi64, _mm_min_epi16, _mm_packs_epi32, _mm_set1_epi16, _mm_set1_epi32, _mm_setr_epi32, _mm_srai_epi32,
        _mm_storel_epi64, _mm_sub_epi16,
      };
      let ds4 = _mm_set1_epi32(ds_q16 * 4);
      let mut a4 = _mm_setr_epi32(acc_q16 + ds_q16, acc_q16 + 2 * ds_q16, acc_q16 + 3 * ds_q16, acc_q16 + 4 * ds_q16);
      let d_abs_v = _mm_set1_epi16(d_abs as i16);
      let mut prev_v = _mm_set1_epi16(q_prev as i16);
      if down {
        while c + 4 <= mid_end {
          let sh = _mm_srai_epi32::<16>(a4);
          let q4 = _mm_min_epi16(_mm_packs_epi32(sh, sh), d_abs_v);
          let deltas = _mm_sub_epi16(q4, _mm_alignr_epi8::<14>(q4, prev_v));
          let p = row_ptr.add(c).cast();
          _mm_storel_epi64(p, _mm_add_epi16(_mm_loadl_epi64(p), deltas));
          prev_v = q4;
          a4 = _mm_add_epi32(a4, ds4);
          acc_q16 += ds_q16 * 4;
          c += 4;
        }
      } else {
        while c + 4 <= mid_end {
          let sh = _mm_srai_epi32::<16>(a4);
          let q4 = _mm_min_epi16(_mm_packs_epi32(sh, sh), d_abs_v);
          let deltas = _mm_sub_epi16(q4, _mm_alignr_epi8::<14>(q4, prev_v));
          let p = row_ptr.add(c).cast();
          _mm_storel_epi64(p, _mm_sub_epi16(_mm_loadl_epi64(p), deltas));
          prev_v = q4;
          a4 = _mm_add_epi32(a4, ds4);
          acc_q16 += ds_q16 * 4;
          c += 4;
        }
      }
      q_prev = (_mm_extract_epi16::<3>(prev_v) as i16) as i32;
    }
    if down {
      while c < mid_end {
        acc_q16 += ds_q16;
        let q_cur = (acc_q16 >> 16).min(d_abs);
        let pc = row_ptr.add(c);
        *pc = (*pc).wrapping_add((q_cur - q_prev) as i16);
        q_prev = q_cur;
        c += 1;
      }
    } else {
      while c < mid_end {
        acc_q16 += ds_q16;
        let q_cur = (acc_q16 >> 16).min(d_abs);
        let pc = row_ptr.add(c);
        *pc = (*pc).wrapping_sub((q_cur - q_prev) as i16);
        q_prev = q_cur;
        c += 1;
      }
    }
    let q_last = (d_f * (1.0 - am) + 0.5).to_int_unchecked::<i32>().max(q_prev).min(d_abs);
    add_i16_pair_x86(row_ptr.add(mid_end), apply_sign(q_last - q_prev, sign_mask), apply_sign(d_abs - q_last, sign_mask));
  }
}

/// Outlined 4-row AVX2 vertical interior loop (`inner_rows >= 4`), keeping
/// `fill_edge_multirow_inbounds_i16_avx2` free of 256-bit YMM state and `vzeroupper`
/// on common 3–5 row edges.
///
/// # Safety
/// Caller must guarantee `rem4 * 4` valid rows starting at `row_ptr`/`meta_ptr` and AVX2 via CPUID.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn fill_vert_rows4_avx2(mut row_ptr: *mut i16, mut meta_ptr: *mut (u32, u32), stride: usize, mut rem4: usize, xi: usize, lr_packed: u32) {
  use core::arch::x86_64::{_mm256_blend_epi32, _mm256_loadu_si256, _mm256_max_epu32, _mm256_min_epu32, _mm256_set1_epi64x, _mm256_storeu_si256};
  // SAFETY: Caller guarantees `rem4 * 4` valid rows starting at `row_ptr`/`meta_ptr` and AVX2 via CPUID.
  unsafe {
    let xi_u32 = xi as u32;
    let xi1_u32 = (xi + 1) as u32;
    let left = lr_packed as i16;
    let right = (lr_packed >> 16) as i16;
    let xi_pair = _mm256_set1_epi64x((u64::from(xi_u32) | (u64::from(xi1_u32) << 32)) as i64);
    while rem4 > 0 {
      let mm = _mm256_loadu_si256(meta_ptr.cast());
      let merged = _mm256_blend_epi32::<0xAA>(_mm256_min_epu32(mm, xi_pair), _mm256_max_epu32(mm, xi_pair));
      _mm256_storeu_si256(meta_ptr.cast(), merged);
      add_i16_pair_x86(row_ptr.add(xi), left, right);
      add_i16_pair_x86(row_ptr.add(stride + xi), left, right);
      add_i16_pair_x86(row_ptr.add(stride * 2 + xi), left, right);
      add_i16_pair_x86(row_ptr.add(stride * 3 + xi), left, right);
      row_ptr = row_ptr.add(stride * 4);
      meta_ptr = meta_ptr.add(4);
      rem4 -= 1;
    }
  }
}

/// Outlined 4-row AVX2 Q16.16 steep interior DDA loop (`inner_rows >= 4`), keeping
/// `fill_edge_multirow_inbounds_i16_avx2` free of 256-bit YMM state and `vzeroupper`
/// on common 3–5 row edges. Fits all 6 args in GPRs (zero stack args).
///
/// # Safety
/// Caller must guarantee `rem4 * 4` valid rows starting at `row_ptr`/`meta_ptr` and AVX2 via CPUID.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn fill_steep_rows4_avx2<const DOWN: bool>(
  mut row_ptr: *mut i16,
  mut meta_ptr: *mut (u32, u32),
  stride: usize,
  mut rem4: usize,
  xm_q16: i32,
  dxdy_q16: i32,
) {
  use core::arch::x86_64::{
    _mm256_blend_epi32, _mm256_loadu_si256, _mm256_max_epu32, _mm256_min_epu32, _mm256_set_m128i, _mm256_storeu_si256, _mm_add_epi32, _mm_and_si128, _mm_cvtsi128_si32, _mm_cvtsi128_si64,
    _mm_packs_epi32, _mm_packus_epi16, _mm_packus_epi32, _mm_set1_epi32, _mm_setr_epi32, _mm_srai_epi32, _mm_unpackhi_epi32, _mm_unpacklo_epi32,
  };
  // SAFETY: Caller guarantees `rem4 * 4` valid rows starting at `row_ptr`/`meta_ptr` and AVX2 via CPUID.
  unsafe {
    let step4 = _mm_set1_epi32(dxdy_q16.wrapping_mul(4));
    let c128 = _mm_set1_epi32(128);
    let c255 = _mm_set1_epi32(255);
    let one_32 = _mm_set1_epi32(1);
    let mut xm_v = _mm_setr_epi32(
      xm_q16,
      xm_q16.wrapping_add(dxdy_q16),
      xm_q16.wrapping_add(dxdy_q16.wrapping_mul(2)),
      xm_q16.wrapping_add(dxdy_q16.wrapping_mul(3)),
    );
    while rem4 > 0 {
      let xm_r = _mm_add_epi32(xm_v, c128);
      let xi_v = _mm_srai_epi32::<16>(xm_r);
      let xi1_v = _mm_add_epi32(xi_v, one_32);
      let pairs256 = _mm256_set_m128i(_mm_unpackhi_epi32(xi_v, xi1_v), _mm_unpacklo_epi32(xi_v, xi1_v));
      let mm = _mm256_loadu_si256(meta_ptr.cast());
      let merged = _mm256_blend_epi32::<0xAA>(_mm256_min_epu32(mm, pairs256), _mm256_max_epu32(mm, pairs256));
      _mm256_storeu_si256(meta_ptr.cast(), merged);

      let frac32 = _mm_and_si128(_mm_srai_epi32::<8>(xm_r), c255);
      let frac16 = _mm_packs_epi32(frac32, frac32);
      let fk = _mm_cvtsi128_si32(_mm_packus_epi16(frac16, frac16)) as u32;
      let xi_k = _mm_cvtsi128_si64(_mm_packus_epi32(xi_v, xi_v)) as u64;

      let f0 = (fk & 0xff) as i16;
      let f1 = ((fk >> 8) & 0xff) as i16;
      let f2 = ((fk >> 16) & 0xff) as i16;
      let f3 = (fk >> 24) as i16;
      if DOWN {
        add_i16_pair_x86(row_ptr.add((xi_k & 0xffff) as usize), 256 - f0, f0);
        add_i16_pair_x86(row_ptr.add(stride + ((xi_k >> 16) & 0xffff) as usize), 256 - f1, f1);
        add_i16_pair_x86(row_ptr.add(stride * 2 + ((xi_k >> 32) & 0xffff) as usize), 256 - f2, f2);
        add_i16_pair_x86(row_ptr.add(stride * 3 + (xi_k >> 48) as usize), 256 - f3, f3);
      } else {
        add_i16_pair_x86(row_ptr.add((xi_k & 0xffff) as usize), f0 - 256, -f0);
        add_i16_pair_x86(row_ptr.add(stride + ((xi_k >> 16) & 0xffff) as usize), f1 - 256, -f1);
        add_i16_pair_x86(row_ptr.add(stride * 2 + ((xi_k >> 32) & 0xffff) as usize), f2 - 256, -f2);
        add_i16_pair_x86(row_ptr.add(stride * 3 + (xi_k >> 48) as usize), f3 - 256, -f3);
      }

      row_ptr = row_ptr.add(stride * 4);
      meta_ptr = meta_ptr.add(4);
      xm_v = _mm_add_epi32(xm_v, step4);
      rem4 -= 1;
    }
  }
}

/// Outlined cold pure-vertical 3+ row in-bounds `Q7.8` `i16` edge deposition on x86_64 AVX2
/// (tail-called from `fill_edge_multirow_inbounds_i16_avx2`, 1 XMM + 5 GPR = zero stack args).
///
/// # Safety
/// Caller must guarantee valid in-bounds multi-row vertical edge and AVX2 via CPUID.
#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn fill_edge_multirow_vert_inbounds_i16_avx2(
  p0x: f32,
  y_packed: u64,
  sign_mask: i32,
  mut row_ptr: *mut i16,
  mut meta_ptr: *mut (u32, u32),
  stride: usize,
) {
  // SAFETY: Caller guarantees valid in-bounds multi-row vertical edge and AVX2 via CPUID.
  unsafe {
    let dy0_fp = (y_packed & 0xffff) as i32;
    let dy_last_fp = ((y_packed >> 16) & 0xffff) as i32;
    let inner_rows = (y_packed >> 32) as usize;
    let xm_fp = (p0x * 256.0 + 0.5).to_int_unchecked::<i32>();
    let xi = (xm_fp >> 8) as usize;
    let frac = xm_fp & 255;
    let xi_u32 = xi as u32;
    let xi1_u32 = (xi + 1) as u32;

    (*meta_ptr).0 = (*meta_ptr).0.min(xi_u32);
    (*meta_ptr).1 = (*meta_ptr).1.max(xi1_u32);
    let r0 = (dy0_fp * frac + 128) >> 8;
    let l0 = dy0_fp - r0;
    add_i16_pair_x86(row_ptr.add(xi), ((l0 ^ sign_mask) - sign_mask) as i16, ((r0 ^ sign_mask) - sign_mask) as i16);
    row_ptr = row_ptr.add(stride);
    meta_ptr = meta_ptr.add(1);

    let left = (((256 - frac) ^ sign_mask) - sign_mask) as i16;
    let right = ((frac ^ sign_mask) - sign_mask) as i16;
    let inner_end = meta_ptr.add(inner_rows);
    if inner_rows >= 4 {
      let done4 = inner_rows & !3;
      let lr_packed = u32::from(left as u16) | (u32::from(right as u16) << 16);
      fill_vert_rows4_avx2(row_ptr, meta_ptr, stride, inner_rows >> 2, xi, lr_packed);
      row_ptr = row_ptr.add(stride * done4);
      meta_ptr = meta_ptr.add(done4);
    }
    while meta_ptr < inner_end {
      (*meta_ptr).0 = (*meta_ptr).0.min(xi_u32);
      (*meta_ptr).1 = (*meta_ptr).1.max(xi1_u32);
      add_i16_pair_x86(row_ptr.add(xi), left, right);
      row_ptr = row_ptr.add(stride);
      meta_ptr = meta_ptr.add(1);
    }

    (*meta_ptr).0 = (*meta_ptr).0.min(xi_u32);
    (*meta_ptr).1 = (*meta_ptr).1.max(xi1_u32);
    let rl = (dy_last_fp * frac + 128) >> 8;
    let ll = dy_last_fp - rl;
    add_i16_pair_x86(row_ptr.add(xi), ((ll ^ sign_mask) - sign_mask) as i16, ((rl ^ sign_mask) - sign_mask) as i16);
  }
}

/// Outlined shallow (`|dxdy| > 1.0`) 3+ row in-bounds `Q7.8` `i16` edge deposition on x86_64 AVX2
/// (tail-called from `fill_edge_multirow_inbounds_i16_avx2`, 4 XMM + 5 GPR = zero stack args).
/// Separating shallow from steep eliminates 6 callee-saved GPR spills and a 0x68 stack frame
/// from the hot steep 3–5 row path.
/// Outlined wide-shallow (`|dxdy| > 3.01`) multi-row interior + bottom-row tail-call helper on
/// x86_64 AVX2: fits all 8 arguments in registers (4 XMM + 4 GPR), hoists `ds_q16`/`ds4`/`d_abs_v`/
/// `half_s256`/`s_24` across all interior rows, and inlines the 4-wide XMM DDA loop to eliminate
/// per-row function calls and XMM register spills/reloads.
///
/// # Safety
/// Caller must guarantee valid in-bounds multi-row edge with `|dxdy| > 3.01` (so every interior row has `x1
/// > x0floor + 3.0`, hence `x1i >= x0i + 4` and `mid_end >= x0i + 3`) and AVX2 via CPUID.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn fill_edge_multirow_shallow_wide_inbounds_i16_avx2(
  p1x: f32,
  mut x: f32,
  dxdy: f32,
  s: f32,
  packed: u64,
  mut row_ptr: *mut i16,
  mut meta_ptr: *mut (u32, u32),
  stride: usize,
) {
  // `stride == w + 1`, so `x_hi == w - 1.0` exactly (`w < 16384`); drift-guard bound.
  let x_hi = stride.saturating_sub(2) as f32;
  use core::arch::x86_64::{
    _mm_add_epi16, _mm_add_epi32, _mm_alignr_epi8, _mm_extract_epi16, _mm_loadl_epi64, _mm_min_epi16, _mm_packs_epi32, _mm_set1_epi16, _mm_set1_epi32, _mm_setr_epi32, _mm_srai_epi32,
    _mm_storel_epi64, _mm_sub_epi16, _mm_xor_si128,
  };
  // SAFETY: Caller guarantees valid in-bounds multi-row edge with `|dxdy| > 3.01` (so every
  // interior row has `x1 > x0floor + 3.0`, hence `x1i >= x0i + 4` and `mid_end >= x0i + 3`)
  // and AVX2 via CPUID.
  unsafe {
    let dy_last_fp = (packed & 0xffff) as i32;
    let inner_rows = ((packed >> 16) & 0xffff) as usize;
    let sign_mask = (packed >> 32) as u32 as i32;
    let sign_v = _mm_set1_epi16(sign_mask as i16);
    let inner_end = meta_ptr.add(inner_rows);
    let half_s256 = 128.0 * s;
    let s_24 = s * 16_777_216.0; // exact `256.0 * s * 65536.0` (power-of-2 exponent shift)
    let ds_q16 = (s_24 + 0.5).to_int_unchecked::<i32>().max(0);
    let ds4 = _mm_set1_epi32(ds_q16 * 4);
    let d_abs_v = _mm_set1_epi16(256);

    #[inline(always)]
    fn apply_sign(mag: i32, sign_mask: i32) -> i16 {
      ((mag ^ sign_mask) - sign_mask) as i16
    }

    macro_rules! wide_inner_loop_avx2 {
      ($is_pos:expr) => {
        while meta_ptr < inner_end {
          // Drift guard: keeps `x0, x1 ∈ [0.5, w - 1]` for any `w, h`.
          let xnext = clamp_x(x + dxdy, 0.5, x_hi);
          let (x0, x1) = if $is_pos { (x, xnext) } else { (xnext, x) };
          let x0floor = floor_nonneg_fast::<true>(x0);
          let x0i = x0.to_int_unchecked::<i32>() as usize;
          let (x1i, x1ceil) = ceil_clamped_nonneg_avx2(x1);
          (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
          (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
          let x0f = x0 - x0floor;
          let omt = 1.0 - x0f;
          let x1f = x1 - x1ceil + 1.0;
          let q0 = (half_s256 * omt * omt + 0.5).to_int_unchecked::<i32>().max(0).min(256);
          let mut acc_q16 = (s_24 * (1.5 - x0f) + 32768.0).to_int_unchecked::<i32>();
          let q1 = (acc_q16 >> 16).max(q0).min(256);
          acc_q16 = acc_q16.max(q1 << 16);
          let mid_end = x1i - 1;
          add_i16_pair_x86(row_ptr.add(x0i), apply_sign(q0, sign_mask), apply_sign(q1 - q0, sign_mask));
          let mut c = x0i + 2;
          let mut q_prev = q1;
          if c + 4 <= mid_end {
            let mut a4 = _mm_setr_epi32(acc_q16 + ds_q16, acc_q16 + 2 * ds_q16, acc_q16 + 3 * ds_q16, acc_q16 + 4 * ds_q16);
            let mut prev_v = _mm_set1_epi16(q_prev as i16);
            while c + 4 <= mid_end {
              let sh = _mm_srai_epi32::<16>(a4);
              let q4 = _mm_min_epi16(_mm_packs_epi32(sh, sh), d_abs_v);
              let deltas = _mm_sub_epi16(q4, _mm_alignr_epi8::<14>(q4, prev_v));
              let signed_deltas = _mm_sub_epi16(_mm_xor_si128(deltas, sign_v), sign_v);
              let p = row_ptr.add(c).cast();
              _mm_storel_epi64(p, _mm_add_epi16(_mm_loadl_epi64(p), signed_deltas));
              prev_v = q4;
              a4 = _mm_add_epi32(a4, ds4);
              acc_q16 += ds_q16 * 4;
              c += 4;
            }
            q_prev = (_mm_extract_epi16::<3>(prev_v) as i16) as i32;
          }
          while c < mid_end {
            acc_q16 += ds_q16;
            let q_cur = (acc_q16 >> 16).min(256);
            let pc = row_ptr.add(c);
            *pc = (*pc).wrapping_add(apply_sign(q_cur - q_prev, sign_mask));
            q_prev = q_cur;
            c += 1;
          }
          let q_last = (256.0 - half_s256 * x1f * x1f + 0.5).to_int_unchecked::<i32>().max(q_prev).min(256);
          add_i16_pair_x86(row_ptr.add(mid_end), apply_sign(q_last - q_prev, sign_mask), apply_sign(256 - q_last, sign_mask));
          x = xnext;
          row_ptr = row_ptr.add(stride);
          meta_ptr = meta_ptr.add(1);
        }
      };
    }

    if dxdy > 0.0 {
      wide_inner_loop_avx2!(true);
    } else {
      wide_inner_loop_avx2!(false);
    }
    draw_line_row_inbounds_i16_avx2(row_ptr, &mut *meta_ptr, x, p1x, dy_last_fp, sign_mask);
  }
}

/// # Safety
/// Caller must guarantee valid in-bounds multi-row edge with `|dxdy| > 1.0` and AVX2 via CPUID.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn fill_edge_multirow_shallow_inbounds_i16_avx2(
  p0x: f32,
  p1x: f32,
  mut x: f32,
  dxdy: f32,
  y_packed: u64,
  sign_mask: i32,
  mut row_ptr: *mut i16,
  mut meta_ptr: *mut (u32, u32),
  stride: usize,
) {
  // `stride == w + 1`, so `x_hi == w - 1.0` exactly (`w < 16384`); drift-guard bound.
  let x_hi = stride.saturating_sub(2) as f32;
  // SAFETY: Caller guarantees valid in-bounds multi-row edge with `|dxdy| > 1.0` and AVX2 via CPUID.
  unsafe {
    let down = sign_mask == 0;
    let dy0_fp = (y_packed & 0xffff) as i32;
    let dy_last_fp = ((y_packed >> 16) & 0xffff) as i32;
    let inner_rows = (y_packed >> 32) as usize;
    draw_line_row_inbounds_i16_avx2(row_ptr, &mut *meta_ptr, p0x, x, dy0_fp, sign_mask);
    row_ptr = row_ptr.add(stride);
    meta_ptr = meta_ptr.add(1);
    let abs_dxdy = dxdy.abs();
    let s = 1.0 / abs_dxdy;
    if abs_dxdy > 3.01 {
      let packed = (dy_last_fp as u64) | ((inner_rows as u64) << 16) | (u64::from(sign_mask as u32) << 32);
      fill_edge_multirow_shallow_wide_inbounds_i16_avx2(p1x, x, dxdy, s, packed, row_ptr, meta_ptr, stride);
      return;
    }
    let inner_end = meta_ptr.add(inner_rows);
    let half_s = 0.5 * s;
    let s256 = 256.0 * s;
    let half_s256 = 128.0 * s;
    macro_rules! shallow_34_leaf_loop_avx2 {
      ($is_pos:expr) => {
        while meta_ptr < inner_end {
          // Drift guard: keeps `x0, x1 ∈ [0.5, w - 1]` for any `w, h`.
          let xnext = clamp_x(x + dxdy, 0.5, x_hi);
          let (x0, x1) = if $is_pos { (x, xnext) } else { (xnext, x) };
          let x0floor = floor_nonneg_fast::<true>(x0);
          let x0i = x0.to_int_unchecked::<i32>() as usize;
          if x1 <= x0floor + 2.0 {
            let x1i = x0i + 2;
            (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
            (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
            let omt = (x0floor + 1.0) - x0;
            let x1f = x1 - (x0floor + 1.0);
            let q0 = (half_s256 * omt * omt + 0.5).to_int_unchecked::<i32>();
            let q2 = (half_s256 * x1f * x1f + 0.5).to_int_unchecked::<i32>();
            let q1 = 256 - q0 - q2;
            let p0 = row_ptr.add(x0i);
            add_i16_pair_x86(p0, ((q0 ^ sign_mask) - sign_mask) as i16, ((q1 ^ sign_mask) - sign_mask) as i16);
            *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
          } else {
            let x1i = x0i + 3;
            (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
            (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
            let x0f = x0 - x0floor;
            let omt = 1.0 - x0f;
            let x1f = x1 - (x0floor + 2.0);
            let q0 = (half_s256 * omt * omt + 0.5).to_int_unchecked::<i32>();
            let q1 = (s256 * (1.5 - x0f) + 0.5).to_int_unchecked::<i32>();
            let q3 = (half_s256 * x1f * x1f + 0.5).to_int_unchecked::<i32>();
            let q2 = 256 - q1 - q3;
            let p0 = row_ptr.add(x0i);
            add_i16_pair_x86(p0, ((q0 ^ sign_mask) - sign_mask) as i16, (((q1 - q0) ^ sign_mask) - sign_mask) as i16);
            add_i16_pair_x86(p0.add(2), ((q2 ^ sign_mask) - sign_mask) as i16, ((q3 ^ sign_mask) - sign_mask) as i16);
          }
          x = xnext;
          row_ptr = row_ptr.add(stride);
          meta_ptr = meta_ptr.add(1);
        }
      };
    }
    macro_rules! shallow_inner_loop_avx2 {
      ($is_pos:expr) => {
        while meta_ptr < inner_end {
          // Drift guard: keeps `x0, x1 ∈ [0.5, w - 1]` for any `w, h`.
          let xnext = clamp_x(x + dxdy, 0.5, x_hi);
          let (x0, x1) = if $is_pos { (x, xnext) } else { (xnext, x) };
          let x0floor = floor_nonneg_fast::<true>(x0);
          let x0i = x0.to_int_unchecked::<i32>() as usize;
          if x1 <= x0floor + 2.0 {
            let x1i = x0i + 2;
            (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
            (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
            let omt = (x0floor + 1.0) - x0;
            let x1f = x1 - (x0floor + 1.0);
            let q0 = (half_s256 * omt * omt + 0.5).to_int_unchecked::<i32>();
            let q2 = (half_s256 * x1f * x1f + 0.5).to_int_unchecked::<i32>();
            let q1 = 256 - q0 - q2;
            let p0 = row_ptr.add(x0i);
            add_i16_pair_x86(p0, ((q0 ^ sign_mask) - sign_mask) as i16, ((q1 ^ sign_mask) - sign_mask) as i16);
            *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
          } else if x1 <= x0floor + 3.0 {
            let x1i = x0i + 3;
            (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
            (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
            let x0f = x0 - x0floor;
            let omt = 1.0 - x0f;
            let x1f = x1 - (x0floor + 2.0);
            let q0 = (half_s256 * omt * omt + 0.5).to_int_unchecked::<i32>();
            let q1 = (s256 * (1.5 - x0f) + 0.5).to_int_unchecked::<i32>();
            let q3 = (half_s256 * x1f * x1f + 0.5).to_int_unchecked::<i32>();
            let q2 = 256 - q1 - q3;
            let p0 = row_ptr.add(x0i);
            add_i16_pair_x86(p0, ((q0 ^ sign_mask) - sign_mask) as i16, (((q1 - q0) ^ sign_mask) - sign_mask) as i16);
            add_i16_pair_x86(p0.add(2), ((q2 ^ sign_mask) - sign_mask) as i16, ((q3 ^ sign_mask) - sign_mask) as i16);
          } else {
            let (x1i, x1ceil) = ceil_clamped_nonneg_avx2(x1);
            (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
            (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
            draw_line_row_wide_i16_preinv_avx2(row_ptr, x0i, x1i, x0, x0floor, x1, x1ceil, 256, down, s, half_s);
          }
          x = xnext;
          row_ptr = row_ptr.add(stride);
          meta_ptr = meta_ptr.add(1);
        }
      };
    }
    if abs_dxdy < 1.99 {
      if dxdy > 0.0 {
        shallow_34_leaf_loop_avx2!(true);
      } else {
        shallow_34_leaf_loop_avx2!(false);
      }
    } else if dxdy > 0.0 {
      shallow_inner_loop_avx2!(true);
    } else {
      shallow_inner_loop_avx2!(false);
    }
    draw_line_row_inbounds_i16_avx2(row_ptr, &mut *meta_ptr, x, p1x, dy_last_fp, sign_mask);
  }
}

/// Outlined 4+ interior-row (`inner_rows >= 4`) steep tail-call helper on x86_64 AVX2
/// (1 XMM + 6 GPR = zero stack args), allowing `fill_edge_multirow_inbounds_i16_avx2` to
/// be a 100% leaf function (zero stack frame, minimal callee-saved regs) on common 3–5 row edges.
///
/// # Safety
/// Caller must guarantee `inner_rows >= 4`, valid in-bounds rows, and AVX2 via CPUID.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn fill_edge_multirow_steep_long_avx2(
  p1x: f32,
  mut xm_q16: i32,
  dxdy_q16: i32,
  packed: u64,
  mut row_ptr: *mut i16,
  mut meta_ptr: *mut (u32, u32),
  stride: usize,
) {
  // SAFETY: Caller guarantees `inner_rows >= 4`, valid in-bounds rows, and AVX2 via CPUID.
  unsafe {
    let dy_last_fp = (packed & 0xffff) as i32;
    let inner_rows = ((packed >> 16) & 0xffff) as usize;
    let sign_mask = (packed >> 32) as u32 as i32;
    let down = sign_mask == 0;
    let inner_end = meta_ptr.add(inner_rows);
    let done4 = inner_rows & !3;
    if down {
      fill_steep_rows4_avx2::<true>(row_ptr, meta_ptr, stride, inner_rows >> 2, xm_q16, dxdy_q16);
    } else {
      fill_steep_rows4_avx2::<false>(row_ptr, meta_ptr, stride, inner_rows >> 2, xm_q16, dxdy_q16);
    }
    row_ptr = row_ptr.add(stride * done4);
    meta_ptr = meta_ptr.add(done4);
    xm_q16 = xm_q16.wrapping_add((done4 as i32).wrapping_mul(dxdy_q16));
    if down {
      while meta_ptr < inner_end {
        let xm_r = xm_q16 + 128;
        let xi = (xm_r >> 16) as usize;
        let frac = ((xm_r >> 8) & 255) as i16;
        (*meta_ptr).0 = (*meta_ptr).0.min(xi as u32);
        (*meta_ptr).1 = (*meta_ptr).1.max((xi + 1) as u32);
        add_i16_pair_x86(row_ptr.add(xi), 256 - frac, frac);
        xm_q16 = xm_q16.wrapping_add(dxdy_q16);
        row_ptr = row_ptr.add(stride);
        meta_ptr = meta_ptr.add(1);
      }
    } else {
      while meta_ptr < inner_end {
        let xm_r = xm_q16 + 128;
        let xi = (xm_r >> 16) as usize;
        let frac = ((xm_r >> 8) & 255) as i16;
        (*meta_ptr).0 = (*meta_ptr).0.min(xi as u32);
        (*meta_ptr).1 = (*meta_ptr).1.max((xi + 1) as u32);
        add_i16_pair_x86(row_ptr.add(xi), frac - 256, -frac);
        xm_q16 = xm_q16.wrapping_add(dxdy_q16);
        row_ptr = row_ptr.add(stride);
        meta_ptr = meta_ptr.add(1);
      }
    }
    let xm_bot_fp = (((xm_q16 - (dxdy_q16 >> 1)) as f32) * (1.0 / 512.0) + p1x * 128.0 + 0.5).to_int_unchecked::<i32>();
    let xi_b = (xm_bot_fp >> 8) as usize;
    let frac_b = xm_bot_fp & 255;
    (*meta_ptr).0 = (*meta_ptr).0.min(xi_b as u32);
    (*meta_ptr).1 = (*meta_ptr).1.max((xi_b + 1) as u32);
    let rb = (dy_last_fp * frac_b + 128) >> 8;
    let lb = dy_last_fp - rb;
    add_i16_pair_x86(row_ptr.add(xi_b), ((lb ^ sign_mask) - sign_mask) as i16, ((rb ^ sign_mask) - sign_mask) as i16);
  }
}

/// Outlined 3+ row in-bounds `Q7.8` `i16` edge deposition on x86_64 AVX2: fits all 8
/// arguments in registers (2 XMM + 6 GPR, zero stack args) and tail-calls vertical,
/// shallow, and `inner_rows >= 4` helpers so the hot 3–5 row steep path is a 100% leaf
/// function (zero stack frame, zero YMM state / zero `vzeroupper`).
///
/// # Safety
/// Caller must guarantee `0 <= p0y_fp < p1y_fp <= h << 8`, `p1y_fp > ((p0y_fp & !255) + 512)`, `0.5 <= p0x,
/// p1x <= w - 1.0`, `meta_ptr` points to `rows[y_start]`, `row_ptr` points to `y_start * stride`, and AVX2
/// is verified via CPUID. Note `y_end = (p1y_fp + 255) >> 8 >= y_start + 3`, so `dy_last_fp = p1y_fp -
/// ((y_end - 1) << 8)` is strictly in `1..=256`.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn fill_edge_multirow_inbounds_i16_avx2(
  p0x: f32,
  p1x: f32,
  p0y_fp: i32,
  p1y_fp: i32,
  sign_mask: i32,
  mut row_ptr: *mut i16,
  mut meta_ptr: *mut (u32, u32),
  stride: usize,
) {
  // `stride == w + 1`, so `x_hi == w - 1.0` exactly (`w < 16384`); drift-guard bound.
  let x_hi = stride.saturating_sub(2) as f32;
  use core::arch::x86_64::{_mm_cvtss_si32, _mm_set_ss};
  // SAFETY: Caller guarantees `0 <= p0y_fp < p1y_fp <= h << 8`, `p1y_fp > ((p0y_fp & !255) + 512)`,
  // `0.5 <= p0x, p1x <= w - 1.0`, `meta_ptr` points to `rows[y_start]`, `row_ptr` points to `y_start * stride`,
  // and AVX2 is verified via CPUID. Note `y_end = (p1y_fp + 255) >> 8 >= y_start + 3`, so
  // `dy_last_fp = p1y_fp - ((y_end - 1) << 8)` is strictly in `1..=256`.
  unsafe {
    let down = sign_mask == 0;
    let y_start = (p0y_fp >> 8) as usize;
    let y_end = ((p1y_fp + 255) >> 8) as usize;
    let y_mid1_fp = (p0y_fp & !255) + 256;
    let dy0_fp = y_mid1_fp - p0y_fp;
    let dy_last_fp = p1y_fp - (((y_end - 1) as i32) << 8);
    let inner_rows = y_end - y_start - 2;

    if p0x == p1x {
      let y_packed = (dy0_fp as u64) | ((dy_last_fp as u64) << 16) | ((inner_rows as u64) << 32);
      fill_edge_multirow_vert_inbounds_i16_avx2(p0x, y_packed, sign_mask, row_ptr, meta_ptr, stride);
      return;
    }

    let dy_tot_i32 = p1y_fp - p0y_fp;
    let dy_tot = dy_tot_i32 as usize;
    let scale_256 = if dy_tot <= 2048 {
      // SAFETY: `p1y_fp > p0y_fp` and `dy_tot <= 2048 < INV_DY_FP_256.len()`.
      *INV_DY_FP_256.get_unchecked(dy_tot)
    } else {
      256.0 / (dy_tot_i32 as f32)
    };
    let dxdy = (p1x - p0x) * scale_256;
    let x = clamp_x(p0x + dxdy * ((dy0_fp as f32) * (1.0 / 256.0)), 0.5, x_hi);
    if dxdy.abs() > 1.0 {
      let y_packed = (dy0_fp as u64) | ((dy_last_fp as u64) << 16) | ((inner_rows as u64) << 32);
      fill_edge_multirow_shallow_inbounds_i16_avx2(p0x, p1x, x, dxdy, y_packed, sign_mask, row_ptr, meta_ptr, stride);
      return;
    }

    draw_line_row_inbounds_i16_le1(row_ptr, &mut *meta_ptr, p0x, x, dy0_fp, sign_mask);
    row_ptr = row_ptr.add(stride);
    meta_ptr = meta_ptr.add(1);
    let mut xm_q16 = ((x + 0.5 * dxdy) * 65536.0 + 0.5).to_int_unchecked::<i32>();
    // `|dxdy| <= 1.0`, so `dxdy * 65536.0` is finite in `[-65536.0, 65536.0]`; single `vcvtss2si`.
    let dxdy_q16 = _mm_cvtss_si32(_mm_set_ss(dxdy * 65536.0));
    if inner_rows >= 4 {
      let packed = (dy_last_fp as u64) | ((inner_rows as u64) << 16) | (u64::from(sign_mask as u32) << 32);
      fill_edge_multirow_steep_long_avx2(p1x, xm_q16, dxdy_q16, packed, row_ptr, meta_ptr, stride);
      return;
    }
    let inner_end = meta_ptr.add(inner_rows);
    if down {
      while meta_ptr < inner_end {
        let xm_r = xm_q16 + 128;
        let xi = (xm_r >> 16) as usize;
        let frac = ((xm_r >> 8) & 255) as i16;
        (*meta_ptr).0 = (*meta_ptr).0.min(xi as u32);
        (*meta_ptr).1 = (*meta_ptr).1.max((xi + 1) as u32);
        add_i16_pair_x86(row_ptr.add(xi), 256 - frac, frac);
        xm_q16 = xm_q16.wrapping_add(dxdy_q16);
        row_ptr = row_ptr.add(stride);
        meta_ptr = meta_ptr.add(1);
      }
    } else {
      while meta_ptr < inner_end {
        let xm_r = xm_q16 + 128;
        let xi = (xm_r >> 16) as usize;
        let frac = ((xm_r >> 8) & 255) as i16;
        (*meta_ptr).0 = (*meta_ptr).0.min(xi as u32);
        (*meta_ptr).1 = (*meta_ptr).1.max((xi + 1) as u32);
        add_i16_pair_x86(row_ptr.add(xi), frac - 256, -frac);
        xm_q16 = xm_q16.wrapping_add(dxdy_q16);
        row_ptr = row_ptr.add(stride);
        meta_ptr = meta_ptr.add(1);
      }
    }
    // Exact IEEE-754 power-of-2 distribution: `((xm_q16 - (dxdy_q16 >> 1)) * 2^-16 + p1x) * 2^7`.
    let xm_bot_fp = (((xm_q16 - (dxdy_q16 >> 1)) as f32) * (1.0 / 512.0) + p1x * 128.0 + 0.5).to_int_unchecked::<i32>();
    let xi_b = (xm_bot_fp >> 8) as usize;
    let frac_b = xm_bot_fp & 255;
    (*meta_ptr).0 = (*meta_ptr).0.min(xi_b as u32);
    (*meta_ptr).1 = (*meta_ptr).1.max((xi_b + 1) as u32);
    let rb = (dy_last_fp * frac_b + 128) >> 8;
    let lb = dy_last_fp - rb;
    add_i16_pair_x86(row_ptr.add(xi_b), ((lb ^ sign_mask) - sign_mask) as i16, ((rb ^ sign_mask) - sign_mask) as i16);
  }
}

/// Outlined single-edge helper for the closing edge of `fill_contour_inbounds_i16_avx2`,
/// keeping the main loop's hot body compact (~1 KB) with a single copy of 1-row/2-row deposition.
///
/// # Safety
/// Caller must guarantee `dy_raw == ny_fp - py_fp != 0`, `0 <= py_fp, ny_fp <= h << 8`, `0.5 <= px, nx <= w
/// - 1.0`, and AVX2 via CPUID.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn deposit_closing_edge_inbounds_i16_avx2(
  px: f32,
  py_fp: i32,
  nx: f32,
  ny_fp: i32,
  dy_raw: i32,
  acc_ptr: *mut i16,
  rows_ptr: *mut (u32, u32),
  stride: usize,
) {
  // `stride == w + 1`, so `x_hi == w - 1.0` exactly (`w < 16384`); drift-guard bound.
  let x_hi = stride.saturating_sub(2) as f32;
  // SAFETY: Caller guarantees `dy_raw == ny_fp - py_fp != 0`, `0 <= py_fp, ny_fp <= h << 8`,
  // `0.5 <= px, nx <= w - 1.0`, and AVX2 via CPUID.
  unsafe {
    let sign_mask = dy_raw >> 31;
    let down = dy_raw > 0;
    let (p0x, p0y_fp, p1x, p1y_fp) = if down { (px, py_fp, nx, ny_fp) } else { (nx, ny_fp, px, py_fp) };
    let y_start = (p0y_fp >> 8) as usize;
    let y_mid1_fp = ((y_start + 1) as i32) << 8;
    let row_ptr = acc_ptr.add(y_start * stride);
    let meta_ptr = rows_ptr.add(y_start);
    if p1y_fp <= y_mid1_fp {
      draw_line_row_inbounds_i16_avx2(row_ptr, &mut *meta_ptr, p0x, p1x, p1y_fp - p0y_fp, sign_mask);
    } else if p1y_fp <= y_mid1_fp + 256 {
      let dy0_fp = y_mid1_fp - p0y_fp;
      let dy1_fp = p1y_fp - y_mid1_fp;
      let dy_tot = (p1y_fp - p0y_fp) as usize;
      // SAFETY: `1 <= dy0_fp <= 256`, `1 <= dy1_fp <= 256`, so `2 <= dy_tot <= 512 < INV_DY_FP.len()`.
      let inv_dy = *INV_DY_FP.get_unchecked(dy_tot);
      let dx = p1x - p0x;
      let x_mid = clamp_x(p0x + dx * ((dy0_fp as f32) * inv_dy), 0.5, x_hi);
      if dx.abs() <= 1.0 {
        draw_line_row_inbounds_i16_le1(row_ptr, &mut *meta_ptr, p0x, x_mid, dy0_fp, sign_mask);
        draw_line_row_inbounds_i16_le1(row_ptr.add(stride), &mut *meta_ptr.add(1), x_mid, p1x, dy1_fp, sign_mask);
      } else {
        draw_line_row_inbounds_i16_avx2(row_ptr, &mut *meta_ptr, p0x, x_mid, dy0_fp, sign_mask);
        draw_line_row_inbounds_i16_avx2(row_ptr.add(stride), &mut *meta_ptr.add(1), x_mid, p1x, dy1_fp, sign_mask);
      }
    } else {
      fill_edge_multirow_inbounds_i16_avx2(p0x, p1x, p0y_fp, p1y_fp, sign_mask, row_ptr, meta_ptr, stride);
    }
  }
}

/// In-bounds `Q7.8` `i16` contour edge deposition on x86_64 AVX2: compact 128-bit-only
/// hot loop for 1-row and 2-row edges (zero YMM state, zero `vzeroupper`), zero endpoint
/// ordering on 1-row edges, and separated closing edge (zero `done`/spill overhead).
///
/// # Safety
/// Caller must guarantee `len >= 3`, all points are finite in `[0.5, w-1] × [0, h]`, `w, h < 16384`,
/// `rows_ptr` has `>= h` entries, `acc_ptr` has `>= stride * h + 1` entries, and AVX2 is verified via
/// CPUID. Every non-horizontal edge satisfies `0 <= p0y_fp < p1y_fp <= h << 8`.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn fill_contour_inbounds_i16_avx2<const HAS_TX: bool>(
  pts: &[crate::math::Vec2],
  tx: f32,
  ty: f32,
  acc_ptr: *mut i16,
  rows_ptr: *mut (u32, u32),
  stride: usize,
  _h: usize,
) {
  // `stride == w + 1`, so `x_hi == w - 1.0` exactly (`w < 16384`); drift-guard bound.
  let x_hi = stride.saturating_sub(2) as f32;
  let len = pts.len();
  // SAFETY: Caller guarantees `len >= 3`, all points are finite in `[0.5, w-1] × [0, h]`,
  // `w, h < 16384`, `rows_ptr` has `>= h` entries, `acc_ptr` has `>= stride * h + 1` entries,
  // and AVX2 is verified via CPUID. Every non-horizontal edge satisfies `0 <= p0y_fp < p1y_fp <= h << 8`.
  unsafe {
    let base_pt = pts.as_ptr();
    let f0 = *base_pt;
    let f0x = if HAS_TX { f0.x + tx } else { f0.x };
    let f0y = if HAS_TX { f0.y + ty } else { f0.y };
    let f0y_fp = (f0y * 256.0 + 0.5).to_int_unchecked::<i32>();
    let mut px = f0x;
    let mut py_fp = f0y_fp;
    let mut p_cur = base_pt.add(1);
    let p_end = base_pt.add(len);

    while p_cur < p_end {
      let pt = *p_cur;
      p_cur = p_cur.add(1);
      let nx = if HAS_TX { pt.x + tx } else { pt.x };
      let ny = if HAS_TX { pt.y + ty } else { pt.y };
      let ny_fp = (ny * 256.0 + 0.5).to_int_unchecked::<i32>();
      let dy_raw = ny_fp - py_fp;
      if dy_raw != 0 {
        let sign_mask = dy_raw >> 31;
        let down = dy_raw > 0;
        let p0y_fp = if down { py_fp } else { ny_fp };
        let p1y_fp = if down { ny_fp } else { py_fp };
        let y_start = (p0y_fp >> 8) as usize;
        let y_mid1_fp = ((y_start + 1) as i32) << 8;
        let row_ptr = acc_ptr.add(y_start * stride);
        let meta_ptr = rows_ptr.add(y_start);
        if p1y_fp <= y_mid1_fp {
          // Single-row deposition is symmetric in `(px, nx)`: skip endpoint ordering completely.
          draw_line_row_inbounds_i16_avx2(row_ptr, &mut *meta_ptr, px, nx, p1y_fp - p0y_fp, sign_mask);
        } else {
          let (p0x, p1x) = if down { (px, nx) } else { (nx, px) };
          if p1y_fp <= y_mid1_fp + 256 {
            let dy0_fp = y_mid1_fp - p0y_fp;
            let dy1_fp = p1y_fp - y_mid1_fp;
            let dy_tot = (p1y_fp - p0y_fp) as usize;
            // SAFETY: `1 <= dy0_fp <= 256`, `1 <= dy1_fp <= 256`, so `2 <= dy_tot <= 512 < INV_DY_FP.len()`.
            let inv_dy = *INV_DY_FP.get_unchecked(dy_tot);
            let dx = p1x - p0x;
            let x_mid = clamp_x(p0x + dx * ((dy0_fp as f32) * inv_dy), 0.5, x_hi);
            if dx.abs() <= 1.0 {
              draw_line_row_inbounds_i16_le1(row_ptr, &mut *meta_ptr, p0x, x_mid, dy0_fp, sign_mask);
              draw_line_row_inbounds_i16_le1(row_ptr.add(stride), &mut *meta_ptr.add(1), x_mid, p1x, dy1_fp, sign_mask);
            } else {
              draw_line_row_inbounds_i16_avx2(row_ptr, &mut *meta_ptr, p0x, x_mid, dy0_fp, sign_mask);
              draw_line_row_inbounds_i16_avx2(row_ptr.add(stride), &mut *meta_ptr.add(1), x_mid, p1x, dy1_fp, sign_mask);
            }
          } else {
            fill_edge_multirow_inbounds_i16_avx2(p0x, p1x, p0y_fp, p1y_fp, sign_mask, row_ptr, meta_ptr, stride);
          }
        }
      }
      px = nx;
      py_fp = ny_fp;
    }

    let dy_close = f0y_fp - py_fp;
    if dy_close != 0 {
      deposit_closing_edge_inbounds_i16_avx2(px, py_fp, f0x, f0y_fp, dy_close, acc_ptr, rows_ptr, stride);
    }
  }
}

/// 32-wide AVX-512BW `Q7.8` `i16` NonZero+AA row sweep with 128-pixel zero-delta skipping.
///
/// # Safety
/// The CPU must support `avx2,avx512f,avx512bw,avx512dq,avx512vl` (callers check
/// `crate::simd::use_avx2()`/`use_avx512()`). Bounds are derived from the slices (`n =
/// row.len().min(cov.len())`), so there is no other precondition.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn sweep_row_nz_aa_i16_avx512(row: &mut [i16], cov: &mut [u8]) {
  use core::arch::x86_64::{
    _mm256_extracti128_si256, _mm256_set1_epi8, _mm256_storeu_si256, _mm512_abs_epi16, _mm512_add_epi16, _mm512_bslli_epi128, _mm512_castsi512_si256, _mm512_cvtusepi16_epi8,
    _mm512_loadu_si512, _mm512_maskz_permutexvar_epi16, _mm512_or_si512, _mm512_permutexvar_epi16, _mm512_set1_epi16, _mm512_setr_epi64, _mm512_setzero_si512, _mm512_storeu_si512,
    _mm512_test_epi64_mask, _mm_extract_epi16, _mm256_castsi256_si128,
  };
  let n = row.len().min(cov.len());
  let row_ptr = row.as_mut_ptr();
  let cov_ptr = cov.as_mut_ptr();
  let zero512 = _mm512_setzero_si512();
  let idx_02 = _mm512_setr_epi64(
    0,
    0,
    0x0007_0007_0007_0007,
    0x0007_0007_0007_0007,
    0,
    0,
    0x0017_0017_0017_0017,
    0x0017_0017_0017_0017,
  );
  let idx_15 = _mm512_set1_epi16(15);
  let idx_31 = _mm512_set1_epi16(31);
  let mut sum_v = zero512;
  let mut cur_cov_v = _mm256_set1_epi8(0);
  let mut i = 0usize;
  // SAFETY: `i + 32 <= n <= row.len().min(cov.len())` inside loop; AVX-512BW verified by caller.
  unsafe {
    while i + 32 <= n {
      let p = row_ptr.add(i).cast();
      let d = _mm512_loadu_si512(p);
      if _mm512_test_epi64_mask(d, d) == 0 {
        _mm256_storeu_si256(cov_ptr.add(i).cast(), cur_cov_v);
        i += 32;
        while i + 128 <= n {
          let q = row_ptr.add(i);
          let z0 = _mm512_or_si512(_mm512_loadu_si512(q.cast()), _mm512_loadu_si512(q.add(32).cast()));
          let z1 = _mm512_or_si512(_mm512_loadu_si512(q.add(64).cast()), _mm512_loadu_si512(q.add(96).cast()));
          let z = _mm512_or_si512(z0, z1);
          if _mm512_test_epi64_mask(z, z) != 0 {
            break;
          }
          _mm256_storeu_si256(cov_ptr.add(i).cast(), cur_cov_v);
          _mm256_storeu_si256(cov_ptr.add(i + 32).cast(), cur_cov_v);
          _mm256_storeu_si256(cov_ptr.add(i + 64).cast(), cur_cov_v);
          _mm256_storeu_si256(cov_ptr.add(i + 96).cast(), cur_cov_v);
          i += 128;
        }
        continue;
      }
      _mm512_storeu_si512(p, zero512);
      let t1 = _mm512_add_epi16(d, _mm512_bslli_epi128::<2>(d));
      let t2 = _mm512_add_epi16(t1, _mm512_bslli_epi128::<4>(t1));
      let t3 = _mm512_add_epi16(t2, _mm512_bslli_epi128::<8>(t2));
      let t4 = _mm512_add_epi16(t3, _mm512_maskz_permutexvar_epi16(0xFF00_FF00, idx_02, t3));
      let t5 = _mm512_add_epi16(t4, _mm512_maskz_permutexvar_epi16(0xFFFF_0000, idx_15, t4));
      let sv = _mm512_add_epi16(sum_v, t5);
      sum_v = _mm512_permutexvar_epi16(idx_31, sv);
      let q32 = _mm512_cvtusepi16_epi8(_mm512_abs_epi16(sv));
      _mm256_storeu_si256(cov_ptr.add(i).cast(), q32);
      let q_hi = _mm256_extracti128_si256::<1>(q32);
      let last_c = (_mm_extract_epi16::<7>(q_hi) >> 8) as i8;
      cur_cov_v = _mm256_set1_epi8(last_c);
      i += 32;
    }
    let mut sum = (_mm_extract_epi16::<0>(_mm256_castsi256_si128(_mm512_castsi512_si256(sum_v))) as i16) as i32;
    while i < n {
      let p = row_ptr.add(i);
      let delta = *p as i32;
      *p = 0;
      sum += delta;
      *cov_ptr.add(i) = sum.abs().min(255) as u8;
      i += 1;
    }
  }
}

/// 16-wide AVX2 `Q7.8` `i16` NonZero+AA row sweep with 64-pixel zero-delta skipping.
///
/// # Safety
/// The CPU must support `avx2` (callers check `crate::simd::use_avx2()`/`use_avx512()`). Bounds are derived
/// from the slices (`n = row.len().min(cov.len())`), so there is no other precondition.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn sweep_row_nz_aa_i16_avx2(row: &mut [i16], cov: &mut [u8]) {
  use core::arch::x86_64::{
    _mm256_abs_epi16, _mm256_add_epi16, _mm256_broadcastw_epi16, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_or_si256, _mm256_set_m128i, _mm256_setzero_si256,
    _mm256_slli_si256, _mm256_storeu_si256, _mm256_testz_si256, _mm_broadcastw_epi16, _mm_extract_epi16, _mm_packus_epi16, _mm_set1_epi8, _mm_setzero_si128, _mm_srli_si128, _mm_storeu_si128,
  };
  let n = row.len().min(cov.len());
  let row_ptr = row.as_mut_ptr();
  let cov_ptr = cov.as_mut_ptr();
  let zero256 = _mm256_setzero_si256();
  let zero128 = _mm_setzero_si128();
  let mut sum_v = zero256;
  let mut cur_cov_v = zero128;
  let mut i = 0usize;
  // SAFETY: `i + 16 <= n <= row.len().min(cov.len())` inside loop; AVX2 verified by caller.
  unsafe {
    while i + 16 <= n {
      let p = row_ptr.add(i).cast();
      let d = _mm256_loadu_si256(p);
      if _mm256_testz_si256(d, d) != 0 {
        _mm_storeu_si128(cov_ptr.add(i).cast(), cur_cov_v);
        i += 16;
        while i + 64 <= n {
          let q = row_ptr.add(i);
          let z0 = _mm256_or_si256(_mm256_loadu_si256(q.cast()), _mm256_loadu_si256(q.add(16).cast()));
          let z1 = _mm256_or_si256(_mm256_loadu_si256(q.add(32).cast()), _mm256_loadu_si256(q.add(48).cast()));
          let z = _mm256_or_si256(z0, z1);
          if _mm256_testz_si256(z, z) == 0 {
            break;
          }
          _mm_storeu_si128(cov_ptr.add(i).cast(), cur_cov_v);
          _mm_storeu_si128(cov_ptr.add(i + 16).cast(), cur_cov_v);
          _mm_storeu_si128(cov_ptr.add(i + 32).cast(), cur_cov_v);
          _mm_storeu_si128(cov_ptr.add(i + 48).cast(), cur_cov_v);
          i += 64;
        }
        continue;
      }
      _mm256_storeu_si256(p, zero256);
      let t1 = _mm256_add_epi16(d, _mm256_slli_si256::<2>(d));
      let t2 = _mm256_add_epi16(t1, _mm256_slli_si256::<4>(t1));
      let t3 = _mm256_add_epi16(t2, _mm256_slli_si256::<8>(t2));
      let lo_last = _mm_broadcastw_epi16(_mm_srli_si128::<14>(_mm256_castsi256_si128(t3)));
      let sv = _mm256_add_epi16(sum_v, _mm256_add_epi16(t3, _mm256_set_m128i(lo_last, zero128)));
      let sv_hi = _mm256_extracti128_si256::<1>(sv);
      sum_v = _mm256_broadcastw_epi16(_mm_srli_si128::<14>(sv_hi));
      let abs_sv = _mm256_abs_epi16(sv);
      let q16 = _mm_packus_epi16(_mm256_castsi256_si128(abs_sv), _mm256_extracti128_si256::<1>(abs_sv));
      _mm_storeu_si128(cov_ptr.add(i).cast(), q16);
      let last_c = (_mm_extract_epi16::<7>(q16) >> 8) as i8;
      cur_cov_v = _mm_set1_epi8(last_c);
      i += 16;
    }
    let mut sum = (_mm_extract_epi16::<0>(_mm256_castsi256_si128(sum_v)) as i16) as i32;
    while i < n {
      let p = row_ptr.add(i);
      let delta = *p as i32;
      *p = 0;
      sum += delta;
      *cov_ptr.add(i) = sum.abs().min(255) as u8;
      i += 1;
    }
  }
}

/// Hoisted per-shape 16-wide AVX2 `Q7.8` `i16` sweep + solid fill (+ optional
/// coverage capture) on x86_64: halves accumulator bandwidth & RSS vs `f32`,
/// uses 64-pixel (2-cache-line) zero-delta opaque blast / empty skip, and
/// replaces 8 serial scalar float additions with a 7-insn 16-wide integer prefix sum.
///
/// # Safety
/// The CPU must support `avx2` (callers check `crate::simd::use_avx2()`/`use_avx512()`). That is the only
/// precondition: every `rows`/`acc`/`pixels` bound (incl. `stride == w + 1`) is validated by the hoisted
/// header guard, which returns early otherwise.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn sweep_and_fill_solid_rows_i16_avx2<const OPAQUE: bool>(
  acc: &mut [i16],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
) -> (usize, usize, usize, usize) {
  use core::arch::x86_64::{
    __m128i, __m256i, _mm256_abs_epi16, _mm256_add_epi16, _mm256_broadcastw_epi16, _mm256_castsi256_si128, _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_mullo_epi16,
    _mm256_or_si256, _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set_m128i, _mm256_setr_epi16, _mm256_setzero_si256, _mm256_slli_si256,
    _mm256_srli_epi16, _mm256_storeu_si256, _mm256_sub_epi16, _mm256_testz_si256, _mm_abs_epi16, _mm_add_epi16, _mm_broadcastw_epi16, _mm_cvtsi128_si64, _mm_extract_epi16, _mm_extract_epi64,
    _mm_loadu_si128, _mm_packus_epi16, _mm_set1_epi8, _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128, _mm_testz_si128,
  };
  let rows_len = rows.len();
  let acc_len = acc.len();
  let px_len = pixels.len();
  if y_end >= rows_len || stride != w + 1 || (y_end + 1).saturating_mul(w) > px_len || (y_end + 1).saturating_mul(stride) > acc_len {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let zero256 = _mm256_setzero_si256();
  let zero128 = _mm_setzero_si128();
  let all255_128 = _mm_set1_epi8(-1);
  let c127 = _mm256_set1_epi16(127);
  let c1 = _mm256_set1_epi16(1);
  let c256 = _mm256_set1_epi16(256);
  let solid_u32 = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let solid_vec = _mm256_set1_epi32(solid_u32 as i32);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let src_rgba_u16 = _mm256_setr_epi16(
    sr as i16, sg as i16, sb as i16, 255, sr as i16, sg as i16, sb as i16, 255, sr as i16, sg as i16, sb as i16, 255, sr as i16, sg as i16, sb as i16, 255,
  );
  let sa_u16 = _mm256_set1_epi16(sa as i16);
  let (full_premul_u16, full_inv1_u16) = if OPAQUE {
    (src_rgba_u16, _mm256_set1_epi16(0))
  } else {
    let s_r_full = ((sr * sa + 127) / 255) as i16;
    let s_g_full = ((sg * sa + 127) / 255) as i16;
    let s_b_full = ((sb * sa + 127) / 255) as i16;
    (
      _mm256_setr_epi16(
        s_r_full, s_g_full, s_b_full, sa as i16, s_r_full, s_g_full, s_b_full, sa as i16, s_r_full, s_g_full, s_b_full, sa as i16, s_r_full, s_g_full, s_b_full, sa as i16,
      ),
      _mm256_set1_epi16((256 - sa) as i16),
    )
  };
  let splat_lo_shuf = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
  let splat_hi_shuf = _mm_setr_epi8(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);

  /// # Safety
  /// caller must guarantee 8 readable+writable `u32` pixels at `dp` (unaligned load/store) and AVX2
  /// (enclosing `#[target_feature]`).
  #[inline]
  #[target_feature(enable = "avx2")]
  unsafe fn blend_uniform_8(dp: *mut u32, s16: __m256i, inv1: __m256i) {
    // SAFETY: caller guarantees 8 readable+writable `u32` pixels at `dp` (unaligned load/store) and AVX2 (enclosing
    // `#[target_feature]`).
    let dv = unsafe { _mm256_loadu_si256(dp.cast()) };
    let d_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(dv));
    let d_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(dv));
    let r_lo = _mm256_add_epi16(s16, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_lo, inv1)));
    let r_hi = _mm256_add_epi16(s16, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_hi, inv1)));
    let out = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(r_lo, r_hi));
    // SAFETY: caller guarantees 8 readable+writable `u32` pixels at `dp` (unaligned load/store) and AVX2 (enclosing
    // `#[target_feature]`).
    unsafe { _mm256_storeu_si256(dp.cast(), out) };
  }

  /// # Safety
  /// caller must guarantee 8 readable+writable `u32` pixels at `dp` (unaligned load/store) and AVX2
  /// (enclosing `#[target_feature]`).
  #[inline]
  #[target_feature(enable = "avx2")]
  #[allow(clippy::too_many_arguments)]
  unsafe fn blend_aa_8<const OPAQUE: bool>(
    dp: *mut u32,
    p8: __m128i,
    splat_lo: __m128i,
    splat_hi: __m128i,
    src_rgba_u16: __m256i,
    sa_u16: __m256i,
    c127: __m256i,
    c1: __m256i,
    c256: __m256i,
  ) {
    let mut ca_lo = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(p8, splat_lo));
    let mut ca_hi = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(p8, splat_hi));
    if !OPAQUE {
      let tl = _mm256_add_epi16(_mm256_mullo_epi16(ca_lo, sa_u16), c127);
      ca_lo = _mm256_srli_epi16::<8>(_mm256_add_epi16(_mm256_add_epi16(tl, _mm256_srli_epi16::<8>(tl)), c1));
      let th = _mm256_add_epi16(_mm256_mullo_epi16(ca_hi, sa_u16), c127);
      ca_hi = _mm256_srli_epi16::<8>(_mm256_add_epi16(_mm256_add_epi16(th, _mm256_srli_epi16::<8>(th)), c1));
    }
    let sl = _mm256_add_epi16(_mm256_mullo_epi16(src_rgba_u16, ca_lo), c127);
    let src_lo = _mm256_srli_epi16::<8>(_mm256_add_epi16(_mm256_add_epi16(sl, _mm256_srli_epi16::<8>(sl)), c1));
    let sh = _mm256_add_epi16(_mm256_mullo_epi16(src_rgba_u16, ca_hi), c127);
    let src_hi = _mm256_srli_epi16::<8>(_mm256_add_epi16(_mm256_add_epi16(sh, _mm256_srli_epi16::<8>(sh)), c1));
    // SAFETY: caller guarantees 8 readable+writable `u32` pixels at `dp` (unaligned load/store) and AVX2 (enclosing
    // `#[target_feature]`).
    let dv = unsafe { _mm256_loadu_si256(dp.cast()) };
    let d_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(dv));
    let d_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(dv));
    let inv_lo = _mm256_sub_epi16(c256, ca_lo);
    let inv_hi = _mm256_sub_epi16(c256, ca_hi);
    let r_lo = _mm256_add_epi16(src_lo, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_lo, inv_lo)));
    let r_hi = _mm256_add_epi16(src_hi, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_hi, inv_hi)));
    let out = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(r_lo, r_hi));
    // SAFETY: caller guarantees 8 readable+writable `u32` pixels at `dp` (unaligned load/store) and AVX2 (enclosing
    // `#[target_feature]`).
    unsafe { _mm256_storeu_si256(dp.cast(), out) };
  }

  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let rows_ptr = rows.as_mut_ptr();
  let acc_base_ptr = acc.as_mut_ptr();
  let px_base_ptr = pixels.as_mut_ptr();

  for y in y_start..=y_end {
    // SAFETY: `y_start <= y <= y_end < rows.len()` (header guard), and `rows_ptr` is the only live pointer derived
    // from `rows`.
    let (rx0, rx1) = unsafe { *rows_ptr.add(y) };
    if rx0 == ROW_EMPTY.0 {
      continue;
    }
    // SAFETY: `y <= y_end < rows.len()` (header guard); exclusive access through `rows_ptr`.
    unsafe {
      *rows_ptr.add(y) = ROW_EMPTY;
    }
    let x0 = (rx0 as usize).min(w - 1);
    let x1 = (rx1 as usize + 1).min(w);
    if x1 <= x0 {
      continue;
    }
    let n = x1 - x0;
    let row_base_acc = y * stride;
    let clear_x1 = (rx1 as usize + 2).min(stride);
    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }

    let cov_ptr = if capture {
      let base = data_out.len();
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` just ran, so `capacity >= len + n` and `as_mut_ptr().add(len)` stays inside the
      // allocation; `cov_ptr` is only written at `[0, n)` before `set_len`, and `data_out` is not touched in between.
      unsafe { data_out.as_mut_ptr().add(base) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: header guard gives `(y_end + 1) * stride <= acc.len()` and `stride == w + 1`; with `y <= y_end` and
    // `x0 < x1 <= w`, the row span `[y*stride + x0, y*stride + x1]` is in bounds.
    let row_ptr = unsafe { acc_base_ptr.add(row_base_acc + x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { px_base_ptr.add(y * w + x0) };
    let mut sum_v = zero256;
    let mut cur_cov = 0u8;
    let mut i = 0usize;

    // SAFETY: every access is `row_ptr`/`dst_ptr`/`cov_ptr` at offsets `[i, i + K)` with `i + K <= n` (vector steps)
    // or `i < n` (scalar tail), each pointer valid for `n` elements (see above); LUT indices are clamped to
    // `0..=1023`; AVX2/AVX-512 was verified by the caller (see this fn's `# Safety`).
    unsafe {
      while i + 16 <= n {
        let p = row_ptr.add(i).cast();
        let d = _mm256_loadu_si256(p);
        if _mm256_testz_si256(d, d) != 0 {
          if cur_cov == 255 {
            if OPAQUE {
              let dp = dst_ptr.add(i);
              _mm256_storeu_si256(dp.cast(), solid_vec);
              _mm256_storeu_si256(dp.add(8).cast(), solid_vec);
              if capture {
                _mm_storeu_si128(cov_ptr.add(i).cast(), all255_128);
              }
              i += 16;
              while i + 64 <= n {
                let q = row_ptr.add(i);
                let z0 = _mm256_or_si256(_mm256_loadu_si256(q.cast()), _mm256_loadu_si256(q.add(16).cast()));
                let z1 = _mm256_or_si256(_mm256_loadu_si256(q.add(32).cast()), _mm256_loadu_si256(q.add(48).cast()));
                let z = _mm256_or_si256(z0, z1);
                if _mm256_testz_si256(z, z) == 0 {
                  break;
                }
                let dp64 = dst_ptr.add(i);
                _mm256_storeu_si256(dp64.cast(), solid_vec);
                _mm256_storeu_si256(dp64.add(8).cast(), solid_vec);
                _mm256_storeu_si256(dp64.add(16).cast(), solid_vec);
                _mm256_storeu_si256(dp64.add(24).cast(), solid_vec);
                _mm256_storeu_si256(dp64.add(32).cast(), solid_vec);
                _mm256_storeu_si256(dp64.add(40).cast(), solid_vec);
                _mm256_storeu_si256(dp64.add(48).cast(), solid_vec);
                _mm256_storeu_si256(dp64.add(56).cast(), solid_vec);
                if capture {
                  _mm_storeu_si128(cov_ptr.add(i).cast(), all255_128);
                  _mm_storeu_si128(cov_ptr.add(i + 16).cast(), all255_128);
                  _mm_storeu_si128(cov_ptr.add(i + 32).cast(), all255_128);
                  _mm_storeu_si128(cov_ptr.add(i + 48).cast(), all255_128);
                }
                i += 64;
              }
              while i + 32 <= n {
                let q = row_ptr.add(i);
                let z = _mm256_or_si256(_mm256_loadu_si256(q.cast()), _mm256_loadu_si256(q.add(16).cast()));
                if _mm256_testz_si256(z, z) == 0 {
                  break;
                }
                let dp32 = dst_ptr.add(i);
                _mm256_storeu_si256(dp32.cast(), solid_vec);
                _mm256_storeu_si256(dp32.add(8).cast(), solid_vec);
                _mm256_storeu_si256(dp32.add(16).cast(), solid_vec);
                _mm256_storeu_si256(dp32.add(24).cast(), solid_vec);
                if capture {
                  _mm_storeu_si128(cov_ptr.add(i).cast(), all255_128);
                  _mm_storeu_si128(cov_ptr.add(i + 16).cast(), all255_128);
                }
                i += 32;
              }
              continue;
            } else {
              blend_uniform_8(dst_ptr.add(i), full_premul_u16, full_inv1_u16);
              blend_uniform_8(dst_ptr.add(i + 8), full_premul_u16, full_inv1_u16);
              if capture {
                _mm_storeu_si128(cov_ptr.add(i).cast(), all255_128);
              }
              i += 16;
              while i + 32 <= n {
                let q = row_ptr.add(i);
                let z = _mm256_or_si256(_mm256_loadu_si256(q.cast()), _mm256_loadu_si256(q.add(16).cast()));
                if _mm256_testz_si256(z, z) == 0 {
                  break;
                }
                blend_uniform_8(dst_ptr.add(i), full_premul_u16, full_inv1_u16);
                blend_uniform_8(dst_ptr.add(i + 8), full_premul_u16, full_inv1_u16);
                blend_uniform_8(dst_ptr.add(i + 16), full_premul_u16, full_inv1_u16);
                blend_uniform_8(dst_ptr.add(i + 24), full_premul_u16, full_inv1_u16);
                if capture {
                  _mm_storeu_si128(cov_ptr.add(i).cast(), all255_128);
                  _mm_storeu_si128(cov_ptr.add(i + 16).cast(), all255_128);
                }
                i += 32;
              }
              continue;
            }
          } else if cur_cov == 0 {
            if capture {
              _mm_storeu_si128(cov_ptr.add(i).cast(), zero128);
            }
            i += 16;
            while i + 64 <= n {
              let q = row_ptr.add(i);
              let z0 = _mm256_or_si256(_mm256_loadu_si256(q.cast()), _mm256_loadu_si256(q.add(16).cast()));
              let z1 = _mm256_or_si256(_mm256_loadu_si256(q.add(32).cast()), _mm256_loadu_si256(q.add(48).cast()));
              let z = _mm256_or_si256(z0, z1);
              if _mm256_testz_si256(z, z) == 0 {
                break;
              }
              if capture {
                _mm_storeu_si128(cov_ptr.add(i).cast(), zero128);
                _mm_storeu_si128(cov_ptr.add(i + 16).cast(), zero128);
                _mm_storeu_si128(cov_ptr.add(i + 32).cast(), zero128);
                _mm_storeu_si128(cov_ptr.add(i + 48).cast(), zero128);
              }
              i += 64;
            }
            while i + 32 <= n {
              let q = row_ptr.add(i);
              let z = _mm256_or_si256(_mm256_loadu_si256(q.cast()), _mm256_loadu_si256(q.add(16).cast()));
              if _mm256_testz_si256(z, z) == 0 {
                break;
              }
              if capture {
                _mm_storeu_si128(cov_ptr.add(i).cast(), zero128);
                _mm_storeu_si128(cov_ptr.add(i + 16).cast(), zero128);
              }
              i += 32;
            }
            continue;
          } else {
            if capture {
              _mm_storeu_si128(cov_ptr.add(i).cast(), _mm_set1_epi8(cur_cov as i8));
            }
            let ca = if OPAQUE { u32::from(cur_cov) } else { crate::simd::div255_round_u8(u32::from(cur_cov), sa) };
            if ca != 0 {
              let s_r = crate::simd::div255_round_u8(sr, ca) as i16;
              let s_g = crate::simd::div255_round_u8(sg, ca) as i16;
              let s_b = crate::simd::div255_round_u8(sb, ca) as i16;
              let s16 = _mm256_setr_epi16(s_r, s_g, s_b, ca as i16, s_r, s_g, s_b, ca as i16, s_r, s_g, s_b, ca as i16, s_r, s_g, s_b, ca as i16);
              let inv1 = _mm256_set1_epi16((256 - ca) as i16);
              blend_uniform_8(dst_ptr.add(i), s16, inv1);
              blend_uniform_8(dst_ptr.add(i + 8), s16, inv1);
            }
            i += 16;
            continue;
          }
        }
        _mm256_storeu_si256(p, zero256);
        let t1 = _mm256_add_epi16(d, _mm256_slli_si256::<2>(d));
        let t2 = _mm256_add_epi16(t1, _mm256_slli_si256::<4>(t1));
        let t3 = _mm256_add_epi16(t2, _mm256_slli_si256::<8>(t2));
        let lo_last = _mm_broadcastw_epi16(_mm_srli_si128::<14>(_mm256_castsi256_si128(t3)));
        let sv = _mm256_add_epi16(sum_v, _mm256_add_epi16(t3, _mm256_set_m128i(lo_last, zero128)));
        let sv_hi = _mm256_extracti128_si256::<1>(sv);
        sum_v = _mm256_broadcastw_epi16(_mm_srli_si128::<14>(sv_hi));
        let abs_sv = _mm256_abs_epi16(sv);
        let q16 = _mm_packus_epi16(_mm256_castsi256_si128(abs_sv), _mm256_extracti128_si256::<1>(abs_sv));
        if capture {
          _mm_storeu_si128(cov_ptr.add(i).cast(), q16);
        }
        let lo8 = _mm_cvtsi128_si64(q16) as u64;
        let hi8 = _mm_extract_epi64::<1>(q16) as u64;
        cur_cov = (hi8 >> 56) as u8;
        if (lo8 | hi8) != 0 {
          let dp = dst_ptr.add(i);
          if lo8 == u64::MAX {
            if OPAQUE {
              _mm256_storeu_si256(dp.cast(), solid_vec);
            } else {
              blend_uniform_8(dp, full_premul_u16, full_inv1_u16);
            }
          } else if lo8 != 0 {
            blend_aa_8::<OPAQUE>(dp, q16, splat_lo_shuf, splat_hi_shuf, src_rgba_u16, sa_u16, c127, c1, c256);
          }
          if hi8 == u64::MAX {
            if OPAQUE {
              _mm256_storeu_si256(dp.add(8).cast(), solid_vec);
            } else {
              blend_uniform_8(dp.add(8), full_premul_u16, full_inv1_u16);
            }
          } else if hi8 != 0 {
            blend_aa_8::<OPAQUE>(dp.add(8), _mm_srli_si128::<8>(q16), splat_lo_shuf, splat_hi_shuf, src_rgba_u16, sa_u16, c127, c1, c256);
          }
        }
        i += 16;
      }
      let mut sum = (_mm_extract_epi16::<0>(_mm256_castsi256_si128(sum_v)) as i16) as i32;
      if i + 8 <= n {
        let p = row_ptr.add(i).cast();
        let d8 = _mm_loadu_si128(p);
        let p8 = if _mm_testz_si128(d8, d8) != 0 {
          _mm_set1_epi8(cur_cov as i8)
        } else {
          _mm_storeu_si128(p, zero128);
          let t1 = _mm_add_epi16(d8, _mm_slli_si128::<2>(d8));
          let t2 = _mm_add_epi16(t1, _mm_slli_si128::<4>(t1));
          let t3 = _mm_add_epi16(t2, _mm_slli_si128::<8>(t2));
          let sv8 = _mm_add_epi16(_mm256_castsi256_si128(sum_v), t3);
          sum = (_mm_extract_epi16::<7>(sv8) as i16) as i32;
          let abs8 = _mm_abs_epi16(sv8);
          _mm_packus_epi16(abs8, abs8)
        };
        let lo8 = _mm_cvtsi128_si64(p8) as u64;
        if capture {
          cov_ptr.add(i).cast::<u64>().write_unaligned(lo8);
        }
        if lo8 != 0 {
          let dp = dst_ptr.add(i);
          if lo8 == u64::MAX {
            if OPAQUE {
              _mm256_storeu_si256(dp.cast(), solid_vec);
            } else {
              blend_uniform_8(dp, full_premul_u16, full_inv1_u16);
            }
          } else {
            blend_aa_8::<OPAQUE>(dp, p8, splat_lo_shuf, splat_hi_shuf, src_rgba_u16, sa_u16, c127, c1, c256);
          }
        }
        i += 8;
      }
      while i < n {
        let p = row_ptr.add(i);
        let delta = *p as i32;
        *p = 0;
        sum += delta;
        let cov = sum.abs().min(255) as u32;
        if capture {
          *cov_ptr.add(i) = cov as u8;
        }
        if cov != 0 {
          let dp = dst_ptr.add(i);
          if OPAQUE {
            if cov == 255 {
              *dp = solid_u32;
            } else {
              let s_rb = crate::simd::div255_round_pair(rb_src, cov);
              let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, cov);
              *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - cov);
            }
          } else {
            let ca = crate::simd::div255_round_u8(cov, sa);
            if ca != 0 {
              let s_rb = crate::simd::div255_round_pair(rb_src, ca);
              let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
              *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - ca);
            }
          }
        }
        i += 1;
      }
    }

    if capture {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    if x1 < clear_x1 {
      // SAFETY: `x1 < clear_x1 <= stride`, so the spill slots `y*stride + x1` (and `+ 1` only when `< clear_x1`) lie
      // inside row `y` of the guarded accumulator.
      unsafe {
        let sp = acc_base_ptr.add(row_base_acc + x1);
        *sp = 0;
        if x1 + 1 < clear_x1 {
          *sp.add(1) = 0;
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

/// Hoisted per-shape 32-wide AVX-512BW `Q7.8` `i16` sweep + solid fill (+ optional
/// coverage capture) on x86_64: loads 32 `i16` deltas (64 bytes = 1 cache line) per
/// iteration, uses 128-pixel / 64-pixel / 32-pixel zero-delta 512-bit ZMM opaque
/// blasts and empty skips, a 32-wide AVX-512BW `vpermw` prefix sum + linear
/// `vpmovuswb` coverage pack, and 16-pixel AVX-512 AA blending.
/// Cold uniform-partial-coverage AVX-512 helper (`cur_cov ∈ 1..=254`), outlined so
/// `sr/sg/sb/sa` stay out of the hot GPR set in `sweep_and_fill_solid_rows_i16_avx512`.
///
/// # Safety
/// Caller must guarantee `dp` has `count` writable `u32` pixels (or valid lanes for `mask16` when `count ==
/// 0`). The CPU must support `avx2,avx512f,avx512bw,avx512dq,avx512vl` (callers check
/// `crate::simd::use_avx2()`/`use_avx512()`).
#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn fill_uniform_partial_avx512<const OPAQUE: bool>(
  dp: *mut u32,
  count: usize,
  mask16: u16,
  cur_cov: u8,
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
) {
  use core::arch::x86_64::{
    _mm256_loadu_si256, _mm256_mask_storeu_epi32, _mm256_maskz_loadu_epi32, _mm256_storeu_si256, _mm512_add_epi16, _mm512_broadcast_i32x4, _mm512_cvtepu8_epi16, _mm512_cvtusepi16_epi8,
    _mm512_loadu_si512, _mm512_mask_storeu_epi32, _mm512_maskz_loadu_epi32, _mm512_mullo_epi16, _mm512_packus_epi16, _mm512_set1_epi16, _mm512_setzero_si512, _mm512_srli_epi16, _mm512_storeu_si512,
    _mm512_unpackhi_epi8, _mm512_unpacklo_epi8, _mm_setr_epi16,
  };
  let ca = if OPAQUE { u32::from(cur_cov) } else { crate::simd::div255_round_u8(u32::from(cur_cov), sa) };
  if ca == 0 {
    return;
  }
  let s_r = crate::simd::div255_round_u8(sr, ca) as i16;
  let s_g = crate::simd::div255_round_u8(sg, ca) as i16;
  let s_b = crate::simd::div255_round_u8(sb, ca) as i16;
  let s128 = _mm_setr_epi16(s_r, s_g, s_b, ca as i16, s_r, s_g, s_b, ca as i16);
  let s512 = _mm512_broadcast_i32x4(s128);
  let inv1 = _mm512_set1_epi16((256 - ca) as i16);
  let zero512 = _mm512_setzero_si512();
  // SAFETY: Caller guarantees `dp` has `count` writable `u32` pixels (or valid lanes for `mask16` when `count == 0`).
  unsafe {
    if count == 0 {
      if mask16 <= 0xFF {
        let mask8 = mask16 as u8;
        let dv = _mm256_maskz_loadu_epi32(mask8, dp.cast());
        let d16 = _mm512_cvtepu8_epi16(dv);
        let r = _mm512_add_epi16(s512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d16, inv1)));
        _mm256_mask_storeu_epi32(dp.cast(), mask8, _mm512_cvtusepi16_epi8(r));
      } else {
        let dv = _mm512_maskz_loadu_epi32(mask16, dp.cast());
        let d_lo = _mm512_unpacklo_epi8(dv, zero512);
        let d_hi = _mm512_unpackhi_epi8(dv, zero512);
        let r_lo = _mm512_add_epi16(s512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_lo, inv1)));
        let r_hi = _mm512_add_epi16(s512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_hi, inv1)));
        _mm512_mask_storeu_epi32(dp.cast(), mask16, _mm512_packus_epi16(r_lo, r_hi));
      }
    } else if count == 8 {
      let dv = _mm256_loadu_si256(dp.cast());
      let d16 = _mm512_cvtepu8_epi16(dv);
      let r = _mm512_add_epi16(s512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d16, inv1)));
      _mm256_storeu_si256(dp.cast(), _mm512_cvtusepi16_epi8(r));
    } else {
      let mut off = 0usize;
      while off < count {
        let p = dp.add(off).cast();
        let dv = _mm512_loadu_si512(p);
        let d_lo = _mm512_unpacklo_epi8(dv, zero512);
        let d_hi = _mm512_unpackhi_epi8(dv, zero512);
        let r_lo = _mm512_add_epi16(s512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_lo, inv1)));
        let r_hi = _mm512_add_epi16(s512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_hi, inv1)));
        _mm512_storeu_si512(p, _mm512_packus_epi16(r_lo, r_hi));
        off += 16;
      }
    }
  }
}

/// # Safety
/// The CPU must support `avx2,avx512f,avx512bw,avx512dq,avx512vl` (callers check
/// `crate::simd::use_avx2()`/`use_avx512()`). That is the only precondition: every `rows`/`acc`/`pixels`
/// bound (incl. `stride == w + 1`) is validated by the hoisted header guard, which returns early otherwise.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn sweep_and_fill_solid_rows_i16_avx512<const OPAQUE: bool>(
  acc: &mut [i16],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
) -> (usize, usize, usize, usize) {
  use core::arch::x86_64::{
    _mm256_abs_epi16, _mm256_add_epi16, _mm256_broadcastq_epi64, _mm256_broadcastsi128_si256, _mm256_broadcastw_epi16, _mm256_castsi256_si128, _mm256_cmpeq_epi8_mask, _mm256_cvtusepi16_epi8,
    _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_mask_storeu_epi16, _mm256_mask_storeu_epi32, _mm256_maskz_loadu_epi16, _mm256_maskz_loadu_epi32, _mm256_set1_epi8, _mm256_set_m128i,
    _mm256_setr_epi8, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_slli_si256, _mm256_storeu_si256, _mm256_testz_si256, _mm512_abs_epi16, _mm512_add_epi16, _mm512_broadcast_i32x4,
    _mm512_bslli_epi128, _mm512_castsi512_si256, _mm512_cvtepu8_epi16, _mm512_cvtusepi16_epi8, _mm512_loadu_si512, _mm512_mask_storeu_epi32, _mm512_maskz_loadu_epi32,
    _mm512_maskz_permutexvar_epi16, _mm512_mulhi_epu16, _mm512_mullo_epi16, _mm512_or_si512, _mm512_packus_epi16, _mm512_permutexvar_epi16, _mm512_set1_epi16, _mm512_set1_epi32,
    _mm512_setr_epi64, _mm512_setzero_si512, _mm512_srli_epi16, _mm512_storeu_si512, _mm512_sub_epi16, _mm512_test_epi64_mask, _mm512_unpackhi_epi8, _mm512_unpacklo_epi8, _mm_abs_epi16,
    _mm_add_epi16, _mm_broadcastw_epi16, _mm_cmpeq_epi8_mask, _mm_cmpneq_epi8_mask, _mm_cvtusepi16_epi8, _mm_extract_epi16, _mm_mask_storeu_epi16, _mm_mask_storeu_epi8, _mm_maskz_loadu_epi16,
    _mm_set1_epi8, _mm_setr_epi16, _mm_setzero_si128, _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128, _mm_testz_si128,
  };
  let rows_len = rows.len();
  let acc_len = acc.len();
  let px_len = pixels.len();
  if y_end >= rows_len || stride != w + 1 || (y_end + 1).saturating_mul(w) > px_len || (y_end + 1).saturating_mul(stride) > acc_len {
    return (usize::MAX, 0, usize::MAX, 0);
  }

  let zero512 = _mm512_setzero_si512();
  let zero256 = _mm256_setzero_si256();
  let zero128 = _mm_setzero_si128();
  let all255_256 = _mm256_set1_epi8(-1);
  let all255_128 = _mm_set1_epi8(-1);
  let c127_512 = _mm512_set1_epi16(127);
  // Exact unsigned reciprocal for `div255_round(x, y)`: `((x * y + 127) * 0x8081) >> 23`
  // has 0 mismatches across all 65,536 pairs `(x, y) ∈ [0..=255]²`.
  let c8081_512 = _mm512_set1_epi16(0x8081u16 as i16);
  let c256_512 = _mm512_set1_epi16(256);
  let idx_02 = _mm512_setr_epi64(
    0,
    0,
    0x0007_0007_0007_0007,
    0x0007_0007_0007_0007,
    0,
    0,
    0x0017_0017_0017_0017,
    0x0017_0017_0017_0017,
  );
  let idx_15 = _mm512_set1_epi16(15);
  let idx_31 = _mm512_set1_epi16(31);

  let solid_u32 = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let solid_vec512 = _mm512_set1_epi32(solid_u32 as i32);
  let solid_vec256 = _mm512_castsi512_si256(solid_vec512);
  let src_rgba_128 = _mm_setr_epi16(sr as i16, sg as i16, sb as i16, 255, sr as i16, sg as i16, sb as i16, 255);
  let src_rgba_u16_512 = _mm512_broadcast_i32x4(src_rgba_128);
  let sa_u16_512 = _mm512_set1_epi16(sa as i16);
  let (full_premul_512, full_inv1_512) = if OPAQUE {
    (src_rgba_u16_512, zero512)
  } else {
    let s_r_full = ((sr * sa + 127) / 255) as i16;
    let s_g_full = ((sg * sa + 127) / 255) as i16;
    let s_b_full = ((sb * sa + 127) / 255) as i16;
    let fp_128 = _mm_setr_epi16(s_r_full, s_g_full, s_b_full, sa as i16, s_r_full, s_g_full, s_b_full, sa as i16);
    (_mm512_broadcast_i32x4(fp_128), _mm512_set1_epi16((256 - sa) as i16))
  };
  let splat_lo_256 = _mm256_setr_epi8(
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7,
  );
  // In-lane pixel order matching `_mm512_unpacklo_epi8` (0,1, 4,5, 8,9, 12,13)
  // and `_mm512_unpackhi_epi8` (2,3, 6,7, 10,11, 14,15) for zero-cross-lane `vpackuswb`.
  let splat_inlane_lo_256 = _mm256_setr_epi8(
    0, 0, 0, 0, 1, 1, 1, 1, 4, 4, 4, 4, 5, 5, 5, 5, 8, 8, 8, 8, 9, 9, 9, 9, 12, 12, 12, 12, 13, 13, 13, 13,
  );
  let splat_inlane_hi_256 = _mm256_setr_epi8(
    2, 2, 2, 2, 3, 3, 3, 3, 6, 6, 6, 6, 7, 7, 7, 7, 10, 10, 10, 10, 11, 11, 11, 11, 14, 14, 14, 14, 15, 15, 15, 15,
  );

  macro_rules! blend_uniform_16 {
    ($dp:expr) => {{
      let dp = $dp;
      let dv = _mm512_loadu_si512(dp.cast());
      let d_lo = _mm512_unpacklo_epi8(dv, zero512);
      let d_hi = _mm512_unpackhi_epi8(dv, zero512);
      let r_lo = _mm512_add_epi16(full_premul_512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_lo, full_inv1_512)));
      let r_hi = _mm512_add_epi16(full_premul_512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_hi, full_inv1_512)));
      _mm512_storeu_si512(dp.cast(), _mm512_packus_epi16(r_lo, r_hi));
    }};
  }

  macro_rules! blend_uniform_16_masked {
    ($dp:expr, $mask:expr) => {{
      let dp = $dp;
      let mask = $mask;
      let dv = _mm512_maskz_loadu_epi32(mask, dp.cast());
      let d_lo = _mm512_unpacklo_epi8(dv, zero512);
      let d_hi = _mm512_unpackhi_epi8(dv, zero512);
      let r_lo = _mm512_add_epi16(full_premul_512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_lo, full_inv1_512)));
      let r_hi = _mm512_add_epi16(full_premul_512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_hi, full_inv1_512)));
      _mm512_mask_storeu_epi32(dp.cast(), mask, _mm512_packus_epi16(r_lo, r_hi));
    }};
  }

  macro_rules! blend_aa_16 {
    ($dp:expr, $p16:expr) => {{
      let dp = $dp;
      let p16_256 = _mm256_broadcastsi128_si256($p16);
      let dv = _mm512_loadu_si512(dp.cast());
      // Compute low half first so `ca_lo`/`src_lo`/`d_lo`/`inv_lo` die before high half (zero ZMM stack spills).
      let mut ca_lo = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(p16_256, splat_inlane_lo_256));
      if !OPAQUE {
        let tl = _mm512_add_epi16(_mm512_mullo_epi16(ca_lo, sa_u16_512), c127_512);
        ca_lo = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(tl, c8081_512));
      }
      let sl = _mm512_add_epi16(_mm512_mullo_epi16(src_rgba_u16_512, ca_lo), c127_512);
      let src_lo = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(sl, c8081_512));
      let d_lo = _mm512_unpacklo_epi8(dv, zero512);
      let inv_lo = _mm512_sub_epi16(c256_512, ca_lo);
      let r_lo = _mm512_add_epi16(src_lo, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_lo, inv_lo)));

      let mut ca_hi = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(p16_256, splat_inlane_hi_256));
      if !OPAQUE {
        let th = _mm512_add_epi16(_mm512_mullo_epi16(ca_hi, sa_u16_512), c127_512);
        ca_hi = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(th, c8081_512));
      }
      let sh = _mm512_add_epi16(_mm512_mullo_epi16(src_rgba_u16_512, ca_hi), c127_512);
      let src_hi = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(sh, c8081_512));
      let d_hi = _mm512_unpackhi_epi8(dv, zero512);
      let inv_hi = _mm512_sub_epi16(c256_512, ca_hi);
      let r_hi = _mm512_add_epi16(src_hi, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_hi, inv_hi)));
      _mm512_storeu_si512(dp.cast(), _mm512_packus_epi16(r_lo, r_hi));
    }};
  }

  macro_rules! blend_aa_16_masked {
    ($dp:expr, $mask:expr, $p16:expr) => {{
      let dp = $dp;
      let mask = $mask;
      let p16_256 = _mm256_broadcastsi128_si256($p16);
      let dv = _mm512_maskz_loadu_epi32(mask, dp.cast());
      let mut ca_lo = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(p16_256, splat_inlane_lo_256));
      if !OPAQUE {
        let tl = _mm512_add_epi16(_mm512_mullo_epi16(ca_lo, sa_u16_512), c127_512);
        ca_lo = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(tl, c8081_512));
      }
      let sl = _mm512_add_epi16(_mm512_mullo_epi16(src_rgba_u16_512, ca_lo), c127_512);
      let src_lo = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(sl, c8081_512));
      let d_lo = _mm512_unpacklo_epi8(dv, zero512);
      let inv_lo = _mm512_sub_epi16(c256_512, ca_lo);
      let r_lo = _mm512_add_epi16(src_lo, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_lo, inv_lo)));

      let mut ca_hi = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(p16_256, splat_inlane_hi_256));
      if !OPAQUE {
        let th = _mm512_add_epi16(_mm512_mullo_epi16(ca_hi, sa_u16_512), c127_512);
        ca_hi = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(th, c8081_512));
      }
      let sh = _mm512_add_epi16(_mm512_mullo_epi16(src_rgba_u16_512, ca_hi), c127_512);
      let src_hi = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(sh, c8081_512));
      let d_hi = _mm512_unpackhi_epi8(dv, zero512);
      let inv_hi = _mm512_sub_epi16(c256_512, ca_hi);
      let r_hi = _mm512_add_epi16(src_hi, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_hi, inv_hi)));
      _mm512_mask_storeu_epi32(dp.cast(), mask, _mm512_packus_epi16(r_lo, r_hi));
    }};
  }

  macro_rules! blend_uniform_8_masked {
    ($dp:expr, $mask:expr) => {{
      let dp = $dp;
      let mask = $mask;
      let dv = _mm256_maskz_loadu_epi32(mask, dp.cast());
      let d16 = _mm512_cvtepu8_epi16(dv);
      let r = _mm512_add_epi16(full_premul_512, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d16, full_inv1_512)));
      _mm256_mask_storeu_epi32(dp.cast(), mask, _mm512_cvtusepi16_epi8(r));
    }};
  }

  macro_rules! blend_aa_8_masked {
    ($dp:expr, $mask:expr, $p8:expr) => {{
      let dp = $dp;
      let mask = $mask;
      let mut ca = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(_mm256_broadcastq_epi64($p8), splat_lo_256));
      if !OPAQUE {
        let t = _mm512_add_epi16(_mm512_mullo_epi16(ca, sa_u16_512), c127_512);
        ca = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(t, c8081_512));
      }
      let s = _mm512_add_epi16(_mm512_mullo_epi16(src_rgba_u16_512, ca), c127_512);
      let src = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(s, c8081_512));
      let dv = _mm256_maskz_loadu_epi32(mask, dp.cast());
      let d16 = _mm512_cvtepu8_epi16(dv);
      let inv = _mm512_sub_epi16(c256_512, ca);
      let r = _mm512_add_epi16(src, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d16, inv)));
      _mm256_mask_storeu_epi32(dp.cast(), mask, _mm512_cvtusepi16_epi8(r));
    }};
  }

  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let rows_ptr = rows.as_mut_ptr();
  // SAFETY: `(y_end + 1) * stride <= acc_len` and `(y_end + 1) * w <= px_len` checked above.
  let mut row_acc_ptr = unsafe { acc.as_mut_ptr().add(y_start * stride) };
  // SAFETY: header guard gives `(y_end + 1) * w <= pixels.len()` and `y_start <= y_end`, so `y_start * w` is in
  // bounds; derived once from `pixels` (no later slice access).
  let mut row_dst_ptr = unsafe { pixels.as_mut_ptr().add(y_start * w) };

  for y in y_start..=y_end {
    let cur_acc_base = row_acc_ptr;
    let cur_dst_base = row_dst_ptr;
    // SAFETY: `y <= y_end`, so advancing stays within or 1-row past buffer end.
    unsafe {
      row_acc_ptr = row_acc_ptr.add(stride);
      row_dst_ptr = row_dst_ptr.add(w);
    }
    // SAFETY: `y_start <= y <= y_end < rows.len()` (header guard), and `rows_ptr` is the only live pointer derived
    // from `rows`.
    let (rx0, rx1) = unsafe { *rows_ptr.add(y) };
    if rx0 == ROW_EMPTY.0 {
      continue;
    }
    // SAFETY: `y <= y_end < rows.len()` (header guard); exclusive access through `rows_ptr`.
    unsafe {
      *rows_ptr.add(y) = ROW_EMPTY;
    }
    let x0 = (rx0 as usize).min(w - 1);
    let x1 = (rx1 as usize + 1).min(w);
    if x1 <= x0 {
      continue;
    }
    let n = x1 - x0;
    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    if min_y == usize::MAX {
      min_y = y;
    }
    max_y = y;
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }

    let cov_ptr = if capture {
      let base = data_out.len();
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` just ran, so `capacity >= len + n` and `as_mut_ptr().add(len)` stays inside the
      // allocation; `cov_ptr` is only written at `[0, n)` before `set_len`, and `data_out` is not touched in between.
      unsafe { data_out.as_mut_ptr().add(base) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: `x0 < x1 <= w < stride`, so `cur_acc_base + x0` and `cur_dst_base + x0` are in bounds.
    let row_ptr = unsafe { cur_acc_base.add(x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { cur_dst_base.add(x0) };

    // SAFETY: Bounds checked above (`(y_end+1)*w <= px_len`, `(y_end+1)*stride <= acc_len`,
    // `stride == w + 1`, `x0 + n = x1 <= w < stride`, `cov_ptr` has `>= n` reserved bytes when `capture`).
    unsafe {
      if n <= 8 {
        // Direct narrow-row fast path (`1..=8` px, `sum_in == 0`): single 128b prefix sum + single ZMM blend.
        let mask8 = ((1u32 << n) - 1) as u8;
        let d8 = _mm_maskz_loadu_epi16(mask8, row_ptr);
        if _mm_testz_si128(d8, d8) != 0 {
          if capture {
            _mm_mask_storeu_epi8(cov_ptr.cast(), u16::from(mask8), zero128);
          }
        } else {
          _mm_mask_storeu_epi16(row_ptr, mask8, zero128);
          let t1 = _mm_add_epi16(d8, _mm_slli_si128::<2>(d8));
          let t2 = _mm_add_epi16(t1, _mm_slli_si128::<4>(t1));
          let sv8 = _mm_add_epi16(t2, _mm_slli_si128::<8>(t2));
          let p8 = _mm_cvtusepi16_epi8(_mm_abs_epi16(sv8));
          if capture {
            _mm_mask_storeu_epi8(cov_ptr.cast(), u16::from(mask8), p8);
          }
          let nz_mask = mask8 & (_mm_cmpneq_epi8_mask(p8, zero128) as u8);
          if nz_mask != 0 {
            let f_mask = nz_mask & (_mm_cmpeq_epi8_mask(p8, all255_128) as u8);
            if f_mask == nz_mask {
              if OPAQUE {
                _mm256_mask_storeu_epi32(dst_ptr.cast(), nz_mask, solid_vec256);
              } else {
                blend_uniform_8_masked!(dst_ptr, nz_mask);
              }
            } else {
              blend_aa_8_masked!(dst_ptr, nz_mask, p8);
            }
          }
        }
      } else if n <= 16 {
        // Direct medium-row fast path (`9..=16` px, `sum_in == 0`): single masked-16 pass, zero tail branches.
        let mask16 = ((1u32 << n) - 1) as u16;
        let d16 = _mm256_maskz_loadu_epi16(mask16, row_ptr);
        if _mm256_testz_si256(d16, d16) != 0 {
          if capture {
            _mm_mask_storeu_epi8(cov_ptr.cast(), mask16, zero128);
          }
        } else {
          _mm256_mask_storeu_epi16(row_ptr, mask16, zero256);
          let t1 = _mm256_add_epi16(d16, _mm256_slli_si256::<2>(d16));
          let t2 = _mm256_add_epi16(t1, _mm256_slli_si256::<4>(t1));
          let t3 = _mm256_add_epi16(t2, _mm256_slli_si256::<8>(t2));
          let lo_last = _mm_broadcastw_epi16(_mm_srli_si128::<14>(_mm256_castsi256_si128(t3)));
          let sv16 = _mm256_add_epi16(t3, _mm256_set_m128i(lo_last, zero128));
          let q16 = _mm256_cvtusepi16_epi8(_mm256_abs_epi16(sv16));
          if capture {
            _mm_mask_storeu_epi8(cov_ptr.cast(), mask16, q16);
          }
          let nz_mask = mask16 & _mm_cmpneq_epi8_mask(q16, zero128);
          if nz_mask != 0 {
            let f_mask = nz_mask & _mm_cmpeq_epi8_mask(q16, all255_128);
            if f_mask == nz_mask {
              if OPAQUE {
                _mm512_mask_storeu_epi32(dst_ptr.cast(), nz_mask, solid_vec512);
              } else {
                blend_uniform_16_masked!(dst_ptr, nz_mask);
              }
            } else {
              blend_aa_16_masked!(dst_ptr, nz_mask, q16);
            }
          }
        }
      } else {
        let mut sum_v = zero512;
        let mut cur_cov = 0u8;
        let mut i = 0usize;

        while i + 32 <= n {
          let p = row_ptr.add(i).cast();
          let d = _mm512_loadu_si512(p);
          if _mm512_test_epi64_mask(d, d) == 0 {
            if cur_cov == 255 {
              if OPAQUE {
                let dp = dst_ptr.add(i);
                _mm512_storeu_si512(dp.cast(), solid_vec512);
                _mm512_storeu_si512(dp.add(16).cast(), solid_vec512);
                if capture {
                  _mm256_storeu_si256(cov_ptr.add(i).cast(), all255_256);
                }
                i += 32;
                while i + 128 <= n {
                  let q = row_ptr.add(i);
                  let z0 = _mm512_or_si512(_mm512_loadu_si512(q.cast()), _mm512_loadu_si512(q.add(32).cast()));
                  let z1 = _mm512_or_si512(_mm512_loadu_si512(q.add(64).cast()), _mm512_loadu_si512(q.add(96).cast()));
                  let z = _mm512_or_si512(z0, z1);
                  if _mm512_test_epi64_mask(z, z) != 0 {
                    break;
                  }
                  let dp128 = dst_ptr.add(i);
                  _mm512_storeu_si512(dp128.cast(), solid_vec512);
                  _mm512_storeu_si512(dp128.add(16).cast(), solid_vec512);
                  _mm512_storeu_si512(dp128.add(32).cast(), solid_vec512);
                  _mm512_storeu_si512(dp128.add(48).cast(), solid_vec512);
                  _mm512_storeu_si512(dp128.add(64).cast(), solid_vec512);
                  _mm512_storeu_si512(dp128.add(80).cast(), solid_vec512);
                  _mm512_storeu_si512(dp128.add(96).cast(), solid_vec512);
                  _mm512_storeu_si512(dp128.add(112).cast(), solid_vec512);
                  if capture {
                    _mm256_storeu_si256(cov_ptr.add(i).cast(), all255_256);
                    _mm256_storeu_si256(cov_ptr.add(i + 32).cast(), all255_256);
                    _mm256_storeu_si256(cov_ptr.add(i + 64).cast(), all255_256);
                    _mm256_storeu_si256(cov_ptr.add(i + 96).cast(), all255_256);
                  }
                  i += 128;
                }
                while i + 64 <= n {
                  let q = row_ptr.add(i);
                  let z = _mm512_or_si512(_mm512_loadu_si512(q.cast()), _mm512_loadu_si512(q.add(32).cast()));
                  if _mm512_test_epi64_mask(z, z) != 0 {
                    break;
                  }
                  let dp64 = dst_ptr.add(i);
                  _mm512_storeu_si512(dp64.cast(), solid_vec512);
                  _mm512_storeu_si512(dp64.add(16).cast(), solid_vec512);
                  _mm512_storeu_si512(dp64.add(32).cast(), solid_vec512);
                  _mm512_storeu_si512(dp64.add(48).cast(), solid_vec512);
                  if capture {
                    _mm256_storeu_si256(cov_ptr.add(i).cast(), all255_256);
                    _mm256_storeu_si256(cov_ptr.add(i + 32).cast(), all255_256);
                  }
                  i += 64;
                }
                continue;
              } else {
                blend_uniform_16!(dst_ptr.add(i));
                blend_uniform_16!(dst_ptr.add(i + 16));
                if capture {
                  _mm256_storeu_si256(cov_ptr.add(i).cast(), all255_256);
                }
                i += 32;
                while i + 64 <= n {
                  let q = row_ptr.add(i);
                  let z = _mm512_or_si512(_mm512_loadu_si512(q.cast()), _mm512_loadu_si512(q.add(32).cast()));
                  if _mm512_test_epi64_mask(z, z) != 0 {
                    break;
                  }
                  blend_uniform_16!(dst_ptr.add(i));
                  blend_uniform_16!(dst_ptr.add(i + 16));
                  blend_uniform_16!(dst_ptr.add(i + 32));
                  blend_uniform_16!(dst_ptr.add(i + 48));
                  if capture {
                    _mm256_storeu_si256(cov_ptr.add(i).cast(), all255_256);
                    _mm256_storeu_si256(cov_ptr.add(i + 32).cast(), all255_256);
                  }
                  i += 64;
                }
                continue;
              }
            } else if cur_cov == 0 {
              if capture {
                _mm256_storeu_si256(cov_ptr.add(i).cast(), zero256);
              }
              i += 32;
              while i + 128 <= n {
                let q = row_ptr.add(i);
                let z0 = _mm512_or_si512(_mm512_loadu_si512(q.cast()), _mm512_loadu_si512(q.add(32).cast()));
                let z1 = _mm512_or_si512(_mm512_loadu_si512(q.add(64).cast()), _mm512_loadu_si512(q.add(96).cast()));
                let z = _mm512_or_si512(z0, z1);
                if _mm512_test_epi64_mask(z, z) != 0 {
                  break;
                }
                if capture {
                  _mm256_storeu_si256(cov_ptr.add(i).cast(), zero256);
                  _mm256_storeu_si256(cov_ptr.add(i + 32).cast(), zero256);
                  _mm256_storeu_si256(cov_ptr.add(i + 64).cast(), zero256);
                  _mm256_storeu_si256(cov_ptr.add(i + 96).cast(), zero256);
                }
                i += 128;
              }
              while i + 64 <= n {
                let q = row_ptr.add(i);
                let z = _mm512_or_si512(_mm512_loadu_si512(q.cast()), _mm512_loadu_si512(q.add(32).cast()));
                if _mm512_test_epi64_mask(z, z) != 0 {
                  break;
                }
                if capture {
                  _mm256_storeu_si256(cov_ptr.add(i).cast(), zero256);
                  _mm256_storeu_si256(cov_ptr.add(i + 32).cast(), zero256);
                }
                i += 64;
              }
              continue;
            } else {
              if capture {
                _mm256_storeu_si256(cov_ptr.add(i).cast(), _mm256_set1_epi8(cur_cov as i8));
              }
              fill_uniform_partial_avx512::<OPAQUE>(dst_ptr.add(i), 32, 0, cur_cov, sr, sg, sb, sa);
              i += 32;
              continue;
            }
          }
          // Clear 64-byte delta line while hot in L1D.
          _mm512_storeu_si512(p, zero512);
          // 32-wide AVX-512BW prefix sum: in-lane 8-wide scan + 2-step `vpermw` carry.
          let t1 = _mm512_add_epi16(d, _mm512_bslli_epi128::<2>(d));
          let t2 = _mm512_add_epi16(t1, _mm512_bslli_epi128::<4>(t1));
          let t3 = _mm512_add_epi16(t2, _mm512_bslli_epi128::<8>(t2));
          let t4 = _mm512_add_epi16(t3, _mm512_maskz_permutexvar_epi16(0xFF00_FF00, idx_02, t3));
          let t5 = _mm512_add_epi16(t4, _mm512_maskz_permutexvar_epi16(0xFFFF_0000, idx_15, t4));
          let sv = _mm512_add_epi16(sum_v, t5);
          sum_v = _mm512_permutexvar_epi16(idx_31, sv);
          let q32 = _mm512_cvtusepi16_epi8(_mm512_abs_epi16(sv));
          if capture {
            _mm256_storeu_si256(cov_ptr.add(i).cast(), q32);
          }
          let q_hi = _mm256_extracti128_si256::<1>(q32);
          cur_cov = (_mm_extract_epi16::<7>(q_hi) >> 8) as u8;
          let z_mask = _mm256_cmpeq_epi8_mask(q32, zero256);
          if z_mask != u32::MAX {
            let f_mask = _mm256_cmpeq_epi8_mask(q32, all255_256);
            let dp = dst_ptr.add(i);
            if (z_mask & 0xFFFF) != 0xFFFF {
              if (f_mask & 0xFFFF) == 0xFFFF {
                if OPAQUE {
                  _mm512_storeu_si512(dp.cast(), solid_vec512);
                } else {
                  blend_uniform_16!(dp);
                }
              } else {
                blend_aa_16!(dp, _mm256_castsi256_si128(q32));
              }
            }
            if (z_mask >> 16) != 0xFFFF {
              let dp_hi = dp.add(16);
              if (f_mask >> 16) == 0xFFFF {
                if OPAQUE {
                  _mm512_storeu_si512(dp_hi.cast(), solid_vec512);
                } else {
                  blend_uniform_16!(dp_hi);
                }
              } else {
                blend_aa_16!(dp_hi, q_hi);
              }
            }
          }
          i += 32;
        }

        let mut sum_v256 = _mm512_castsi512_si256(sum_v);
        if i + 16 <= n {
          let p = row_ptr.add(i).cast();
          let d16 = _mm256_loadu_si256(p);
          if _mm256_testz_si256(d16, d16) != 0 {
            if capture {
              _mm_storeu_si128(cov_ptr.add(i).cast(), _mm_set1_epi8(cur_cov as i8));
            }
            if cur_cov == 255 {
              let dp = dst_ptr.add(i);
              if OPAQUE {
                _mm512_storeu_si512(dp.cast(), solid_vec512);
              } else {
                blend_uniform_16!(dp);
              }
            } else if cur_cov != 0 {
              fill_uniform_partial_avx512::<OPAQUE>(dst_ptr.add(i), 16, 0, cur_cov, sr, sg, sb, sa);
            }
          } else {
            _mm256_storeu_si256(p, zero256);
            let t1 = _mm256_add_epi16(d16, _mm256_slli_si256::<2>(d16));
            let t2 = _mm256_add_epi16(t1, _mm256_slli_si256::<4>(t1));
            let t3 = _mm256_add_epi16(t2, _mm256_slli_si256::<8>(t2));
            let lo_last = _mm_broadcastw_epi16(_mm_srli_si128::<14>(_mm256_castsi256_si128(t3)));
            let sv16 = _mm256_add_epi16(sum_v256, _mm256_add_epi16(t3, _mm256_set_m128i(lo_last, zero128)));
            let sv_hi = _mm256_extracti128_si256::<1>(sv16);
            sum_v256 = _mm256_broadcastw_epi16(_mm_srli_si128::<14>(sv_hi));
            let q16 = _mm256_cvtusepi16_epi8(_mm256_abs_epi16(sv16));
            cur_cov = (_mm_extract_epi16::<7>(q16) >> 8) as u8;
            if capture {
              _mm_storeu_si128(cov_ptr.add(i).cast(), q16);
            }
            let z16 = _mm_cmpeq_epi8_mask(q16, zero128);
            if z16 != u16::MAX {
              let f16 = _mm_cmpeq_epi8_mask(q16, all255_128);
              let dp = dst_ptr.add(i);
              if f16 == u16::MAX {
                if OPAQUE {
                  _mm512_storeu_si512(dp.cast(), solid_vec512);
                } else {
                  blend_uniform_16!(dp);
                }
              } else {
                blend_aa_16!(dp, q16);
              }
            }
          }
          i += 16;
        }

        // Unified masked tail for remaining 1..=15 pixels (1..=8 single-ZMM or 9..=15 single masked-16).
        let rem = n - i;
        if rem != 0 {
          if rem <= 8 {
            let mask8 = ((1u32 << rem) - 1) as u8;
            let p = row_ptr.add(i);
            let d8 = _mm_maskz_loadu_epi16(mask8, p);
            if _mm_testz_si128(d8, d8) != 0 {
              if capture {
                _mm_mask_storeu_epi8(cov_ptr.add(i).cast(), u16::from(mask8), _mm_set1_epi8(cur_cov as i8));
              }
              if cur_cov == 255 {
                let dp = dst_ptr.add(i);
                if OPAQUE {
                  _mm256_mask_storeu_epi32(dp.cast(), mask8, solid_vec256);
                } else {
                  blend_uniform_8_masked!(dp, mask8);
                }
              } else if cur_cov != 0 {
                fill_uniform_partial_avx512::<OPAQUE>(dst_ptr.add(i), 0, u16::from(mask8), cur_cov, sr, sg, sb, sa);
              }
            } else {
              _mm_mask_storeu_epi16(p, mask8, zero128);
              let t1 = _mm_add_epi16(d8, _mm_slli_si128::<2>(d8));
              let t2 = _mm_add_epi16(t1, _mm_slli_si128::<4>(t1));
              let t3 = _mm_add_epi16(t2, _mm_slli_si128::<8>(t2));
              let sv8 = _mm_add_epi16(_mm256_castsi256_si128(sum_v256), t3);
              let p8 = _mm_cvtusepi16_epi8(_mm_abs_epi16(sv8));
              if capture {
                _mm_mask_storeu_epi8(cov_ptr.add(i).cast(), u16::from(mask8), p8);
              }
              let nz_mask = mask8 & (_mm_cmpneq_epi8_mask(p8, zero128) as u8);
              if nz_mask != 0 {
                let dp = dst_ptr.add(i);
                let f_mask = nz_mask & (_mm_cmpeq_epi8_mask(p8, all255_128) as u8);
                if f_mask == nz_mask {
                  if OPAQUE {
                    _mm256_mask_storeu_epi32(dp.cast(), nz_mask, solid_vec256);
                  } else {
                    blend_uniform_8_masked!(dp, nz_mask);
                  }
                } else {
                  blend_aa_8_masked!(dp, nz_mask, p8);
                }
              }
            }
          } else {
            let mask16 = ((1u32 << rem) - 1) as u16;
            let p = row_ptr.add(i);
            let d16 = _mm256_maskz_loadu_epi16(mask16, p);
            if _mm256_testz_si256(d16, d16) != 0 {
              if capture {
                _mm_mask_storeu_epi8(cov_ptr.add(i).cast(), mask16, _mm_set1_epi8(cur_cov as i8));
              }
              if cur_cov == 255 {
                let dp = dst_ptr.add(i);
                if OPAQUE {
                  _mm512_mask_storeu_epi32(dp.cast(), mask16, solid_vec512);
                } else {
                  blend_uniform_16_masked!(dp, mask16);
                }
              } else if cur_cov != 0 {
                fill_uniform_partial_avx512::<OPAQUE>(dst_ptr.add(i), 0, mask16, cur_cov, sr, sg, sb, sa);
              }
            } else {
              _mm256_mask_storeu_epi16(p, mask16, zero256);
              let t1 = _mm256_add_epi16(d16, _mm256_slli_si256::<2>(d16));
              let t2 = _mm256_add_epi16(t1, _mm256_slli_si256::<4>(t1));
              let t3 = _mm256_add_epi16(t2, _mm256_slli_si256::<8>(t2));
              let lo_last = _mm_broadcastw_epi16(_mm_srli_si128::<14>(_mm256_castsi256_si128(t3)));
              let sv16 = _mm256_add_epi16(sum_v256, _mm256_add_epi16(t3, _mm256_set_m128i(lo_last, zero128)));
              let q16 = _mm256_cvtusepi16_epi8(_mm256_abs_epi16(sv16));
              if capture {
                _mm_mask_storeu_epi8(cov_ptr.add(i).cast(), mask16, q16);
              }
              let nz_mask = mask16 & _mm_cmpneq_epi8_mask(q16, zero128);
              if nz_mask != 0 {
                let dp = dst_ptr.add(i);
                let f_mask = nz_mask & _mm_cmpeq_epi8_mask(q16, all255_128);
                if f_mask == nz_mask {
                  if OPAQUE {
                    _mm512_mask_storeu_epi32(dp.cast(), nz_mask, solid_vec512);
                  } else {
                    blend_uniform_16_masked!(dp, nz_mask);
                  }
                } else {
                  blend_aa_16_masked!(dp, nz_mask, q16);
                }
              }
            }
          }
        }
      }
    }

    if capture {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    // SAFETY: `stride == w + 1` and `x0 + n = x1 <= w < stride`, so `row_ptr.add(n)` is the sole spill slot.
    unsafe {
      *row_ptr.add(n) = 0;
    }
  }
  (min_x, max_x, min_y, max_y)
}

/// Fused AVX-512 `Q7.8` `i16` sweep + radial gradient fill: 32-wide AVX-512BW
/// delta scan with bitmask `trailing_ones()` edge parsing and cross-block `cov == 255`
/// coalescing into single contiguous spans routed directly into AVX-512 two-zone
/// `radial_span_full_with_splits_avx512` (via `radial_span_full_with_splits_avx2`).
///
/// # Safety
/// The CPU must support `avx2,avx512f,avx512bw,avx512dq,avx512vl` (callers check
/// `crate::simd::use_avx2()`/`use_avx512()`). That is the only precondition: every `rows`/`acc`/`pixels`
/// bound (incl. `stride == w + 1`) is validated by the hoisted header guard, which returns early otherwise.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn sweep_and_fill_radial_rows_i16_avx512(
  acc: &mut [i16],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  lut: &[u32; 1024],
  opaque_lut: bool,
  inv_a: f32,
  inv_b: f32,
  inv_c: f32,
  inv_d: f32,
  inv_tx: f32,
  inv_ty: f32,
  sx: f32,
  sy: f32,
  inv_r: f32,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
) -> Option<(usize, usize, usize, usize)> {
  use core::arch::x86_64::{
    _mm256_abs_epi16, _mm256_add_epi16, _mm256_broadcastw_epi16, _mm256_castsi256_si128, _mm256_cmpeq_epi8_mask, _mm256_cvtusepi16_epi8, _mm256_extracti128_si256, _mm256_loadu_si256,
    _mm256_set1_epi8, _mm256_set_m128i, _mm256_setzero_si256, _mm256_slli_si256, _mm256_storeu_si256, _mm256_testz_si256, _mm512_abs_epi16, _mm512_add_epi16, _mm512_bslli_epi128,
    _mm512_castsi512_si256, _mm512_cvtusepi16_epi8, _mm512_loadu_si512, _mm512_maskz_permutexvar_epi16, _mm512_or_si512, _mm512_permutexvar_epi16, _mm512_set1_epi16, _mm512_setr_epi64,
    _mm512_setzero_si512, _mm512_storeu_si512, _mm512_test_epi64_mask, _mm_broadcastw_epi16, _mm_cmpeq_epi8_mask, _mm_extract_epi16, _mm_set1_epi8, _mm_setzero_si128, _mm_srli_si128, _mm_storeu_si128,
  };

  if y_end >= rows.len() || stride != w + 1 || (y_end + 1).saturating_mul(w) > pixels.len() || (y_end + 1).saturating_mul(stride) > acc.len() {
    return None;
  }
  let mut ctx = crate::simd::RadialHoisted::new(lut, w, y_end + 1, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, sx, sy, inv_r)?;
  if y_end - y_start < 16 {
    ctx.smooth_step = 1;
    ctx.tail_smooth_step = 1;
  }
  let lut_ptr = lut.as_ptr();
  let zero512 = _mm512_setzero_si512();
  let zero256 = _mm256_setzero_si256();
  let zero128 = _mm_setzero_si128();
  let all255_256 = _mm256_set1_epi8(-1);
  let all255_128 = _mm_set1_epi8(-1);
  let idx_02 = _mm512_setr_epi64(
    0,
    0,
    0x0007_0007_0007_0007,
    0x0007_0007_0007_0007,
    0,
    0,
    0x0017_0017_0017_0017,
    0x0017_0017_0017_0017,
  );
  let idx_15 = _mm512_set1_epi16(15);
  let idx_31 = _mm512_set1_epi16(31);
  // SAFETY: `(y_end + 1) * stride <= acc.len()` and `(y_end + 1) * w <= pixels.len()` checked above.
  let mut row_acc_ptr = unsafe { acc.as_mut_ptr().add(y_start * stride) };
  // SAFETY: header guard gives `(y_end + 1) * w <= pixels.len()` and `y_start <= y_end`, so `y_start * w` is in
  // bounds; derived once from `pixels` (no later slice access).
  let mut row_dst_ptr = unsafe { pixels.as_mut_ptr().add(y_start * w) };
  let rows_ptr = rows.as_mut_ptr();
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;

  /// # Safety
  /// The CPU must support AVX2, `lut_ptr` must point to 1024 readable `u32`s, and `dst_slice`/`col`/split
  /// bounds must satisfy `crate::simd::radial_span_full_with_splits_avx2`'s contract.
  #[inline]
  #[allow(clippy::too_many_arguments)]
  unsafe fn radial_span_avx2_dispatch(
    opaque_lut: bool,
    dst_slice: &mut [u32],
    lut_ptr: *const u32,
    ctx: &crate::simd::RadialHoisted,
    row_sx0: f32,
    row_sy0: f32,
    col: usize,
    row_lo: usize,
    row_hi: usize,
    flat_lo: usize,
    flat_hi: usize,
  ) {
    // SAFETY: caller verified AVX2 (the `radial_span_full_with_splits_avx2` precondition), `lut_ptr` points to the
    // 1024-entry LUT, and `dst_slice` is a valid exclusive row span.
    unsafe {
      if opaque_lut {
        crate::simd::radial_span_full_with_splits_avx2::<true>(dst_slice, lut_ptr, ctx, row_sx0, row_sy0, col, row_lo, row_hi, flat_lo, flat_hi);
      } else {
        crate::simd::radial_span_full_with_splits_avx2::<false>(dst_slice, lut_ptr, ctx, row_sx0, row_sy0, col, row_lo, row_hi, flat_lo, flat_hi);
      }
    }
  }

  #[inline(always)]
  #[allow(clippy::too_many_arguments)]
  fn blend_edge_px(
    opaque: bool,
    d: &mut u32,
    covu: u32,
    col: usize,
    row_lo: usize,
    row_hi: usize,
    row_sx0: f32,
    row_sy0: f32,
    ctx: &crate::simd::RadialHoisted,
    lut: &[u32; 1024],
  ) {
    let src = if col < row_lo || col >= row_hi {
      ctx.outer_px
    } else {
      let xf = (col as i32) as f32;
      let sxx = row_sx0 + xf * ctx.sda;
      let syy = row_sy0 + xf * ctx.sdb;
      let sq = (sxx * sxx + syy * syy).sqrt().min(1023.0);
      // SAFETY: `sq` is finite in `[0.0, 1023.0]`.
      let idx = unsafe { (sq + 0.5).to_int_unchecked::<i32>() as usize };
      lut[idx & 1023]
    };
    if (src >> 24) != 0 {
      let s_rb = crate::simd::div255_round_pair(src & 0x00ff_00ff, covu);
      let s_ga_hi = crate::simd::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
      if opaque && *d == 0 {
        *d = s_rb | s_ga_hi;
      } else {
        *d = crate::simd::blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - (s_ga_hi >> 24));
      }
    }
  }

  for y in y_start..=y_end {
    let cur_acc_ptr = row_acc_ptr;
    let cur_dst_ptr = row_dst_ptr;
    // SAFETY: `y <= y_end`, so stepping at end of loop stays within or 1-row past buffer end.
    unsafe {
      row_acc_ptr = row_acc_ptr.add(stride);
      row_dst_ptr = row_dst_ptr.add(w);
    }
    // SAFETY: `y <= y_end < rows.len()`.
    let (rx0, rx1) = unsafe { *rows_ptr.add(y) };
    if rx0 == ROW_EMPTY.0 || rx0 > rx1 {
      continue;
    }
    // SAFETY: `y <= y_end < rows.len()`.
    unsafe {
      *rows_ptr.add(y) = ROW_EMPTY;
    }
    let x0 = rx0 as usize;
    let clear_x1 = (rx1 as usize + 2).min(stride);
    if x0 >= w {
      if x0 < clear_x1 {
        // SAFETY: `x0 < clear_x1 <= stride` within current row.
        unsafe { core::ptr::write_bytes(cur_acc_ptr.add(x0), 0, clear_x1 - x0) };
      }
      continue;
    }
    let x1 = (rx1 as usize + 1).min(w);
    if x1 <= x0 {
      if x0 < clear_x1 {
        // SAFETY: `x0 < clear_x1 <= stride` within current row.
        unsafe { core::ptr::write_bytes(cur_acc_ptr.add(x0), 0, clear_x1 - x0) };
      }
      continue;
    }
    let n = x1 - x0;
    let yf = (y as i32) as f32 + 0.5;
    let row_sx0 = ctx.base_sx0 + ctx.sdc * yf;
    let row_sy0 = ctx.base_sy0 + ctx.sdd * yf;
    let row_splits = ctx.row_splits(w, row_sx0, row_sy0);
    if row_splits.is_none() && !capture {
      // SAFETY: `x0 < x1 + 1 <= stride` within current row.
      unsafe { core::ptr::write_bytes(cur_acc_ptr.add(x0), 0, n + 1) };
      continue;
    }
    let (skip_blend, row_lo, row_hi, flat_lo, flat_hi) = match row_splits {
      Some((lo, hi, flo, fhi)) => (false, lo, hi, flo, fhi),
      None => (true, w, w, 0, 0),
    };
    if !skip_blend {
      min_x = min_x.min(x0);
      max_x = max_x.max(x1);
      if min_y == usize::MAX {
        min_y = y;
      }
      max_y = y;
      if let Some(ref mut cb) = on_row {
        cb(y, x0, x1);
      }
    }
    let cov_ptr = if capture {
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` just ran, so `capacity >= len + n` and `as_mut_ptr().add(len)` stays inside the
      // allocation; `cov_ptr` is only written at `[0, n)` before `set_len`, and `data_out` is not touched in between.
      unsafe { data_out.as_mut_ptr().add(data_out.len()) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: `x0 < x1 <= w < stride`, so `cur_acc_ptr + x0` and `cur_dst_ptr + x0` are in bounds.
    let row_ptr = unsafe { cur_acc_ptr.add(x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { cur_dst_ptr.add(x0) };
    let mut sum_v = zero512;
    let mut cur_cov: u8 = 0;
    let mut i = 0usize;
    let mut full_start = usize::MAX;
    let mut cov_tmp = [0u8; 32];

    // SAFETY: Bounds verified above (`(y_end+1)*w <= pixels.len()`, `(y_end+1)*stride <= acc.len()`,
    // `x0 + n = x1 <= w <= stride`, `cov_ptr` has `>= n` reserved bytes when `capture`).
    unsafe {
      while i + 32 <= n {
        let p = row_ptr.add(i).cast();
        let d = _mm512_loadu_si512(p);
        if _mm512_test_epi64_mask(d, d) == 0 {
          if cur_cov == 0 {
            if !skip_blend && full_start != usize::MAX {
              let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(full_start), i - full_start);
              radial_span_avx2_dispatch(opaque_lut, dst_slice, lut_ptr, &ctx, row_sx0, row_sy0, x0 + full_start, row_lo, row_hi, flat_lo, flat_hi);
              full_start = usize::MAX;
            }
            if capture {
              _mm256_storeu_si256(cov_ptr.add(i).cast(), zero256);
            }
            i += 32;
            while i + 128 <= n {
              let q = row_ptr.add(i);
              let z0 = _mm512_or_si512(_mm512_loadu_si512(q.cast()), _mm512_loadu_si512(q.add(32).cast()));
              let z1 = _mm512_or_si512(_mm512_loadu_si512(q.add(64).cast()), _mm512_loadu_si512(q.add(96).cast()));
              let z = _mm512_or_si512(z0, z1);
              if _mm512_test_epi64_mask(z, z) != 0 {
                break;
              }
              if capture {
                _mm256_storeu_si256(cov_ptr.add(i).cast(), zero256);
                _mm256_storeu_si256(cov_ptr.add(i + 32).cast(), zero256);
                _mm256_storeu_si256(cov_ptr.add(i + 64).cast(), zero256);
                _mm256_storeu_si256(cov_ptr.add(i + 96).cast(), zero256);
              }
              i += 128;
            }
            while i + 32 <= n {
              let dn = _mm512_loadu_si512(row_ptr.add(i).cast());
              if _mm512_test_epi64_mask(dn, dn) != 0 {
                break;
              }
              if capture {
                _mm256_storeu_si256(cov_ptr.add(i).cast(), zero256);
              }
              i += 32;
            }
            continue;
          }
          if cur_cov == 255 {
            if !skip_blend && full_start == usize::MAX {
              full_start = i;
            }
            if capture {
              _mm256_storeu_si256(cov_ptr.add(i).cast(), all255_256);
            }
            i += 32;
            while i + 128 <= n {
              let q = row_ptr.add(i);
              let z0 = _mm512_or_si512(_mm512_loadu_si512(q.cast()), _mm512_loadu_si512(q.add(32).cast()));
              let z1 = _mm512_or_si512(_mm512_loadu_si512(q.add(64).cast()), _mm512_loadu_si512(q.add(96).cast()));
              let z = _mm512_or_si512(z0, z1);
              if _mm512_test_epi64_mask(z, z) != 0 {
                break;
              }
              if capture {
                _mm256_storeu_si256(cov_ptr.add(i).cast(), all255_256);
                _mm256_storeu_si256(cov_ptr.add(i + 32).cast(), all255_256);
                _mm256_storeu_si256(cov_ptr.add(i + 64).cast(), all255_256);
                _mm256_storeu_si256(cov_ptr.add(i + 96).cast(), all255_256);
              }
              i += 128;
            }
            while i + 32 <= n {
              let dn = _mm512_loadu_si512(row_ptr.add(i).cast());
              if _mm512_test_epi64_mask(dn, dn) != 0 {
                break;
              }
              if capture {
                _mm256_storeu_si256(cov_ptr.add(i).cast(), all255_256);
              }
              i += 32;
            }
            continue;
          }
          if !skip_blend && full_start != usize::MAX {
            let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(full_start), i - full_start);
            radial_span_avx2_dispatch(opaque_lut, dst_slice, lut_ptr, &ctx, row_sx0, row_sy0, x0 + full_start, row_lo, row_hi, flat_lo, flat_hi);
            full_start = usize::MAX;
          }
          if capture {
            _mm256_storeu_si256(cov_ptr.add(i).cast(), _mm256_set1_epi8(cur_cov as i8));
          }
          if !skip_blend {
            let covu = u32::from(cur_cov);
            for k in 0..32 {
              blend_edge_px(opaque_lut, &mut *dst_ptr.add(i + k), covu, x0 + i + k, row_lo, row_hi, row_sx0, row_sy0, &ctx, lut);
            }
          }
          i += 32;
          continue;
        }
        _mm512_storeu_si512(p, zero512);
        let t1 = _mm512_add_epi16(d, _mm512_bslli_epi128::<2>(d));
        let t2 = _mm512_add_epi16(t1, _mm512_bslli_epi128::<4>(t1));
        let t3 = _mm512_add_epi16(t2, _mm512_bslli_epi128::<8>(t2));
        let t4 = _mm512_add_epi16(t3, _mm512_maskz_permutexvar_epi16(0xFF00_FF00, idx_02, t3));
        let t5 = _mm512_add_epi16(t4, _mm512_maskz_permutexvar_epi16(0xFFFF_0000, idx_15, t4));
        let sv = _mm512_add_epi16(sum_v, t5);
        sum_v = _mm512_permutexvar_epi16(idx_31, sv);
        let q32 = _mm512_cvtusepi16_epi8(_mm512_abs_epi16(sv));
        if capture {
          _mm256_storeu_si256(cov_ptr.add(i).cast(), q32);
        }
        let q_hi = _mm256_extracti128_si256::<1>(q32);
        cur_cov = (_mm_extract_epi16::<7>(q_hi) >> 8) as u8;
        if !skip_blend {
          let z_mask = _mm256_cmpeq_epi8_mask(q32, zero256);
          if z_mask == u32::MAX {
            if full_start != usize::MAX {
              let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(full_start), i - full_start);
              radial_span_avx2_dispatch(opaque_lut, dst_slice, lut_ptr, &ctx, row_sx0, row_sy0, x0 + full_start, row_lo, row_hi, flat_lo, flat_hi);
              full_start = usize::MAX;
            }
          } else {
            let f_mask = _mm256_cmpeq_epi8_mask(q32, all255_256);
            if f_mask == u32::MAX {
              if full_start == usize::MAX {
                full_start = i;
              }
            } else {
              _mm256_storeu_si256(cov_tmp.as_mut_ptr().cast(), q32);
              for half in 0..2usize {
                let h_off = half * 16;
                let z16 = ((z_mask >> h_off) & 0xffff) as u16;
                let f16 = ((f_mask >> h_off) & 0xffff) as u16;
                if f16 == u16::MAX {
                  if full_start == usize::MAX {
                    full_start = i + h_off;
                  }
                  continue;
                }
                if full_start != usize::MAX {
                  let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(full_start), i + h_off - full_start);
                  radial_span_avx2_dispatch(opaque_lut, dst_slice, lut_ptr, &ctx, row_sx0, row_sy0, x0 + full_start, row_lo, row_hi, flat_lo, flat_hi);
                  full_start = usize::MAX;
                }
                if z16 == u16::MAX {
                  continue;
                }
                let mut k = 0usize;
                while k < 16 {
                  let rem_z = (z16 >> k).trailing_ones() as usize;
                  if rem_z > 0 {
                    k += rem_z;
                    continue;
                  }
                  let rem_f = (f16 >> k).trailing_ones() as usize;
                  if rem_f > 0 {
                    let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(i + h_off + k), rem_f);
                    radial_span_avx2_dispatch(opaque_lut, dst_slice, lut_ptr, &ctx, row_sx0, row_sy0, x0 + i + h_off + k, row_lo, row_hi, flat_lo, flat_hi);
                    k += rem_f;
                    continue;
                  }
                  blend_edge_px(opaque_lut, &mut *dst_ptr.add(i + h_off + k), u32::from(cov_tmp[h_off + k]), x0 + i + h_off + k, row_lo, row_hi, row_sx0, row_sy0, &ctx, lut);
                  k += 1;
                }
              }
            }
          }
        }
        i += 32;
      }

      let mut sum_v256 = _mm512_castsi512_si256(sum_v);
      if i + 16 <= n {
        let p = row_ptr.add(i).cast();
        let d16 = _mm256_loadu_si256(p);
        let q16 = if _mm256_testz_si256(d16, d16) != 0 {
          _mm_set1_epi8(cur_cov as i8)
        } else {
          _mm256_storeu_si256(p, zero256);
          let t1 = _mm256_add_epi16(d16, _mm256_slli_si256::<2>(d16));
          let t2 = _mm256_add_epi16(t1, _mm256_slli_si256::<4>(t1));
          let t3 = _mm256_add_epi16(t2, _mm256_slli_si256::<8>(t2));
          let lo_last = _mm_broadcastw_epi16(_mm_srli_si128::<14>(_mm256_castsi256_si128(t3)));
          let sv16 = _mm256_add_epi16(sum_v256, _mm256_add_epi16(t3, _mm256_set_m128i(lo_last, zero128)));
          let sv_hi = _mm256_extracti128_si256::<1>(sv16);
          sum_v256 = _mm256_broadcastw_epi16(_mm_srli_si128::<14>(sv_hi));
          _mm256_cvtusepi16_epi8(_mm256_abs_epi16(sv16))
        };
        if capture {
          _mm_storeu_si128(cov_ptr.add(i).cast(), q16);
        }
        if !skip_blend {
          let z16 = _mm_cmpeq_epi8_mask(q16, zero128);
          let f16 = _mm_cmpeq_epi8_mask(q16, all255_128);
          if f16 == u16::MAX {
            if full_start == usize::MAX {
              full_start = i;
            }
          } else {
            if full_start != usize::MAX {
              let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(full_start), i - full_start);
              radial_span_avx2_dispatch(opaque_lut, dst_slice, lut_ptr, &ctx, row_sx0, row_sy0, x0 + full_start, row_lo, row_hi, flat_lo, flat_hi);
              full_start = usize::MAX;
            }
            if z16 != u16::MAX {
              _mm_storeu_si128(cov_tmp.as_mut_ptr().cast(), q16);
              let mut k = 0usize;
              while k < 16 {
                let rem_z = (z16 >> k).trailing_ones() as usize;
                if rem_z > 0 {
                  k += rem_z;
                  continue;
                }
                let rem_f = (f16 >> k).trailing_ones() as usize;
                if rem_f > 0 {
                  let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(i + k), rem_f);
                  radial_span_avx2_dispatch(opaque_lut, dst_slice, lut_ptr, &ctx, row_sx0, row_sy0, x0 + i + k, row_lo, row_hi, flat_lo, flat_hi);
                  k += rem_f;
                  continue;
                }
                blend_edge_px(opaque_lut, &mut *dst_ptr.add(i + k), u32::from(cov_tmp[k]), x0 + i + k, row_lo, row_hi, row_sx0, row_sy0, &ctx, lut);
                k += 1;
              }
            }
          }
        }
        i += 16;
      }

      if !skip_blend && full_start != usize::MAX {
        let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(full_start), i - full_start);
        radial_span_avx2_dispatch(opaque_lut, dst_slice, lut_ptr, &ctx, row_sx0, row_sy0, x0 + full_start, row_lo, row_hi, flat_lo, flat_hi);
      }

      let mut sum = (_mm_extract_epi16::<0>(_mm256_castsi256_si128(sum_v256)) as i16) as i32;
      while i < n {
        let p = row_ptr.add(i);
        let delta = *p as i32;
        *p = 0;
        sum += delta;
        let cov = sum.abs().min(255) as u32;
        if capture {
          *cov_ptr.add(i) = cov as u8;
        }
        if !skip_blend && cov != 0 {
          if cov == 255 {
            let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(i), 1);
            radial_span_avx2_dispatch(opaque_lut, dst_slice, lut_ptr, &ctx, row_sx0, row_sy0, x0 + i, row_lo, row_hi, flat_lo, flat_hi);
          } else {
            blend_edge_px(opaque_lut, &mut *dst_ptr.add(i), cov, x0 + i, row_lo, row_hi, row_sx0, row_sy0, &ctx, lut);
          }
        }
        i += 1;
      }
    }

    if capture {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    // SAFETY: `stride == w + 1` and `x0 + n = x1 <= w`, so `row_ptr.add(n)` is the single spill slot at `x1 < stride`.
    unsafe {
      *row_ptr.add(n) = 0;
    }
  }
  Some((min_x, max_x, min_y, max_y))
}

/// Fused AVX2 `Q7.8` `i16` sweep + radial gradient fill: coalesces consecutive
/// zero-delta `cov == 255` interior blocks into single contiguous spans routed
/// directly into `radial_span_full_with_splits_avx2` (`smooth_step` + flat-band
/// clipping) while skipping zero-coverage runs in 16-pixel chunks.
///
/// # Safety
/// The CPU must support `avx2` (callers check `crate::simd::use_avx2()`/`use_avx512()`). That is the only
/// precondition: every `rows`/`acc`/`pixels` bound (incl. `stride == w + 1`) is validated by the hoisted
/// header guard, which returns early otherwise.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn sweep_and_fill_radial_rows_i16_avx2(
  acc: &mut [i16],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  lut: &[u32; 1024],
  opaque_lut: bool,
  inv_a: f32,
  inv_b: f32,
  inv_c: f32,
  inv_d: f32,
  inv_tx: f32,
  inv_ty: f32,
  sx: f32,
  sy: f32,
  inv_r: f32,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
) -> Option<(usize, usize, usize, usize)> {
  use core::arch::x86_64::{
    _mm256_abs_epi16, _mm256_add_epi16, _mm256_broadcastw_epi16, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_setzero_si256,
    _mm256_slli_si256, _mm256_storeu_si256, _mm256_testz_si256, _mm_extract_epi16, _mm_packus_epi16, _mm_set1_epi8, _mm_setzero_si128, _mm_srli_si128, _mm_storeu_si128,
  };

  // Hoisted bounds guard (was only established by the caller): every raw `acc`/`pixels`
  // access below is at `y * stride + x` / `y * w + x` with `y <= y_end`, `x < stride`/`x < w`.
  if y_end >= rows.len() || y_start > y_end || stride != w + 1 || (y_end + 1).saturating_mul(w) > pixels.len() || (y_end + 1).saturating_mul(stride) > acc.len() {
    return None;
  }
  let mut ctx = crate::simd::RadialHoisted::new(lut, w, y_end + 1, inv_a, inv_b, inv_c, inv_d, inv_tx, inv_ty, sx, sy, inv_r)?;
  if y_end - y_start < 16 {
    ctx.smooth_step = 1;
    ctx.tail_smooth_step = 1;
  }
  if ctx.smooth_step == 1 && !ctx.is_constant && !ctx.has_inner && !ctx.outer_zero && crate::simd::use_avx512() && (y_end - y_start) < 48 {
    return None;
  }
  let lut_ptr = lut.as_ptr();
  let zero256 = _mm256_setzero_si256();
  let zero128 = _mm_setzero_si128();
  let all255_128 = _mm_set1_epi8(-1);
  let acc_base_ptr = acc.as_mut_ptr();
  let pix_base_ptr = pixels.as_mut_ptr();
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;

  /// # Safety
  /// The CPU must support AVX2, `lut_ptr` must point to 1024 readable `u32`s, and `dst_slice`/`col`/split
  /// bounds must satisfy `crate::simd::radial_span_full_with_splits_avx2`'s contract.
  #[inline]
  #[allow(clippy::too_many_arguments)]
  unsafe fn radial_span_avx2_dispatch(
    opaque_lut: bool,
    dst_slice: &mut [u32],
    lut_ptr: *const u32,
    ctx: &crate::simd::RadialHoisted,
    row_sx0: f32,
    row_sy0: f32,
    col: usize,
    row_lo: usize,
    row_hi: usize,
    flat_lo: usize,
    flat_hi: usize,
  ) {
    // SAFETY: caller verified AVX2 (the `radial_span_full_with_splits_avx2` precondition), `lut_ptr` points to the
    // 1024-entry LUT, and `dst_slice` is a valid exclusive row span.
    unsafe {
      if opaque_lut {
        crate::simd::radial_span_full_with_splits_avx2::<true>(dst_slice, lut_ptr, ctx, row_sx0, row_sy0, col, row_lo, row_hi, flat_lo, flat_hi);
      } else {
        crate::simd::radial_span_full_with_splits_avx2::<false>(dst_slice, lut_ptr, ctx, row_sx0, row_sy0, col, row_lo, row_hi, flat_lo, flat_hi);
      }
    }
  }

  #[inline(always)]
  #[allow(clippy::too_many_arguments)]
  fn blend_edge_px(
    opaque: bool,
    d: &mut u32,
    covu: u32,
    col: usize,
    row_lo: usize,
    row_hi: usize,
    row_sx0: f32,
    row_sy0: f32,
    ctx: &crate::simd::RadialHoisted,
    lut: &[u32; 1024],
  ) {
    let src = if col < row_lo || col >= row_hi {
      ctx.outer_px
    } else {
      let xf = (col as i32) as f32;
      let sxx = row_sx0 + xf * ctx.sda;
      let syy = row_sy0 + xf * ctx.sdb;
      let sq = (sxx * sxx + syy * syy).sqrt().min(1023.0);
      // SAFETY: `sq` is finite in `[0.0, 1023.0]`.
      let idx = unsafe { (sq + 0.5).to_int_unchecked::<i32>() as usize };
      lut[idx & 1023]
    };
    if (src >> 24) != 0 {
      let s_rb = crate::simd::div255_round_pair(src & 0x00ff_00ff, covu);
      let s_ga_hi = crate::simd::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
      if opaque && *d == 0 {
        *d = s_rb | s_ga_hi;
      } else {
        *d = crate::simd::blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - (s_ga_hi >> 24));
      }
    }
  }

  for y in y_start..=y_end {
    let (rx0, rx1) = rows[y];
    if rx0 > rx1 {
      continue;
    }
    rows[y] = (u32::MAX, 0);
    let x0 = rx0 as usize;
    let clear_x1 = (rx1 as usize + 1).min(stride);
    let row_base_acc = y * stride;
    if x0 >= w {
      if x0 < clear_x1 {
        // SAFETY: `y <= y_end` and the header guard gives `(y_end + 1) * stride <= acc.len()`;
        // `x0 < clear_x1 <= stride`, so `[y*stride + x0, y*stride + clear_x1)` is in bounds. Written via
        // `acc_base_ptr` (not `acc[..]`) so the raw pointer stays valid under Stacked/Tree Borrows.
        unsafe { core::ptr::write_bytes(acc_base_ptr.add(row_base_acc + x0), 0, clear_x1 - x0) };
      }
      continue;
    }
    let x1 = (rx1 as usize + 1).min(w);
    let n = x1 - x0;
    let yf = (y as i32) as f32 + 0.5;
    let row_sx0 = ctx.base_sx0 + ctx.sdc * yf;
    let row_sy0 = ctx.base_sy0 + ctx.sdd * yf;
    let row_splits = ctx.row_splits(w, row_sx0, row_sy0);
    if row_splits.is_none() && !capture {
      if x0 < clear_x1 {
        // SAFETY: `y <= y_end` and the header guard gives `(y_end + 1) * stride <= acc.len()`;
        // `x0 < clear_x1 <= stride`, so `[y*stride + x0, y*stride + clear_x1)` is in bounds. Written via
        // `acc_base_ptr` (not `acc[..]`) so the raw pointer stays valid under Stacked/Tree Borrows.
        unsafe { core::ptr::write_bytes(acc_base_ptr.add(row_base_acc + x0), 0, clear_x1 - x0) };
      }
      continue;
    }
    let (skip_blend, row_lo, row_hi, flat_lo, flat_hi) = match row_splits {
      Some((lo, hi, flo, fhi)) => (false, lo, hi, flo, fhi),
      None => (true, w, w, 0, 0),
    };
    if !skip_blend {
      if x0 < min_x {
        min_x = x0;
      }
      if x1 > max_x {
        max_x = x1;
      }
      if y < min_y {
        min_y = y;
      }
      if y > max_y {
        max_y = y;
      }
      if let Some(ref mut cb) = on_row {
        cb(y, x0, x1);
      }
    }
    let cov_ptr = if capture {
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` just ran, so `capacity >= len + n` and `as_mut_ptr().add(len)` stays inside the
      // allocation; `cov_ptr` is only written at `[0, n)` before `set_len`, and `data_out` is not touched in between.
      unsafe { data_out.as_mut_ptr().add(data_out.len()) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: header guard gives `(y_end + 1) * stride <= acc.len()` and `stride == w + 1`; with `y <= y_end` and
    // `x0 < x1 <= w`, the row span `[y*stride + x0, y*stride + x1]` is in bounds.
    let row_ptr = unsafe { acc_base_ptr.add(row_base_acc + x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { pix_base_ptr.add(y * w + x0) };
    let mut sum_v = zero256;
    let mut cur_cov: u8 = 0;
    let mut i = 0usize;
    let mut cov_tmp = [0u8; 16];

    // SAFETY: every access is `row_ptr`/`dst_ptr`/`cov_ptr` at offsets `[i, i + K)` with `i + K <= n` (vector steps)
    // or `i < n` (scalar tail), each pointer valid for `n` elements (see above); LUT indices are clamped to
    // `0..=1023`; AVX2/AVX-512 was verified by the caller (see this fn's `# Safety`).
    unsafe {
      while i + 16 <= n {
        let p = row_ptr.add(i).cast();
        let d = _mm256_loadu_si256(p);
        if _mm256_testz_si256(d, d) != 0 {
          if cur_cov == 0 {
            if capture {
              _mm_storeu_si128(cov_ptr.add(i).cast(), zero128);
            }
            i += 16;
            while i + 16 <= n {
              let dn = _mm256_loadu_si256(row_ptr.add(i).cast());
              if _mm256_testz_si256(dn, dn) == 0 {
                break;
              }
              if capture {
                _mm_storeu_si128(cov_ptr.add(i).cast(), zero128);
              }
              i += 16;
            }
            continue;
          }
          if cur_cov == 255 {
            let run_start = i;
            if capture {
              _mm_storeu_si128(cov_ptr.add(i).cast(), all255_128);
            }
            i += 16;
            while i + 16 <= n {
              let dn = _mm256_loadu_si256(row_ptr.add(i).cast());
              if _mm256_testz_si256(dn, dn) == 0 {
                break;
              }
              if capture {
                _mm_storeu_si128(cov_ptr.add(i).cast(), all255_128);
              }
              i += 16;
            }
            if !skip_blend {
              let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(run_start), i - run_start);
              radial_span_avx2_dispatch(opaque_lut, dst_slice, lut_ptr, &ctx, row_sx0, row_sy0, x0 + run_start, row_lo, row_hi, flat_lo, flat_hi);
            }
            continue;
          }
          // Constant partial coverage across 16 pixels (rare).
          if capture {
            _mm_storeu_si128(cov_ptr.add(i).cast(), _mm_set1_epi8(cur_cov as i8));
          }
          if !skip_blend {
            let covu = u32::from(cur_cov);
            for k in 0..16 {
              blend_edge_px(opaque_lut, &mut *dst_ptr.add(i + k), covu, x0 + i + k, row_lo, row_hi, row_sx0, row_sy0, &ctx, lut);
            }
          }
          i += 16;
          continue;
        }
        _mm256_storeu_si256(p, zero256);
        let t1 = _mm256_add_epi16(d, _mm256_slli_si256::<2>(d));
        let t2 = _mm256_add_epi16(t1, _mm256_slli_si256::<4>(t1));
        let t3 = _mm256_add_epi16(t2, _mm256_slli_si256::<8>(t2));
        let lo_last = _mm256_broadcastw_epi16(_mm_srli_si128::<14>(_mm256_castsi256_si128(t3)));
        let carry_hi = _mm256_add_epi16(t3, _mm256_permute2x128_si256::<0x08>(lo_last, zero256));
        let sv = _mm256_add_epi16(sum_v, carry_hi);
        let sv_hi = _mm256_extracti128_si256::<1>(sv);
        sum_v = _mm256_broadcastw_epi16(_mm_srli_si128::<14>(sv_hi));
        let abs_sv = _mm256_abs_epi16(sv);
        let q16 = _mm_packus_epi16(_mm256_castsi256_si128(abs_sv), _mm256_extracti128_si256::<1>(abs_sv));
        if capture {
          _mm_storeu_si128(cov_ptr.add(i).cast(), q16);
        }
        _mm_storeu_si128(cov_tmp.as_mut_ptr().cast(), q16);
        cur_cov = cov_tmp[15];
        if !skip_blend {
          let mut k = 0usize;
          while k < 16 {
            let c = cov_tmp[k];
            if c == 0 {
              k += 1;
              continue;
            }
            if c == 255 {
              let ks = k;
              k += 1;
              while k < 16 && cov_tmp[k] == 255 {
                k += 1;
              }
              let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(i + ks), k - ks);
              radial_span_avx2_dispatch(opaque_lut, dst_slice, lut_ptr, &ctx, row_sx0, row_sy0, x0 + i + ks, row_lo, row_hi, flat_lo, flat_hi);
              continue;
            }
            blend_edge_px(opaque_lut, &mut *dst_ptr.add(i + k), u32::from(c), x0 + i + k, row_lo, row_hi, row_sx0, row_sy0, &ctx, lut);
            k += 1;
          }
        }
        i += 16;
      }

      let mut sum = (_mm_extract_epi16::<0>(_mm256_castsi256_si128(sum_v)) as i16) as i32;
      while i < n {
        let p = row_ptr.add(i);
        let delta = *p as i32;
        *p = 0;
        sum += delta;
        let cov = sum.abs().min(255) as u32;
        if capture {
          *cov_ptr.add(i) = cov as u8;
        }
        if !skip_blend && cov != 0 {
          if cov == 255 {
            let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(i), 1);
            radial_span_avx2_dispatch(opaque_lut, dst_slice, lut_ptr, &ctx, row_sx0, row_sy0, x0 + i, row_lo, row_hi, flat_lo, flat_hi);
          } else {
            blend_edge_px(opaque_lut, &mut *dst_ptr.add(i), cov, x0 + i, row_lo, row_hi, row_sx0, row_sy0, &ctx, lut);
          }
        }
        i += 1;
      }
    }

    if capture {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    if x1 < clear_x1 {
      // SAFETY: `x1 < clear_x1 <= stride`, so the spill slots `y*stride + x1` (and `+ 1` only when `< clear_x1`) lie
      // inside row `y` of the guarded accumulator.
      unsafe {
        let sp = acc_base_ptr.add(row_base_acc + x1);
        *sp = 0;
        if x1 + 1 < clear_x1 {
          *sp.add(1) = 0;
        }
      }
    }
  }
  Some((min_x, max_x, min_y, max_y))
}

/// Fused AVX-512 `Q7.8` `i16` sweep + linear gradient fill: 32-wide AVX-512BW
/// delta scan with bitmask `trailing_ones()` edge parsing, full cross-block
/// `cov == 255` coalescing into single contiguous `linear_lut_fill` / `linear_lut_over`
/// spans, and constant-row fast path when `dtx == 0.0`.
/// Fused native AVX-512 `Q7.8` `i16` sweep + linear gradient fill: zero `vzeroupper`,
/// zero external `linear_lut_*` calls/spills, in-lane `vpermd`/`vpermi2d`/`vpgatherdd`,
/// in-lane `vpunpcklbw`/`vpackuswb` SrcOver + AA blending, `n <= 8` fast path, and
/// unified masked 1..=15px tail.
///
/// # Safety
/// The CPU must support `avx2,avx512f,avx512bw,avx512dq,avx512vl` (callers check
/// `crate::simd::use_avx2()`/`use_avx512()`). That is the only precondition: every `rows`/`acc`/`pixels`
/// bound (incl. `stride == w + 1`) is validated by the hoisted header guard, which returns early otherwise.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn sweep_and_fill_linear_rows_i16_avx512(
  acc: &mut [i16],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  lut: &[u32; 1024],
  opaque_lut: bool,
  base_t0: f32,
  dtx: f32,
  dty: f32,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
) -> (usize, usize, usize, usize) {
  use core::arch::x86_64::{
    _mm256_abs_epi16, _mm256_add_epi16, _mm256_add_ps, _mm256_broadcastq_epi64, _mm256_broadcastsi128_si256, _mm256_broadcastw_epi16, _mm256_castsi256_si128, _mm256_cmpeq_epi8_mask,
    _mm256_cvttps_epi32, _mm256_cvtusepi16_epi8, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_mask_storeu_epi16, _mm256_mask_storeu_epi32, _mm256_maskz_loadu_epi16,
    _mm256_maskz_loadu_epi32, _mm256_max_ps, _mm256_min_ps, _mm256_mmask_i32gather_epi32, _mm256_mul_ps, _mm256_set1_epi8, _mm256_set1_ps, _mm256_set_m128i, _mm256_setr_epi8, _mm256_setr_ps,
    _mm256_setzero_ps, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_slli_si256, _mm256_storeu_si256, _mm256_testz_si256, _mm512_abs_epi16, _mm512_add_epi16, _mm512_add_ps,
    _mm512_bslli_epi128, _mm512_castsi512_si128, _mm512_castsi512_si256, _mm512_cmpeq_epi32_mask, _mm512_cvtepu8_epi16, _mm512_cvttps_epi32, _mm512_cvtusepi16_epi8, _mm512_extracti32x4_epi32,
    _mm512_i32gather_epi32, _mm512_loadu_si512, _mm512_mask_i32gather_epi32, _mm512_mask_storeu_epi32, _mm512_maskz_loadu_epi32, _mm512_maskz_permutexvar_epi16, _mm512_max_ps, _mm512_min_ps,
    _mm512_mul_ps, _mm512_mulhi_epu16, _mm512_mullo_epi16, _mm512_or_si512, _mm512_packus_epi16, _mm512_permutex2var_epi32, _mm512_permutexvar_epi16, _mm512_permutexvar_epi32, _mm512_set1_epi16,
    _mm512_set1_epi32, _mm512_set1_ps, _mm512_setr_epi64, _mm512_setr_ps, _mm512_setzero_ps, _mm512_setzero_si512, _mm512_shufflehi_epi16, _mm512_shufflelo_epi16, _mm512_srli_epi16,
    _mm512_storeu_si512, _mm512_sub_epi16, _mm512_sub_epi32, _mm512_test_epi64_mask, _mm512_unpackhi_epi8, _mm512_unpacklo_epi8, _mm_abs_epi16, _mm_add_epi16, _mm_broadcastw_epi16,
    _mm_cmpeq_epi8_mask, _mm_cmpneq_epi8_mask, _mm_cvtsi128_si32, _mm_cvtusepi16_epi8, _mm_extract_epi16, _mm_extract_epi32, _mm_mask_storeu_epi16, _mm_mask_storeu_epi8, _mm_maskz_loadu_epi16,
    _mm_set1_epi8, _mm_setzero_si128, _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128, _mm_testz_si128,
  };

  if y_end >= rows.len() || stride != w + 1 || (y_end + 1).saturating_mul(w) > pixels.len() || (y_end + 1).saturating_mul(stride) > acc.len() {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let lut_ptr = lut.as_ptr().cast::<i32>();
  let zero512 = _mm512_setzero_si512();
  let zero256 = _mm256_setzero_si256();
  let zero128 = _mm_setzero_si128();
  let all255_256 = _mm256_set1_epi8(-1);
  let all255_128 = _mm_set1_epi8(-1);
  let c127_512 = _mm512_set1_epi16(127);
  let c8081_512 = _mm512_set1_epi16(0x8081u16 as i16);
  let c256_512 = _mm512_set1_epi16(256);
  let zero_f512 = _mm512_setzero_ps();
  let one_f512 = _mm512_set1_ps(1.0);
  let half_f512 = _mm512_set1_ps(0.5);
  let scale_f512 = _mm512_set1_ps(1023.0);
  let lanes16 = _mm512_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0);
  let dtx_v512 = _mm512_set1_ps(dtx);
  let zero_f256 = _mm256_setzero_ps();
  let one_f256 = _mm256_set1_ps(1.0);
  let half_f256 = _mm256_set1_ps(0.5);
  let scale_f256 = _mm256_set1_ps(1023.0);
  let lanes8 = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
  let dtx_v256 = _mm256_set1_ps(dtx);
  let idx_02 = _mm512_setr_epi64(
    0,
    0,
    0x0007_0007_0007_0007,
    0x0007_0007_0007_0007,
    0,
    0,
    0x0017_0017_0017_0017,
    0x0017_0017_0017_0017,
  );
  let idx_15 = _mm512_set1_epi16(15);
  let idx_31 = _mm512_set1_epi16(31);
  let splat_lo_256 = _mm256_setr_epi8(
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7,
  );
  let splat_inlane_lo_256 = _mm256_setr_epi8(
    0, 0, 0, 0, 1, 1, 1, 1, 4, 4, 4, 4, 5, 5, 5, 5, 8, 8, 8, 8, 9, 9, 9, 9, 12, 12, 12, 12, 13, 13, 13, 13,
  );
  let splat_inlane_hi_256 = _mm256_setr_epi8(
    2, 2, 2, 2, 3, 3, 3, 3, 6, 6, 6, 6, 7, 7, 7, 7, 10, 10, 10, 10, 11, 11, 11, 11, 14, 14, 14, 14, 15, 15, 15, 15,
  );

  let dtx_zero = dtx == 0.0;
  let dtx_pos = dtx >= 0.0;
  let span16 = 15.0 * dtx.abs() * 1023.0;
  let safe_span = (base_t0.abs() + (w as f32) * dtx.abs() + ((y_end + 1) as f32) * dty.abs()) < 1e4;
  // 0 = vpermd (<=13.5), 1 = vpermi2d (<=29.5), 2 = vpgatherdd
  let lut_mode: u8 = if safe_span && span16 <= 13.5 {
    0
  } else if safe_span && span16 <= 29.5 {
    1
  } else {
    2
  };
  let lut0_vec512 = _mm512_set1_epi32(lut[0] as i32);
  let lut1_vec512 = _mm512_set1_epi32(lut[1023] as i32);

  macro_rules! splat_alpha_512 {
    ($half:expr) => {{
      let h = $half;
      _mm512_shufflehi_epi16::<0xFF>(_mm512_shufflelo_epi16::<0xFF>(h))
    }};
  }

  macro_rules! gather_lin_16 {
    ($col:expr, $row_t0_v:expr, $row_vec:expr) => {{
      if dtx_zero {
        $row_vec
      } else {
        let kf = _mm512_add_ps(_mm512_set1_ps(($col) as f32), lanes16);
        let t = _mm512_add_ps($row_t0_v, _mm512_mul_ps(kf, dtx_v512));
        let tc = _mm512_min_ps(_mm512_max_ps(t, zero_f512), one_f512);
        let idx = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc, scale_f512), half_f512));
        if lut_mode == 0 {
          let min_i = if dtx_pos {
            _mm_cvtsi128_si32(_mm512_castsi512_si128(idx))
          } else {
            _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(idx))
          };
          let base = (min_i as u32).min(1008) as i32;
          let rel = _mm512_sub_epi32(idx, _mm512_set1_epi32(base));
          let tbl = _mm512_loadu_si512(lut_ptr.add(base as usize).cast());
          _mm512_permutexvar_epi32(rel, tbl)
        } else if lut_mode == 1 {
          let min_i = if dtx_pos {
            _mm_cvtsi128_si32(_mm512_castsi512_si128(idx))
          } else {
            _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(idx))
          };
          let base = (min_i as u32).min(992) as i32;
          let rel = _mm512_sub_epi32(idx, _mm512_set1_epi32(base));
          let t0 = _mm512_loadu_si512(lut_ptr.add(base as usize).cast());
          let t1 = _mm512_loadu_si512(lut_ptr.add(base as usize + 16).cast());
          _mm512_permutex2var_epi32(t0, rel, t1)
        } else {
          _mm512_i32gather_epi32::<4>(idx, lut_ptr)
        }
      }
    }};
  }

  macro_rules! gather_lin_16_masked {
    ($mask:expr, $col:expr, $row_t0_v:expr, $row_vec:expr) => {{
      if dtx_zero {
        $row_vec
      } else {
        let kf = _mm512_add_ps(_mm512_set1_ps(($col) as f32), lanes16);
        let t = _mm512_add_ps($row_t0_v, _mm512_mul_ps(kf, dtx_v512));
        let tc = _mm512_min_ps(_mm512_max_ps(t, zero_f512), one_f512);
        let idx = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(tc, scale_f512), half_f512));
        _mm512_mask_i32gather_epi32::<4>(zero512, $mask, idx, lut_ptr)
      }
    }};
  }

  macro_rules! gather_lin_8_masked {
    ($mask:expr, $col:expr, $row_t0_256:expr, $row_vec:expr) => {{
      if dtx_zero {
        $row_vec
      } else {
        let kf = _mm256_add_ps(_mm256_set1_ps(($col) as f32), lanes8);
        let t = _mm256_add_ps($row_t0_256, _mm256_mul_ps(kf, dtx_v256));
        let tc = _mm256_min_ps(_mm256_max_ps(t, zero_f256), one_f256);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(tc, scale_f256), half_f256));
        _mm256_mmask_i32gather_epi32::<4>(zero256, $mask, idx, lut_ptr)
      }
    }};
  }

  macro_rules! store_or_over_16 {
    ($dp:expr, $s:expr) => {{
      let dp = $dp;
      let s = $s;
      if opaque_lut {
        _mm512_storeu_si512(dp.cast(), s);
      } else if _mm512_cmpeq_epi32_mask(s, zero512) != 0xFFFF {
        let s_lo = _mm512_unpacklo_epi8(s, zero512);
        let s_hi = _mm512_unpackhi_epi8(s, zero512);
        let inv_lo = _mm512_sub_epi16(c256_512, splat_alpha_512!(s_lo));
        let inv_hi = _mm512_sub_epi16(c256_512, splat_alpha_512!(s_hi));
        let dv = _mm512_loadu_si512(dp.cast());
        let d_lo = _mm512_unpacklo_epi8(dv, zero512);
        let d_hi = _mm512_unpackhi_epi8(dv, zero512);
        let r_lo = _mm512_add_epi16(s_lo, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_lo, inv_lo)));
        let r_hi = _mm512_add_epi16(s_hi, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_hi, inv_hi)));
        _mm512_storeu_si512(dp.cast(), _mm512_packus_epi16(r_lo, r_hi));
      }
    }};
  }

  macro_rules! store_or_over_16_masked {
    ($dp:expr, $mask:expr, $s:expr) => {{
      let dp = $dp;
      let mask = $mask;
      let s = $s;
      if opaque_lut {
        _mm512_mask_storeu_epi32(dp.cast(), mask, s);
      } else {
        let s_lo = _mm512_unpacklo_epi8(s, zero512);
        let s_hi = _mm512_unpackhi_epi8(s, zero512);
        let inv_lo = _mm512_sub_epi16(c256_512, splat_alpha_512!(s_lo));
        let inv_hi = _mm512_sub_epi16(c256_512, splat_alpha_512!(s_hi));
        let dv = _mm512_maskz_loadu_epi32(mask, dp.cast());
        let d_lo = _mm512_unpacklo_epi8(dv, zero512);
        let d_hi = _mm512_unpackhi_epi8(dv, zero512);
        let r_lo = _mm512_add_epi16(s_lo, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_lo, inv_lo)));
        let r_hi = _mm512_add_epi16(s_hi, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_hi, inv_hi)));
        _mm512_mask_storeu_epi32(dp.cast(), mask, _mm512_packus_epi16(r_lo, r_hi));
      }
    }};
  }

  macro_rules! store_or_over_8_masked {
    ($dp:expr, $mask:expr, $s256:expr) => {{
      let dp = $dp;
      let mask = $mask;
      let s256 = $s256;
      if opaque_lut {
        _mm256_mask_storeu_epi32(dp.cast(), mask, s256);
      } else {
        let s16 = _mm512_cvtepu8_epi16(s256);
        let inv16 = _mm512_sub_epi16(c256_512, splat_alpha_512!(s16));
        let dv = _mm256_maskz_loadu_epi32(mask, dp.cast());
        let d16 = _mm512_cvtepu8_epi16(dv);
        let r = _mm512_add_epi16(s16, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d16, inv16)));
        _mm256_mask_storeu_epi32(dp.cast(), mask, _mm512_cvtusepi16_epi8(r));
      }
    }};
  }

  macro_rules! blend_lin_aa_16 {
    ($dp:expr, $s:expr, $p16:expr) => {{
      let dp = $dp;
      let s = $s;
      let p16_256 = _mm256_broadcastsi128_si256($p16);
      let dv = _mm512_loadu_si512(dp.cast());
      // Compute low half before high half to minimize live ZMMs and avoid stack spills.
      let ca_lo = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(p16_256, splat_inlane_lo_256));
      let s_lo_raw = _mm512_unpacklo_epi8(s, zero512);
      let s_lo = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(_mm512_add_epi16(_mm512_mullo_epi16(s_lo_raw, ca_lo), c127_512), c8081_512));
      let inv_lo = _mm512_sub_epi16(c256_512, splat_alpha_512!(s_lo));
      let d_lo = _mm512_unpacklo_epi8(dv, zero512);
      let r_lo = _mm512_add_epi16(s_lo, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_lo, inv_lo)));

      let ca_hi = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(p16_256, splat_inlane_hi_256));
      let s_hi_raw = _mm512_unpackhi_epi8(s, zero512);
      let s_hi = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(_mm512_add_epi16(_mm512_mullo_epi16(s_hi_raw, ca_hi), c127_512), c8081_512));
      let inv_hi = _mm512_sub_epi16(c256_512, splat_alpha_512!(s_hi));
      let d_hi = _mm512_unpackhi_epi8(dv, zero512);
      let r_hi = _mm512_add_epi16(s_hi, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_hi, inv_hi)));
      _mm512_storeu_si512(dp.cast(), _mm512_packus_epi16(r_lo, r_hi));
    }};
  }

  macro_rules! blend_lin_aa_16_masked {
    ($dp:expr, $mask:expr, $s:expr, $p16:expr) => {{
      let dp = $dp;
      let mask = $mask;
      let s = $s;
      let p16_256 = _mm256_broadcastsi128_si256($p16);
      let dv = _mm512_maskz_loadu_epi32(mask, dp.cast());
      let ca_lo = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(p16_256, splat_inlane_lo_256));
      let s_lo_raw = _mm512_unpacklo_epi8(s, zero512);
      let s_lo = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(_mm512_add_epi16(_mm512_mullo_epi16(s_lo_raw, ca_lo), c127_512), c8081_512));
      let inv_lo = _mm512_sub_epi16(c256_512, splat_alpha_512!(s_lo));
      let d_lo = _mm512_unpacklo_epi8(dv, zero512);
      let r_lo = _mm512_add_epi16(s_lo, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_lo, inv_lo)));

      let ca_hi = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(p16_256, splat_inlane_hi_256));
      let s_hi_raw = _mm512_unpackhi_epi8(s, zero512);
      let s_hi = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(_mm512_add_epi16(_mm512_mullo_epi16(s_hi_raw, ca_hi), c127_512), c8081_512));
      let inv_hi = _mm512_sub_epi16(c256_512, splat_alpha_512!(s_hi));
      let d_hi = _mm512_unpackhi_epi8(dv, zero512);
      let r_hi = _mm512_add_epi16(s_hi, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_hi, inv_hi)));
      _mm512_mask_storeu_epi32(dp.cast(), mask, _mm512_packus_epi16(r_lo, r_hi));
    }};
  }

  macro_rules! blend_lin_aa_8_masked {
    ($dp:expr, $mask:expr, $s256:expr, $p8:expr) => {{
      let dp = $dp;
      let mask = $mask;
      let ca = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(_mm256_broadcastq_epi64($p8), splat_lo_256));
      let s_raw = _mm512_cvtepu8_epi16($s256);
      let s_scaled = _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(_mm512_add_epi16(_mm512_mullo_epi16(s_raw, ca), c127_512), c8081_512));
      let inv = _mm512_sub_epi16(c256_512, splat_alpha_512!(s_scaled));
      let dv = _mm256_maskz_loadu_epi32(mask, dp.cast());
      let d16 = _mm512_cvtepu8_epi16(dv);
      let r = _mm512_add_epi16(s_scaled, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d16, inv)));
      _mm256_mask_storeu_epi32(dp.cast(), mask, _mm512_cvtusepi16_epi8(r));
    }};
  }

  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let rows_ptr = rows.as_mut_ptr();
  // SAFETY: `(y_end + 1) * stride <= acc_len` and `(y_end + 1) * w <= px_len` checked above.
  let mut row_acc_ptr = unsafe { acc.as_mut_ptr().add(y_start * stride) };
  // SAFETY: header guard gives `(y_end + 1) * w <= pixels.len()` and `y_start <= y_end`, so `y_start * w` is in
  // bounds; derived once from `pixels` (no later slice access).
  let mut row_dst_ptr = unsafe { pixels.as_mut_ptr().add(y_start * w) };

  for y in y_start..=y_end {
    let cur_acc_base = row_acc_ptr;
    let cur_dst_base = row_dst_ptr;
    // SAFETY: `y <= y_end`, so advancing stays within or 1-row past buffer end.
    unsafe {
      row_acc_ptr = row_acc_ptr.add(stride);
      row_dst_ptr = row_dst_ptr.add(w);
    }
    // SAFETY: `y <= y_end < rows.len()`.
    let (rx0, rx1) = unsafe { *rows_ptr.add(y) };
    if rx0 == ROW_EMPTY.0 || rx0 > rx1 {
      continue;
    }
    // SAFETY: `y <= y_end < rows.len()`.
    unsafe {
      *rows_ptr.add(y) = ROW_EMPTY;
    }
    let x0 = rx0 as usize;
    if x0 >= w {
      if x0 < stride {
        // SAFETY: `x0 < stride` within current row.
        unsafe {
          *cur_acc_base.add(x0) = 0;
        }
      }
      continue;
    }
    let x1 = (rx1 as usize + 1).min(w);
    if x1 <= x0 {
      // SAFETY: `x0 < w < stride` within current row.
      unsafe {
        *cur_acc_base.add(x0) = 0;
      }
      continue;
    }
    let n = x1 - x0;
    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    if min_y == usize::MAX {
      min_y = y;
    }
    max_y = y;
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }
    let row_t0 = base_t0 + ((y as i32) as f32 + 0.5) * dty;
    let row_t0_v512 = _mm512_set1_ps(row_t0);
    let row_t0_v256 = _mm256_set1_ps(row_t0);
    let (row_vec512, row_vec256) = if dtx_zero {
      // SAFETY: `row_t0.clamp(0.0, 1.0) * 1023.0 + 0.5` is finite in `[0.5, 1023.5]`.
      let idx = unsafe { (row_t0.clamp(0.0, 1.0) * 1023.0 + 0.5).to_int_unchecked::<i32>() as usize };
      let rv = _mm512_set1_epi32(lut[idx & 1023] as i32);
      (rv, _mm512_castsi512_si256(rv))
    } else {
      (zero512, zero256)
    };
    let cov_ptr = if capture {
      data_out.reserve(n);
      // SAFETY: `data_out.len() <= data_out.capacity()` after `reserve(n)`.
      unsafe { data_out.as_mut_ptr().add(data_out.len()) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: `x0 < x1 <= w < stride`, so `cur_acc_base + x0` and `cur_dst_base + x0` are in bounds.
    let row_ptr = unsafe { cur_acc_base.add(x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { cur_dst_base.add(x0) };

    // SAFETY: Bounds verified above (`stride == w + 1`, `(y_end+1)*w <= pixels.len()`,
    // `(y_end+1)*stride <= acc.len()`, `x0 + n = x1 <= w < stride`, `cov_ptr` has `>= n` reserved bytes).
    unsafe {
      if n <= 8 {
        let mask8 = ((1u32 << n) - 1) as u8;
        let d8 = _mm_maskz_loadu_epi16(mask8, row_ptr);
        if _mm_testz_si128(d8, d8) != 0 {
          if capture {
            _mm_mask_storeu_epi8(cov_ptr.cast(), u16::from(mask8), zero128);
          }
        } else {
          _mm_mask_storeu_epi16(row_ptr, mask8, zero128);
          let t1 = _mm_add_epi16(d8, _mm_slli_si128::<2>(d8));
          let t2 = _mm_add_epi16(t1, _mm_slli_si128::<4>(t1));
          let sv8 = _mm_add_epi16(t2, _mm_slli_si128::<8>(t2));
          let p8 = _mm_cvtusepi16_epi8(_mm_abs_epi16(sv8));
          if capture {
            _mm_mask_storeu_epi8(cov_ptr.cast(), u16::from(mask8), p8);
          }
          let nz_mask = mask8 & (_mm_cmpneq_epi8_mask(p8, zero128) as u8);
          if nz_mask != 0 {
            let s256 = gather_lin_8_masked!(nz_mask, x0, row_t0_v256, row_vec256);
            let f_mask = nz_mask & (_mm_cmpeq_epi8_mask(p8, all255_128) as u8);
            if f_mask == nz_mask {
              store_or_over_8_masked!(dst_ptr, nz_mask, s256);
            } else {
              blend_lin_aa_8_masked!(dst_ptr, nz_mask, s256, p8);
            }
          }
        }
      } else {
        let mut sum_v = zero512;
        let mut cur_cov: u8 = 0;
        let mut i = 0usize;

        while i + 32 <= n {
          let p = row_ptr.add(i).cast();
          let d = _mm512_loadu_si512(p);
          if _mm512_test_epi64_mask(d, d) == 0 {
            if cur_cov == 0 {
              if capture {
                _mm256_storeu_si256(cov_ptr.add(i).cast(), zero256);
              }
              i += 32;
              while i + 128 <= n {
                let q = row_ptr.add(i);
                let z0 = _mm512_or_si512(_mm512_loadu_si512(q.cast()), _mm512_loadu_si512(q.add(32).cast()));
                let z1 = _mm512_or_si512(_mm512_loadu_si512(q.add(64).cast()), _mm512_loadu_si512(q.add(96).cast()));
                let z = _mm512_or_si512(z0, z1);
                if _mm512_test_epi64_mask(z, z) != 0 {
                  break;
                }
                if capture {
                  _mm256_storeu_si256(cov_ptr.add(i).cast(), zero256);
                  _mm256_storeu_si256(cov_ptr.add(i + 32).cast(), zero256);
                  _mm256_storeu_si256(cov_ptr.add(i + 64).cast(), zero256);
                  _mm256_storeu_si256(cov_ptr.add(i + 96).cast(), zero256);
                }
                i += 128;
              }
              continue;
            }
            if cur_cov == 255 {
              let col = x0 + i;
              let dp = dst_ptr.add(i);
              // Fast check for constant color across this 32px block (vertical gradient or clamped band).
              let t_a = row_t0 + (col as f32) * dtx;
              let t_b = row_t0 + ((col + 31) as f32) * dtx;
              let const_vec = if dtx_zero {
                Some(row_vec512)
              } else if t_a <= 0.0 && t_b <= 0.0 {
                Some(lut0_vec512)
              } else if t_a >= 1.0 && t_b >= 1.0 {
                Some(lut1_vec512)
              } else {
                None
              };
              if let Some(cv) = const_vec {
                store_or_over_16!(dp, cv);
                store_or_over_16!(dp.add(16), cv);
              } else {
                let s0 = gather_lin_16!(col, row_t0_v512, row_vec512);
                let s1 = gather_lin_16!(col + 16, row_t0_v512, row_vec512);
                store_or_over_16!(dp, s0);
                store_or_over_16!(dp.add(16), s1);
              }
              if capture {
                _mm256_storeu_si256(cov_ptr.add(i).cast(), all255_256);
              }
              i += 32;
              continue;
            }
            // Uniform partial coverage (`0 < cur_cov < 255`) across 32px block.
            let p16_u = _mm_set1_epi8(cur_cov as i8);
            if capture {
              _mm256_storeu_si256(cov_ptr.add(i).cast(), _mm256_set1_epi8(cur_cov as i8));
            }
            let col = x0 + i;
            let dp = dst_ptr.add(i);
            let s0 = gather_lin_16!(col, row_t0_v512, row_vec512);
            let s1 = gather_lin_16!(col + 16, row_t0_v512, row_vec512);
            blend_lin_aa_16!(dp, s0, p16_u);
            blend_lin_aa_16!(dp.add(16), s1, p16_u);
            i += 32;
            continue;
          }
          _mm512_storeu_si512(p, zero512);
          let t1 = _mm512_add_epi16(d, _mm512_bslli_epi128::<2>(d));
          let t2 = _mm512_add_epi16(t1, _mm512_bslli_epi128::<4>(t1));
          let t3 = _mm512_add_epi16(t2, _mm512_bslli_epi128::<8>(t2));
          let t4 = _mm512_add_epi16(t3, _mm512_maskz_permutexvar_epi16(0xFF00_FF00, idx_02, t3));
          let t5 = _mm512_add_epi16(t4, _mm512_maskz_permutexvar_epi16(0xFFFF_0000, idx_15, t4));
          let sv = _mm512_add_epi16(sum_v, t5);
          sum_v = _mm512_permutexvar_epi16(idx_31, sv);
          let q32 = _mm512_cvtusepi16_epi8(_mm512_abs_epi16(sv));
          if capture {
            _mm256_storeu_si256(cov_ptr.add(i).cast(), q32);
          }
          let q_hi = _mm256_extracti128_si256::<1>(q32);
          cur_cov = (_mm_extract_epi16::<7>(q_hi) >> 8) as u8;
          let z_mask = _mm256_cmpeq_epi8_mask(q32, zero256);
          if z_mask != u32::MAX {
            let f_mask = _mm256_cmpeq_epi8_mask(q32, all255_256);
            let dp = dst_ptr.add(i);
            let col = x0 + i;
            if (z_mask & 0xFFFF) != 0xFFFF {
              let s0 = gather_lin_16!(col, row_t0_v512, row_vec512);
              if (f_mask & 0xFFFF) == 0xFFFF {
                store_or_over_16!(dp, s0);
              } else {
                blend_lin_aa_16!(dp, s0, _mm256_castsi256_si128(q32));
              }
            }
            if (z_mask >> 16) != 0xFFFF {
              let s1 = gather_lin_16!(col + 16, row_t0_v512, row_vec512);
              if (f_mask >> 16) == 0xFFFF {
                store_or_over_16!(dp.add(16), s1);
              } else {
                blend_lin_aa_16!(dp.add(16), s1, q_hi);
              }
            }
          }
          i += 32;
        }

        let mut sum_v256 = _mm512_castsi512_si256(sum_v);
        if i + 16 <= n {
          let p = row_ptr.add(i).cast();
          let d16 = _mm256_loadu_si256(p);
          if _mm256_testz_si256(d16, d16) != 0 {
            if capture {
              _mm_storeu_si128(cov_ptr.add(i).cast(), _mm_set1_epi8(cur_cov as i8));
            }
            if cur_cov != 0 {
              let dp = dst_ptr.add(i);
              let s0 = gather_lin_16!(x0 + i, row_t0_v512, row_vec512);
              if cur_cov == 255 {
                store_or_over_16!(dp, s0);
              } else {
                blend_lin_aa_16!(dp, s0, _mm_set1_epi8(cur_cov as i8));
              }
            }
          } else {
            _mm256_storeu_si256(p, zero256);
            let t1 = _mm256_add_epi16(d16, _mm256_slli_si256::<2>(d16));
            let t2 = _mm256_add_epi16(t1, _mm256_slli_si256::<4>(t1));
            let t3 = _mm256_add_epi16(t2, _mm256_slli_si256::<8>(t2));
            let lo_last = _mm_broadcastw_epi16(_mm_srli_si128::<14>(_mm256_castsi256_si128(t3)));
            let sv16 = _mm256_add_epi16(sum_v256, _mm256_add_epi16(t3, _mm256_set_m128i(lo_last, zero128)));
            let sv_hi = _mm256_extracti128_si256::<1>(sv16);
            sum_v256 = _mm256_broadcastw_epi16(_mm_srli_si128::<14>(sv_hi));
            let q16 = _mm256_cvtusepi16_epi8(_mm256_abs_epi16(sv16));
            cur_cov = (_mm_extract_epi16::<7>(q16) >> 8) as u8;
            if capture {
              _mm_storeu_si128(cov_ptr.add(i).cast(), q16);
            }
            let z16 = _mm_cmpeq_epi8_mask(q16, zero128);
            if z16 != u16::MAX {
              let f16 = _mm_cmpeq_epi8_mask(q16, all255_128);
              let dp = dst_ptr.add(i);
              let s0 = gather_lin_16!(x0 + i, row_t0_v512, row_vec512);
              if f16 == u16::MAX {
                store_or_over_16!(dp, s0);
              } else {
                blend_lin_aa_16!(dp, s0, q16);
              }
            }
          }
          i += 16;
        }

        // Unified masked tail for remaining 1..=15 pixels (1..=8 single-ZMM or 9..=15 single masked-16).
        let rem = n - i;
        if rem != 0 {
          if rem <= 8 {
            let mask8 = ((1u32 << rem) - 1) as u8;
            let p = row_ptr.add(i);
            let d8 = _mm_maskz_loadu_epi16(mask8, p);
            if _mm_testz_si128(d8, d8) != 0 {
              if capture {
                _mm_mask_storeu_epi8(cov_ptr.add(i).cast(), u16::from(mask8), _mm_set1_epi8(cur_cov as i8));
              }
              if cur_cov != 0 {
                let dp = dst_ptr.add(i);
                let s256 = gather_lin_8_masked!(mask8, x0 + i, row_t0_v256, row_vec256);
                if cur_cov == 255 {
                  store_or_over_8_masked!(dp, mask8, s256);
                } else {
                  blend_lin_aa_8_masked!(dp, mask8, s256, _mm_set1_epi8(cur_cov as i8));
                }
              }
            } else {
              _mm_mask_storeu_epi16(p, mask8, zero128);
              let t1 = _mm_add_epi16(d8, _mm_slli_si128::<2>(d8));
              let t2 = _mm_add_epi16(t1, _mm_slli_si128::<4>(t1));
              let t3 = _mm_add_epi16(t2, _mm_slli_si128::<8>(t2));
              let sv8 = _mm_add_epi16(_mm256_castsi256_si128(sum_v256), t3);
              let p8 = _mm_cvtusepi16_epi8(_mm_abs_epi16(sv8));
              if capture {
                _mm_mask_storeu_epi8(cov_ptr.add(i).cast(), u16::from(mask8), p8);
              }
              let nz_mask = mask8 & (_mm_cmpneq_epi8_mask(p8, zero128) as u8);
              if nz_mask != 0 {
                let dp = dst_ptr.add(i);
                let s256 = gather_lin_8_masked!(nz_mask, x0 + i, row_t0_v256, row_vec256);
                let f_mask = nz_mask & (_mm_cmpeq_epi8_mask(p8, all255_128) as u8);
                if f_mask == nz_mask {
                  store_or_over_8_masked!(dp, nz_mask, s256);
                } else {
                  blend_lin_aa_8_masked!(dp, nz_mask, s256, p8);
                }
              }
            }
          } else {
            let mask16 = ((1u32 << rem) - 1) as u16;
            let p = row_ptr.add(i);
            let d16 = _mm256_maskz_loadu_epi16(mask16, p);
            if _mm256_testz_si256(d16, d16) != 0 {
              if capture {
                _mm_mask_storeu_epi8(cov_ptr.add(i).cast(), mask16, _mm_set1_epi8(cur_cov as i8));
              }
              if cur_cov != 0 {
                let dp = dst_ptr.add(i);
                let s0 = gather_lin_16_masked!(mask16, x0 + i, row_t0_v512, row_vec512);
                if cur_cov == 255 {
                  store_or_over_16_masked!(dp, mask16, s0);
                } else {
                  blend_lin_aa_16_masked!(dp, mask16, s0, _mm_set1_epi8(cur_cov as i8));
                }
              }
            } else {
              _mm256_mask_storeu_epi16(p, mask16, zero256);
              let t1 = _mm256_add_epi16(d16, _mm256_slli_si256::<2>(d16));
              let t2 = _mm256_add_epi16(t1, _mm256_slli_si256::<4>(t1));
              let t3 = _mm256_add_epi16(t2, _mm256_slli_si256::<8>(t2));
              let lo_last = _mm_broadcastw_epi16(_mm_srli_si128::<14>(_mm256_castsi256_si128(t3)));
              let sv16 = _mm256_add_epi16(sum_v256, _mm256_add_epi16(t3, _mm256_set_m128i(lo_last, zero128)));
              let q16 = _mm256_cvtusepi16_epi8(_mm256_abs_epi16(sv16));
              if capture {
                _mm_mask_storeu_epi8(cov_ptr.add(i).cast(), mask16, q16);
              }
              let nz_mask = mask16 & _mm_cmpneq_epi8_mask(q16, zero128);
              if nz_mask != 0 {
                let dp = dst_ptr.add(i);
                let s0 = gather_lin_16_masked!(nz_mask, x0 + i, row_t0_v512, row_vec512);
                let f_mask = nz_mask & _mm_cmpeq_epi8_mask(q16, all255_128);
                if f_mask == nz_mask {
                  store_or_over_16_masked!(dp, nz_mask, s0);
                } else {
                  blend_lin_aa_16_masked!(dp, nz_mask, s0, q16);
                }
              }
            }
          }
        }
      }
    }

    if capture {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    // SAFETY: `stride == w + 1` and `x0 + n = x1 <= w < stride`, so `row_ptr.add(n)` is the sole spill slot.
    unsafe {
      *row_ptr.add(n) = 0;
    }
  }
  (min_x, max_x, min_y, max_y)
}

/// Fused AVX2 `Q7.8` `i16` sweep + linear gradient fill: coalesces consecutive
/// zero-delta `cov == 255` interior blocks into single contiguous spans dispatched
/// to `linear_lut_fill` / `linear_lut_over` (which use 16-wide AVX-512 + clamped-band
/// `fill_u32_fast` splitting + constant-row fast path).
///
/// # Safety
/// The CPU must support `avx2` (callers check `crate::simd::use_avx2()`/`use_avx512()`). That is the only
/// precondition: every `rows`/`acc`/`pixels` bound (incl. `stride == w + 1`) is validated by the hoisted
/// header guard, which returns early otherwise.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn sweep_and_fill_linear_rows_i16_avx2(
  acc: &mut [i16],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  lut: &[u32; 1024],
  opaque_lut: bool,
  base_t0: f32,
  dtx: f32,
  dty: f32,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
) -> (usize, usize, usize, usize) {
  use core::arch::x86_64::{
    _mm256_abs_epi16, _mm256_add_epi16, _mm256_broadcastw_epi16, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_setzero_si256,
    _mm256_slli_si256, _mm256_storeu_si256, _mm256_testz_si256, _mm_extract_epi16, _mm_packus_epi16, _mm_set1_epi8, _mm_setzero_si128, _mm_srli_si128, _mm_storeu_si128,
  };

  // Hoisted bounds guard (was only established by the caller): every raw `acc`/`pixels`
  // access below is at `y * stride + x` / `y * w + x` with `y <= y_end`, `x < stride`/`x < w`.
  if y_end >= rows.len() || stride != w + 1 || (y_end + 1).saturating_mul(w) > pixels.len() || (y_end + 1).saturating_mul(stride) > acc.len() {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let zero256 = _mm256_setzero_si256();
  let zero128 = _mm_setzero_si128();
  let all255_128 = _mm_set1_epi8(-1);
  let acc_base_ptr = acc.as_mut_ptr();
  let pix_base_ptr = pixels.as_mut_ptr();
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;

  #[inline(always)]
  fn blend_lin_edge_px(opaque: bool, d: &mut u32, covu: u32, col: usize, row_t0: f32, dtx: f32, lut: &[u32; 1024]) {
    let t = (row_t0 + (col as i32) as f32 * dtx).clamp(0.0, 1.0);
    // SAFETY: `t` is clamped to `[0.0, 1.0]`.
    let idx = unsafe { (t * 1023.0 + 0.5).to_int_unchecked::<i32>() as usize };
    let src = lut[idx & 1023];
    if (src >> 24) != 0 {
      let s_rb = crate::simd::div255_round_pair(src & 0x00ff_00ff, covu);
      let s_ga_hi = crate::simd::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
      if opaque && *d == 0 {
        *d = s_rb | s_ga_hi;
      } else {
        *d = crate::simd::blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - (s_ga_hi >> 24));
      }
    }
  }

  for y in y_start..=y_end {
    let (rx0, rx1) = rows[y];
    if rx0 > rx1 {
      continue;
    }
    rows[y] = (u32::MAX, 0);
    let x0 = rx0 as usize;
    let clear_x1 = (rx1 as usize + 1).min(stride);
    let row_base_acc = y * stride;
    if x0 >= w {
      if x0 < clear_x1 {
        // SAFETY: `y <= y_end` and the header guard gives `(y_end + 1) * stride <= acc.len()`;
        // `x0 < clear_x1 <= stride`, so `[y*stride + x0, y*stride + clear_x1)` is in bounds. Written via
        // `acc_base_ptr` (not `acc[..]`) so the raw pointer stays valid under Stacked/Tree Borrows.
        unsafe { core::ptr::write_bytes(acc_base_ptr.add(row_base_acc + x0), 0, clear_x1 - x0) };
      }
      continue;
    }
    let x1 = (rx1 as usize + 1).min(w);
    let n = x1 - x0;
    if x0 < min_x {
      min_x = x0;
    }
    if x1 > max_x {
      max_x = x1;
    }
    if y < min_y {
      min_y = y;
    }
    if y > max_y {
      max_y = y;
    }
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }
    let row_t0 = base_t0 + ((y as i32) as f32 + 0.5) * dty;
    let cov_ptr = if capture {
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` just ran, so `capacity >= len + n` and `as_mut_ptr().add(len)` stays inside the
      // allocation; `cov_ptr` is only written at `[0, n)` before `set_len`, and `data_out` is not touched in between.
      unsafe { data_out.as_mut_ptr().add(data_out.len()) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: header guard gives `(y_end + 1) * stride <= acc.len()` and `stride == w + 1`; with `y <= y_end` and
    // `x0 < x1 <= w`, the row span `[y*stride + x0, y*stride + x1]` is in bounds.
    let row_ptr = unsafe { acc_base_ptr.add(row_base_acc + x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { pix_base_ptr.add(y * w + x0) };
    let mut sum_v = zero256;
    let mut cur_cov: u8 = 0;
    let mut i = 0usize;
    let mut cov_tmp = [0u8; 16];

    // SAFETY: every access is `row_ptr`/`dst_ptr`/`cov_ptr` at offsets `[i, i + K)` with `i + K <= n` (vector steps)
    // or `i < n` (scalar tail), each pointer valid for `n` elements (see above); LUT indices are clamped to
    // `0..=1023`; AVX2/AVX-512 was verified by the caller (see this fn's `# Safety`).
    unsafe {
      while i + 16 <= n {
        let p = row_ptr.add(i).cast();
        let d = _mm256_loadu_si256(p);
        if _mm256_testz_si256(d, d) != 0 {
          if cur_cov == 0 {
            if capture {
              _mm_storeu_si128(cov_ptr.add(i).cast(), zero128);
            }
            i += 16;
            while i + 16 <= n {
              let dn = _mm256_loadu_si256(row_ptr.add(i).cast());
              if _mm256_testz_si256(dn, dn) == 0 {
                break;
              }
              if capture {
                _mm_storeu_si128(cov_ptr.add(i).cast(), zero128);
              }
              i += 16;
            }
            continue;
          }
          if cur_cov == 255 {
            let run_start = i;
            if capture {
              _mm_storeu_si128(cov_ptr.add(i).cast(), all255_128);
            }
            i += 16;
            while i + 16 <= n {
              let dn = _mm256_loadu_si256(row_ptr.add(i).cast());
              if _mm256_testz_si256(dn, dn) == 0 {
                break;
              }
              if capture {
                _mm_storeu_si128(cov_ptr.add(i).cast(), all255_128);
              }
              i += 16;
            }
            let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(run_start), i - run_start);
            if opaque_lut {
              crate::simd::linear_lut_fill(dst_slice, lut, row_t0, dtx, (x0 + run_start) as f32);
            } else {
              crate::simd::linear_lut_over(dst_slice, lut, row_t0, dtx, (x0 + run_start) as f32);
            }
            continue;
          }
          if capture {
            _mm_storeu_si128(cov_ptr.add(i).cast(), _mm_set1_epi8(cur_cov as i8));
          }
          let covu = u32::from(cur_cov);
          for k in 0..16 {
            blend_lin_edge_px(opaque_lut, &mut *dst_ptr.add(i + k), covu, x0 + i + k, row_t0, dtx, lut);
          }
          i += 16;
          continue;
        }
        _mm256_storeu_si256(p, zero256);
        let t1 = _mm256_add_epi16(d, _mm256_slli_si256::<2>(d));
        let t2 = _mm256_add_epi16(t1, _mm256_slli_si256::<4>(t1));
        let t3 = _mm256_add_epi16(t2, _mm256_slli_si256::<8>(t2));
        let lo_last = _mm256_broadcastw_epi16(_mm_srli_si128::<14>(_mm256_castsi256_si128(t3)));
        let carry_hi = _mm256_add_epi16(t3, _mm256_permute2x128_si256::<0x08>(lo_last, zero256));
        let sv = _mm256_add_epi16(sum_v, carry_hi);
        let sv_hi = _mm256_extracti128_si256::<1>(sv);
        sum_v = _mm256_broadcastw_epi16(_mm_srli_si128::<14>(sv_hi));
        let abs_sv = _mm256_abs_epi16(sv);
        let q16 = _mm_packus_epi16(_mm256_castsi256_si128(abs_sv), _mm256_extracti128_si256::<1>(abs_sv));
        if capture {
          _mm_storeu_si128(cov_ptr.add(i).cast(), q16);
        }
        _mm_storeu_si128(cov_tmp.as_mut_ptr().cast(), q16);
        cur_cov = cov_tmp[15];
        let mut k = 0usize;
        while k < 16 {
          let c = cov_tmp[k];
          if c == 0 {
            k += 1;
            continue;
          }
          if c == 255 {
            let ks = k;
            k += 1;
            while k < 16 && cov_tmp[k] == 255 {
              k += 1;
            }
            let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(i + ks), k - ks);
            if opaque_lut {
              crate::simd::linear_lut_fill(dst_slice, lut, row_t0, dtx, (x0 + i + ks) as f32);
            } else {
              crate::simd::linear_lut_over(dst_slice, lut, row_t0, dtx, (x0 + i + ks) as f32);
            }
            continue;
          }
          blend_lin_edge_px(opaque_lut, &mut *dst_ptr.add(i + k), u32::from(c), x0 + i + k, row_t0, dtx, lut);
          k += 1;
        }
        i += 16;
      }

      let mut sum = (_mm_extract_epi16::<0>(_mm256_castsi256_si128(sum_v)) as i16) as i32;
      while i < n {
        let p = row_ptr.add(i);
        let delta = *p as i32;
        *p = 0;
        sum += delta;
        let cov = sum.abs().min(255) as u32;
        if capture {
          *cov_ptr.add(i) = cov as u8;
        }
        if cov != 0 {
          if cov == 255 {
            let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(i), 1);
            if opaque_lut {
              crate::simd::linear_lut_fill(dst_slice, lut, row_t0, dtx, (x0 + i) as f32);
            } else {
              crate::simd::linear_lut_over(dst_slice, lut, row_t0, dtx, (x0 + i) as f32);
            }
          } else {
            blend_lin_edge_px(opaque_lut, &mut *dst_ptr.add(i), cov, x0 + i, row_t0, dtx, lut);
          }
        }
        i += 1;
      }
    }

    if capture {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    if x1 < clear_x1 {
      // SAFETY: `x1 < clear_x1 <= stride`, so the spill slots `y*stride + x1` (and `+ 1` only when `< clear_x1`) lie
      // inside row `y` of the guarded accumulator.
      unsafe {
        let sp = acc_base_ptr.add(row_base_acc + x1);
        *sp = 0;
        if x1 + 1 < clear_x1 {
          *sp.add(1) = 0;
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

/// Shared scalar `f32` fallback for `sweep_and_fill_solid_nz_aa_impl` on WASM SIMD128 and ARM32
/// when a shape exceeds `MAX_I16_RUNS` or `w >= 16384`.
#[cfg(any(all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm", target_arch = "x86_64"))]
#[cfg_attr(any(target_arch = "wasm32", target_arch = "arm"), allow(dead_code))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[cold]
fn sweep_and_fill_solid_rows_f32_scalar(
  acc: &mut [f32],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  opaque: bool,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
) -> (usize, usize, usize, usize) {
  let sa = sa.min(255);
  if y_end >= rows.len() || (y_end + 1).saturating_mul(w) > pixels.len() || (y_end + 1).saturating_mul(stride) > acc.len() {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let solid_u32 = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  for y in y_start..=y_end {
    let (rx0, rx1) = rows[y];
    if rx0 == ROW_EMPTY.0 {
      continue;
    }
    rows[y] = ROW_EMPTY;
    let x0 = (rx0 as usize).min(w - 1);
    let x1 = (rx1 as usize + 1).min(w);
    if x1 <= x0 {
      continue;
    }
    let n = x1 - x0;
    let row_base_acc = y * stride;
    let clear_x1 = (rx1 as usize + 2).min(stride);
    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }
    if capture {
      data_out.reserve(n);
    }
    let mut sum = 0.0f32;
    let dst_row = &mut pixels[y * w + x0..y * w + x1];
    let acc_row = &mut acc[row_base_acc + x0..row_base_acc + x1];
    for (dst, src) in dst_row.iter_mut().zip(acc_row.iter_mut()) {
      let delta = *src;
      *src = 0.0;
      sum += delta;
      let a = sum.abs();
      let c = if a < 1.0 { a } else { 1.0 };
      // SAFETY: `c` is finite in `[0.0, 1.0]`, so `c * 255.0 + 0.5` is in `[0.5, 255.5]`.
      #[allow(unsafe_code)]
      let cov = unsafe { (c * 255.0 + 0.5).to_int_unchecked::<i32>() as u32 };
      if capture {
        data_out.push(cov as u8);
      }
      if cov != 0 {
        if opaque {
          if cov == 255 {
            *dst = solid_u32;
          } else {
            let s_rb = crate::simd::div255_round_pair(rb_src, cov);
            let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, cov);
            *dst = crate::simd::blend_over_premult_swar(*dst, s_rb, s_ga_hi, 256 - cov);
          }
        } else {
          let ca = crate::simd::div255_round_u8(cov, sa);
          if ca != 0 {
            let s_rb = crate::simd::div255_round_pair(rb_src, ca);
            let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
            *dst = crate::simd::blend_over_premult_swar(*dst, s_rb, s_ga_hi, 256 - ca);
          }
        }
      }
    }
    if capture {
      rows_out.push((y as u32, x0 as u32, n as u32));
    }
    if x1 < clear_x1 {
      acc[row_base_acc + x1..row_base_acc + clear_x1].fill(0.0);
    }
  }
  (min_x, max_x, min_y, max_y)
}

// ============================================================================
// WASM32 SIMD128 Dense Q7.8 i16 & f32 Rasterizer Kernels
// ============================================================================

/// 4-wide WASM `simd128` NonZero+AA `f32` row sweep with fast zero-delta interior skipping.
/// Accumulates `sum` strictly left-to-right for 100% bit-exact parity with `sweep_row_nz_aa_scalar`.
///
/// # Safety
/// SIMD128 must be enabled (statically guaranteed by the cfg gate). Bounds are derived from the slices (`n
/// = row.len().min(cov.len())`), so there is no other precondition.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(unsafe_code)]
unsafe fn sweep_row_nz_aa_wasm(row: &mut [f32], cov: &mut [u8]) {
  use core::arch::wasm32::{
    f32x4, f32x4_abs, f32x4_add, f32x4_mul, f32x4_pmin, f32x4_splat, i16x8_narrow_i32x4, i32x4_trunc_sat_f32x4, u32x4_extract_lane, u32x4_splat, u8x16_narrow_i16x8, v128_any_true, v128_load,
    v128_or, v128_store,
  };
  let n = row.len().min(cov.len());
  let row_ptr = row.as_mut_ptr();
  let cov_ptr = cov.as_mut_ptr();
  let zero = f32x4_splat(0.0);
  let one = f32x4_splat(1.0);
  let v255 = f32x4_splat(255.0);
  let vhalf = f32x4_splat(0.5);
  let mut sum = 0.0f32;
  let mut cur_cov4 = 0u32;
  let mut i = 0usize;
  // SAFETY: `target_feature = "simd128"` is statically verified; `i + 4 <= n <= row.len().min(cov.len())`.
  unsafe {
    while i + 4 <= n {
      let rp = row_ptr.add(i);
      let dv = v128_load(rp.cast());
      if !v128_any_true(dv) {
        sum += 0.0;
        cov_ptr.add(i).cast::<u32>().write_unaligned(cur_cov4);
        i += 4;
        if i + 16 <= n {
          let cur_cov16 = u32x4_splat(cur_cov4);
          while i + 16 <= n {
            let q = row_ptr.add(i);
            let z01 = v128_or(v128_load(q.cast()), v128_load(q.add(4).cast()));
            let z23 = v128_or(v128_load(q.add(8).cast()), v128_load(q.add(12).cast()));
            if v128_any_true(v128_or(z01, z23)) {
              break;
            }
            v128_store(cov_ptr.add(i).cast(), cur_cov16);
            i += 16;
          }
        }
        continue;
      } else {
        let d = rp.cast::<[f32; 4]>().read_unaligned();
        v128_store(rp.cast(), zero);
        let s0 = sum + d[0];
        let s1 = s0 + d[1];
        let s2 = s1 + d[2];
        let s3 = s2 + d[3];
        sum = s3;
        let sv = f32x4(s0, s1, s2, s3);
        let a = f32x4_abs(sv);
        // `f32x4_pmin(a, one)` evaluates `a < 1.0 ? a : 1.0`, matching scalar NaN/+Inf handling.
        let c = f32x4_pmin(a, one);
        let q = i32x4_trunc_sat_f32x4(f32x4_add(f32x4_mul(c, v255), vhalf));
        let p16 = i16x8_narrow_i32x4(q, q);
        let p8 = u8x16_narrow_i16x8(p16, p16);
        let packed = u32x4_extract_lane::<0>(p8);
        cov_ptr.add(i).cast::<u32>().write_unaligned(packed);
        cur_cov4 = (packed >> 24).wrapping_mul(0x0101_0101);
      }
      i += 4;
    }
    while i < n {
      let rp = row_ptr.add(i);
      let delta = *rp;
      *rp = 0.0;
      sum += delta;
      let a = sum.abs();
      let c = if a < 1.0 { a } else { 1.0 };
      *cov_ptr.add(i) = (c * 255.0 + 0.5).to_int_unchecked::<i32>() as u8;
      i += 1;
    }
  }
}

/// 8-wide WASM `simd128` `Q7.8` `i16` NonZero+AA row sweep with 32px/16px zero-delta
/// interior skipping via `v128_any_true(v128_or(...))` + `v128_store`.
///
/// # Safety
/// SIMD128 must be enabled (statically guaranteed by the cfg gate). Bounds are derived from the slices (`n
/// = row.len().min(cov.len())`), so there is no other precondition.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(unsafe_code)]
unsafe fn sweep_row_nz_aa_i16_wasm(row: &mut [i16], cov: &mut [u8]) {
  use core::arch::wasm32::{
    i16x8_abs, i16x8_add, i16x8_extract_lane, i16x8_splat, i8x16_shuffle, u64x2_extract_lane, u64x2_splat, u8x16_narrow_i16x8, v128_any_true, v128_load, v128_or, v128_store,
  };
  let n = row.len().min(cov.len());
  let row_ptr = row.as_mut_ptr();
  let cov_ptr = cov.as_mut_ptr();
  let zero = i16x8_splat(0);
  let mut sum_v = zero;
  let mut cur_cov8 = 0u64;
  let mut i = 0usize;
  // SAFETY: `target_feature = "simd128"` is statically verified; all loads/stores stay in `0..n`.
  unsafe {
    while i + 8 <= n {
      let p = row_ptr.add(i);
      let d = v128_load(p.cast());
      if !v128_any_true(d) {
        cov_ptr.add(i).cast::<u64>().write_unaligned(cur_cov8);
        i += 8;
        if i + 16 <= n {
          let cur_cov16 = u64x2_splat(cur_cov8);
          while i + 32 <= n {
            let q = row_ptr.add(i);
            let z01 = v128_or(v128_load(q.cast()), v128_load(q.add(8).cast()));
            let z23 = v128_or(v128_load(q.add(16).cast()), v128_load(q.add(24).cast()));
            if v128_any_true(v128_or(z01, z23)) {
              if !v128_any_true(z01) {
                v128_store(cov_ptr.add(i).cast(), cur_cov16);
                i += 16;
              }
              break;
            }
            v128_store(cov_ptr.add(i).cast(), cur_cov16);
            v128_store(cov_ptr.add(i + 16).cast(), cur_cov16);
            i += 32;
          }
          if i + 16 <= n {
            let q = row_ptr.add(i);
            if !v128_any_true(v128_or(v128_load(q.cast()), v128_load(q.add(8).cast()))) {
              v128_store(cov_ptr.add(i).cast(), cur_cov16);
              i += 16;
            }
          }
        }
        continue;
      }
      v128_store(p.cast(), zero);
      let s1 = i8x16_shuffle::<0, 1, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(zero, d);
      let t1 = i16x8_add(d, s1);
      let s2 = i8x16_shuffle::<0, 1, 2, 3, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27>(zero, t1);
      let t2 = i16x8_add(t1, s2);
      let s4 = i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23>(zero, t2);
      let t3 = i16x8_add(t2, s4);
      let sv = i16x8_add(sum_v, t3);
      sum_v = i8x16_shuffle::<14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15>(sv, sv);
      let abs_sv = i16x8_abs(sv);
      let q16 = u8x16_narrow_i16x8(abs_sv, abs_sv);
      let packed8 = u64x2_extract_lane::<0>(q16);
      cov_ptr.add(i).cast::<u64>().write_unaligned(packed8);
      cur_cov8 = (packed8 >> 56).wrapping_mul(0x0101_0101_0101_0101);
      i += 8;
    }
    let mut sum = i16x8_extract_lane::<0>(sum_v) as i32;
    while i < n {
      let p = row_ptr.add(i);
      let delta = *p as i32;
      *p = 0;
      sum += delta;
      *cov_ptr.add(i) = sum.abs().min(255) as u8;
      i += 1;
    }
  }
}

/// Outlined 4+-column `Q7.8` `i16` trapezoid deposit with 8-wide WASM `simd128`
/// integer middle loop, exact conservation (`sum_slots == ±d_abs`), and exact seam cancellation.
///
/// # Safety
/// Caller must guarantee `x0i + 2 < x1i <= w`, `row_ptr` has `w + 2` slots, and `d_abs ∈ 1..=256`, `0 <= a0
/// <= a1 <= 1.0`, `0 <= am <= 1.0`. SIMD128 must be enabled (statically guaranteed by the cfg gate).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn draw_line_row_wide_i16_preinv_wasm(
  row_ptr: *mut i16,
  x0i: usize,
  x1i: usize,
  x0: f32,
  x0floor: f32,
  x1: f32,
  x1ceil: f32,
  d_abs: i32,
  down: bool,
  s: f32,
  half_s: f32,
) {
  use core::arch::wasm32::{
    i16x8_add, i16x8_extract_lane, i16x8_min, i16x8_narrow_i32x4, i16x8_splat, i16x8_sub, i32x4, i32x4_add, i32x4_shr, i32x4_splat, i8x16_shuffle, v128_load, v128_store,
  };
  let d_f = d_abs as f32;
  let x0f = x0 - x0floor;
  let omt = 1.0 - x0f;
  let a0 = half_s * omt * omt;
  let x1f = x1 - x1ceil + 1.0;
  let am = half_s * x1f * x1f;
  let a1 = s * (1.5 - x0f);
  let sign_mask = if down { 0i32 } else { -1i32 };
  #[inline(always)]
  fn apply_sign(mag: i32, sign_mask: i32) -> i16 {
    ((mag ^ sign_mask) - sign_mask) as i16
  }
  // SAFETY: Caller guarantees `x0i + 2 < x1i <= w`, `row_ptr` has `w + 2` slots,
  // and `d_abs ∈ 1..=256`, `0 <= a0 <= a1 <= 1.0`, `0 <= am <= 1.0`.
  unsafe {
    let q0 = (d_f * a0 + 0.5).to_int_unchecked::<i32>().max(0).min(d_abs);
    let mut acc_q16 = (d_f * a1 * 65536.0 + 32768.0).to_int_unchecked::<i32>();
    let q1 = (acc_q16 >> 16).max(q0).min(d_abs);
    acc_q16 = acc_q16.max(q1 << 16);
    let ds_q16 = (d_f * s * 65536.0 + 0.5).to_int_unchecked::<i32>().max(0);
    let mid_end = x1i - 1;
    let p0 = row_ptr.add(x0i);
    *p0 = (*p0).wrapping_add(apply_sign(q0, sign_mask));
    let p1 = row_ptr.add(x0i + 1);
    *p1 = (*p1).wrapping_add(apply_sign(q1 - q0, sign_mask));
    let mut c = x0i + 2;
    let mut q_prev = q1;
    if c + 8 <= mid_end {
      let ds8 = i32x4_splat(ds_q16.wrapping_mul(8));
      let mut a_lo = i32x4(
        acc_q16.wrapping_add(ds_q16),
        acc_q16.wrapping_add(ds_q16.wrapping_mul(2)),
        acc_q16.wrapping_add(ds_q16.wrapping_mul(3)),
        acc_q16.wrapping_add(ds_q16.wrapping_mul(4)),
      );
      let mut a_hi = i32x4(
        acc_q16.wrapping_add(ds_q16.wrapping_mul(5)),
        acc_q16.wrapping_add(ds_q16.wrapping_mul(6)),
        acc_q16.wrapping_add(ds_q16.wrapping_mul(7)),
        acc_q16.wrapping_add(ds_q16.wrapping_mul(8)),
      );
      let d_abs_v = i16x8_splat(d_abs as i16);
      let mut prev_v = i16x8_splat(q_prev as i16);
      if down {
        while c + 8 <= mid_end {
          let q8 = i16x8_min(i16x8_narrow_i32x4(i32x4_shr(a_lo, 16), i32x4_shr(a_hi, 16)), d_abs_v);
          let shifted = i8x16_shuffle::<14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(prev_v, q8);
          let deltas = i16x8_sub(q8, shifted);
          let p = row_ptr.add(c);
          v128_store(p.cast(), i16x8_add(v128_load(p.cast()), deltas));
          prev_v = q8;
          a_lo = i32x4_add(a_lo, ds8);
          a_hi = i32x4_add(a_hi, ds8);
          acc_q16 = acc_q16.wrapping_add(ds_q16.wrapping_mul(8));
          c += 8;
        }
      } else {
        while c + 8 <= mid_end {
          let q8 = i16x8_min(i16x8_narrow_i32x4(i32x4_shr(a_lo, 16), i32x4_shr(a_hi, 16)), d_abs_v);
          let shifted = i8x16_shuffle::<14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(prev_v, q8);
          let deltas = i16x8_sub(q8, shifted);
          let p = row_ptr.add(c);
          v128_store(p.cast(), i16x8_sub(v128_load(p.cast()), deltas));
          prev_v = q8;
          a_lo = i32x4_add(a_lo, ds8);
          a_hi = i32x4_add(a_hi, ds8);
          acc_q16 = acc_q16.wrapping_add(ds_q16.wrapping_mul(8));
          c += 8;
        }
      }
      q_prev = i16x8_extract_lane::<7>(prev_v) as i32;
    }
    while c < mid_end {
      acc_q16 = acc_q16.wrapping_add(ds_q16);
      let q_cur = (acc_q16 >> 16).max(q_prev).min(d_abs);
      let pc = row_ptr.add(c);
      *pc = (*pc).wrapping_add(apply_sign(q_cur - q_prev, sign_mask));
      q_prev = q_cur;
      c += 1;
    }
    let q_last = (d_f * (1.0 - am) + 0.5).to_int_unchecked::<i32>().max(q_prev).min(d_abs);
    let pm = row_ptr.add(mid_end);
    *pm = (*pm).wrapping_add(apply_sign(q_last - q_prev, sign_mask));
    let pe = row_ptr.add(x1i);
    *pe = (*pe).wrapping_add(apply_sign(d_abs - q_last, sign_mask));
  }
}

/// Inline 2-slot and 3-slot in-bounds single-row `Q7.8` `i16` deposition on WASM SIMD128,
/// outlining 4+ slot rows to `draw_line_row_inbounds_i16_gt1`.
///
/// # Safety
/// Caller must guarantee `0.5 <= x, xnext <= w - 1.0 < 16384`. SIMD128 must be enabled (statically
/// guaranteed by the cfg gate).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn draw_line_row_inbounds_i16_wasm(row_ptr: *mut i16, row_meta: &mut (u32, u32), x: f32, xnext: f32, d_abs: i32, sign_mask: i32) {
  // SAFETY: Caller guarantees `0.5 <= x, xnext <= w - 1.0 < 16384`.
  unsafe {
    if (x - xnext).abs() <= 1.0 {
      draw_line_row_inbounds_i16_le1(row_ptr, row_meta, x, xnext, d_abs, sign_mask);
      return;
    }
    let (x0, x1) = if x < xnext { (x, xnext) } else { (xnext, x) };
    let x0i = x0.to_int_unchecked::<i32>() as usize;
    let x0floor = x0i as f32;
    if x1 <= x0floor + 2.0 {
      let x1i = x0i + 2;
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      let half_s = 0.5 / (x1 - x0);
      let omt = (x0floor + 1.0) - x0;
      let a0 = half_s * omt * omt;
      let x1f = x1 - (x0floor + 1.0);
      let am = half_s * x1f * x1f;
      let d_f = d_abs as f32;
      let q0 = round_nonneg_i32(d_f * a0).max(0).min(d_abs);
      let q2 = round_nonneg_i32(d_f * am).max(0).min(d_abs - q0);
      let q1 = d_abs - q0 - q2;
      let p0 = row_ptr.add(x0i);
      *p0 = (*p0).wrapping_add(((q0 ^ sign_mask) - sign_mask) as i16);
      *p0.add(1) = (*p0.add(1)).wrapping_add(((q1 ^ sign_mask) - sign_mask) as i16);
      *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
      return;
    }
    draw_line_row_inbounds_i16_gt1(row_ptr, row_meta, x0, x1, d_abs, sign_mask);
  }
}

/// Outlined `Q7.8` `i16` in-bounds contour rasterizer for WASM `simd128`:
/// exact `Q23.8` y-quantization (telescoping to 0 around every closed contour),
/// 4-vertex SIMD128 horizontal-run skip, `INV_DY_FP`/`INV_DY_FP_256` LUTs,
/// pure-vertical fast path, and branchless zero-FP `Q16.16` integer steep DDA.
///
/// # Safety
/// Caller must guarantee `len >= 3`, all points are finite in `[0.5, w-1] × [0, h]`, `w, h < 16384`,
/// `rows_ptr` has `>= h` entries, and `acc_ptr` has `>= stride * h + 1` entries. SIMD128 must be enabled
/// (statically guaranteed by the cfg gate).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn fill_contour_inbounds_i16_wasm<const HAS_TX: bool>(
  pts: &[crate::math::Vec2],
  tx: f32,
  ty: f32,
  acc_ptr: *mut i16,
  rows_ptr: *mut (u32, u32),
  stride: usize,
  _h: usize,
) {
  // `stride == w + 1`, so `x_hi == w - 1.0` exactly (`w < 16384`); drift-guard bound.
  let x_hi = stride.saturating_sub(2) as f32;
  use core::arch::wasm32::{f32x4_add, f32x4_extract_lane, f32x4_mul, f32x4_splat, i32x4_shuffle, i32x4_splat, i32x4_trunc_sat_f32x4, v128_any_true, v128_load, v128_xor};
  let len = pts.len();
  // SAFETY: Caller guarantees `len >= 3`, all points are finite in `[0.5, w-1] × [0, h]`,
  // `w, h < 16384`, `rows_ptr` has `>= h` entries, and `acc_ptr` has `>= stride * h + 1` entries.
  unsafe {
    let base_pt = pts.as_ptr();
    let f0 = *base_pt;
    let f0x = if HAS_TX { f0.x + tx } else { f0.x };
    let f0y = if HAS_TX { f0.y + ty } else { f0.y };
    let f0y_fp = (f0y * 256.0 + 0.5).to_int_unchecked::<i32>();
    let mut px = f0x;
    let mut py_fp = f0y_fp;
    let mut p_cur = base_pt.add(1);
    let p_end = base_pt.add(len);
    loop {
      let (nx, ny_fp, done) = if p_cur < p_end {
        let pt = *p_cur;
        p_cur = p_cur.add(1);
        let x = if HAS_TX { pt.x + tx } else { pt.x };
        let y = if HAS_TX { pt.y + ty } else { pt.y };
        (x, (y * 256.0 + 0.5).to_int_unchecked::<i32>(), false)
      } else {
        (f0x, f0y_fp, true)
      };
      let dy_raw = ny_fp - py_fp;
      if dy_raw != 0 {
        let down = dy_raw > 0;
        let sign_mask = dy_raw >> 31;
        let p0x = if down { px } else { nx };
        let p0y_fp = if down { py_fp } else { ny_fp };
        let p1x = if down { nx } else { px };
        let p1y_fp = if down { ny_fp } else { py_fp };
        let y_start = (p0y_fp >> 8) as usize;
        let y_mid1_fp = ((y_start + 1) as i32) << 8;
        let mut row_ptr = acc_ptr.add(y_start * stride);
        let mut meta_ptr = rows_ptr.add(y_start);
        if p1y_fp <= y_mid1_fp {
          draw_line_row_inbounds_i16_wasm(row_ptr, &mut *meta_ptr, p0x, p1x, p1y_fp - p0y_fp, sign_mask);
        } else if p1y_fp <= y_mid1_fp + 256 {
          let dy0_fp = y_mid1_fp - p0y_fp;
          let dy1_fp = p1y_fp - y_mid1_fp;
          let dy_tot = (p1y_fp - p0y_fp) as usize;
          // SAFETY: `2 <= dy_tot <= 512 < INV_DY_FP.len()`.
          let inv_dy = *INV_DY_FP.get_unchecked(dy_tot);
          let dx = p1x - p0x;
          let x_mid = clamp_x(p0x + dx * ((dy0_fp as f32) * inv_dy), 0.5, x_hi);
          if dx.abs() <= 1.0 {
            draw_line_row_inbounds_i16_le1(row_ptr, &mut *meta_ptr, p0x, x_mid, dy0_fp, sign_mask);
            draw_line_row_inbounds_i16_le1(row_ptr.add(stride), &mut *meta_ptr.add(1), x_mid, p1x, dy1_fp, sign_mask);
          } else {
            draw_line_row_inbounds_i16_wasm(row_ptr, &mut *meta_ptr, p0x, x_mid, dy0_fp, sign_mask);
            draw_line_row_inbounds_i16_wasm(row_ptr.add(stride), &mut *meta_ptr.add(1), x_mid, p1x, dy1_fp, sign_mask);
          }
        } else {
          let y_end = ((p1y_fp + 255) >> 8) as usize;
          let dy0_fp = y_mid1_fp - p0y_fp;
          let dy_last_fp = p1y_fp - (((y_end - 1) as i32) << 8);
          let inner_end = rows_ptr.add(y_end - 1);
          if p0x == p1x {
            let xm_fp = (p0x * 256.0 + 0.5).to_int_unchecked::<i32>();
            let xi = (xm_fp >> 8) as usize;
            let frac = xm_fp & 255;
            let xi_u32 = xi as u32;
            let xi1_u32 = (xi + 1) as u32;

            (*meta_ptr).0 = (*meta_ptr).0.min(xi_u32);
            (*meta_ptr).1 = (*meta_ptr).1.max(xi1_u32);
            let r0 = (dy0_fp * frac + 128) >> 8;
            let l0 = dy0_fp - r0;
            let pt0 = row_ptr.add(xi);
            *pt0 = (*pt0).wrapping_add(((l0 ^ sign_mask) - sign_mask) as i16);
            *pt0.add(1) = (*pt0.add(1)).wrapping_add(((r0 ^ sign_mask) - sign_mask) as i16);
            row_ptr = row_ptr.add(stride);
            meta_ptr = meta_ptr.add(1);

            let left = (((256 - frac) ^ sign_mask) - sign_mask) as i16;
            let right = ((frac ^ sign_mask) - sign_mask) as i16;
            while meta_ptr < inner_end {
              (*meta_ptr).0 = (*meta_ptr).0.min(xi_u32);
              (*meta_ptr).1 = (*meta_ptr).1.max(xi1_u32);
              let p0 = row_ptr.add(xi);
              *p0 = (*p0).wrapping_add(left);
              *p0.add(1) = (*p0.add(1)).wrapping_add(right);
              row_ptr = row_ptr.add(stride);
              meta_ptr = meta_ptr.add(1);
            }

            (*meta_ptr).0 = (*meta_ptr).0.min(xi_u32);
            (*meta_ptr).1 = (*meta_ptr).1.max(xi1_u32);
            let rl = (dy_last_fp * frac + 128) >> 8;
            let ll = dy_last_fp - rl;
            let pl = row_ptr.add(xi);
            *pl = (*pl).wrapping_add(((ll ^ sign_mask) - sign_mask) as i16);
            *pl.add(1) = (*pl.add(1)).wrapping_add(((rl ^ sign_mask) - sign_mask) as i16);
          } else {
            let dy_tot_i32 = p1y_fp - p0y_fp;
            let dy_tot = dy_tot_i32 as usize;
            let scale_256 = if dy_tot <= 2048 {
              // SAFETY: `p1y_fp > p0y_fp` and `dy_tot <= 2048 < INV_DY_FP_256.len()`.
              *INV_DY_FP_256.get_unchecked(dy_tot)
            } else {
              256.0 / (dy_tot_i32 as f32)
            };
            let dxdy = (p1x - p0x) * scale_256;
            let mut x = clamp_x(p0x + dxdy * ((dy0_fp as f32) * (1.0 / 256.0)), 0.5, x_hi);
            let abs_dxdy = dxdy.abs();
            if abs_dxdy <= 1.0 {
              draw_line_row_inbounds_i16_le1(row_ptr, &mut *meta_ptr, p0x, x, dy0_fp, sign_mask);
              row_ptr = row_ptr.add(stride);
              meta_ptr = meta_ptr.add(1);
              let mut xm_r = ((x + 0.5 * dxdy) * 65536.0 + 0.5).to_int_unchecked::<i32>().wrapping_add(128);
              let dxdy_q16 = (dxdy * 65536.0 + if dxdy >= 0.0 { 0.5 } else { -0.5 }).to_int_unchecked::<i32>();
              if down {
                while meta_ptr < inner_end {
                  let xi = (xm_r >> 16) as usize;
                  let frac = (xm_r >> 8) & 255;
                  (*meta_ptr).0 = (*meta_ptr).0.min(xi as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max((xi + 1) as u32);
                  let p0 = row_ptr.add(xi);
                  *p0 = (*p0).wrapping_add((256 - frac) as i16);
                  *p0.add(1) = (*p0.add(1)).wrapping_add(frac as i16);
                  xm_r = xm_r.wrapping_add(dxdy_q16);
                  row_ptr = row_ptr.add(stride);
                  meta_ptr = meta_ptr.add(1);
                }
              } else {
                while meta_ptr < inner_end {
                  let xi = (xm_r >> 16) as usize;
                  let frac = (xm_r >> 8) & 255;
                  (*meta_ptr).0 = (*meta_ptr).0.min(xi as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max((xi + 1) as u32);
                  let p0 = row_ptr.add(xi);
                  *p0 = (*p0).wrapping_add((frac - 256) as i16);
                  *p0.add(1) = (*p0.add(1)).wrapping_sub(frac as i16);
                  xm_r = xm_r.wrapping_add(dxdy_q16);
                  row_ptr = row_ptr.add(stride);
                  meta_ptr = meta_ptr.add(1);
                }
              }
              let x_last = ((xm_r.wrapping_sub(128) - (dxdy_q16 >> 1)) as f32) * (1.0 / 65536.0);
              draw_line_row_inbounds_i16_le1(row_ptr, &mut *meta_ptr, clamp_x(x_last, 0.5, x_hi), p1x, dy_last_fp, sign_mask);
            } else {
              draw_line_row_inbounds_i16_wasm(row_ptr, &mut *meta_ptr, p0x, x, dy0_fp, sign_mask);
              row_ptr = row_ptr.add(stride);
              meta_ptr = meta_ptr.add(1);
              let s = 1.0 / abs_dxdy;
              let half_s = 0.5 * s;
              let s256 = 256.0 * s;
              let half_s256 = 128.0 * s;
              let pos = dxdy > 0.0;
              while meta_ptr < inner_end {
                // Drift guard: keeps `x0, x1 ∈ [0.5, w - 1]` for any `w, h`.
                let xnext = clamp_x(x + dxdy, 0.5, x_hi);
                let (x0, x1) = if pos { (x, xnext) } else { (xnext, x) };
                let x0i = x0.to_int_unchecked::<i32>() as usize;
                let x0floor = x0i as f32;
                if x1 <= x0floor + 2.0 {
                  let x1i = x0i + 2;
                  (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
                  let omt = (x0floor + 1.0) - x0;
                  let x1f = x1 - (x0floor + 1.0);
                  let q0 = round_nonneg_i32(half_s256 * omt * omt).max(0).min(256);
                  let q2 = round_nonneg_i32(half_s256 * x1f * x1f).max(0).min(256 - q0);
                  let q1 = 256 - q0 - q2;
                  let p0 = row_ptr.add(x0i);
                  *p0 = (*p0).wrapping_add(((q0 ^ sign_mask) - sign_mask) as i16);
                  *p0.add(1) = (*p0.add(1)).wrapping_add(((q1 ^ sign_mask) - sign_mask) as i16);
                  *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
                } else if x1 <= x0floor + 3.0 {
                  let x1i = x0i + 3;
                  (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
                  let x0f = x0 - x0floor;
                  let omt = 1.0 - x0f;
                  let x1f = x1 - (x0floor + 2.0);
                  let q0 = round_nonneg_i32(half_s256 * omt * omt).max(0).min(256);
                  let q1 = round_nonneg_i32(s256 * (1.5 - x0f)).max(q0).min(256);
                  let q3 = round_nonneg_i32(half_s256 * x1f * x1f).max(0).min(256 - q1);
                  let q2 = 256 - q1 - q3;
                  let p0 = row_ptr.add(x0i);
                  *p0 = (*p0).wrapping_add(((q0 ^ sign_mask) - sign_mask) as i16);
                  *p0.add(1) = (*p0.add(1)).wrapping_add((((q1 - q0) ^ sign_mask) - sign_mask) as i16);
                  *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
                  *p0.add(3) = (*p0.add(3)).wrapping_add(((q3 ^ sign_mask) - sign_mask) as i16);
                } else {
                  let (x1i, x1ceil) = ceil_clamped_nonneg(x1);
                  (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
                  draw_line_row_wide_i16_preinv_wasm(row_ptr, x0i, x1i, x0, x0floor, x1, x1ceil, 256, down, s, half_s);
                }
                x = xnext;
                row_ptr = row_ptr.add(stride);
                meta_ptr = meta_ptr.add(1);
              }
              draw_line_row_inbounds_i16_wasm(row_ptr, &mut *meta_ptr, x, p1x, dy_last_fp, sign_mask);
            }
          }
        }
      } else if !done && p_cur.add(4) <= p_end {
        let c256_f = f32x4_splat(256.0);
        let chalf_f = f32x4_splat(0.5);
        let ty_v = f32x4_splat(ty);
        let py_v = i32x4_splat(py_fp);
        px = nx;
        while p_cur.add(4) <= p_end {
          let v0 = v128_load(p_cur.cast());
          let v1 = v128_load(p_cur.add(2).cast());
          let ys_raw = i32x4_shuffle::<1, 3, 5, 7>(v0, v1);
          let ys = if HAS_TX { f32x4_add(ys_raw, ty_v) } else { ys_raw };
          let ny4 = i32x4_trunc_sat_f32x4(f32x4_add(f32x4_mul(ys, c256_f), chalf_f));
          if v128_any_true(v128_xor(ny4, py_v)) {
            break;
          }
          let x3 = f32x4_extract_lane::<2>(v1);
          px = if HAS_TX { x3 + tx } else { x3 };
          p_cur = p_cur.add(4);
        }
        continue;
      }
      if done {
        break;
      }
      px = nx;
      py_fp = ny_fp;
    }
  }
}

/// Fused 8-wide WASM `simd128` `Q7.8` `i16` sweep + solid fill (+ optional coverage capture):
/// 32px/16px zero-delta coalescing (`cur_cov == 0` skip, `cur_cov == 255 && OPAQUE` `v128_store`
/// blast, `!OPAQUE` `u16x8_extmul` + `u8x16_add_sat` SrcOver blend) and 4px `i8x16_swizzle`
/// AA edge SrcOver blend.
///
/// # Safety
/// SIMD128 must be enabled (statically guaranteed by the cfg gate). That is the only precondition: every
/// `rows`/`acc`/`pixels` bound (incl. `stride == w + 1`) is validated by the hoisted header guard, which
/// returns early otherwise.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(dead_code, clippy::too_many_arguments, unsafe_code)]
#[inline(never)]
unsafe fn sweep_and_fill_solid_rows_i16_wasm<const OPAQUE: bool>(
  acc: &mut [i16],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
) -> (usize, usize, usize, usize) {
  use core::arch::wasm32::{
    i16x8_abs, i16x8_add, i16x8_extract_lane, i16x8_splat, i8x16_shuffle, i8x16_swizzle, u16x8_add, u16x8_extmul_high_u8x16, u16x8_extmul_low_u8x16, u16x8_shr, u16x8_splat, u32x4_splat,
    u64x2_extract_lane, u8x16, u8x16_add_sat, u8x16_narrow_i16x8, u8x16_splat, u8x16_sub, v128, v128_any_true, v128_load, v128_or, v128_store,
  };
  let sa = sa.min(255);
  let rows_len = rows.len();
  let acc_len = acc.len();
  let px_len = pixels.len();
  if y_end >= rows_len || stride != w + 1 || (y_end + 1).saturating_mul(w) > px_len || (y_end + 1).saturating_mul(stride) > acc_len {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  if !OPAQUE && sa == 0 && !capture {
    for y in y_start..=y_end {
      let (rx0, rx1) = rows[y];
      if rx0 == ROW_EMPTY.0 {
        continue;
      }
      rows[y] = ROW_EMPTY;
      let x0 = (rx0 as usize).min(w - 1);
      let clear_x1 = (rx1 as usize + 2).min(stride);
      if x0 < clear_x1 {
        acc[y * stride + x0..y * stride + clear_x1].fill(0);
      }
    }
    return (usize::MAX, 0, usize::MAX, 0);
  }

  let zero_s16 = i16x8_splat(0);
  let zero_u8 = u8x16_splat(0);
  let all255_u8 = u8x16_splat(255);
  let c128_u16 = u16x8_splat(128);
  let c255_u16 = u16x8_splat(255);
  let solid_u32 = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let solid_vec = u32x4_splat(solid_u32);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let idx_lo = u8x16(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
  let idx_hi = u8x16(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
  let (full_premul, full_inv8, sa_u8v) = if OPAQUE {
    (solid_vec, u8x16_splat(0), u8x16_splat(255))
  } else {
    let s_r_full = (sr * sa + 127) / 255;
    let s_g_full = (sg * sa + 127) / 255;
    let s_b_full = (sb * sa + 127) / 255;
    (
      u32x4_splat(crate::pixel::pack_premultiplied_rgba(s_r_full, s_g_full, s_b_full, sa)),
      u8x16_splat((256 - sa.max(1)) as u8),
      u8x16_splat(sa as u8),
    )
  };

  /// # Safety
  /// Caller must guarantee 4 writable `u32` pixels (16 bytes) at `dp`. SIMD128 must be enabled (statically
  /// guaranteed by the cfg gate).
  #[inline(always)]
  unsafe fn blend_full_4_wasm(dp: *mut u32, full_premul: v128, full_inv8: v128) {
    // SAFETY: Caller guarantees 4 writable `u32` pixels (16 bytes) at `dp`.
    unsafe {
      let dv = v128_load(dp.cast());
      let lo = u16x8_shr(u16x8_extmul_low_u8x16(dv, full_inv8), 8);
      let hi = u16x8_shr(u16x8_extmul_high_u8x16(dv, full_inv8), 8);
      v128_store(dp.cast(), u8x16_add_sat(full_premul, u8x16_narrow_i16x8(lo, hi)));
    }
  }

  /// # Safety
  /// Caller must guarantee 8 writable `u32` pixels (32 bytes) at `dp`. SIMD128 must be enabled (statically
  /// guaranteed by the cfg gate).
  #[inline(always)]
  unsafe fn blend_full_8_wasm(dp: *mut u32, full_premul: v128, full_inv8: v128) {
    // SAFETY: Caller guarantees 8 writable `u32` pixels (32 bytes) at `dp`.
    unsafe {
      blend_full_4_wasm(dp, full_premul, full_inv8);
      blend_full_4_wasm(dp.add(4), full_premul, full_inv8);
    }
  }

  /// # Safety
  /// Caller must guarantee 4 writable `u32` pixels (16 bytes) at `dp`. SIMD128 must be enabled (statically
  /// guaranteed by the cfg gate).
  #[inline(always)]
  unsafe fn blend_aa_4_wasm(dp: *mut u32, eff16: v128, idx: v128, rgba_src: v128, c128: v128, c255: v128) {
    // Exact `div255_round(p) == ((p + 128) + ((p + 128) >> 8)) >> 8` and
    // `(d * (256 - ca)) >> 8 == d - ((d * ca + 255) >> 8)` for all `0..=255`.
    // SAFETY: Caller guarantees 4 writable `u32` pixels (16 bytes) at `dp`.
    unsafe {
      let ca16 = i8x16_swizzle(eff16, idx);
      let p_lo = u16x8_extmul_low_u8x16(rgba_src, ca16);
      let p_hi = u16x8_extmul_high_u8x16(rgba_src, ca16);
      let t_lo = u16x8_add(p_lo, c128);
      let s_lo = u16x8_shr(u16x8_add(t_lo, u16x8_shr(t_lo, 8)), 8);
      let t_hi = u16x8_add(p_hi, c128);
      let s_hi = u16x8_shr(u16x8_add(t_hi, u16x8_shr(t_hi, 8)), 8);
      let src_premul = u8x16_narrow_i16x8(s_lo, s_hi);

      let dv = v128_load(dp.cast());
      let d_lo = u16x8_shr(u16x8_add(u16x8_extmul_low_u8x16(dv, ca16), c255), 8);
      let d_hi = u16x8_shr(u16x8_add(u16x8_extmul_high_u8x16(dv, ca16), c255), 8);
      let sub = u8x16_narrow_i16x8(d_lo, d_hi);
      v128_store(dp.cast(), u8x16_add_sat(src_premul, u8x16_sub(dv, sub)));
    }
  }

  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let rows_ptr = rows.as_mut_ptr();
  let acc_base_ptr = acc.as_mut_ptr();
  let px_base_ptr = pixels.as_mut_ptr();

  for y in y_start..=y_end {
    // SAFETY: `y_start <= y <= y_end < rows.len()` (header guard), and `rows_ptr` is the only live pointer derived
    // from `rows`.
    let (rx0, rx1) = unsafe { *rows_ptr.add(y) };
    if rx0 == ROW_EMPTY.0 {
      continue;
    }
    // SAFETY: `y <= y_end < rows.len()` (header guard); exclusive access through `rows_ptr`.
    unsafe {
      *rows_ptr.add(y) = ROW_EMPTY;
    }
    let x0 = (rx0 as usize).min(w - 1);
    let x1 = (rx1 as usize + 1).min(w);
    if x1 <= x0 {
      continue;
    }
    let n = x1 - x0;
    let row_base_acc = y * stride;
    let clear_x1 = (rx1 as usize + 2).min(stride);
    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }
    let cov_ptr = if capture {
      let base = data_out.len();
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` just ran, so `capacity >= len + n` and `as_mut_ptr().add(len)` stays inside the
      // allocation; `cov_ptr` is only written at `[0, n)` before `set_len`, and `data_out` is not touched in between.
      unsafe { data_out.as_mut_ptr().add(base) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: header guard gives `(y_end + 1) * stride <= acc.len()` and `stride == w + 1`; with `y <= y_end` and
    // `x0 < x1 <= w`, the row span `[y*stride + x0, y*stride + x1]` is in bounds.
    let row_ptr = unsafe { acc_base_ptr.add(row_base_acc + x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { px_base_ptr.add(y * w + x0) };
    let mut sum_v = zero_s16;
    let mut cur_cov = 0u8;
    let mut i = 0usize;

    // SAFETY: every access is `row_ptr`/`dst_ptr`/`cov_ptr` at offsets `[i, i + K)` with `i + K <= n` (vector steps)
    // or `i < n` (scalar tail), each pointer valid for `n` elements (see above); LUT indices are clamped to
    // `0..=1023`; SIMD128 is statically enabled (cfg).
    unsafe {
      while i + 8 <= n {
        let p = row_ptr.add(i);
        let d = v128_load(p.cast());
        if !v128_any_true(d) {
          if cur_cov == 255 {
            if OPAQUE {
              let dp = dst_ptr.add(i);
              v128_store(dp.cast(), solid_vec);
              v128_store(dp.add(4).cast(), solid_vec);
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
              }
              i += 8;
              while i + 64 <= n {
                let q = row_ptr.add(i);
                let z01 = v128_or(v128_load(q.cast()), v128_load(q.add(8).cast()));
                let z23 = v128_or(v128_load(q.add(16).cast()), v128_load(q.add(24).cast()));
                let z45 = v128_or(v128_load(q.add(32).cast()), v128_load(q.add(40).cast()));
                let z67 = v128_or(v128_load(q.add(48).cast()), v128_load(q.add(56).cast()));
                if v128_any_true(v128_or(v128_or(z01, z23), v128_or(z45, z67))) {
                  break;
                }
                let dp64 = dst_ptr.add(i);
                v128_store(dp64.cast(), solid_vec);
                v128_store(dp64.add(4).cast(), solid_vec);
                v128_store(dp64.add(8).cast(), solid_vec);
                v128_store(dp64.add(12).cast(), solid_vec);
                v128_store(dp64.add(16).cast(), solid_vec);
                v128_store(dp64.add(20).cast(), solid_vec);
                v128_store(dp64.add(24).cast(), solid_vec);
                v128_store(dp64.add(28).cast(), solid_vec);
                v128_store(dp64.add(32).cast(), solid_vec);
                v128_store(dp64.add(36).cast(), solid_vec);
                v128_store(dp64.add(40).cast(), solid_vec);
                v128_store(dp64.add(44).cast(), solid_vec);
                v128_store(dp64.add(48).cast(), solid_vec);
                v128_store(dp64.add(52).cast(), solid_vec);
                v128_store(dp64.add(56).cast(), solid_vec);
                v128_store(dp64.add(60).cast(), solid_vec);
                if capture {
                  let cp = cov_ptr.add(i);
                  v128_store(cp.cast(), all255_u8);
                  v128_store(cp.add(16).cast(), all255_u8);
                  v128_store(cp.add(32).cast(), all255_u8);
                  v128_store(cp.add(48).cast(), all255_u8);
                }
                i += 64;
              }
              while i + 32 <= n {
                let q = row_ptr.add(i);
                let z01 = v128_or(v128_load(q.cast()), v128_load(q.add(8).cast()));
                let z23 = v128_or(v128_load(q.add(16).cast()), v128_load(q.add(24).cast()));
                if v128_any_true(v128_or(z01, z23)) {
                  if !v128_any_true(z01) {
                    let dp16 = dst_ptr.add(i);
                    v128_store(dp16.cast(), solid_vec);
                    v128_store(dp16.add(4).cast(), solid_vec);
                    v128_store(dp16.add(8).cast(), solid_vec);
                    v128_store(dp16.add(12).cast(), solid_vec);
                    if capture {
                      v128_store(cov_ptr.add(i).cast(), all255_u8);
                    }
                    i += 16;
                  }
                  break;
                }
                let dp32 = dst_ptr.add(i);
                v128_store(dp32.cast(), solid_vec);
                v128_store(dp32.add(4).cast(), solid_vec);
                v128_store(dp32.add(8).cast(), solid_vec);
                v128_store(dp32.add(12).cast(), solid_vec);
                v128_store(dp32.add(16).cast(), solid_vec);
                v128_store(dp32.add(20).cast(), solid_vec);
                v128_store(dp32.add(24).cast(), solid_vec);
                v128_store(dp32.add(28).cast(), solid_vec);
                if capture {
                  v128_store(cov_ptr.add(i).cast(), all255_u8);
                  v128_store(cov_ptr.add(i + 16).cast(), all255_u8);
                }
                i += 32;
              }
              if i + 16 <= n {
                let q = row_ptr.add(i);
                if !v128_any_true(v128_or(v128_load(q.cast()), v128_load(q.add(8).cast()))) {
                  let dp16 = dst_ptr.add(i);
                  v128_store(dp16.cast(), solid_vec);
                  v128_store(dp16.add(4).cast(), solid_vec);
                  v128_store(dp16.add(8).cast(), solid_vec);
                  v128_store(dp16.add(12).cast(), solid_vec);
                  if capture {
                    v128_store(cov_ptr.add(i).cast(), all255_u8);
                  }
                  i += 16;
                }
              }
              continue;
            } else {
              blend_full_8_wasm(dst_ptr.add(i), full_premul, full_inv8);
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
              }
              i += 8;
              while i + 16 <= n {
                let q = row_ptr.add(i);
                if v128_any_true(v128_or(v128_load(q.cast()), v128_load(q.add(8).cast()))) {
                  break;
                }
                let dp16 = dst_ptr.add(i);
                blend_full_8_wasm(dp16, full_premul, full_inv8);
                blend_full_8_wasm(dp16.add(8), full_premul, full_inv8);
                if capture {
                  v128_store(cov_ptr.add(i).cast(), all255_u8);
                }
                i += 16;
              }
              continue;
            }
          } else if cur_cov == 0 {
            if capture {
              cov_ptr.add(i).cast::<u64>().write_unaligned(0);
            }
            i += 8;
            while i + 32 <= n {
              let q = row_ptr.add(i);
              let z01 = v128_or(v128_load(q.cast()), v128_load(q.add(8).cast()));
              let z23 = v128_or(v128_load(q.add(16).cast()), v128_load(q.add(24).cast()));
              if v128_any_true(v128_or(z01, z23)) {
                if !v128_any_true(z01) {
                  if capture {
                    v128_store(cov_ptr.add(i).cast(), zero_u8);
                  }
                  i += 16;
                }
                break;
              }
              if capture {
                v128_store(cov_ptr.add(i).cast(), zero_u8);
                v128_store(cov_ptr.add(i + 16).cast(), zero_u8);
              }
              i += 32;
            }
            if i + 16 <= n {
              let q = row_ptr.add(i);
              if !v128_any_true(v128_or(v128_load(q.cast()), v128_load(q.add(8).cast()))) {
                if capture {
                  v128_store(cov_ptr.add(i).cast(), zero_u8);
                }
                i += 16;
              }
            }
            continue;
          } else {
            if capture {
              cov_ptr.add(i).cast::<u64>().write_unaligned(u64::from(cur_cov).wrapping_mul(0x0101_0101_0101_0101));
            }
            let ca = if OPAQUE { u32::from(cur_cov) } else { crate::simd::div255_round_u8(u32::from(cur_cov), sa) };
            if ca != 0 {
              let s_rb = crate::simd::div255_round_pair(rb_src, ca);
              let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
              let premul_v = u32x4_splat(s_rb | s_ga_hi);
              let inv_v = u8x16_splat((256 - ca) as u8);
              blend_full_8_wasm(dst_ptr.add(i), premul_v, inv_v);
            }
            i += 8;
            continue;
          }
        }
        v128_store(p.cast(), zero_s16);
        let s1 = i8x16_shuffle::<0, 1, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(zero_s16, d);
        let t1 = i16x8_add(d, s1);
        let s2 = i8x16_shuffle::<0, 1, 2, 3, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27>(zero_s16, t1);
        let t2 = i16x8_add(t1, s2);
        let s4 = i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23>(zero_s16, t2);
        let t3 = i16x8_add(t2, s4);
        let sv = i16x8_add(sum_v, t3);
        sum_v = i8x16_shuffle::<14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15>(sv, sv);
        let abs_sv = i16x8_abs(sv);
        let q16 = u8x16_narrow_i16x8(abs_sv, abs_sv);
        let packed8 = u64x2_extract_lane::<0>(q16);
        if capture {
          cov_ptr.add(i).cast::<u64>().write_unaligned(packed8);
        }
        cur_cov = (packed8 >> 56) as u8;
        if packed8 != 0 {
          let dp = dst_ptr.add(i);
          if packed8 == u64::MAX {
            if OPAQUE {
              v128_store(dp.cast(), solid_vec);
              v128_store(dp.add(4).cast(), solid_vec);
            } else {
              blend_full_8_wasm(dp, full_premul, full_inv8);
            }
          } else {
            let eff16 = if OPAQUE {
              q16
            } else {
              let p_lo = u16x8_extmul_low_u8x16(q16, sa_u8v);
              let t_lo = u16x8_add(p_lo, c128_u16);
              let e_lo = u16x8_shr(u16x8_add(t_lo, u16x8_shr(t_lo, 8)), 8);
              u8x16_narrow_i16x8(e_lo, e_lo)
            };
            let packed_lo = packed8 as u32;
            if packed_lo == u32::MAX {
              if OPAQUE {
                v128_store(dp.cast(), solid_vec);
              } else {
                blend_full_4_wasm(dp, full_premul, full_inv8);
              }
            } else if packed_lo != 0 {
              blend_aa_4_wasm(dp, eff16, idx_lo, solid_vec, c128_u16, c255_u16);
            }
            let packed_hi = (packed8 >> 32) as u32;
            if packed_hi == u32::MAX {
              if OPAQUE {
                v128_store(dp.add(4).cast(), solid_vec);
              } else {
                blend_full_4_wasm(dp.add(4), full_premul, full_inv8);
              }
            } else if packed_hi != 0 {
              blend_aa_4_wasm(dp.add(4), eff16, idx_hi, solid_vec, c128_u16, c255_u16);
            }
          }
        }
        i += 8;
      }

      let mut sum = i16x8_extract_lane::<0>(sum_v) as i32;
      while i < n {
        let p = row_ptr.add(i);
        let delta = *p as i32;
        *p = 0;
        sum += delta;
        let cov = sum.abs().min(255) as u32;
        if capture {
          *cov_ptr.add(i) = cov as u8;
        }
        if cov != 0 {
          let dp = dst_ptr.add(i);
          if OPAQUE {
            if cov == 255 {
              *dp = solid_u32;
            } else {
              let s_rb = crate::simd::div255_round_pair(rb_src, cov);
              let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, cov);
              *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - cov);
            }
          } else {
            let ca = crate::simd::div255_round_u8(cov, sa);
            if ca != 0 {
              let s_rb = crate::simd::div255_round_pair(rb_src, ca);
              let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
              *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - ca);
            }
          }
        }
        i += 1;
      }
    }

    if capture {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    if x1 < clear_x1 {
      // SAFETY: `x1 < clear_x1 <= stride`, so the spill slots `y*stride + x1` (and `+ 1` only when `< clear_x1`) lie
      // inside row `y` of the guarded accumulator.
      unsafe {
        let sp = acc_base_ptr.add(row_base_acc + x1);
        *sp = 0;
        if x1 + 1 < clear_x1 {
          *sp.add(1) = 0;
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

/// Fused 8-wide WASM `simd128` `Q7.8` `i16` sweep + linear gradient fill (+ optional capture):
/// coalesces `cur_cov == 0` skips and `cur_cov == 255` interior spans into contiguous
/// `simd::linear_lut_fill` / `simd::linear_lut_over` calls (with fast-path vertical `dtx == 0.0`).
///
/// # Safety
/// SIMD128 must be enabled (statically guaranteed by the cfg gate). That is the only precondition: every
/// `rows`/`acc`/`pixels` bound (incl. `stride == w + 1`) is validated by the hoisted header guard, which
/// returns early otherwise.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(dead_code, clippy::too_many_arguments, unsafe_code)]
#[inline(never)]
unsafe fn sweep_and_fill_linear_rows_i16_wasm(
  acc: &mut [i16],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  lut: &[u32; 1024],
  opaque_lut: bool,
  base_t0: f32,
  dtx: f32,
  dty: f32,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
) -> (usize, usize, usize, usize) {
  use core::arch::wasm32::{
    i16x8_abs, i16x8_add, i16x8_extract_lane, i16x8_splat, i8x16_shuffle, u64x2_extract_lane, u8x16_narrow_i16x8, v128_any_true, v128_load, v128_store,
  };
  if y_end >= rows.len() || stride != w + 1 || (y_end + 1).saturating_mul(w) > pixels.len() || (y_end + 1).saturating_mul(stride) > acc.len() {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let zero_s16 = i16x8_splat(0);
  let acc_base_ptr = acc.as_mut_ptr();
  let pix_base_ptr = pixels.as_mut_ptr();
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;

  #[inline(always)]
  fn blend_lin_edge_px(opaque: bool, d: &mut u32, covu: u32, col: usize, row_t0: f32, dtx: f32, lut: &[u32; 1024]) {
    let t = (row_t0 + (col as i32) as f32 * dtx).clamp(0.0, 1.0);
    // SAFETY: `t` is clamped to `[0.0, 1.0]`.
    let idx = unsafe { (t * 1023.0 + 0.5).to_int_unchecked::<i32>() as usize };
    let src = lut[idx & 1023];
    if (src >> 24) != 0 {
      let s_rb = crate::simd::div255_round_pair(src & 0x00ff_00ff, covu);
      let s_ga_hi = crate::simd::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
      if opaque && *d == 0 {
        *d = s_rb | s_ga_hi;
      } else {
        *d = crate::simd::blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - (s_ga_hi >> 24));
      }
    }
  }

  for y in y_start..=y_end {
    let (rx0, rx1) = rows[y];
    if rx0 == ROW_EMPTY.0 {
      continue;
    }
    rows[y] = ROW_EMPTY;
    let x0 = (rx0 as usize).min(w - 1);
    let x1 = (rx1 as usize + 1).min(w);
    let clear_x1 = (rx1 as usize + 2).min(stride);
    let row_base_acc = y * stride;
    if x1 <= x0 {
      if x0 < clear_x1 {
        if x0 < clear_x1 {
          // SAFETY: `y <= y_end` and the header guard gives `(y_end + 1) * stride <= acc.len()`;
          // `x0 < clear_x1 <= stride`, so `[y*stride + x0, y*stride + clear_x1)` is in bounds. Written via
          // `acc_base_ptr` (not `acc[..]`) so the raw pointer stays valid under Stacked/Tree Borrows.
          unsafe { core::ptr::write_bytes(acc_base_ptr.add(row_base_acc + x0), 0, clear_x1 - x0) };
        }
      }
      continue;
    }
    let n = x1 - x0;
    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }
    let row_t0 = base_t0 + ((y as i32) as f32 + 0.5) * dty;
    let cov_ptr = if capture {
      let base = data_out.len();
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` just ran, so `capacity >= len + n` and `as_mut_ptr().add(len)` stays inside the
      // allocation; `cov_ptr` is only written at `[0, n)` before `set_len`, and `data_out` is not touched in between.
      unsafe { data_out.as_mut_ptr().add(base) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: header guard gives `(y_end + 1) * stride <= acc.len()` and `stride == w + 1`; with `y <= y_end` and
    // `x0 < x1 <= w`, the row span `[y*stride + x0, y*stride + x1]` is in bounds.
    let row_ptr = unsafe { acc_base_ptr.add(row_base_acc + x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { pix_base_ptr.add(y * w + x0) };
    let mut sum_v = zero_s16;
    let mut cur_cov: u8 = 0;
    let mut i = 0usize;

    // SAFETY: every access is `row_ptr`/`dst_ptr`/`cov_ptr` at offsets `[i, i + K)` with `i + K <= n` (vector steps)
    // or `i < n` (scalar tail), each pointer valid for `n` elements (see above); LUT indices are clamped to
    // `0..=1023`; SIMD128 is statically enabled (cfg).
    unsafe {
      while i + 8 <= n {
        let p = row_ptr.add(i);
        let d = v128_load(p.cast());
        if !v128_any_true(d) {
          if cur_cov == 0 {
            if capture {
              cov_ptr.add(i).cast::<u64>().write_unaligned(0);
            }
            i += 8;
            while i + 8 <= n {
              if v128_any_true(v128_load(row_ptr.add(i).cast())) {
                break;
              }
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(0);
              }
              i += 8;
            }
            continue;
          }
          if cur_cov == 255 {
            let run_start = i;
            if capture {
              cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
            }
            i += 8;
            while i + 8 <= n {
              if v128_any_true(v128_load(row_ptr.add(i).cast())) {
                break;
              }
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
              }
              i += 8;
            }
            let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(run_start), i - run_start);
            if opaque_lut {
              crate::simd::linear_lut_fill(dst_slice, lut, row_t0, dtx, (x0 + run_start) as f32);
            } else {
              crate::simd::linear_lut_over(dst_slice, lut, row_t0, dtx, (x0 + run_start) as f32);
            }
            continue;
          }
          if capture {
            cov_ptr.add(i).cast::<u64>().write_unaligned(u64::from(cur_cov).wrapping_mul(0x0101_0101_0101_0101));
          }
          let covu = u32::from(cur_cov);
          for k in 0..8 {
            blend_lin_edge_px(opaque_lut, &mut *dst_ptr.add(i + k), covu, x0 + i + k, row_t0, dtx, lut);
          }
          i += 8;
          continue;
        }
        v128_store(p.cast(), zero_s16);
        let s1 = i8x16_shuffle::<0, 1, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(zero_s16, d);
        let t1 = i16x8_add(d, s1);
        let s2 = i8x16_shuffle::<0, 1, 2, 3, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27>(zero_s16, t1);
        let t2 = i16x8_add(t1, s2);
        let s4 = i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23>(zero_s16, t2);
        let t3 = i16x8_add(t2, s4);
        let sv = i16x8_add(sum_v, t3);
        sum_v = i8x16_shuffle::<14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15>(sv, sv);
        let abs_sv = i16x8_abs(sv);
        let q16 = u8x16_narrow_i16x8(abs_sv, abs_sv);
        let packed8 = u64x2_extract_lane::<0>(q16);
        if capture {
          cov_ptr.add(i).cast::<u64>().write_unaligned(packed8);
        }
        cur_cov = (packed8 >> 56) as u8;
        if packed8 != 0 {
          if packed8 == u64::MAX {
            let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(i), 8);
            if opaque_lut {
              crate::simd::linear_lut_fill(dst_slice, lut, row_t0, dtx, (x0 + i) as f32);
            } else {
              crate::simd::linear_lut_over(dst_slice, lut, row_t0, dtx, (x0 + i) as f32);
            }
          } else {
            let cov_bytes = packed8.to_le_bytes();
            let mut k = 0usize;
            while k < 8 {
              let c = cov_bytes[k];
              if c == 0 {
                k += 1;
                continue;
              }
              if c == 255 {
                let ks = k;
                k += 1;
                while k < 8 && cov_bytes[k] == 255 {
                  k += 1;
                }
                let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(i + ks), k - ks);
                if opaque_lut {
                  crate::simd::linear_lut_fill(dst_slice, lut, row_t0, dtx, (x0 + i + ks) as f32);
                } else {
                  crate::simd::linear_lut_over(dst_slice, lut, row_t0, dtx, (x0 + i + ks) as f32);
                }
                continue;
              }
              blend_lin_edge_px(opaque_lut, &mut *dst_ptr.add(i + k), u32::from(c), x0 + i + k, row_t0, dtx, lut);
              k += 1;
            }
          }
        }
        i += 8;
      }

      let mut sum = i16x8_extract_lane::<0>(sum_v) as i32;
      while i < n {
        let p = row_ptr.add(i);
        let delta = *p as i32;
        *p = 0;
        sum += delta;
        let cov = sum.abs().min(255) as u32;
        if capture {
          *cov_ptr.add(i) = cov as u8;
        }
        if cov != 0 {
          if cov == 255 {
            let dst_slice = core::slice::from_raw_parts_mut(dst_ptr.add(i), 1);
            if opaque_lut {
              crate::simd::linear_lut_fill(dst_slice, lut, row_t0, dtx, (x0 + i) as f32);
            } else {
              crate::simd::linear_lut_over(dst_slice, lut, row_t0, dtx, (x0 + i) as f32);
            }
          } else {
            blend_lin_edge_px(opaque_lut, &mut *dst_ptr.add(i), cov, x0 + i, row_t0, dtx, lut);
          }
        }
        i += 1;
      }
    }

    if capture {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    if x1 < clear_x1 {
      // SAFETY: `x1 < clear_x1 <= stride`, so the spill slots `y*stride + x1` (and `+ 1` only when `< clear_x1`) lie
      // inside row `y` of the guarded accumulator.
      unsafe {
        let sp = acc_base_ptr.add(row_base_acc + x1);
        *sp = 0;
        if x1 + 1 < clear_x1 {
          *sp.add(1) = 0;
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

/// Fused 8-wide WASM `simd128` `Q7.8` `i16` sweep + radial gradient fill (+ optional capture):
/// clips transparent outer rows via `RadialHoisted::row_splits`, coalesces `cur_cov == 0` skips
/// and `cur_cov == 255` interior spans with inline 4-wide `f32x4_sqrt` + `u16x8_extmul` SrcOver!
///
/// # Safety
/// SIMD128 must be enabled (statically guaranteed by the cfg gate). That is the only precondition: every
/// `rows`/`acc`/`pixels` bound (incl. `stride == w + 1`) is validated by the hoisted header guard, which
/// returns early otherwise.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(dead_code, clippy::too_many_arguments, unsafe_code)]
#[inline(never)]
unsafe fn sweep_and_fill_radial_rows_i16_wasm(
  acc: &mut [i16],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  lut: &[u32; 1024],
  opaque_lut: bool,
  inv_a: f32,
  inv_b: f32,
  inv_c: f32,
  inv_d: f32,
  inv_tx: f32,
  inv_ty: f32,
  sx: f32,
  sy: f32,
  inv_r: f32,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
) -> Option<(usize, usize, usize, usize)> {
  use core::arch::wasm32::{
    f32x4, f32x4_add, f32x4_mul, f32x4_pmin, f32x4_splat, f32x4_sqrt, i16x8_abs, i16x8_add, i16x8_extract_lane, i16x8_splat, i32x4_trunc_sat_f32x4, i8x16_shuffle, i8x16_swizzle, u16x8_add,
    u16x8_extmul_high_u8x16, u16x8_extmul_low_u8x16, u16x8_shr, u16x8_splat, u32x4, u32x4_extract_lane, u64x2_extract_lane, u8x16, u8x16_add_sat, u8x16_narrow_i16x8, u8x16_sub, v128_any_true,
    v128_load, v128_store,
  };
  if y_end >= rows.len() || stride != w + 1 || (y_end + 1).saturating_mul(w) > pixels.len() || (y_end + 1).saturating_mul(stride) > acc.len() {
    return Some((usize::MAX, 0, usize::MAX, 0));
  }
  let k_scale = inv_r * 1023.0;
  let sda = inv_a * k_scale;
  let sdb = inv_b * k_scale;
  let sdc = inv_c * k_scale;
  let sdd = inv_d * k_scale;
  let base_sx0 = (inv_a * 0.5 + inv_tx - sx) * k_scale;
  let base_sy0 = (inv_b * 0.5 + inv_ty - sy) * k_scale;
  let a_quad = sda * sda + sdb * sdb;
  let inv_a_quad = if a_quad > 1e-12 { 1.0 / a_quad } else { 0.0 };
  let outer_px = lut[1023];
  let outer_zero = (outer_px >> 24) == 0;
  let zero_s16 = i16x8_splat(0);
  let v1023 = f32x4_splat(1023.0);
  let vhalf = f32x4_splat(0.5);
  let v0123 = f32x4(0.0, 1.0, 2.0, 3.0);
  let vsda = f32x4_splat(sda);
  let vsdb = f32x4_splat(sdb);
  let vsda4 = f32x4_splat(sda * 4.0);
  let vsdb4 = f32x4_splat(sdb * 4.0);
  let alpha_idx = u8x16(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
  let c255_u16 = u16x8_splat(255);
  let lut_ptr = lut.as_ptr();
  let acc_base_ptr = acc.as_mut_ptr();
  let pix_base_ptr = pixels.as_mut_ptr();
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;

  #[inline(always)]
  fn radial_row_bounds(w: usize, row_sx0: f32, row_sy0: f32, sda: f32, sdb: f32, a_quad: f32, inv_a_quad: f32) -> (usize, usize) {
    // Solve `(row_sx0 + x*sda)^2 + (row_sy0 + x*sdb)^2 <= 1023^2` for inner gradient interval.
    const R_SQ: f32 = 1023.0 * 1023.0;
    if inv_a_quad == 0.0 {
      if row_sx0 * row_sx0 + row_sy0 * row_sy0 >= R_SQ {
        return (w, w);
      }
      return (0, w);
    }
    let b_half = row_sx0 * sda + row_sy0 * sdb;
    let c = row_sx0 * row_sx0 + row_sy0 * row_sy0 - R_SQ;
    let disc = b_half * b_half - a_quad * c;
    if disc <= 0.0 {
      return (w, w);
    }
    let sd = disc.sqrt();
    let x_lo = ((-b_half - sd) * inv_a_quad).floor();
    let x_hi = ((-b_half + sd) * inv_a_quad).ceil();
    if x_hi <= 0.0 || x_lo >= w as f32 {
      return (w, w);
    }
    let lo = if x_lo <= 0.0 { 0 } else { (x_lo as usize).min(w) };
    let hi = if x_hi >= w as f32 { w } else { (x_hi as usize + 1).min(w) };
    (lo, hi)
  }

  #[inline(always)]
  #[allow(clippy::too_many_arguments)]
  fn blend_edge_px(
    opaque: bool,
    d: &mut u32,
    covu: u32,
    col: usize,
    row_lo: usize,
    row_hi: usize,
    row_sx0: f32,
    row_sy0: f32,
    sda: f32,
    sdb: f32,
    outer_px: u32,
    lut: &[u32; 1024],
  ) {
    let src = if col < row_lo || col >= row_hi {
      outer_px
    } else {
      let xf = (col as i32) as f32;
      let sxx = row_sx0 + xf * sda;
      let syy = row_sy0 + xf * sdb;
      let sq = (sxx * sxx + syy * syy).sqrt().min(1023.0);
      // SAFETY: `sq` is finite in `[0.0, 1023.0]`.
      let idx = unsafe { (sq + 0.5).to_int_unchecked::<i32>() as usize };
      lut[idx & 1023]
    };
    if (src >> 24) != 0 {
      let s_rb = crate::simd::div255_round_pair(src & 0x00ff_00ff, covu);
      let s_ga_hi = crate::simd::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
      if opaque && *d == 0 {
        *d = s_rb | s_ga_hi;
      } else {
        *d = crate::simd::blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - (s_ga_hi >> 24));
      }
    }
  }

  /// # Safety
  /// Caller must guarantee `len` writable pixels at `dst` and `lut_ptr` has 1024 entries. SIMD128 must be
  /// enabled (statically guaranteed by the cfg gate).
  #[inline(always)]
  #[allow(clippy::too_many_arguments)]
  unsafe fn fill_radial_full_span_wasm(
    opaque: bool,
    dst: *mut u32,
    len: usize,
    col_start: usize,
    row_lo: usize,
    row_hi: usize,
    row_sx0: f32,
    row_sy0: f32,
    sda: f32,
    sdb: f32,
    outer_px: u32,
    outer_zero: bool,
    lut_ptr: *const u32,
    v1023: core::arch::wasm32::v128,
    vhalf: core::arch::wasm32::v128,
    v0123: core::arch::wasm32::v128,
    vsda: core::arch::wasm32::v128,
    vsdb: core::arch::wasm32::v128,
    vsda4: core::arch::wasm32::v128,
    vsdb4: core::arch::wasm32::v128,
    alpha_idx: core::arch::wasm32::v128,
    c255_u16: core::arch::wasm32::v128,
  ) {
    let col_end = col_start + len;
    let mid_lo = col_start.max(row_lo).min(col_end);
    let mid_hi = col_end.min(row_hi).max(mid_lo);
    let pre = mid_lo - col_start;
    let mid = mid_hi - mid_lo;
    let post = col_end - mid_hi;
    // SAFETY: Caller guarantees `len` writable pixels at `dst` and `lut_ptr` has 1024 entries.
    unsafe {
      if pre > 0 && !outer_zero {
        let s = core::slice::from_raw_parts_mut(dst, pre);
        if opaque {
          crate::simd::fill_u32_fast(s, outer_px);
        } else {
          crate::simd::over_uniform_premultiplied(s, outer_px);
        }
      }
      if mid > 0 {
        let mut dp = dst.add(pre);
        let mut rem = mid;
        let x0f = (mid_lo as i32) as f32;
        let mut vx = f32x4_add(f32x4_splat(row_sx0 + x0f * sda), f32x4_mul(v0123, vsda));
        let mut vy = f32x4_add(f32x4_splat(row_sy0 + x0f * sdb), f32x4_mul(v0123, vsdb));
        while rem >= 4 {
          let sq = f32x4_pmin(f32x4_sqrt(f32x4_add(f32x4_mul(vx, vx), f32x4_mul(vy, vy))), v1023);
          let idxs = i32x4_trunc_sat_f32x4(f32x4_add(sq, vhalf));
          let i0 = (u32x4_extract_lane::<0>(idxs) as usize) & 1023;
          let i1 = (u32x4_extract_lane::<1>(idxs) as usize) & 1023;
          let i2 = (u32x4_extract_lane::<2>(idxs) as usize) & 1023;
          let i3 = (u32x4_extract_lane::<3>(idxs) as usize) & 1023;
          let sv = u32x4(*lut_ptr.add(i0), *lut_ptr.add(i1), *lut_ptr.add(i2), *lut_ptr.add(i3));
          if opaque {
            v128_store(dp.cast(), sv);
          } else {
            let dv = v128_load(dp.cast());
            let sa16 = i8x16_swizzle(sv, alpha_idx);
            let d_lo = u16x8_shr(u16x8_add(u16x8_extmul_low_u8x16(dv, sa16), c255_u16), 8);
            let d_hi = u16x8_shr(u16x8_add(u16x8_extmul_high_u8x16(dv, sa16), c255_u16), 8);
            let sub = u8x16_narrow_i16x8(d_lo, d_hi);
            v128_store(dp.cast(), u8x16_add_sat(sv, u8x16_sub(dv, sub)));
          }
          vx = f32x4_add(vx, vsda4);
          vy = f32x4_add(vy, vsdb4);
          dp = dp.add(4);
          rem -= 4;
        }
        let mut col = mid_hi - rem;
        while rem > 0 {
          let xf = (col as i32) as f32;
          let sxx = row_sx0 + xf * sda;
          let syy = row_sy0 + xf * sdb;
          let sq = (sxx * sxx + syy * syy).sqrt().min(1023.0);
          let idx = (sq + 0.5).to_int_unchecked::<i32>() as usize;
          let src = *lut_ptr.add(idx & 1023);
          if opaque {
            *dp = src;
          } else {
            crate::simd::over_px_k255(&mut *dp, src);
          }
          dp = dp.add(1);
          col += 1;
          rem -= 1;
        }
      }
      if post > 0 && !outer_zero {
        let s = core::slice::from_raw_parts_mut(dst.add(pre + mid), post);
        if opaque {
          crate::simd::fill_u32_fast(s, outer_px);
        } else {
          crate::simd::over_uniform_premultiplied(s, outer_px);
        }
      }
    }
  }

  for y in y_start..=y_end {
    let (rx0, rx1) = rows[y];
    if rx0 == ROW_EMPTY.0 {
      continue;
    }
    rows[y] = ROW_EMPTY;
    let x0 = (rx0 as usize).min(w - 1);
    let x1 = (rx1 as usize + 1).min(w);
    let clear_x1 = (rx1 as usize + 2).min(stride);
    let row_base_acc = y * stride;
    if x1 <= x0 {
      if x0 < clear_x1 {
        if x0 < clear_x1 {
          // SAFETY: `y <= y_end` and the header guard gives `(y_end + 1) * stride <= acc.len()`;
          // `x0 < clear_x1 <= stride`, so `[y*stride + x0, y*stride + clear_x1)` is in bounds. Written via
          // `acc_base_ptr` (not `acc[..]`) so the raw pointer stays valid under Stacked/Tree Borrows.
          unsafe { core::ptr::write_bytes(acc_base_ptr.add(row_base_acc + x0), 0, clear_x1 - x0) };
        }
      }
      continue;
    }
    let n = x1 - x0;
    let yf = (y as i32) as f32 + 0.5;
    let row_sx0 = base_sx0 + sdc * yf;
    let row_sy0 = base_sy0 + sdd * yf;
    let (row_lo, row_hi) = radial_row_bounds(w, row_sx0, row_sy0, sda, sdb, a_quad, inv_a_quad);
    let skip_blend = outer_zero && row_lo >= row_hi;
    if skip_blend && !capture {
      if x0 < clear_x1 {
        // SAFETY: `y <= y_end` and the header guard gives `(y_end + 1) * stride <= acc.len()`;
        // `x0 < clear_x1 <= stride`, so `[y*stride + x0, y*stride + clear_x1)` is in bounds. Written via
        // `acc_base_ptr` (not `acc[..]`) so the raw pointer stays valid under Stacked/Tree Borrows.
        unsafe { core::ptr::write_bytes(acc_base_ptr.add(row_base_acc + x0), 0, clear_x1 - x0) };
      }
      continue;
    }
    if !skip_blend {
      min_x = min_x.min(x0);
      max_x = max_x.max(x1);
      min_y = min_y.min(y);
      max_y = max_y.max(y);
      if let Some(ref mut cb) = on_row {
        cb(y, x0, x1);
      }
    }
    let cov_ptr = if capture {
      let base = data_out.len();
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` just ran, so `capacity >= len + n` and `as_mut_ptr().add(len)` stays inside the
      // allocation; `cov_ptr` is only written at `[0, n)` before `set_len`, and `data_out` is not touched in between.
      unsafe { data_out.as_mut_ptr().add(base) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: header guard gives `(y_end + 1) * stride <= acc.len()` and `stride == w + 1`; with `y <= y_end` and
    // `x0 < x1 <= w`, the row span `[y*stride + x0, y*stride + x1]` is in bounds.
    let row_ptr = unsafe { acc_base_ptr.add(row_base_acc + x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { pix_base_ptr.add(y * w + x0) };
    let mut sum_v = zero_s16;
    let mut cur_cov: u8 = 0;
    let mut i = 0usize;

    // SAFETY: every access is `row_ptr`/`dst_ptr`/`cov_ptr` at offsets `[i, i + K)` with `i + K <= n` (vector steps)
    // or `i < n` (scalar tail), each pointer valid for `n` elements (see above); LUT indices are clamped to
    // `0..=1023`; SIMD128 is statically enabled (cfg).
    unsafe {
      while i + 8 <= n {
        let p = row_ptr.add(i);
        let d = v128_load(p.cast());
        if !v128_any_true(d) {
          if cur_cov == 0 {
            if capture {
              cov_ptr.add(i).cast::<u64>().write_unaligned(0);
            }
            i += 8;
            while i + 8 <= n {
              if v128_any_true(v128_load(row_ptr.add(i).cast())) {
                break;
              }
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(0);
              }
              i += 8;
            }
            continue;
          }
          if cur_cov == 255 {
            let run_start = i;
            if capture {
              cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
            }
            i += 8;
            while i + 8 <= n {
              if v128_any_true(v128_load(row_ptr.add(i).cast())) {
                break;
              }
              if capture {
                cov_ptr.add(i).cast::<u64>().write_unaligned(u64::MAX);
              }
              i += 8;
            }
            if !skip_blend {
              fill_radial_full_span_wasm(opaque_lut,
                dst_ptr.add(run_start),
                i - run_start,
                x0 + run_start,
                row_lo,
                row_hi,
                row_sx0,
                row_sy0,
                sda,
                sdb,
                outer_px,
                outer_zero,
                lut_ptr,
                v1023,
                vhalf,
                v0123,
                vsda,
                vsdb,
                vsda4,
                vsdb4,
                alpha_idx,
                c255_u16,
              );
            }
            continue;
          }
          if capture {
            cov_ptr.add(i).cast::<u64>().write_unaligned(u64::from(cur_cov).wrapping_mul(0x0101_0101_0101_0101));
          }
          if !skip_blend {
            let covu = u32::from(cur_cov);
            for k in 0..8 {
              blend_edge_px(opaque_lut, &mut *dst_ptr.add(i + k), covu, x0 + i + k, row_lo, row_hi, row_sx0, row_sy0, sda, sdb, outer_px, lut);
            }
          }
          i += 8;
          continue;
        }
        v128_store(p.cast(), zero_s16);
        let s1 = i8x16_shuffle::<0, 1, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(zero_s16, d);
        let t1 = i16x8_add(d, s1);
        let s2 = i8x16_shuffle::<0, 1, 2, 3, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27>(zero_s16, t1);
        let t2 = i16x8_add(t1, s2);
        let s4 = i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23>(zero_s16, t2);
        let t3 = i16x8_add(t2, s4);
        let sv = i16x8_add(sum_v, t3);
        sum_v = i8x16_shuffle::<14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15>(sv, sv);
        let abs_sv = i16x8_abs(sv);
        let q16 = u8x16_narrow_i16x8(abs_sv, abs_sv);
        let packed8 = u64x2_extract_lane::<0>(q16);
        if capture {
          cov_ptr.add(i).cast::<u64>().write_unaligned(packed8);
        }
        cur_cov = (packed8 >> 56) as u8;
        if !skip_blend && packed8 != 0 {
          if packed8 == u64::MAX {
            fill_radial_full_span_wasm(opaque_lut,
              dst_ptr.add(i),
              8,
              x0 + i,
              row_lo,
              row_hi,
              row_sx0,
              row_sy0,
              sda,
              sdb,
              outer_px,
              outer_zero,
              lut_ptr,
              v1023,
              vhalf,
              v0123,
              vsda,
              vsdb,
              vsda4,
              vsdb4,
              alpha_idx,
              c255_u16,
            );
          } else {
            let cov_bytes = packed8.to_le_bytes();
            let mut k = 0usize;
            while k < 8 {
              let c = cov_bytes[k];
              if c == 0 {
                k += 1;
                continue;
              }
              if c == 255 {
                let ks = k;
                k += 1;
                while k < 8 && cov_bytes[k] == 255 {
                  k += 1;
                }
                fill_radial_full_span_wasm(opaque_lut,
                  dst_ptr.add(i + ks),
                  k - ks,
                  x0 + i + ks,
                  row_lo,
                  row_hi,
                  row_sx0,
                  row_sy0,
                  sda,
                  sdb,
                  outer_px,
                  outer_zero,
                  lut_ptr,
                  v1023,
                  vhalf,
                  v0123,
                  vsda,
                  vsdb,
                  vsda4,
                  vsdb4,
                  alpha_idx,
                  c255_u16,
                );
                continue;
              }
              blend_edge_px(opaque_lut, &mut *dst_ptr.add(i + k), u32::from(c), x0 + i + k, row_lo, row_hi, row_sx0, row_sy0, sda, sdb, outer_px, lut);
              k += 1;
            }
          }
        }
        i += 8;
      }

      let mut sum = i16x8_extract_lane::<0>(sum_v) as i32;
      while i < n {
        let p = row_ptr.add(i);
        let delta = *p as i32;
        *p = 0;
        sum += delta;
        let cov = sum.abs().min(255) as u32;
        if capture {
          *cov_ptr.add(i) = cov as u8;
        }
        if !skip_blend && cov != 0 {
          if cov == 255 {
            fill_radial_full_span_wasm(opaque_lut,
              dst_ptr.add(i),
              1,
              x0 + i,
              row_lo,
              row_hi,
              row_sx0,
              row_sy0,
              sda,
              sdb,
              outer_px,
              outer_zero,
              lut_ptr,
              v1023,
              vhalf,
              v0123,
              vsda,
              vsdb,
              vsda4,
              vsdb4,
              alpha_idx,
              c255_u16,
            );
          } else {
            blend_edge_px(opaque_lut, &mut *dst_ptr.add(i), cov, x0 + i, row_lo, row_hi, row_sx0, row_sy0, sda, sdb, outer_px, lut);
          }
        }
        i += 1;
      }
    }

    if capture {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    if x1 < clear_x1 {
      // SAFETY: `x1 < clear_x1 <= stride`, so the spill slots `y*stride + x1` (and `+ 1` only when `< clear_x1`) lie
      // inside row `y` of the guarded accumulator.
      unsafe {
        let sp = acc_base_ptr.add(row_base_acc + x1);
        *sp = 0;
        if x1 + 1 < clear_x1 {
          *sp.add(1) = 0;
        }
      }
    }
  }
  Some((min_x, max_x, min_y, max_y))
}

// ============================================================================
// ARM 32-bit (armv7) Runtime-Detected Hardware NEON & Q7.8 i16 Kernels
// ============================================================================

/// Cached runtime ARMv7 NEON detector using `getauxval(AT_HWCAP)` (`HWCAP_NEON = 1 << 12`).
/// Compiles on 100% stable Rust without `-C target-feature=+neon`.
#[cfg(target_arch = "arm")]
#[inline(always)]
pub(crate) fn arm32_has_neon() -> bool {
  // Miri: no getauxval; force the NEON paths so their Rust models are exercised.
  if cfg!(miri) {
    return true;
  }
  #[cfg(target_feature = "neon")]
  {
    true
  }
  #[cfg(all(not(target_feature = "neon"), any(target_os = "android", target_os = "linux")))]
  {
    use core::sync::atomic::{AtomicU8, Ordering};
    static NEON_STATE: AtomicU8 = AtomicU8::new(0);
    match NEON_STATE.load(Ordering::Relaxed) {
      2 => true,
      1 => false,
      _ => {
        const AT_HWCAP: usize = 16;
        const HWCAP_NEON: usize = 1 << 12;
        #[allow(unsafe_code)]
        unsafe extern "C" {
          fn getauxval(ty: usize) -> usize;
        }
        // SAFETY: `getauxval(AT_HWCAP)` is a standard Bionic/glibc/musl auxv query
        // taking an integer key and returning the hardware capability bitmask.
        #[allow(unsafe_code)]
        let has = (unsafe { getauxval(AT_HWCAP) } & HWCAP_NEON) != 0;
        NEON_STATE.store(if has { 2 } else { 1 }, Ordering::Relaxed);
        has
      }
    }
  }
  #[cfg(all(not(target_feature = "neon"), not(any(target_os = "android", target_os = "linux"))))]
  {
    false
  }
}

/// Outlined 4+-column `Q7.8` `i16` trapezoid deposit for 32-bit ARM with exact conservation.
///
/// # Safety
/// Caller must guarantee `x0i + 2 < x1i <= w`, `row_ptr` has `w + 2` slots, and `d_abs ∈ 1..=256`, `0 <= a0
/// <= a1 <= 1.0`, `0 <= am <= 1.0`. The caller must have verified `arm32_has_neon()`.
#[cfg(target_arch = "arm")]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn draw_line_row_wide_i16_preinv_arm32(
  row_ptr: *mut i16,
  x0i: usize,
  x1i: usize,
  x0: f32,
  x0floor: f32,
  x1: f32,
  x1ceil: f32,
  d_abs: i32,
  down: bool,
  s: f32,
  half_s: f32,
) {
  let d_f = d_abs as f32;
  let x0f = x0 - x0floor;
  let omt = 1.0 - x0f;
  let a0 = half_s * omt * omt;
  let x1f = x1 - x1ceil + 1.0;
  let am = half_s * x1f * x1f;
  let a1 = s * (1.5 - x0f);
  let sign_mask = if down { 0i32 } else { -1i32 };
  #[inline(always)]
  fn apply_sign(mag: i32, sign_mask: i32) -> i16 {
    ((mag ^ sign_mask) - sign_mask) as i16
  }
  // SAFETY: Caller guarantees `x0i + 2 < x1i <= w`, `row_ptr` has `w + 2` slots,
  // and `d_abs ∈ 1..=256`, `0 <= a0 <= a1 <= 1.0`, `0 <= am <= 1.0`.
  unsafe {
    let q0 = (d_f * a0 + 0.5).to_int_unchecked::<i32>().max(0).min(d_abs);
    let mut acc_q16 = (d_f * a1 * 65536.0 + 32768.0).to_int_unchecked::<i32>();
    let q1 = (acc_q16 >> 16).max(q0).min(d_abs);
    acc_q16 = acc_q16.max(q1 << 16);
    let ds_q16 = (d_f * s * 65536.0 + 0.5).to_int_unchecked::<i32>().max(0);
    let mid_end = x1i - 1;
    let p0 = row_ptr.add(x0i);
    *p0 = (*p0).wrapping_add(apply_sign(q0, sign_mask));
    let p1 = row_ptr.add(x0i + 1);
    *p1 = (*p1).wrapping_add(apply_sign(q1 - q0, sign_mask));
    let mut c = x0i + 2;
    let mut q_prev = q1;
    while c < mid_end {
      acc_q16 = acc_q16.wrapping_add(ds_q16);
      let q_cur = (acc_q16 >> 16).max(q_prev).min(d_abs);
      let pc = row_ptr.add(c);
      *pc = (*pc).wrapping_add(apply_sign(q_cur - q_prev, sign_mask));
      q_prev = q_cur;
      c += 1;
    }
    let q_last = (d_f * (1.0 - am) + 0.5).to_int_unchecked::<i32>().max(q_prev).min(d_abs);
    let pm = row_ptr.add(mid_end);
    *pm = (*pm).wrapping_add(apply_sign(q_last - q_prev, sign_mask));
    let pe = row_ptr.add(x1i);
    *pe = (*pe).wrapping_add(apply_sign(d_abs - q_last, sign_mask));
  }
}

/// Inline 2-slot and 3-slot in-bounds single-row `Q7.8` `i16` deposition for 32-bit ARM.
///
/// # Safety
/// Caller must guarantee `0.5 <= x, xnext <= w - 1.0 < 16384`. The caller must have verified
/// `arm32_has_neon()`.
#[cfg(target_arch = "arm")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn draw_line_row_inbounds_i16_arm32(row_ptr: *mut i16, row_meta: &mut (u32, u32), x: f32, xnext: f32, d_abs: i32, sign_mask: i32) {
  // SAFETY: Caller guarantees `0.5 <= x, xnext <= w - 1.0 < 16384`.
  unsafe {
    if (x - xnext).abs() <= 1.0 {
      draw_line_row_inbounds_i16_le1(row_ptr, row_meta, x, xnext, d_abs, sign_mask);
      return;
    }
    let (x0, x1) = if x < xnext { (x, xnext) } else { (xnext, x) };
    let x0i = x0.to_int_unchecked::<i32>() as usize;
    let x0floor = x0i as f32;
    if x1 <= x0floor + 2.0 {
      let x1i = x0i + 2;
      row_meta.0 = row_meta.0.min(x0i as u32);
      row_meta.1 = row_meta.1.max(x1i as u32);
      let half_s = 0.5 / (x1 - x0);
      let omt = (x0floor + 1.0) - x0;
      let a0 = half_s * omt * omt;
      let x1f = x1 - (x0floor + 1.0);
      let am = half_s * x1f * x1f;
      let d_f = d_abs as f32;
      let q0 = round_nonneg_i32(d_f * a0).max(0).min(d_abs);
      let q2 = round_nonneg_i32(d_f * am).max(0).min(d_abs - q0);
      let q1 = d_abs - q0 - q2;
      let p0 = row_ptr.add(x0i);
      *p0 = (*p0).wrapping_add(((q0 ^ sign_mask) - sign_mask) as i16);
      *p0.add(1) = (*p0.add(1)).wrapping_add(((q1 ^ sign_mask) - sign_mask) as i16);
      *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
      return;
    }
    draw_line_row_inbounds_i16_gt1(row_ptr, row_meta, x0, x1, d_abs, sign_mask);
  }
}

/// Outlined `Q7.8` `i16` in-bounds contour rasterizer for 32-bit ARM:
/// exact `Q23.8` y-quantization, `INV_DY_FP`/`INV_DY_FP_256` LUTs, fast vertical edges,
/// and zero-FP `Q16.16` integer steep DDA.
///
/// # Safety
/// Caller must guarantee `len >= 3`, all points are finite in `[0.5, w-1] × [0, h]`, `w, h < 16384`,
/// `rows_ptr` has `>= h` entries, and `acc_ptr` has `>= stride * h + 1` entries. The caller must have
/// verified `arm32_has_neon()`.
#[cfg(target_arch = "arm")]
#[inline(never)]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn fill_contour_inbounds_i16_arm32<const HAS_TX: bool>(
  pts: &[crate::math::Vec2],
  tx: f32,
  ty: f32,
  acc_ptr: *mut i16,
  rows_ptr: *mut (u32, u32),
  stride: usize,
  _h: usize,
  y_base: usize,
) {
  // `stride == w + 1`, so `x_hi == w - 1.0` exactly (`w < 16384`); drift-guard bound.
  let x_hi = stride.saturating_sub(2) as f32;
  let len = pts.len();
  // SAFETY: Caller guarantees `len >= 3`, all points are finite in `[0.5, w-1] × [0, h]`,
  // `w, h < 16384`, `rows_ptr` has `>= h` entries, and `acc_ptr` has `>= stride * h + 1` entries.
  unsafe {
    let base_pt = pts.as_ptr();
    let f0 = *base_pt;
    let f0x = if HAS_TX { f0.x + tx } else { f0.x };
    let f0y = if HAS_TX { f0.y + ty } else { f0.y };
    let f0y_fp = (f0y * 256.0 + 0.5).to_int_unchecked::<i32>();
    let mut px = f0x;
    let mut py_fp = f0y_fp;
    let mut p_cur = base_pt.add(1);
    let p_end = base_pt.add(len);
    loop {
      let (nx, ny_fp, done) = if p_cur < p_end {
        let pt = *p_cur;
        p_cur = p_cur.add(1);
        let x = if HAS_TX { pt.x + tx } else { pt.x };
        let y = if HAS_TX { pt.y + ty } else { pt.y };
        (x, (y * 256.0 + 0.5).to_int_unchecked::<i32>(), false)
      } else {
        (f0x, f0y_fp, true)
      };
      let dy_raw = ny_fp - py_fp;
      if dy_raw != 0 {
        let down = dy_raw > 0;
        let sign_mask = dy_raw >> 31;
        let p0x = if down { px } else { nx };
        let p0y_fp = if down { py_fp } else { ny_fp };
        let p1x = if down { nx } else { px };
        let p1y_fp = if down { ny_fp } else { py_fp };
        let y_start = (p0y_fp >> 8) as usize;
        let y_mid1_fp = ((y_start + 1) as i32) << 8;
        let mut row_ptr = acc_ptr.add(y_start.saturating_sub(y_base) * stride);
        let mut meta_ptr = rows_ptr.add(y_start);
        if p1y_fp <= y_mid1_fp {
          draw_line_row_inbounds_i16_arm32(row_ptr, &mut *meta_ptr, p0x, p1x, p1y_fp - p0y_fp, sign_mask);
        } else if p1y_fp <= y_mid1_fp + 256 {
          let dy0_fp = y_mid1_fp - p0y_fp;
          let dy1_fp = p1y_fp - y_mid1_fp;
          let dy_tot = (p1y_fp - p0y_fp) as usize;
          // SAFETY: `2 <= dy_tot <= 512 < INV_DY_FP.len()`.
          let inv_dy = *INV_DY_FP.get_unchecked(dy_tot);
          let dx = p1x - p0x;
          let x_mid = clamp_x(p0x + dx * ((dy0_fp as f32) * inv_dy), 0.5, x_hi);
          if dx.abs() <= 1.0 {
            draw_line_row_inbounds_i16_le1(row_ptr, &mut *meta_ptr, p0x, x_mid, dy0_fp, sign_mask);
            draw_line_row_inbounds_i16_le1(row_ptr.add(stride), &mut *meta_ptr.add(1), x_mid, p1x, dy1_fp, sign_mask);
          } else {
            draw_line_row_inbounds_i16_arm32(row_ptr, &mut *meta_ptr, p0x, x_mid, dy0_fp, sign_mask);
            draw_line_row_inbounds_i16_arm32(row_ptr.add(stride), &mut *meta_ptr.add(1), x_mid, p1x, dy1_fp, sign_mask);
          }
        } else {
          let y_end = ((p1y_fp + 255) >> 8) as usize;
          let dy0_fp = y_mid1_fp - p0y_fp;
          let dy_last_fp = p1y_fp - (((y_end - 1) as i32) << 8);
          let inner_end = rows_ptr.add(y_end - 1);
          if p0x == p1x {
            let xm_fp = (p0x * 256.0 + 0.5).to_int_unchecked::<i32>();
            let xi = (xm_fp >> 8) as usize;
            let frac = xm_fp & 255;
            let xi_u32 = xi as u32;
            let xi1_u32 = (xi + 1) as u32;

            (*meta_ptr).0 = (*meta_ptr).0.min(xi_u32);
            (*meta_ptr).1 = (*meta_ptr).1.max(xi1_u32);
            let r0 = (dy0_fp * frac + 128) >> 8;
            let l0 = dy0_fp - r0;
            let pt0 = row_ptr.add(xi);
            *pt0 = (*pt0).wrapping_add(((l0 ^ sign_mask) - sign_mask) as i16);
            *pt0.add(1) = (*pt0.add(1)).wrapping_add(((r0 ^ sign_mask) - sign_mask) as i16);
            row_ptr = row_ptr.add(stride);
            meta_ptr = meta_ptr.add(1);

            let left = (((256 - frac) ^ sign_mask) - sign_mask) as i16;
            let right = ((frac ^ sign_mask) - sign_mask) as i16;
            while meta_ptr < inner_end {
              (*meta_ptr).0 = (*meta_ptr).0.min(xi_u32);
              (*meta_ptr).1 = (*meta_ptr).1.max(xi1_u32);
              let p0 = row_ptr.add(xi);
              *p0 = (*p0).wrapping_add(left);
              *p0.add(1) = (*p0.add(1)).wrapping_add(right);
              row_ptr = row_ptr.add(stride);
              meta_ptr = meta_ptr.add(1);
            }

            (*meta_ptr).0 = (*meta_ptr).0.min(xi_u32);
            (*meta_ptr).1 = (*meta_ptr).1.max(xi1_u32);
            let rl = (dy_last_fp * frac + 128) >> 8;
            let ll = dy_last_fp - rl;
            let pl = row_ptr.add(xi);
            *pl = (*pl).wrapping_add(((ll ^ sign_mask) - sign_mask) as i16);
            *pl.add(1) = (*pl.add(1)).wrapping_add(((rl ^ sign_mask) - sign_mask) as i16);
          } else {
            let dy_tot_i32 = p1y_fp - p0y_fp;
            let dy_tot = dy_tot_i32 as usize;
            let scale_256 = if dy_tot <= 2048 {
              // SAFETY: `p1y_fp > p0y_fp` and `dy_tot <= 2048 < INV_DY_FP_256.len()`.
              *INV_DY_FP_256.get_unchecked(dy_tot)
            } else {
              256.0 / (dy_tot_i32 as f32)
            };
            let dxdy = (p1x - p0x) * scale_256;
            let mut x = clamp_x(p0x + dxdy * ((dy0_fp as f32) * (1.0 / 256.0)), 0.5, x_hi);
            let abs_dxdy = dxdy.abs();
            if abs_dxdy <= 1.0 {
              draw_line_row_inbounds_i16_le1(row_ptr, &mut *meta_ptr, p0x, x, dy0_fp, sign_mask);
              row_ptr = row_ptr.add(stride);
              meta_ptr = meta_ptr.add(1);
              let mut xm_r = ((x + 0.5 * dxdy) * 65536.0 + 0.5).to_int_unchecked::<i32>().wrapping_add(128);
              let dxdy_q16 = (dxdy * 65536.0 + if dxdy >= 0.0 { 0.5 } else { -0.5 }).to_int_unchecked::<i32>();
              if down {
                while meta_ptr < inner_end {
                  let xi = (xm_r >> 16) as usize;
                  let frac = (xm_r >> 8) & 255;
                  (*meta_ptr).0 = (*meta_ptr).0.min(xi as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max((xi + 1) as u32);
                  let p0 = row_ptr.add(xi);
                  *p0 = (*p0).wrapping_add((256 - frac) as i16);
                  *p0.add(1) = (*p0.add(1)).wrapping_add(frac as i16);
                  xm_r = xm_r.wrapping_add(dxdy_q16);
                  row_ptr = row_ptr.add(stride);
                  meta_ptr = meta_ptr.add(1);
                }
              } else {
                while meta_ptr < inner_end {
                  let xi = (xm_r >> 16) as usize;
                  let frac = (xm_r >> 8) & 255;
                  (*meta_ptr).0 = (*meta_ptr).0.min(xi as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max((xi + 1) as u32);
                  let p0 = row_ptr.add(xi);
                  *p0 = (*p0).wrapping_add((frac - 256) as i16);
                  *p0.add(1) = (*p0.add(1)).wrapping_sub(frac as i16);
                  xm_r = xm_r.wrapping_add(dxdy_q16);
                  row_ptr = row_ptr.add(stride);
                  meta_ptr = meta_ptr.add(1);
                }
              }
              let x_last = ((xm_r.wrapping_sub(128) - (dxdy_q16 >> 1)) as f32) * (1.0 / 65536.0);
              draw_line_row_inbounds_i16_le1(row_ptr, &mut *meta_ptr, clamp_x(x_last, 0.5, x_hi), p1x, dy_last_fp, sign_mask);
            } else {
              draw_line_row_inbounds_i16_arm32(row_ptr, &mut *meta_ptr, p0x, x, dy0_fp, sign_mask);
              row_ptr = row_ptr.add(stride);
              meta_ptr = meta_ptr.add(1);
              let s = 1.0 / abs_dxdy;
              let half_s = 0.5 * s;
              let s256 = 256.0 * s;
              let half_s256 = 128.0 * s;
              let pos = dxdy > 0.0;
              while meta_ptr < inner_end {
                // Drift guard: keeps `x0, x1 ∈ [0.5, w - 1]` for any `w, h`.
                let xnext = clamp_x(x + dxdy, 0.5, x_hi);
                let (x0, x1) = if pos { (x, xnext) } else { (xnext, x) };
                let x0i = x0.to_int_unchecked::<i32>() as usize;
                let x0floor = x0i as f32;
                if x1 <= x0floor + 2.0 {
                  let x1i = x0i + 2;
                  (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
                  let omt = (x0floor + 1.0) - x0;
                  let x1f = x1 - (x0floor + 1.0);
                  let q0 = round_nonneg_i32(half_s256 * omt * omt).max(0).min(256);
                  let q2 = round_nonneg_i32(half_s256 * x1f * x1f).max(0).min(256 - q0);
                  let q1 = 256 - q0 - q2;
                  let p0 = row_ptr.add(x0i);
                  *p0 = (*p0).wrapping_add(((q0 ^ sign_mask) - sign_mask) as i16);
                  *p0.add(1) = (*p0.add(1)).wrapping_add(((q1 ^ sign_mask) - sign_mask) as i16);
                  *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
                } else if x1 <= x0floor + 3.0 {
                  let x1i = x0i + 3;
                  (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
                  let x0f = x0 - x0floor;
                  let omt = 1.0 - x0f;
                  let x1f = x1 - (x0floor + 2.0);
                  let q0 = round_nonneg_i32(half_s256 * omt * omt).max(0).min(256);
                  let q1 = round_nonneg_i32(s256 * (1.5 - x0f)).max(q0).min(256);
                  let q3 = round_nonneg_i32(half_s256 * x1f * x1f).max(0).min(256 - q1);
                  let q2 = 256 - q1 - q3;
                  let p0 = row_ptr.add(x0i);
                  *p0 = (*p0).wrapping_add(((q0 ^ sign_mask) - sign_mask) as i16);
                  *p0.add(1) = (*p0.add(1)).wrapping_add((((q1 - q0) ^ sign_mask) - sign_mask) as i16);
                  *p0.add(2) = (*p0.add(2)).wrapping_add(((q2 ^ sign_mask) - sign_mask) as i16);
                  *p0.add(3) = (*p0.add(3)).wrapping_add(((q3 ^ sign_mask) - sign_mask) as i16);
                } else {
                  let (x1i, x1ceil) = ceil_clamped_nonneg(x1);
                  (*meta_ptr).0 = (*meta_ptr).0.min(x0i as u32);
                  (*meta_ptr).1 = (*meta_ptr).1.max(x1i as u32);
                  draw_line_row_wide_i16_preinv_arm32(row_ptr, x0i, x1i, x0, x0floor, x1, x1ceil, 256, down, s, half_s);
                }
                x = xnext;
                row_ptr = row_ptr.add(stride);
                meta_ptr = meta_ptr.add(1);
              }
              draw_line_row_inbounds_i16_arm32(row_ptr, &mut *meta_ptr, x, p1x, dy_last_fp, sign_mask);
            }
          }
        }
      }
      if done {
        break;
      }
      px = nx;
      py_fp = ny_fp;
    }
  }
}

/// ARMv7 NEON 32-pixel (64-byte) zero-delta check using only caller-saved `q0`–`q3`.
///
/// # Safety
/// Caller verified `arm32_has_neon()` and 64 readable bytes at `p`. Only caller-saved `q0`–`q3` are
/// clobbered; `p` advance is tracked via `inout(reg)`.
#[cfg(target_arch = "arm")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn is_zero_32_i16_arm32_neon(p: *const i16) -> bool {
  let mut or_bits: u32;
  // SAFETY: Caller verified `arm32_has_neon()` and 64 readable bytes at `p`.
  // Only caller-saved `q0`–`q3` are clobbered; `p` advance is tracked via `inout(reg)`.
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: 32-byte `vld1` at `p` (post-inc) then 32-byte
  // `vld1` at `p + 32`; OR-reduce. Read-only. Extent: `p..p + 64` bytes (32 `i16`).
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(5, "is_zero_32_i16_arm32_neon");
    let b = p.cast::<u8>();
    let mut acc = 0u8;
    for off in [0usize, 16, 32, 48] {
      acc |= m::vld1_q(b.wrapping_add(off)).iter().fold(0u8, |a, &x| a | x);
    }
    or_bits = u32::from(acc);
  }
  #[cfg(not(miri))]
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vld1.32 {{d0, d1, d2, d3}}, [{p}]!",
      "vld1.32 {{d4, d5, d6, d7}}, [{p}]",
      "vorr q0, q0, q1",
      "vorr q2, q2, q3",
      "vorr q0, q0, q2",
      "vorr d0, d0, d1",
      "vmov {r0}, {r1}, d0",
      "orr {r0}, {r0}, {r1}",
      p = inout(reg) p => _,
      r0 = out(reg) or_bits,
      r1 = out(reg) _,
      out("d0") _, out("d1") _,
      out("d2") _, out("d3") _,
      out("d4") _, out("d5") _,
      out("d6") _, out("d7") _,
      options(nostack, readonly),
    );
  }
  or_bits == 0
}

/// ARMv7 NEON 16-pixel (32-byte) zero-delta check using only caller-saved `q0`–`q1`.
///
/// # Safety
/// Caller verified `arm32_has_neon()` and 32 readable bytes at `p`.
#[cfg(target_arch = "arm")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn is_zero_16_i16_arm32_neon(p: *const i16) -> bool {
  let mut or_bits: u32;
  // SAFETY: Caller verified `arm32_has_neon()` and 32 readable bytes at `p`.
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: one 32-byte `vld1` at `p`; OR-reduce.
  // Read-only. Extent: `p..p + 32` bytes (16 `i16`).
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(6, "is_zero_16_i16_arm32_neon");
    let b = p.cast::<u8>();
    let mut acc = 0u8;
    for off in [0usize, 16] {
      acc |= m::vld1_q(b.wrapping_add(off)).iter().fold(0u8, |a, &x| a | x);
    }
    or_bits = u32::from(acc);
  }
  #[cfg(not(miri))]
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vld1.32 {{d0, d1, d2, d3}}, [{p}]",
      "vorr q0, q0, q1",
      "vorr d0, d0, d1",
      "vmov {r0}, {r1}, d0",
      "orr {r0}, {r0}, {r1}",
      p = in(reg) p,
      r0 = out(reg) or_bits,
      r1 = out(reg) _,
      out("d0") _, out("d1") _,
      out("d2") _, out("d3") _,
      options(nostack, readonly),
    );
  }
  or_bits == 0
}

/// ARMv7 NEON 8-pixel (16-byte) zero-delta check using only caller-saved `q0`.
///
/// # Safety
/// Caller verified `arm32_has_neon()` and 16 readable bytes at `p`.
#[cfg(target_arch = "arm")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn is_zero_8_i16_arm32_neon(p: *const i16) -> bool {
  let mut or_bits: u32;
  // SAFETY: Caller verified `arm32_has_neon()` and 16 readable bytes at `p`.
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: one 16-byte `vld1` at `p`; OR-reduce.
  // Read-only. Extent: `p..p + 16` bytes (8 `i16`).
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(7, "is_zero_8_i16_arm32_neon");
    or_bits = u32::from(m::vld1_q(p.cast::<u8>()).iter().fold(0u8, |a, &x| a | x));
  }
  #[cfg(not(miri))]
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vld1.32 {{d0, d1}}, [{p}]",
      "vorr d0, d0, d1",
      "vmov {r0}, {r1}, d0",
      "orr {r0}, {r0}, {r1}",
      p = in(reg) p,
      r0 = out(reg) or_bits,
      r1 = out(reg) _,
      out("d0") _, out("d1") _,
      options(nostack, readonly),
    );
  }
  or_bits == 0
}

/// ARMv7 NEON 32-byte coverage fill (`vdup.8` + `vst1.8`).
///
/// # Safety
/// Caller verified `arm32_has_neon()` and 32 writable bytes at `cp`.
#[cfg(target_arch = "arm")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn fill_cov_32_arm32_neon(cp: *mut u8, val: u8) {
  let v32 = u32::from(val);
  // SAFETY: Caller verified `arm32_has_neon()` and 32 writable bytes at `cp`.
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: two 16-byte `vst1` at `cp`, `cp + 16`.
  // Extent: `cp..cp + 32` bytes.
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(8, "fill_cov_32_arm32_neon");
    let q = [m::vdup8(v32); 16];
    m::vst1_q(cp, q);
    m::vst1_q(cp.wrapping_add(16), q);
  }
  #[cfg(not(miri))]
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vdup.8 q0, {v}",
      "vst1.8 {{d0, d1}}, [{cp}]!",
      "vst1.8 {{d0, d1}}, [{cp}]",
      cp = inout(reg) cp => _,
      v = in(reg) v32,
      out("d0") _, out("d1") _,
      options(nostack),
    );
  }
}

/// ARMv7 NEON 16-byte coverage fill (`vdup.8` + `vst1.8`).
///
/// # Safety
/// Caller verified `arm32_has_neon()` and 16 writable bytes at `cp`.
#[cfg(target_arch = "arm")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn fill_cov_16_arm32_neon(cp: *mut u8, val: u8) {
  let v32 = u32::from(val);
  // SAFETY: Caller verified `arm32_has_neon()` and 16 writable bytes at `cp`.
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: one 16-byte `vst1` at `cp`. Extent: `cp..cp + 16`.
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(9, "fill_cov_16_arm32_neon");
    m::vst1_q(cp, [m::vdup8(v32); 16]);
  }
  #[cfg(not(miri))]
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vdup.8 q0, {v}",
      "vst1.8 {{d0, d1}}, [{cp}]",
      cp = in(reg) cp,
      v = in(reg) v32,
      out("d0") _, out("d1") _,
      options(nostack),
    );
  }
}

/// ARMv7 NEON 8-wide `Q7.8` `i16` prefix sum + zero-clear + `|sv|` + saturating narrow to 8 `u8`s.
/// Uses ONLY caller-saved `q0`–`q2` (zero callee-saved register pressure).
/// Returns `(packed_lo_4_bytes, packed_hi_4_bytes)` and updates `*sum` to the final `i16` winding.
///
/// # Safety
/// Caller verified `arm32_has_neon()` and 16 readable+writable bytes (8 `i16`s) at `p`. `vext.8 #14/#12/#8`
/// shifts left by 1/2/4 `i16` lanes with zero fill from `q1`, matching AArch64 `vextq_s16::<7/6/4>`.
/// `d1[3]` is lane 7 of `q0`. Only caller-saved `q0`–`q2` are used.
#[cfg(target_arch = "arm")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn sweep_8_i16_step_arm32_neon(p: *mut i16, sum: &mut i32) -> (u32, u32) {
  let mut s = *sum;
  let lo: u32;
  let hi: u32;
  // SAFETY: Caller verified `arm32_has_neon()` and 16 readable+writable bytes (8 `i16`s) at `p`.
  // `vext.8 #14/#12/#8` shifts left by 1/2/4 `i16` lanes with zero fill from `q1`, matching
  // AArch64 `vextq_s16::<7/6/4>`. `d1[3]` is lane 7 of `q0`. Only caller-saved `q0`–`q2` are used.
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: one 16-byte `vld1` at `p`, then one 16-byte
  // zero `vst1` at `p`. Extent: `p..p + 16` bytes (8 `i16`), read then written.
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(10, "sweep_8_i16_step_arm32_neon");
    let b = p.cast::<u8>();
    let v = m::vld1_q(b);
    m::vst1_q(b, [0u8; 16]);
    let mut l = [0i16; 8];
    for k in 0..8 {
      l[k] = i16::from_le_bytes([v[2 * k], v[2 * k + 1]]);
    }
    // `vext.8 q2, q1(=0), q0, #{14,12,8}` + `vadd.i16`: wrapping shift-by-{1,2,4}-lanes adds.
    for sh in [1usize, 2, 4] {
      let prev = l;
      for k in sh..8 {
        l[k] = l[k].wrapping_add(prev[k - sh]);
      }
    }
    // `vdup.16 q2, {sum}` uses the low halfword of `sum`.
    let sd = s as i16;
    for x in l.iter_mut() {
      *x = x.wrapping_add(sd);
    }
    // `vmov.s16 {sum}, d1[3]` sign-extends lane 7.
    s = i32::from(l[7]);
    let mut o = [0u8; 8];
    for k in 0..8 {
      o[k] = m::vabs_vqmovun_s16(l[k]);
    }
    lo = u32::from_le_bytes([o[0], o[1], o[2], o[3]]);
    hi = u32::from_le_bytes([o[4], o[5], o[6], o[7]]);
  }
  #[cfg(not(miri))]
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vld1.16 {{d0, d1}}, [{p}]",
      "vmov.i16 q1, #0",
      "vst1.16 {{d2, d3}}, [{p}]",
      "vext.8 q2, q1, q0, #14",
      "vadd.i16 q0, q0, q2",
      "vext.8 q2, q1, q0, #12",
      "vadd.i16 q0, q0, q2",
      "vext.8 q2, q1, q0, #8",
      "vadd.i16 q0, q0, q2",
      "vdup.16 q2, {sum}",
      "vadd.i16 q0, q0, q2",
      "vmov.s16 {sum}, d1[3]",
      "vabs.s16 q0, q0",
      "vqmovun.s16 d0, q0",
      "vmov {lo}, {hi}, d0",
      p = in(reg) p,
      sum = inout(reg) s,
      lo = out(reg) lo,
      hi = out(reg) hi,
      out("d0") _, out("d1") _,
      out("d2") _, out("d3") _,
      out("d4") _, out("d5") _,
      options(nostack),
    );
  }
  *sum = s;
  (lo, hi)
}

/// ARMv7 NEON 4-wide `Q7.8` `i16` prefix sum + zero-clear + `|sv|` + saturating narrow to 4 `u8`s
/// (the 4-lane twin of [`sweep_8_i16_step_arm32_neon`], for row tails). Returns the 4 coverage
/// bytes packed little-endian and updates `*sum` to the final `i16` winding (sign-extended).
///
/// # Safety
/// Caller verified `arm32_has_neon()` and 8 readable+writable bytes (4 `i16`s) at `p`.
#[cfg(target_arch = "arm")]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn sweep_4_i16_step_arm32_neon(p: *mut i16, sum: &mut i32) -> u32 {
  let mut s = *sum;
  let lo: u32;
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: one 8-byte `vld1` at `p`, then one 8-byte zero
  // `vst1` at `p`. Extent: `p..p + 8` bytes (4 `i16`), read then written.
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(23, "sweep_4_i16_step_arm32_neon");
    let b = p.cast::<[u8; 8]>();
    let v = b.read_unaligned();
    b.write_unaligned([0u8; 8]);
    let mut l = [0i16; 4];
    for k in 0..4 {
      l[k] = i16::from_le_bytes([v[2 * k], v[2 * k + 1]]);
    }
    // `vext.8 d2, d1(=0), d0, #{6,4}` + `vadd.i16`: wrapping shift-by-{1,2}-lanes adds.
    for sh in [1usize, 2] {
      let prev = l;
      for k in sh..4 {
        l[k] = l[k].wrapping_add(prev[k - sh]);
      }
    }
    let sd = s as i16;
    for x in l.iter_mut() {
      *x = x.wrapping_add(sd);
    }
    s = i32::from(l[3]);
    lo = u32::from_le_bytes([m::vabs_vqmovun_s16(l[0]), m::vabs_vqmovun_s16(l[1]), m::vabs_vqmovun_s16(l[2]), m::vabs_vqmovun_s16(l[3])]);
  }
  #[cfg(not(miri))]
  // SAFETY: Caller verified NEON and 8 readable+writable bytes at `p`: one 8-byte `vld1.16`
  // and one 8-byte `vst1.16` at `p` (no writeback). `vext.8 #6/#4` shift left by 1/2 `i16`
  // lanes with zero fill from `d1` (zeroed); `vqmovun.s16 d0, q0` narrows `d0` (lanes 0-3)
  // and the zero `d1` (lanes 4-7). Only caller-saved d0-d2 are written (declared).
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vld1.16 {{d0}}, [{p}]",
      "vmov.i16 d1, #0",
      "vst1.16 {{d1}}, [{p}]",
      "vext.8 d2, d1, d0, #6",
      "vadd.i16 d0, d0, d2",
      "vext.8 d2, d1, d0, #4",
      "vadd.i16 d0, d0, d2",
      "vdup.16 d2, {sum}",
      "vadd.i16 d0, d0, d2",
      "vmov.s16 {sum}, d0[3]",
      "vabs.s16 d0, d0",
      "vqmovun.s16 d0, q0",
      "vmov.32 {lo}, d0[0]",
      p = in(reg) p,
      sum = inout(reg) s,
      lo = out(reg) lo,
      out("d0") _, out("d1") _, out("d2") _,
      options(nostack, preserves_flags),
    );
  }
  *sum = s;
  lo
}

/// 8-wide ARMv7 NEON `Q7.8` `i16` NonZero+AA row sweep with 32px/16px zero-delta skipping.
///
/// # Safety
/// The caller must have verified `arm32_has_neon()`. Bounds are derived from the slices (`n =
/// row.len().min(cov.len())`), so there is no other precondition.
#[cfg(target_arch = "arm")]
#[inline(never)]
#[allow(unsafe_code)]
unsafe fn sweep_row_nz_aa_i16_arm32_neon(row: &mut [i16], cov: &mut [u8]) {
  let n = row.len().min(cov.len());
  let row_ptr = row.as_mut_ptr();
  let cov_ptr = cov.as_mut_ptr();
  let mut sum = 0i32;
  let mut cur_cov = 0u8;
  let mut cur_cov4 = 0u32;
  let mut i = 0usize;
  // SAFETY: Caller verified `arm32_has_neon()`; all pointer accesses stay in `0..n`.
  unsafe {
    while i + 8 <= n {
      let p = row_ptr.add(i);
      if is_zero_8_i16_arm32_neon(p) {
        let cp = cov_ptr.add(i).cast::<u32>();
        cp.write_unaligned(cur_cov4);
        cp.add(1).write_unaligned(cur_cov4);
        i += 8;
        while i + 32 <= n && is_zero_32_i16_arm32_neon(row_ptr.add(i)) {
          fill_cov_32_arm32_neon(cov_ptr.add(i), cur_cov);
          i += 32;
        }
        if i + 16 <= n && is_zero_16_i16_arm32_neon(row_ptr.add(i)) {
          fill_cov_16_arm32_neon(cov_ptr.add(i), cur_cov);
          i += 16;
        }
        continue;
      }
      let (lo, hi) = sweep_8_i16_step_arm32_neon(p, &mut sum);
      let cp = cov_ptr.add(i).cast::<u32>();
      cp.write_unaligned(lo);
      cp.add(1).write_unaligned(hi);
      cur_cov = (hi >> 24) as u8;
      cur_cov4 = u32::from(cur_cov).wrapping_mul(0x0101_0101);
      i += 8;
    }
    if i + 4 <= n {
      let c4 = sweep_4_i16_step_arm32_neon(row_ptr.add(i), &mut sum);
      cov_ptr.add(i).cast::<u32>().write_unaligned(c4);
      i += 4;
    }
    while i < n {
      let p = row_ptr.add(i);
      let delta = *p as i32;
      *p = 0;
      sum += delta;
      *cov_ptr.add(i) = sum.abs().min(255) as u8;
      i += 1;
    }
  }
}

/// ARMv7 NEON 16-pixel (64-byte) opaque solid fill (`vdup.32` + 4× `vst1.32`).
///
/// # Safety
/// Caller verified `arm32_has_neon()` and 16 writable `u32` pixels (64 bytes) at `dp`.
#[cfg(target_arch = "arm")]
#[allow(dead_code, unsafe_code)]
#[inline(always)]
unsafe fn fill_opaque_16_arm32_neon(dp: *mut u32, color: u32) {
  // SAFETY: Caller verified `arm32_has_neon()` and 16 writable `u32` pixels (64 bytes) at `dp`.
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: four 16-byte `vst1` at `dp + {0,16,32,48}` bytes.
  // Extent: `dp..dp + 64` bytes (16 pixels).
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(11, "fill_opaque_16_arm32_neon");
    let q = m::vdup32_q(color);
    for k in 0..4 {
      m::vst1_q(dp.cast::<u8>().wrapping_add(16 * k), q);
    }
  }
  #[cfg(not(miri))]
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vdup.32 q0, {c}",
      "vst1.32 {{d0, d1}}, [{dp}]!",
      "vst1.32 {{d0, d1}}, [{dp}]!",
      "vst1.32 {{d0, d1}}, [{dp}]!",
      "vst1.32 {{d0, d1}}, [{dp}]",
      dp = inout(reg) dp => _,
      c = in(reg) color,
      out("d0") _, out("d1") _,
      options(nostack),
    );
  }
}

/// ARMv7 NEON 8-pixel (32-byte) opaque solid fill (`vdup.32` + 2× `vst1.32`).
///
/// # Safety
/// Caller verified `arm32_has_neon()` and 8 writable `u32` pixels (32 bytes) at `dp`.
#[cfg(target_arch = "arm")]
#[allow(dead_code, unsafe_code)]
#[inline(always)]
unsafe fn fill_opaque_8_arm32_neon(dp: *mut u32, color: u32) {
  // SAFETY: Caller verified `arm32_has_neon()` and 8 writable `u32` pixels (32 bytes) at `dp`.
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: two 16-byte `vst1` at `dp`, `dp + 16` bytes.
  // Extent: `dp..dp + 32` bytes (8 pixels).
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(12, "fill_opaque_8_arm32_neon");
    let q = m::vdup32_q(color);
    m::vst1_q(dp.cast::<u8>(), q);
    m::vst1_q(dp.cast::<u8>().wrapping_add(16), q);
  }
  #[cfg(not(miri))]
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vdup.32 q0, {c}",
      "vst1.32 {{d0, d1}}, [{dp}]!",
      "vst1.32 {{d0, d1}}, [{dp}]",
      dp = inout(reg) dp => _,
      c = in(reg) color,
      out("d0") _, out("d1") _,
      options(nostack),
    );
  }
}

/// ARMv7 NEON 4-pixel (16-byte) opaque solid fill (`vdup.32` + `vst1.32`).
///
/// # Safety
/// Caller verified `arm32_has_neon()` and 4 writable `u32` pixels (16 bytes) at `dp`.
#[cfg(target_arch = "arm")]
#[allow(dead_code, unsafe_code)]
#[inline(always)]
unsafe fn fill_opaque_4_arm32_neon(dp: *mut u32, color: u32) {
  // SAFETY: Caller verified `arm32_has_neon()` and 4 writable `u32` pixels (16 bytes) at `dp`.
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: one 16-byte `vst1` at `dp`. Extent: `dp..dp + 16` bytes.
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(13, "fill_opaque_4_arm32_neon");
    m::vst1_q(dp.cast::<u8>(), m::vdup32_q(color));
  }
  #[cfg(not(miri))]
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vdup.32 q0, {c}",
      "vst1.32 {{d0, d1}}, [{dp}]",
      dp = in(reg) dp,
      c = in(reg) color,
      out("d0") _, out("d1") _,
      options(nostack),
    );
  }
}

/// ARMv7 NEON uniform SrcOver blend over `4 * count4` RGBA pixels (`count4 > 0`):
/// `dst = sat_add_u8(premul, (dst * inv8) >> 8)` using `vmull.u8` + `vshrn.i16 #8` + `vqadd.u8`.
/// Uses ONLY caller-saved `q0`–`q3` (zero callee-saved register pressure).
///
/// # Safety
/// Caller verified `arm32_has_neon()` and `4 * count4` readable and writable `u32` pixels at `dp`.
/// `count4 == 0` is a no-op (guarded here because the asm loop is do-while).
/// `q0`–`q3` are caller-saved; `subs` updates flags so `preserves_flags` is omitted.
#[cfg(target_arch = "arm")]
#[allow(dead_code, unsafe_code)]
#[inline(always)]
pub(crate) unsafe fn blend_uniform_4_arm32_neon(dp: *mut u32, count4: usize, premul: u32, inv8: u32) {
  if count4 == 0 {
    return;
  }
  // SAFETY: Caller verified `arm32_has_neon()`; `count4 > 0` (checked above), and `4 * count4` readable/writable
  // `u32` pixels at `dp`. `q0`–`q3` are caller-saved; `subs` updates flags so `preserves_flags`
  // is omitted.
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below. Do-while over `count4` (wrapping `subs`): 16-byte
  // `vld1` at `dp`, SrcOver, 16-byte `vst1` at `dp` (post-inc 16). Extent:
  // `dp..dp + 16*count4` bytes (`count4 == 0` would wrap to 2^32 iterations, as the asm does).
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(14, "blend_uniform_4_arm32_neon");
    let q0 = m::vdup32_q(premul);
    let d2 = m::vdup8(inv8);
    let mut b = dp.cast::<u8>();
    let mut cnt = count4;
    loop {
      let v = m::vld1_q(b);
      let mut o = [0u8; 16];
      for k in 0..16 {
        o[k] = m::srcover_lane(v[k], d2, q0[k]);
      }
      m::vst1_q(b, o);
      b = b.wrapping_add(16);
      cnt = cnt.wrapping_sub(1);
      if cnt == 0 {
        break;
      }
    }
  }
  #[cfg(not(miri))]
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vdup.32 q0, {premul}",
      "vdup.8 d2, {inv8}",
      "2:",
      "vld1.8 {{d4, d5}}, [{dp}]",
      "vmull.u8 q3, d4, d2",
      "vshrn.i16 d4, q3, #8",
      "vmull.u8 q3, d5, d2",
      "vshrn.i16 d5, q3, #8",
      "vqadd.u8 q2, q0, q2",
      "vst1.8 {{d4, d5}}, [{dp}]!",
      "subs {cnt}, {cnt}, #1",
      "bne 2b",
      dp = inout(reg) dp => _,
      cnt = inout(reg) count4 => _,
      premul = in(reg) premul,
      inv8 = in(reg) inv8,
      out("d0") _, out("d1") _,
      out("d2") _, out("d3") _,
      out("d4") _, out("d5") _,
      out("d6") _, out("d7") _,
      options(nostack),
    );
  }
}

/// ARMv7 NEON anti-aliased SrcOver of 4 pixels with per-pixel coverage bytes (`cov4` byte `k` is
/// pixel `k`): `ca = OPAQUE ? cov : rnd(cov * sa / 255)`, then per channel
/// `dst = rnd(src * ca / 255) + ((dst * (256 - ca)) >> 8)` where `src = solid` (alpha 255).
/// Bit-identical to the scalar SWAR path (`div255_round_pair` / `div255_round_u8` +
/// `blend_over_premult_swar`): `vmull.u8` + `vrsra.u16 #8` + `vrshrn.i16 #8` is the exact
/// `(x * f + 127) / 255`, `dst - ((dst * ca + 255) >> 8)` (`vaddhn` with 255) equals
/// `(dst * (256 - ca)) >> 8`, and the final per-channel sum never exceeds 255 (premultiplied
/// source, see `blend_over_premult_swar`), so `vqadd.u8` equals the wrapping add.
///
/// # Safety
/// Caller verified `arm32_has_neon()` and 4 readable+writable `u32` pixels (16 bytes) at `dp`.
#[cfg(target_arch = "arm")]
#[inline(always)]
#[allow(unsafe_code)]
pub(crate) unsafe fn blend_aa_4_arm32_neon<const OPAQUE: bool>(dp: *mut u32, cov4: u32, solid: u32, sa: u32) {
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: one 16-byte read and one 16-byte write at `dp`
  // (caller guarantees both), same per-byte arithmetic.
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(22, "blend_aa_4_arm32_neon");
    let b = dp.cast::<u8>();
    let d = m::vld1_q(b);
    let mut o = [0u8; 16];
    for px in 0..4 {
      let cov = ((cov4 >> (8 * px)) & 0xff) as u8;
      let ca = if OPAQUE { cov } else { m::mul_rsra_rshrn(cov, sa as u8) };
      for ch in 0..4 {
        let k = 4 * px + ch;
        let s = m::mul_rsra_rshrn(((solid >> (8 * ch)) & 0xff) as u8, ca);
        let sub = ((u32::from(m::vmull_u8(d[k], ca)) + 255) >> 8) as u8;
        o[k] = m::vqadd_u8(d[k].wrapping_sub(sub), s);
      }
    }
    m::vst1_q(b, o);
  }
  #[cfg(not(miri))]
  // SAFETY: Caller verified NEON and 16 readable+writable bytes at `dp`; exactly one 16-byte
  // `vld1` and one 16-byte `vst1` at `dp` (no writeback). Only caller-saved d0-d7/d16-d21 are
  // written (declared); no flags are touched.
  unsafe {
    if OPAQUE {
      core::arch::asm!(
        ".fpu neon",
        "vmov.32 d0[0], {cov}",
        "vmov d1, d0",
        "vzip.8 d0, d1",
        "vmov d1, d0",
        "vzip.16 d0, d1",
        "vdup.32 d2, {src}",
        "vld1.32 {{d6, d7}}, [{dp}]",
        "vmull.u8 q2, d2, d0",
        "vmull.u8 q8, d2, d1",
        "vrsra.u16 q2, q2, #8",
        "vrsra.u16 q8, q8, #8",
        "vrshrn.i16 d4, q2, #8",
        "vrshrn.i16 d5, q8, #8",
        "vmull.u8 q8, d6, d0",
        "vmull.u8 q9, d7, d1",
        "vmov.i16 q10, #255",
        "vaddhn.i16 d16, q8, q10",
        "vaddhn.i16 d17, q9, q10",
        "vsub.i8 q3, q3, q8",
        "vqadd.u8 q3, q3, q2",
        "vst1.32 {{d6, d7}}, [{dp}]",
        dp = in(reg) dp,
        cov = in(reg) cov4,
        src = in(reg) solid,
        out("d0") _, out("d1") _, out("d2") _, out("d3") _,
        out("d4") _, out("d5") _, out("d6") _, out("d7") _,
        out("d16") _, out("d17") _, out("d18") _, out("d19") _, out("d20") _, out("d21") _,
        options(nostack, preserves_flags),
      );
    } else {
      core::arch::asm!(
        ".fpu neon",
        "vmov.32 d0[0], {cov}",
        "vdup.8 d1, {sa}",
        "vmull.u8 q1, d0, d1",
        "vrsra.u16 q1, q1, #8",
        "vrshrn.i16 d0, q1, #8",
        "vmov d1, d0",
        "vzip.8 d0, d1",
        "vmov d1, d0",
        "vzip.16 d0, d1",
        "vdup.32 d2, {src}",
        "vld1.32 {{d6, d7}}, [{dp}]",
        "vmull.u8 q2, d2, d0",
        "vmull.u8 q8, d2, d1",
        "vrsra.u16 q2, q2, #8",
        "vrsra.u16 q8, q8, #8",
        "vrshrn.i16 d4, q2, #8",
        "vrshrn.i16 d5, q8, #8",
        "vmull.u8 q8, d6, d0",
        "vmull.u8 q9, d7, d1",
        "vmov.i16 q10, #255",
        "vaddhn.i16 d16, q8, q10",
        "vaddhn.i16 d17, q9, q10",
        "vsub.i8 q3, q3, q8",
        "vqadd.u8 q3, q3, q2",
        "vst1.32 {{d6, d7}}, [{dp}]",
        dp = in(reg) dp,
        cov = in(reg) cov4,
        sa = in(reg) sa,
        src = in(reg) solid,
        out("d0") _, out("d1") _, out("d2") _, out("d3") _,
        out("d4") _, out("d5") _, out("d6") _, out("d7") _,
        out("d16") _, out("d17") _, out("d18") _, out("d19") _, out("d20") _, out("d21") _,
        options(nostack, preserves_flags),
      );
    }
  }
}

/// Fused 8-wide ARMv7 NEON `Q7.8` `i16` sweep + solid fill (+ optional capture):
/// 32px/16px zero-delta coalescing with hardware NEON `vst1.32` opaque blasts and
/// `vmull.u8` + `vshrn.i16 #8` + `vqadd.u8` SrcOver blends.
///
/// # Safety
/// The caller must have verified `arm32_has_neon()`. That is the only precondition: every
/// `rows`/`acc`/`pixels` bound (incl. `stride == w + 1`) is validated by the hoisted header guard, which
/// returns early otherwise.
#[cfg(target_arch = "arm")]
#[allow(dead_code, clippy::too_many_arguments, unsafe_code)]
#[inline(never)]
unsafe fn sweep_and_fill_solid_rows_i16_arm32_neon<const OPAQUE: bool>(
  acc: &mut [i16],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
  y_base: usize,
) -> (usize, usize, usize, usize) {
  let sa = sa.min(255);
  if y_end >= rows.len() || stride != w + 1 || (y_end + 1).saturating_mul(w) > pixels.len() || (y_end + 1).saturating_mul(stride) > acc.len() {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  if !OPAQUE && sa == 0 && !capture {
    for y in y_start..=y_end {
      let (rx0, rx1) = rows[y];
      if rx0 == ROW_EMPTY.0 {
        continue;
      }
      rows[y] = ROW_EMPTY;
      let x0 = (rx0 as usize).min(w - 1);
      let clear_x1 = (rx1 as usize + 2).min(stride);
      if x0 < clear_x1 {
        acc[y.saturating_sub(y_base) * stride + x0..y.saturating_sub(y_base) * stride + clear_x1].fill(0);
      }
    }
    return (usize::MAX, 0, usize::MAX, 0);
  }

  let solid_u32 = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let (full_premul, full_inv8) = if OPAQUE {
    (solid_u32, 0u32)
  } else {
    let s_r_full = (sr * sa + 127) / 255;
    let s_g_full = (sg * sa + 127) / 255;
    let s_b_full = (sb * sa + 127) / 255;
    (crate::pixel::pack_premultiplied_rgba(s_r_full, s_g_full, s_b_full, sa), 256 - sa.max(1))
  };

  /// # Safety
  /// Caller must guarantee 4 readable+writable `u32` pixels at `dp` and that `arm32_has_neon()` was
  /// verified (true for the only caller, this NEON-gated function).
  #[inline(always)]
  unsafe fn blend_aa_4_swar<const OPAQUE_FLAG: bool>(dp: *mut u32, cov4: u32, solid_u32: u32, full_premul: u32, full_inv8: u32, rb_src: u32, ga_src: u32, sa: u32) {
    // SAFETY: Caller guarantees NEON and 4 readable+writable `u32` pixels at `dp`.
    unsafe {
      if cov4 == u32::MAX {
        if OPAQUE_FLAG {
          fill_opaque_4_arm32_neon(dp, solid_u32);
        } else {
          blend_uniform_4_arm32_neon(dp, 1, full_premul, full_inv8);
        }
        return;
      }
      let _ = (rb_src, ga_src);
      blend_aa_4_arm32_neon::<OPAQUE_FLAG>(dp, cov4, solid_u32, sa);
    }
  }

  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let rows_ptr = rows.as_mut_ptr();
  let acc_base_ptr = acc.as_mut_ptr();
  let px_base_ptr = pixels.as_mut_ptr();

  for y in y_start..=y_end {
    // SAFETY: `y_start <= y <= y_end < rows.len()` (header guard), and `rows_ptr` is the only live pointer derived
    // from `rows`.
    let (rx0, rx1) = unsafe { *rows_ptr.add(y) };
    if rx0 == ROW_EMPTY.0 {
      continue;
    }
    // SAFETY: `y <= y_end < rows.len()` (header guard); exclusive access through `rows_ptr`.
    unsafe {
      *rows_ptr.add(y) = ROW_EMPTY;
    }
    let x0 = (rx0 as usize).min(w - 1);
    let x1 = (rx1 as usize + 1).min(w);
    if x1 <= x0 {
      continue;
    }
    let n = x1 - x0;
    let row_base_acc = y.saturating_sub(y_base) * stride;
    let clear_x1 = (rx1 as usize + 2).min(stride);
    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }
    let cov_ptr = if capture {
      let base = data_out.len();
      data_out.reserve(n);
      // SAFETY: `data_out.reserve(n)` just ran, so `capacity >= len + n` and `as_mut_ptr().add(len)` stays inside the
      // allocation; `cov_ptr` is only written at `[0, n)` before `set_len`, and `data_out` is not touched in between.
      unsafe { data_out.as_mut_ptr().add(base) }
    } else {
      core::ptr::null_mut()
    };

    // SAFETY: header guard gives `(y_end + 1) * stride <= acc.len()` and `stride == w + 1`; with `y <= y_end` and
    // `x0 < x1 <= w`, the row span `[y*stride + x0, y*stride + x1]` is in bounds.
    let row_ptr = unsafe { acc_base_ptr.add(row_base_acc + x0) };
    // SAFETY: `y * w + x0 < y * w + x1 <= (y_end + 1) * w <= pixels.len()` (header guard, `x1 <= w`).
    let dst_ptr = unsafe { px_base_ptr.add(y * w + x0) };
    let mut sum = 0i32;
    let mut cur_cov = 0u8;
    let mut i = 0usize;

    // SAFETY: every access is `row_ptr`/`dst_ptr`/`cov_ptr` at offsets `[i, i + K)` with `i + K <= n` (vector steps)
    // or `i < n` (scalar tail), each pointer valid for `n` elements (see above); LUT indices are clamped to
    // `0..=1023`; the caller verified `arm32_has_neon()`.
    unsafe {
      while i + 8 <= n {
        let p = row_ptr.add(i);
        if is_zero_8_i16_arm32_neon(p) {
          if cur_cov == 255 {
            if OPAQUE {
              fill_opaque_8_arm32_neon(dst_ptr.add(i), solid_u32);
              if capture {
                let cp = cov_ptr.add(i).cast::<u32>();
                cp.write_unaligned(u32::MAX);
                cp.add(1).write_unaligned(u32::MAX);
              }
              i += 8;
              while i + 32 <= n && is_zero_32_i16_arm32_neon(row_ptr.add(i)) {
                fill_opaque_16_arm32_neon(dst_ptr.add(i), solid_u32);
                fill_opaque_16_arm32_neon(dst_ptr.add(i + 16), solid_u32);
                if capture {
                  fill_cov_32_arm32_neon(cov_ptr.add(i), 255);
                }
                i += 32;
              }
              if i + 16 <= n && is_zero_16_i16_arm32_neon(row_ptr.add(i)) {
                fill_opaque_16_arm32_neon(dst_ptr.add(i), solid_u32);
                if capture {
                  fill_cov_16_arm32_neon(cov_ptr.add(i), 255);
                }
                i += 16;
              }
              continue;
            } else {
              let run_start = i;
              if capture {
                let cp = cov_ptr.add(i).cast::<u32>();
                cp.write_unaligned(u32::MAX);
                cp.add(1).write_unaligned(u32::MAX);
              }
              i += 8;
              while i + 32 <= n && is_zero_32_i16_arm32_neon(row_ptr.add(i)) {
                if capture {
                  fill_cov_32_arm32_neon(cov_ptr.add(i), 255);
                }
                i += 32;
              }
              if i + 16 <= n && is_zero_16_i16_arm32_neon(row_ptr.add(i)) {
                if capture {
                  fill_cov_16_arm32_neon(cov_ptr.add(i), 255);
                }
                i += 16;
              }
              blend_uniform_4_arm32_neon(dst_ptr.add(run_start), (i - run_start) >> 2, full_premul, full_inv8);
              continue;
            }
          } else if cur_cov == 0 {
            if capture {
              let cp = cov_ptr.add(i).cast::<u32>();
              cp.write_unaligned(0);
              cp.add(1).write_unaligned(0);
            }
            i += 8;
            while i + 32 <= n && is_zero_32_i16_arm32_neon(row_ptr.add(i)) {
              if capture {
                fill_cov_32_arm32_neon(cov_ptr.add(i), 0);
              }
              i += 32;
            }
            if i + 16 <= n && is_zero_16_i16_arm32_neon(row_ptr.add(i)) {
              if capture {
                fill_cov_16_arm32_neon(cov_ptr.add(i), 0);
              }
              i += 16;
            }
            continue;
          } else {
            if capture {
              let c4 = u32::from(cur_cov).wrapping_mul(0x0101_0101);
              let cp = cov_ptr.add(i).cast::<u32>();
              cp.write_unaligned(c4);
              cp.add(1).write_unaligned(c4);
            }
            let ca = if OPAQUE { u32::from(cur_cov) } else { crate::simd::div255_round_u8(u32::from(cur_cov), sa) };
            if ca != 0 {
              let s_rb = crate::simd::div255_round_pair(rb_src, ca);
              let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
              blend_uniform_4_arm32_neon(dst_ptr.add(i), 2, s_rb | s_ga_hi, 256 - ca);
            }
            i += 8;
            continue;
          }
        }
        let (lo, hi) = sweep_8_i16_step_arm32_neon(p, &mut sum);
        if capture {
          let cp = cov_ptr.add(i).cast::<u32>();
          cp.write_unaligned(lo);
          cp.add(1).write_unaligned(hi);
        }
        cur_cov = (hi >> 24) as u8;
        if (lo | hi) != 0 {
          let dp = dst_ptr.add(i);
          if (lo & hi) == u32::MAX {
            if OPAQUE {
              fill_opaque_8_arm32_neon(dp, solid_u32);
            } else {
              blend_uniform_4_arm32_neon(dp, 2, full_premul, full_inv8);
            }
          } else {
            if lo != 0 {
              blend_aa_4_swar::<OPAQUE>(dp, lo, solid_u32, full_premul, full_inv8, rb_src, ga_src, sa);
            }
            if hi != 0 {
              blend_aa_4_swar::<OPAQUE>(dp.add(4), hi, solid_u32, full_premul, full_inv8, rb_src, ga_src, sa);
            }
          }
        }
        i += 8;
      }

      if i + 4 <= n {
        let c4 = sweep_4_i16_step_arm32_neon(row_ptr.add(i), &mut sum);
        if capture {
          cov_ptr.add(i).cast::<u32>().write_unaligned(c4);
        }
        if c4 != 0 {
          blend_aa_4_swar::<OPAQUE>(dst_ptr.add(i), c4, solid_u32, full_premul, full_inv8, rb_src, ga_src, sa);
        }
        i += 4;
      }

      while i < n {
        let p = row_ptr.add(i);
        let delta = *p as i32;
        *p = 0;
        sum += delta;
        let cov = sum.abs().min(255) as u32;
        if capture {
          *cov_ptr.add(i) = cov as u8;
        }
        if cov != 0 {
          let dp = dst_ptr.add(i);
          if OPAQUE {
            if cov == 255 {
              *dp = solid_u32;
            } else {
              let s_rb = crate::simd::div255_round_pair(rb_src, cov);
              let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, cov);
              *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - cov);
            }
          } else {
            let ca = crate::simd::div255_round_u8(cov, sa);
            if ca != 0 {
              let s_rb = crate::simd::div255_round_pair(rb_src, ca);
              let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
              *dp = crate::simd::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - ca);
            }
          }
        }
        i += 1;
      }
    }

    if capture {
      // SAFETY: `reserve(n)` above guarantees `capacity >= len + n`, and the row loop wrote every byte of
      // `cov_ptr[0..n]` (each branch that advances `i` by `k` writes `k` coverage bytes when capturing), so `[len, len
      // + n)` is initialized.
      unsafe {
        let new_len = data_out.len() + n;
        data_out.set_len(new_len);
      }
      rows_out.push((y as u32, x0 as u32, n as u32));
    }

    if x1 < clear_x1 {
      // SAFETY: `x1 < clear_x1 <= stride`, so the spill slots `y*stride + x1` (and `+ 1` only when `< clear_x1`) lie
      // inside row `y` of the guarded accumulator.
      unsafe {
        let sp = acc_base_ptr.add(row_base_acc + x1);
        *sp = 0;
        if x1 + 1 < clear_x1 {
          *sp.add(1) = 0;
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

/// Scalar `Q7.8` `i16` fallback for ARMv7 CPUs without hardware NEON.
#[cfg(target_arch = "arm")]
#[allow(dead_code, clippy::too_many_arguments)]
#[inline(never)]
#[cold]
fn sweep_and_fill_solid_rows_i16_scalar(
  acc: &mut [i16],
  rows: &mut [(u32, u32)],
  pixels: &mut [u32],
  w: usize,
  stride: usize,
  y_start: usize,
  y_end: usize,
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  opaque: bool,
  capture: bool,
  rows_out: &mut Vec<(u32, u32, u32)>,
  data_out: &mut Vec<u8>,
  mut on_row: Option<&mut dyn FnMut(usize, usize, usize)>,
  y_base: usize,
) -> (usize, usize, usize, usize) {
  let sa = sa.min(255);
  if y_end >= rows.len() || (y_end + 1).saturating_mul(w) > pixels.len() || (y_end + 1).saturating_mul(stride) > acc.len() {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let solid_u32 = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  for y in y_start..=y_end {
    let (rx0, rx1) = rows[y];
    if rx0 == ROW_EMPTY.0 {
      continue;
    }
    rows[y] = ROW_EMPTY;
    let x0 = (rx0 as usize).min(w - 1);
    let x1 = (rx1 as usize + 1).min(w);
    if x1 <= x0 {
      continue;
    }
    let n = x1 - x0;
    let row_base_acc = y.saturating_sub(y_base) * stride;
    let clear_x1 = (rx1 as usize + 2).min(stride);
    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if let Some(ref mut cb) = on_row {
      cb(y, x0, x1);
    }
    if capture {
      data_out.reserve(n);
    }
    let mut sum = 0i32;
    let dst_row = &mut pixels[y * w + x0..y * w + x1];
    let acc_row = &mut acc[row_base_acc + x0..row_base_acc + x1];
    for (dst, src) in dst_row.iter_mut().zip(acc_row.iter_mut()) {
      let delta = *src as i32;
      *src = 0;
      sum += delta;
      let cov = sum.abs().min(255) as u32;
      if capture {
        data_out.push(cov as u8);
      }
      if cov != 0 {
        if opaque {
          if cov == 255 {
            *dst = solid_u32;
          } else {
            let s_rb = crate::simd::div255_round_pair(rb_src, cov);
            let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, cov);
            *dst = crate::simd::blend_over_premult_swar(*dst, s_rb, s_ga_hi, 256 - cov);
          }
        } else {
          let ca = crate::simd::div255_round_u8(cov, sa);
          if ca != 0 {
            let s_rb = crate::simd::div255_round_pair(rb_src, ca);
            let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
            *dst = crate::simd::blend_over_premult_swar(*dst, s_rb, s_ga_hi, 256 - ca);
          }
        }
      }
    }
    if capture {
      rows_out.push((y as u32, x0 as u32, n as u32));
    }
    if x1 < clear_x1 {
      acc[row_base_acc + x1..row_base_acc + clear_x1].fill(0);
    }
  }
  (min_x, max_x, min_y, max_y)
}

#[cfg(all(test, target_arch = "x86_64"))]
mod avx512_raster_tests {
  use super::*;
  use crate::math::Vec2;

  #[test]
  fn sweep_i16_avx512_matches_avx2_bit_exact() {
    if !crate::simd::use_avx512() {
      return;
    }
    let shapes = [
      Contour {
        points: alloc::vec![Vec2::new(3.2, 4.7), Vec2::new(197.8, 12.1), Vec2::new(181.3, 61.9), Vec2::new(11.6, 55.4)],
        anchors: Vec::new(),
        inv_lin: None,
      },
      Contour {
        points: alloc::vec![Vec2::new(0.5, 0.5), Vec2::new(47.5, 22.3), Vec2::new(28.1, 45.7), Vec2::new(1.2, 31.4)],
        anchors: Vec::new(),
        inv_lin: None,
      },
      Contour {
        points: alloc::vec![Vec2::new(10.0, 2.0), Vec2::new(170.0, 2.0), Vec2::new(170.0, 40.0), Vec2::new(10.0, 40.0)],
        anchors: Vec::new(),
        inv_lin: None,
      },
    ];
    for &(w, h) in &[(64usize, 48usize), (211, 64), (320, 72)] {
      for &(sa, capture) in &[(255u32, false), (255, true), (137, false), (137, true)] {
        let mut r1 = Rasterizer::new(w, h);
        let mut r2 = Rasterizer::new(w, h);
        r1.fill_contours(&shapes);
        r2.fill_contours(&shapes);
        assert!(r1.i16_active && r2.i16_active);
        let stride = r1.stride();
        let need = stride * h + 1;
        let bg = 0xff22_4466u32;
        let mut px1 = alloc::vec![bg; w * h];
        let mut px2 = alloc::vec![bg; w * h];
        let (mut rows1, mut data1) = (Vec::new(), Vec::new());
        let (mut rows2, mut data2) = (Vec::new(), Vec::new());
        let acc1 = r1.acc.get_mut_i16(need).unwrap();
        let acc2 = r2.acc.get_mut_i16(need).unwrap();
        let (y0, y1) = (r1.min_y, r1.max_y);
        // SAFETY: `use_avx512()` verified above.
        #[allow(unsafe_code)]
        unsafe {
          if sa == 255 {
            sweep_and_fill_solid_rows_i16_avx2::<true>(acc1, &mut r1.rows, &mut px1, w, stride, y0, y1, 210, 95, 140, sa, capture, &mut rows1, &mut data1, None);
            sweep_and_fill_solid_rows_i16_avx512::<true>(acc2, &mut r2.rows, &mut px2, w, stride, y0, y1, 210, 95, 140, sa, capture, &mut rows2, &mut data2, None);
          } else {
            sweep_and_fill_solid_rows_i16_avx2::<false>(acc1, &mut r1.rows, &mut px1, w, stride, y0, y1, 210, 95, 140, sa, capture, &mut rows1, &mut data1, None);
            sweep_and_fill_solid_rows_i16_avx512::<false>(acc2, &mut r2.rows, &mut px2, w, stride, y0, y1, 210, 95, 140, sa, capture, &mut rows2, &mut data2, None);
          }
        }
        assert_eq!(px1, px2, "pixels mismatch w={w} h={h} sa={sa} capture={capture}");
        assert_eq!(rows1, rows2);
        assert_eq!(data1, data2);
        assert!(acc2.iter().all(|&v| v == 0), "accumulator not zeroed");
      }
    }
  }
}

#[cfg(all(test, target_arch = "arm"))]
mod arm32_blend_tests {
  use super::*;

  #[test]
  fn sweep_4_step_matches_sweep_8_prefix() {
    if !arm32_has_neon() {
      return;
    }
    let mut st = 0xdead_beefu32;
    let mut rng = || {
      st ^= st << 13;
      st ^= st >> 17;
      st ^= st << 5;
      st
    };
    let iters = if cfg!(miri) { 20 } else { 100_000 };
    for _ in 0..iters {
      let mut a = [0i16; 8];
      for k in 0..4 {
        a[k] = match rng() % 4 {
          0 => 0,
          1 => (rng() % 513) as i16 - 256,
          2 => (rng() as i16),
          _ => 256,
        };
      }
      let start = (rng() % 1025) as i32 - 512;
      let mut b = a;
      let mut s4 = start;
      let mut s8 = start;
      // SAFETY: NEON verified; `a` has 4 (8) readable+writable i16s.
      #[allow(unsafe_code)]
      let (c4, (lo8, _hi8)) = unsafe { (sweep_4_i16_step_arm32_neon(a.as_mut_ptr(), &mut s4), sweep_8_i16_step_arm32_neon(b.as_mut_ptr(), &mut s8)) };
      assert_eq!(c4, lo8, "{b:?} start={start}");
      assert_eq!(s4, s8);
      assert_eq!(a, [0i16; 8]);
    }
  }

  #[test]
  fn blend_aa_4_arm32_neon_matches_swar() {
    if !arm32_has_neon() {
      return;
    }
    let mut st = 0x1234_5679u32;
    let mut rng = || {
      st ^= st << 13;
      st ^= st >> 17;
      st ^= st << 5;
      st
    };
    let iters = if cfg!(miri) { 20 } else { 200_000 };
    for _ in 0..iters {
      let (sr, sg, sb) = (rng() & 255, rng() & 255, rng() & 255);
      let sa = match rng() % 3 {
        0 => 255,
        1 => rng() & 255,
        _ => 1 + (rng() % 254),
      };
      let cov4 = match rng() % 4 {
        0 => rng() & 0x00ff_ff00,
        _ => rng(),
      };
      let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
      let rb_src = sr | (sb << 16);
      let ga_src = sg | (255 << 16);
      let px: [u32; 4] = [rng(), rng(), rng(), rng()];
      for opaque in [true, false] {
        let mut want = px;
        for (k, p) in want.iter_mut().enumerate() {
          let cov = (cov4 >> (8 * k)) & 255;
          let ca = if opaque { cov } else { crate::simd::div255_round_u8(cov, sa) };
          if ca != 0 {
            let s_rb = crate::simd::div255_round_pair(rb_src, ca);
            let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
            *p = crate::simd::blend_over_premult_swar(*p, s_rb, s_ga_hi, 256 - ca);
          }
        }
        let mut got = px;
        // SAFETY: NEON verified above; `got` is 4 writable u32s.
        #[allow(unsafe_code)]
        unsafe {
          if opaque {
            blend_aa_4_arm32_neon::<true>(got.as_mut_ptr(), cov4, solid, sa);
          } else {
            blend_aa_4_arm32_neon::<false>(got.as_mut_ptr(), cov4, solid, sa);
          }
        }
        assert_eq!(got, want, "opaque={opaque} cov4={cov4:08x} sa={sa} solid={solid:08x}");
      }
    }
  }
}

#[cfg(test)]
#[path = "tests/raster.rs"]
mod tests;

/// Miri differential self-checks for the arm32 asm models (exact-size buffers, so any
/// access outside the documented extent is a Miri out-of-bounds error).
#[cfg(all(test, miri, target_arch = "arm"))]
#[allow(unsafe_code, dead_code)]
mod neon32_model_selfcheck {
  use super::*;
  fn rnd(s: &mut u64) -> u32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 16) as u32
  }
  fn premult(s: &mut u64) -> u32 {
    let w = rnd(s);
    match w & 7 {
      0 => 0,
      1 => 0xff00_0000 | (w & 0x00ff_ffff),
      _ => {
        let a = (w >> 24) & 0xff;
        let r = ((w >> 16) & 0xff).min(a);
        let g = ((w >> 8) & 0xff).min(a);
        let b = (w & 0xff).min(a);
        (a << 24) | (b << 16) | (g << 8) | r
      }
    }
  }
  /// Independent per-channel reference: `round(c * f / 255)`.
  fn mul255(c: u32, f: u32) -> u32 {
    (c * f + 127) / 255
  }
  fn scale_px(p: u32, f: u32) -> u32 {
    let mut o = 0;
    for k in 0..4 {
      o |= mul255((p >> (8 * k)) & 255, f) << (8 * k);
    }
    o
  }
  fn srcover_px(d: u32, s: u32, inv: u32) -> u32 {
    let mut o = 0;
    for k in 0..4 {
      let v = ((s >> (8 * k)) & 255) + ((((d >> (8 * k)) & 255) * (inv & 255)) >> 8);
      o |= v.min(255) << (8 * k);
    }
    o
  }

  #[test]
  fn raster_arm32_asm_models_match_reference() {
    let mut seed = 0x1234_5678_9abc_def1u64;
    unsafe {
      // is_zero_{8,16,32}: exact-size reads; every lane participates in the test.
      for n in [8usize, 16, 32] {
        let mut v = vec![0i16; n];
        let f = |p: *const i16| match n {
          8 => is_zero_8_i16_arm32_neon(p),
          16 => is_zero_16_i16_arm32_neon(p),
          _ => is_zero_32_i16_arm32_neon(p),
        };
        assert!(f(v.as_ptr()));
        for k in 0..n {
          v[k] = if k & 1 == 0 { 1 } else { i16::MIN };
          assert!(!f(v.as_ptr()), "n={n} k={k}");
          v[k] = 0;
        }
      }
      // fill_cov_{16,32}
      for n in [16usize, 32] {
        let mut c = vec![0u8; n];
        let val = (rnd(&mut seed) as u8) | 1;
        if n == 16 { fill_cov_16_arm32_neon(c.as_mut_ptr(), val) } else { fill_cov_32_arm32_neon(c.as_mut_ptr(), val) }
        assert!(c.iter().all(|&x| x == val));
      }
      // fill_opaque_{4,8,16}
      for n in [4usize, 8, 16] {
        let mut d = vec![0u32; n];
        let col = rnd(&mut seed);
        match n {
          4 => fill_opaque_4_arm32_neon(d.as_mut_ptr(), col),
          8 => fill_opaque_8_arm32_neon(d.as_mut_ptr(), col),
          _ => fill_opaque_16_arm32_neon(d.as_mut_ptr(), col),
        }
        assert!(d.iter().all(|&x| x == col));
      }
      // sweep_8_i16_step: sequential wrapping-i16 prefix-sum reference.
      for it in 0..64 {
        let mut row = [0i16; 8];
        for x in row.iter_mut() {
          let r = rnd(&mut seed);
          *x = if it < 32 { ((r & 0x3ff) as i16) - 512 } else { r as i16 };
        }
        let sum0 = if it % 3 == 0 { rnd(&mut seed) as i32 } else { ((rnd(&mut seed) & 0x7ff) as i32) - 1024 };
        let mut rv = row.to_vec();
        let mut sum = sum0;
        let (lo, hi) = sweep_8_i16_step_arm32_neon(rv.as_mut_ptr(), &mut sum);
        assert!(rv.iter().all(|&x| x == 0));
        let mut run = sum0 as i16;
        let mut want = [0u8; 8];
        for k in 0..8 {
          run = run.wrapping_add(row[k]);
          let a = run.wrapping_abs();
          want[k] = if a < 0 { 0 } else { a.min(255) as u8 };
          if it < 32 && (-1024..1024).contains(&sum0) {
            // In-range: agrees with the scalar tail `sum.abs().min(255)`.
            let s32: i32 = sum0 + row[..=k].iter().map(|&x| i32::from(x)).sum::<i32>();
            assert_eq!(u32::from(want[k]), s32.unsigned_abs().min(255));
          }
        }
        assert_eq!(sum, i32::from(run));
        assert_eq!((lo, hi), (u32::from_le_bytes([want[0], want[1], want[2], want[3]]), u32::from_le_bytes([want[4], want[5], want[6], want[7]])));
      }
      // blend_uniform_4: count4 in 1..=5 on an exact `4*count4` buffer.
      for count4 in 1usize..=5 {
        for _ in 0..8 {
          let s = premult(&mut seed) | 0x0100_0000;
          let sa = s >> 24;
          let inv = 256 - sa;
          let init: Vec<u32> = (0..4 * count4).map(|_| premult(&mut seed)).collect();
          let mut d = init.clone();
          blend_uniform_4_arm32_neon(d.as_mut_ptr(), count4, s, inv);
          for (k, (&g, &i0)) in d.iter().zip(init.iter()).enumerate() {
            assert_eq!(g, srcover_px(i0, s, inv), "count4={count4} k={k}");
            assert_eq!(g, crate::simd::blend_over_premult_swar(i0, s & 0x00ff_00ff, s & 0xff00_ff00, inv));
          }
        }
      }
      // End-to-end: the dispatched NEON row sweep vs a scalar reference on exact-size rows.
      for n in [8usize, 9, 15, 16, 24, 40, 57, 80] {
        let mut row = vec![0i16; n];
        for k in 0..n {
          if rnd(&mut seed) % 5 == 0 {
            row[k] = ((rnd(&mut seed) & 0x1ff) as i16) - 256;
          }
        }
        let mut s = 0i32;
        let want: Vec<u8> = row.iter().map(|&d| { s += i32::from(d); s.unsigned_abs().min(255) as u8 }).collect();
        let mut cov = vec![0xaau8; n];
        sweep_row_nz_aa_i16_arm32_neon(&mut row, &mut cov);
        assert_eq!(cov, want, "n={n}");
        assert!(row.iter().all(|&x| x == 0));
      }
    }
  }
}
