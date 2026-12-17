//! CPU implementation of renderer-neutral frame operations.

#![allow(unsafe_code)]

#[cfg(not(feature = "std"))]
use crate::compat::FloatExt as _;
use crate::model::FillRule;
use crate::renderer::frame::{Composite, FrameRenderer, Geometry, GradientKind, GradientPaint, Paint, Rule};
use alloc::vec::Vec;

use super::executor::{apply_matte, mark_row_bounds, mode_s_wins, mode_s_wins_solid, modulate, Canvas, CovCache, DirtyBox, GradientMap, GradientMapKind, PlaneData, RowBounds, SurfaceKind};
use super::CPURenderer;

/// A fixed solid source-over maps each destination byte monotonically back
/// into 0..=255. Repetition reaches a fixed point after at most 255 changes;
/// subsequent identical draws cannot change any pixel, including AA edges.
/// Keep this local to the CPU's integer blend implementation.
#[derive(Default)]
pub(super) struct SolidRepeat {
  key: u128,
  color_bits: [u32; 5],
  tx_bits: u32,
  ty_bits: u32,
  rule: u8,
  /// `0` means no previous solid draw is tracked.
  draws: u8,
}

impl SolidRepeat {
  #[inline(always)]
  fn reset(&mut self) {
    self.draws = 0;
  }

  #[inline(always)]
  fn skip_solid(&mut self, key: u128, solid: &crate::renderer::frame::SolidPaint, tx: f32, ty: f32, has_geom: bool) -> bool {
    if !has_geom {
      self.draws = 0;
      return false;
    }
    let color = solid.color;
    let c0 = color.r.to_bits();
    let c1 = color.g.to_bits();
    let c2 = color.b.to_bits();
    let c3 = color.a.to_bits();
    let c4 = solid.opacity.to_bits();
    let tx = tx.to_bits();
    let ty = ty.to_bits();
    let rule = match solid.rule {
      Rule::NonZero => 0u8,
      Rule::EvenOdd => 1u8,
    };
    if self.draws != 0
      && self.key == key
      && self.rule == rule
      && self.tx_bits == tx
      && self.ty_bits == ty
      && self.color_bits == [c0, c1, c2, c3, c4]
    {
      if self.draws == u8::MAX {
        return true;
      }
      self.draws += 1;
      return false;
    }
    self.key = key;
    self.color_bits = [c0, c1, c2, c3, c4];
    self.tx_bits = tx;
    self.ty_bits = ty;
    self.rule = rule;
    self.draws = 1;
    false
  }

  #[inline]
  fn skip(&mut self, geometry: &Geometry<'_>, paint: Paint<'_>, retained: bool) -> bool {
    let Paint::Solid(solid) = paint else {
      self.draws = 0;
      return false;
    };
    let tr = geometry.raw_translation();
    self.skip_solid(geometry.cache_key, &solid, tr.x, tr.y, retained || !geometry.is_empty())
  }
}

struct BitmapReset<'a>(&'a mut CPURenderer);

impl Drop for BitmapReset<'_> {
  fn drop(&mut self) {
    self.0.bitmap = None;
    let mut saw_direct = false;
    while let Some(kind) = self.0.state.surface_kinds.pop() {
      let dirty = self.0.surface_dirty.pop().unwrap_or_else(DirtyBox::empty);
      let rows = self.0.surface_rows.pop().unwrap_or_default();
      match kind {
        SurfaceKind::Alpha => {
          if let Some(surface) = self.0.state.alpha_surfaces.pop() {
            self.0.state.put_surface_u8_dirty(surface, self.0.width, &rows, dirty);
          }
        }
        SurfaceKind::Rgba => {
          if let Some(surface) = self.0.surfaces.pop() {
            // If a Direct child aborted mid-frame while aliasing this surface,
            // drop the surface instead of pooling potentially uncleared pixels.
            if !saw_direct {
              self.0.state.put_surface_u32_dirty(surface, self.0.width, &rows, dirty);
            }
          }
        }
        SurfaceKind::Direct => {
          if !dirty.is_empty() {
            saw_direct = true;
          }
        }
      }
      self.0.recycle_row_bounds(rows, dirty);
    }
    while let Some(surface) = self.0.surfaces.pop() {
      let dirty = self.0.surface_dirty.pop().unwrap_or_else(DirtyBox::empty);
      let rows = self.0.surface_rows.pop().unwrap_or_default();
      if !saw_direct {
        self.0.state.put_surface_u32_dirty(surface, self.0.width, &rows, dirty);
      }
      self.0.recycle_row_bounds(rows, dirty);
    }
    while let Some(surface) = self.0.state.alpha_surfaces.pop() {
      let dirty = self.0.surface_dirty.pop().unwrap_or_else(DirtyBox::empty);
      let rows = self.0.surface_rows.pop().unwrap_or_default();
      self.0.state.put_surface_u8_dirty(surface, self.0.width, &rows, dirty);
      self.0.recycle_row_bounds(rows, dirty);
    }
    self.0.bitmap_dirty = false;
    if let Some(mask) = self.0.mask_accumulator.take() {
      self.0.state.put_u8(mask);
    }
  }
}

impl CPURenderer {
  /// Temporarily binds a caller-owned bitmap while `render` streams drawing
  /// operations into this renderer.
  pub(super) fn with_bitmap<T>(&mut self, pixels: &mut [u32], width: u32, height: u32, options: crate::RenderOptions, render: impl FnOnce(&mut Self) -> crate::Result<T>) -> crate::Result<T> {
    if self.bitmap.is_some() {
      return Err(crate::Error::InvalidLottie {
        offset: 0,
        what: "CPU renderer already has a bound bitmap",
      });
    }
    let Some(expected) = (width as usize).checked_mul(height as usize) else {
      return Err(crate::Error::InvalidLottie {
        offset: 0,
        what: "render size overflow",
      });
    };
    let Some(target) = pixels.get_mut(..expected) else {
      return Err(crate::Error::InvalidLottie {
        offset: 0,
        what: "pixel buffer too small",
      });
    };
    if options.clear {
      // 32-bit ARM: `fill(0)` lowers to the word-at-a-time `__aeabi_memclr4` from
      // compiler-builtins; use the NEON burst fill instead.
      #[cfg(target_arch = "arm")]
      crate::simd::fill_u32_fast(target, 0);
      #[cfg(not(target_arch = "arm"))]
      target.fill(0);
    }
    self.width = width as usize;
    self.height = height as usize;
    self.antialias = options.antialias;
    self.alpha_only = options.alpha_only;
    // Existing pixels are destination content. Marking them dirty makes
    // empty-target fast paths use the same source-over compositors as
    // layers, masks, and mattes.
    self.bitmap_dirty = !options.clear;
    self.solid_repeat.reset();
    self.state.cov_cache.set_budget_for_canvas(self.width, self.height);
    self.state.cov_cache.frame_tick();
    // Invariant relied on by every `bitmap.as_mut()`: `target` (a reborrow of `pixels`) is never
    // touched again while `self.bitmap` is `Some`; `BitmapReset::drop` clears it before `pixels`'
    // borrow ends. `with_bitmap` is `pub(super)` and its only non-test caller
    // (`cpu/renderer.rs` `render`) passes a closure that does not move `*self` out (no `mem::swap`).
    self.bitmap = Some(core::ptr::NonNull::from(target));
    let reset = BitmapReset(self);
    render(&mut *reset.0)
  }

  fn active(&mut self) -> &mut [u32] {
    match self.surfaces.last_mut() {
      Some(surface) => surface,
      None => match self.bitmap {
        Some(mut bitmap) => {
          // SAFETY: `bitmap` came from the `&mut [u32]` that `with_bitmap` keeps exclusively borrowed
          // (and unused) until `BitmapReset::drop` sets it to `None`, so it is live and unaliased.
          // The result borrows `&mut self`, so no second `bitmap.as_mut()` can coexist with it.
          unsafe { bitmap.as_mut() }
        }
        None => &mut [],
      },
    }
  }

  #[inline]
  fn active_is_alpha(&self) -> bool {
    self.state.surface_kinds.last().copied() == Some(SurfaceKind::Alpha)
  }

  #[inline]
  fn comp_has_luma_matte(&mut self) -> bool {
    let ptr = alloc::sync::Arc::as_ptr(&self.comp) as usize;
    if self.state.comp_luma_matte.0 == ptr {
      return self.state.comp_luma_matte.1;
    }
    let has = self.comp.layers.iter().any(|l| matches!(l.matte, Some(3 | 4)))
      || self.comp.assets.iter().any(|a| a.layers.iter().any(|l| matches!(l.matte, Some(3 | 4))));
    self.state.comp_luma_matte = (ptr, has);
    has
  }

  #[inline]
  fn take_row_bounds(&mut self) -> Vec<RowBounds> {
    let mut rows = self.row_bounds_pool.pop().unwrap_or_default();
    if rows.len() != self.height {
      rows.clear();
      rows.resize(self.height, RowBounds::empty());
    }
    rows
  }

  #[inline]
  fn recycle_row_bounds(&mut self, mut rows: Vec<RowBounds>, dirty: DirtyBox) {
    if !dirty.is_empty() && !rows.is_empty() {
      let y0 = dirty.y0.min(rows.len());
      let y1 = dirty.y1.saturating_add(1).min(rows.len());
      for r in &mut rows[y0..y1] {
        *r = RowBounds::empty();
      }
    }
    self.row_bounds_pool.push(rows);
  }

  #[inline(never)]
  fn draw_alpha(&mut self, geometry: Geometry<'_>, paint: Paint<'_>) {
    if let Paint::Solid(_) = paint {
      let retained = self.state.cov_cache.contains_coverage(geometry.cache_key);
      if self.solid_repeat.skip(&geometry, paint, retained) {
        return;
      }
    } else {
      self.solid_repeat.reset();
    }
    let Some(mut alpha_buf) = self.state.alpha_surfaces.pop() else {
      return;
    };
    let dst_clear = self.surface_dirty.last().is_some_and(DirtyBox::is_empty);
    let mut dirty_rows = self.surface_rows.last_mut().map(Vec::as_mut_slice);
    let mut grad_row = core::mem::take(&mut self.state.alpha_grad_row);
    let mut grad_buf = core::mem::take(&mut self.state.alpha_grad_buf);
    let draw_dirty = super::alpha_backend::draw_into_alpha8(
      &mut alpha_buf,
      self.width,
      self.height,
      self.antialias,
      dst_clear,
      &mut self.state,
      &mut dirty_rows,
      &mut grad_row,
      &mut grad_buf,
      geometry,
      paint,
    );
    if grad_row.capacity() <= 4096 {
      self.state.alpha_grad_row = grad_row;
    }
    if grad_buf.capacity() <= 4096 {
      self.state.alpha_grad_buf = grad_buf;
    }
    self.state.alpha_surfaces.push(alpha_buf);
    if let Some(dirty) = self.surface_dirty.last_mut() {
      dirty.union(draw_dirty);
    }
  }

  fn draw(&mut self, geometry: Geometry<'_>, paint: Paint<'_>) {
    if self.active_is_alpha() {
      self.draw_alpha(geometry, paint);
      return;
    }
    let key = geometry.cache_key;
    // Single-probe solid cache-hit fast path: skips second `CovCache` lookup,
    // skips `Canvas` construction and scratch `Vec` shuffling, and dispatches
    // hoisted per-shape NEON/AVX-512 row replay with minimal stack frame.
    if let Paint::Solid(solid) = paint {
      let cached = self.state.cov_cache.peek_coverage(key);
      let tr = geometry.raw_translation();
      if self.solid_repeat.skip_solid(key, &solid, tr.x, tr.y, cached.is_some() || !geometry.is_empty()) {
        return;
      }
      if let Some(entry) = cached {
        let pixels = match self.surfaces.last_mut() {
          Some(surface) => surface.as_mut_slice(),
          None => match self.bitmap {
            Some(mut bitmap) => {
              // SAFETY: `bitmap` came from the `&mut [u32]` that `with_bitmap` keeps exclusively borrowed
              // (and unused) until `BitmapReset::drop` sets it to `None`, so it is live and unaliased.
              // It is the only `as_mut()` in this function, and the `self.surfaces` borrow unified with
              // this arm forbids `&mut self` calls (e.g. `active()`) while the result is alive.
              unsafe { bitmap.as_mut() }
            }
            None => return,
          },
        };
        let mut dirty_rows = self.surface_rows.last_mut().map(Vec::as_mut_slice);
        let color = alpha_color(solid.color, self.alpha_only);
        let draw_dirty = if dirty_rows.is_some() {
          Canvas::replay_solid_entry::<true>(pixels, self.width, self.height, &mut dirty_rows, entry, color, solid.opacity)
        } else {
          Canvas::replay_solid_entry::<false>(pixels, self.width, self.height, &mut dirty_rows, entry, color, solid.opacity)
        };
        self.state.cov_cache.record_hit();
        if let Some(dirty) = self.surface_dirty.last_mut() {
          dirty.union(draw_dirty);
        } else {
          self.bitmap_dirty |= !draw_dirty.is_empty();
        }
        return;
      }
      self.draw_solid_uncached(geometry, solid);
      return;
    }

    let destination_dirty = self.surface_dirty.last().is_some_and(|bounds| !bounds.is_empty()) || (self.surface_dirty.is_empty() && self.bitmap_dirty);
    if !self.alpha_only {
      if let Paint::Gradient(gradient) = paint {
        self.solid_repeat.reset();
        if gradient.alpha == 0 {
          return;
        }
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        let src_entry = self.state.cov_cache.peek_src(gradient.source_key);
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let src_entry = self.state.cov_cache.get(gradient.source_key);
        if let Some(entry) = src_entry {
          if let PlaneData::Src(src_data) = &entry.data {
            let pixels = match self.surfaces.last_mut() {
              Some(surface) => surface.as_mut_slice(),
              None => match self.bitmap {
                Some(mut bitmap) => {
                  // SAFETY: `bitmap` came from the `&mut [u32]` that `with_bitmap` keeps exclusively borrowed
                  // (and unused) until `BitmapReset::drop` sets it to `None`, so it is live and unaliased.
                  // It is the only `as_mut()` in this function, and the `self.surfaces` borrow unified with
                  // this arm forbids `&mut self` calls (e.g. `active()`) while the result is alive.
                  unsafe { bitmap.as_mut() }
                }
                None => return,
              },
            };
            let mut dirty_rows = self.surface_rows.last_mut().map(Vec::as_mut_slice);
            let h = self.height.min(pixels.len() / self.width.max(1));
            let dst_clear = !destination_dirty;
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            let (min_x, max_x, min_y, max_y) = if dirty_rows.is_some() {
              crate::simd::composite_over_src_rows_hoisted::<true>(pixels, self.width, h, &entry.rows, src_data, gradient.alpha, dst_clear, |y, rx0, rx1| {
                mark_row_bounds(&mut dirty_rows, y, rx0, rx1);
              })
            } else {
              crate::simd::composite_over_src_rows_hoisted::<false>(pixels, self.width, h, &entry.rows, src_data, gradient.alpha, dst_clear, |_, _, _| {})
            };
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            let (min_x, max_x, min_y, max_y) = {
              let w = self.width;
              let k = u32::from(gradient.alpha);
              let fast_copy = gradient.alpha == 255 && dst_clear;
              let track = dirty_rows.is_some();
              let mut off = 0usize;
              let mut min_x = usize::MAX;
              let mut max_x = 0usize;
              let mut min_y = usize::MAX;
              let mut max_y = 0usize;
              for &(y, x0, len) in &entry.rows {
                let (y, x0, len) = (y as usize, x0 as usize, len as usize);
                if y >= h || x0.saturating_add(len) > w {
                  break;
                }
                let lo = y * w + x0;
                let hi = lo + len;
                let (Some(dst_row), Some(src_row)) = (pixels.get_mut(lo..hi), src_data.get(off..off + len)) else {
                  break;
                };
                if len > 0 {
                  min_x = min_x.min(x0);
                  max_x = max_x.max(x0 + len);
                  min_y = min_y.min(y);
                  max_y = max_y.max(y);
                  if track {
                    mark_row_bounds(&mut dirty_rows, y, x0, x0 + len);
                  }
                  if fast_copy {
                    dst_row.copy_from_slice(src_row);
                  } else {
                    crate::simd::composite_over_span(dst_row, src_row, k);
                  }
                }
                off += len;
              }
              (min_x, max_x, min_y, max_y)
            };
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            self.state.cov_cache.record_hit();
            if min_y <= max_y && min_x < max_x {
              let mut draw_dirty = DirtyBox::empty();
              draw_dirty.mark_row(min_y, min_x, max_x);
              draw_dirty.mark_row(max_y, min_x, max_x);
              if let Some(dirty) = self.surface_dirty.last_mut() {
                dirty.union(draw_dirty);
              } else {
                self.bitmap_dirty = true;
              }
            }
            return;
          }
        }
      }
    }
    self.draw_gradient_slow(geometry, paint, destination_dirty);
  }

  #[inline]
  fn draw_solid_uncached(&mut self, geometry: Geometry<'_>, solid: crate::renderer::frame::SolidPaint) {
    let key = geometry.cache_key;
    let contours = geometry.raw_contours();
    if contours.is_empty() {
      return;
    }
    let translation = geometry.raw_translation();
    let use_mode_s = geometry.raster_mode.unwrap_or_else(|| mode_s_wins_solid(contours, self.width.saturating_mul(self.height)));
    let (raster, cells, raster_mode) = if use_mode_s {
      (None, Some(self.state.take_cells(self.width, self.height)), Some(true))
    } else {
      (Some(self.state.take_raster(self.width, self.height)), None, Some(false))
    };
    let scratch = &mut self.state;
    let pixels = match self.surfaces.last_mut() {
      Some(surface) => surface.as_mut_slice(),
      None => match self.bitmap {
        Some(mut bitmap) => {
          // SAFETY: `bitmap` came from the `&mut [u32]` that `with_bitmap` keeps exclusively borrowed
          // (and unused) until `BitmapReset::drop` sets it to `None`, so it is live and unaliased.
          // It is the only `as_mut()` in this function, and the `self.surfaces` borrow unified with
          // this arm forbids `&mut self` calls (e.g. `active()`) while the result is alive.
          unsafe { bitmap.as_mut() }
        }
        None => return,
      },
    };
    let dirty_rows = self.surface_rows.last_mut().map(Vec::as_mut_slice);
    let track_rows = dirty_rows.is_some();
    let row_cov = core::mem::take(&mut scratch.canvas_row_cov);
    let row_ones = core::mem::take(&mut scratch.canvas_row_ones);
    let span_buf = core::mem::take(&mut scratch.canvas_span_buf);
    let mut canvas = Canvas::with_single_raster_and_rows(pixels, self.width, self.height, raster, cells, raster_mode, self.antialias, dirty_rows, row_cov, row_ones, span_buf);
    let color = alpha_color(solid.color, self.alpha_only);
    if track_rows {
      canvas.fill_translated_uncached::<true>(&mut scratch.cov_cache, key, contours, translation, fill_rule(solid.rule), color, solid.opacity);
    } else {
      canvas.fill_translated_uncached::<false>(&mut scratch.cov_cache, key, contours, translation, fill_rule(solid.rule), color, solid.opacity);
    }
    let draw_dirty = canvas.dirty;
    if let Some(raster) = canvas.raster.take() {
      scratch.put_raster(raster);
    }
    if let Some(cells) = canvas.cells.take() {
      scratch.put_cells(cells);
    }
    if canvas.span_buf.capacity() <= 4096 {
      scratch.canvas_span_buf = core::mem::take(&mut canvas.span_buf);
    }
    if canvas.row_cov.capacity() <= 2048 {
      scratch.canvas_row_cov = core::mem::take(&mut canvas.row_cov);
    }
    if canvas.row_ones.capacity() <= 2048 {
      scratch.canvas_row_ones = core::mem::take(&mut canvas.row_ones);
    }
    if let Some(dirty) = self.surface_dirty.last_mut() {
      dirty.union(draw_dirty);
    } else {
      self.bitmap_dirty |= !draw_dirty.is_empty();
    }
  }

  #[inline(never)]
  fn draw_gradient_slow(&mut self, geometry: Geometry<'_>, paint: Paint<'_>, destination_dirty: bool) {
    let key = geometry.cache_key;
    let contours = geometry.raw_contours();
    let translation = geometry.raw_translation();
    let retained = paint_is_retained(&self.state.cov_cache, key, paint, self.alpha_only);
    if self.solid_repeat.skip(&geometry, paint, retained) {
      return;
    }
    let (raster, cells, raster_mode) = if retained {
      (None, None, geometry.raster_mode)
    } else if contours.is_empty() {
      (None, None, geometry.raster_mode)
    } else {
      let use_mode_s = geometry.raster_mode.unwrap_or_else(|| mode_s_wins(contours, self.width.saturating_mul(self.height)));
      if use_mode_s {
        (None, Some(self.state.take_cells(self.width, self.height)), Some(true))
      } else {
        (Some(self.state.take_raster(self.width, self.height)), None, Some(false))
      }
    };
    let scratch = &mut self.state;
    let pixels = match self.surfaces.last_mut() {
      Some(surface) => surface.as_mut_slice(),
      None => match self.bitmap {
        Some(mut bitmap) => {
          // SAFETY: `bitmap` came from the `&mut [u32]` that `with_bitmap` keeps exclusively borrowed
          // (and unused) until `BitmapReset::drop` sets it to `None`, so it is live and unaliased.
          // It is the only `as_mut()` in this function, and the `self.surfaces` borrow unified with
          // this arm forbids `&mut self` calls (e.g. `active()`) while the result is alive.
          unsafe { bitmap.as_mut() }
        }
        None => return,
      },
    };
    let dirty_rows = self.surface_rows.last_mut().map(Vec::as_mut_slice);
    let row_cov = core::mem::take(&mut scratch.canvas_row_cov);
    let row_ones = core::mem::take(&mut scratch.canvas_row_ones);
    let span_buf = core::mem::take(&mut scratch.canvas_span_buf);
    let mut canvas = Canvas::with_single_raster_and_rows(pixels, self.width, self.height, raster, cells, raster_mode, self.antialias, dirty_rows, row_cov, row_ones, span_buf);
    if destination_dirty {
      // `Canvas` uses an empty dirty box to select a gradient copy fast
      // path. It is recreated for each streamed command, so carry the
      // destination's content state across commands explicitly.
      canvas.dirty.mark_row(0, 0, 1);
    }
    if let Paint::Gradient(gradient) = paint {
      let map = gradient_map(gradient);
      // `TRACK_ROWS = true` checks `dirty_rows.as_deref_mut()` once per row
      // (a single predictable no-op when `dirty_rows` is `None`), avoiding
      // duplicating the entire gradient fill pipeline for `<false>`.
      fill_gradient::<true>(&mut canvas, &mut scratch.cov_cache, key, contours, translation, gradient, &map, self.alpha_only);
    }
    let draw_dirty = canvas.dirty;
    if let Some(raster) = canvas.raster.take() {
      scratch.put_raster(raster);
    }
    if let Some(cells) = canvas.cells.take() {
      scratch.put_cells(cells);
    }
    if canvas.span_buf.capacity() <= 4096 {
      scratch.canvas_span_buf = core::mem::take(&mut canvas.span_buf);
    }
    if canvas.row_cov.capacity() <= 2048 {
      scratch.canvas_row_cov = core::mem::take(&mut canvas.row_cov);
    }
    if canvas.row_ones.capacity() <= 2048 {
      scratch.canvas_row_ones = core::mem::take(&mut canvas.row_ones);
    }
    if let Some(dirty) = self.surface_dirty.last_mut() {
      dirty.union(draw_dirty);
    } else {
      self.bitmap_dirty |= !draw_dirty.is_empty();
    }
  }

  fn end_layer(&mut self, composite: Composite) {
    self.solid_repeat.reset();
    match composite {
      Composite::Over { opacity } => {
        let Some(kind) = self.state.surface_kinds.pop() else {
          return;
        };
        if kind == SurfaceKind::Alpha {
          let Some(mut source) = self.state.alpha_surfaces.pop() else {
            return;
          };
          let source_dirty = self.surface_dirty.pop().unwrap_or_else(DirtyBox::empty);
          let mut source_rows = self.surface_rows.pop().unwrap_or_default();
          if source_dirty.is_empty() {
            if self.state.surface_u8_pool_has_room() {
              self.state.put_surface_u8_cleared(source);
            }
            self.recycle_row_bounds(source_rows, source_dirty);
            return;
          }
          if !self.active_is_alpha() {
            self.state.put_surface_u8_dirty(source, self.width, &source_rows, source_dirty);
            self.recycle_row_bounds(source_rows, source_dirty);
            return;
          }
          if opacity == 255 {
            if let (Some(parent), Some(parent_dirty), Some(parent_rows)) = (
              self.state.alpha_surfaces.last_mut(),
              self.surface_dirty.last_mut(),
              self.surface_rows.last_mut(),
            ) {
              if parent_dirty.is_empty() && parent.len() == source.len() {
                core::mem::swap(parent, &mut source);
                *parent_dirty = source_dirty;
                core::mem::swap(parent_rows, &mut source_rows);
                if self.state.surface_u8_pool_has_room() {
                  self.state.put_surface_u8_cleared(source);
                }
                self.recycle_row_bounds(source_rows, DirtyBox::empty());
                return;
              }
            }
          }
          let width = self.width;
          let will_pool = self.state.surface_u8_pool_has_room();
          if let Some(parent) = self.state.alpha_surfaces.last_mut() {
            if width != 0 {
              let height = parent.len().min(source.len()) / width;
              let y0 = source_dirty.y0.min(height).min(source_rows.len());
              let y1 = source_dirty.y1.saturating_add(1).min(height).min(source_rows.len());
              for y in y0..y1 {
                let bounds = source_rows[y];
                if bounds.is_empty() {
                  continue;
                }
                let x0 = bounds.x0.min(width);
                let x1 = bounds.x1.saturating_add(1).min(width);
                if x0 >= x1 {
                  continue;
                }
                let start = y * width + x0;
                let end = y * width + x1;
                if let (Some(dst_row), Some(src_row)) = (parent.get_mut(start..end), source.get_mut(start..end)) {
                  if opacity != 0 {
                    crate::simd::alpha_composite_over(dst_row, src_row, opacity);
                  }
                  if will_pool {
                    src_row.fill(0);
                  }
                }
              }
            }
          } else if will_pool {
            self.state.put_surface_u8_dirty(source, width, &source_rows, source_dirty);
            self.recycle_row_bounds(source_rows, source_dirty);
            return;
          }
          if opacity != 0 {
            self.mark_active_dirty(source_dirty, &source_rows);
          }
          if will_pool {
            self.state.put_surface_u8_cleared(source);
          }
          self.recycle_row_bounds(source_rows, source_dirty);
          return;
        }
        if kind == SurfaceKind::Direct {
          let source_dirty = self.surface_dirty.pop().unwrap_or_else(DirtyBox::empty);
          let source_rows = self.surface_rows.pop().unwrap_or_default();
          if source_dirty.is_empty() {
            self.recycle_row_bounds(source_rows, source_dirty);
            return;
          }
          let width = self.width;
          if opacity == 0 {
            clear_rows_u32(self.active(), width, &source_rows, source_dirty);
          } else {
            if opacity < 255 {
              scale_rows_in_place(self.active(), width, &source_rows, source_dirty, opacity);
            }
            self.mark_active_dirty(source_dirty, &source_rows);
          }
          self.recycle_row_bounds(source_rows, source_dirty);
          return;
        }
        let Some(mut source) = self.surfaces.pop() else {
          return;
        };
        let source_dirty = self.surface_dirty.pop().unwrap_or_else(DirtyBox::empty);
        let mut source_rows = self.surface_rows.pop().unwrap_or_default();
        if source_dirty.is_empty() {
          if self.state.surface_u32_pool_has_room() {
            self.state.put_surface_u32_cleared(source);
          }
          self.recycle_row_bounds(source_rows, source_dirty);
          return;
        }
        // O(1) surface swap: when compositing an opaque layer onto an empty
        // owned offscreen parent surface, swap buffers & row bounds directly
        // instead of copying and clearing 16 MB of pixels.
        if opacity == 255 && !self.active_is_alpha() {
          if self.state.surface_kinds.last() == Some(&SurfaceKind::Rgba) {
            if let (Some(parent), Some(parent_dirty), Some(parent_rows)) = (
              self.surfaces.last_mut(),
              self.surface_dirty.last_mut(),
              self.surface_rows.last_mut(),
            ) {
              if parent_dirty.is_empty() && parent.len() == source.len() {
                core::mem::swap(parent, &mut source);
                *parent_dirty = source_dirty;
                core::mem::swap(parent_rows, &mut source_rows);
                if self.state.surface_u32_pool_has_room() {
                  self.state.put_surface_u32_cleared(source);
                }
                self.recycle_row_bounds(source_rows, DirtyBox::empty());
                return;
              }
            }
          } else if self.surface_dirty.last().map_or(!self.bitmap_dirty, DirtyBox::is_empty) {
            // Compositing an opaque layer onto a clean root bitmap or clean
            // Direct parent: copy dirty rows directly without reading
            // destination zeroes or blending.
            let width = self.width;
            let will_pool = self.state.surface_u32_pool_has_room();
            if will_pool {
              copy_rows_and_clear(self.active(), &mut source, width, &source_rows, source_dirty);
            } else {
              copy_rows(self.active(), &source, width, &source_rows, source_dirty);
            }
            self.mark_active_dirty(source_dirty, &source_rows);
            if will_pool {
              self.state.put_surface_u32_cleared(source);
            }
            self.recycle_row_bounds(source_rows, source_dirty);
            return;
          }
        }
        let width = self.width;
        let will_pool = self.state.surface_u32_pool_has_room();
        if will_pool {
          composite_over_rows_and_clear(self.active(), &mut source, width, &source_rows, source_dirty, opacity);
        } else {
          composite_over_rows(self.active(), &source, width, &source_rows, source_dirty, opacity);
        }
        if opacity != 0 {
          self.mark_active_dirty(source_dirty, &source_rows);
        }
        if will_pool {
          self.state.put_surface_u32_cleared(source);
        }
        self.recycle_row_bounds(source_rows, source_dirty);
      }
      Composite::Matte { kind, opacity, source_opacity } => {
        let Some(target_kind) = self.state.surface_kinds.pop() else {
          return;
        };
        let target_dirty = self.surface_dirty.pop().unwrap_or_else(DirtyBox::empty);
        let target_rows = self.surface_rows.pop().unwrap_or_default();
        let Some(source_kind) = self.state.surface_kinds.pop() else {
          match target_kind {
            SurfaceKind::Alpha => {
              if let Some(target) = self.state.alpha_surfaces.pop() {
                self.state.put_surface_u8_dirty(target, self.width, &target_rows, target_dirty);
              }
            }
            SurfaceKind::Rgba => {
              if let Some(target) = self.surfaces.pop() {
                self.state.put_surface_u32_dirty(target, self.width, &target_rows, target_dirty);
              }
            }
            SurfaceKind::Direct => {
              let width = self.width;
              clear_rows_u32(self.active(), width, &target_rows, target_dirty);
            }
          }
          self.recycle_row_bounds(target_rows, target_dirty);
          return;
        };
        let source_dirty = self.surface_dirty.pop().unwrap_or_else(DirtyBox::empty);
        let source_rows = self.surface_rows.pop().unwrap_or_default();
        let width = self.width;

        match (target_kind, source_kind) {
          (SurfaceKind::Direct, SurfaceKind::Alpha) => {
            let Some(mut source) = self.state.alpha_surfaces.pop() else {
              clear_rows_u32(self.active(), width, &target_rows, target_dirty);
              self.recycle_row_bounds(target_rows, target_dirty);
              self.recycle_row_bounds(source_rows, source_dirty);
              return;
            };
            let inverted = kind == 2;
            let (comp_y0, comp_y1) = if width == 0 || target_dirty.is_empty() {
              (usize::MAX, 0)
            } else {
              let height = self.height.min(source.len() / width);
              (target_dirty.y0.min(height), target_dirty.y1.saturating_add(1).min(height))
            };
            let clear_y0 = if target_dirty.is_empty() {
              source_dirty.y0
            } else if source_dirty.is_empty() {
              target_dirty.y0
            } else {
              target_dirty.y0.min(source_dirty.y0)
            };
            let clear_y1 = if target_dirty.is_empty() {
              if source_dirty.is_empty() { 0 } else { source_dirty.y1.saturating_add(1) }
            } else if source_dirty.is_empty() {
              target_dirty.y1.saturating_add(1)
            } else {
              target_dirty.y1.max(source_dirty.y1).saturating_add(1)
            };
            let will_pool_u8 = self.state.surface_u8_pool_has_room();
            modulate_matte_alpha8_in_place_rows(
              self.active(),
              &mut source,
              width,
              &target_rows,
              &source_rows,
              comp_y0,
              comp_y1,
              clear_y0,
              clear_y1,
              opacity,
              source_opacity,
              inverted,
              will_pool_u8,
            );
            if will_pool_u8 {
              self.state.put_surface_u8_cleared(source);
            }
            if opacity != 0 && !target_dirty.is_empty() {
              if !inverted {
                if source_opacity != 0 {
                  self.mark_active_dirty_intersect(comp_y0, comp_y1, &target_rows, &source_rows);
                }
              } else {
                self.mark_active_dirty(target_dirty, &target_rows);
              }
            }
            self.recycle_row_bounds(target_rows, target_dirty);
            self.recycle_row_bounds(source_rows, source_dirty);
            return;
          }
          (SurfaceKind::Rgba, SurfaceKind::Alpha) => {
            let Some(mut target) = self.surfaces.pop() else {
              if let Some(source) = self.state.alpha_surfaces.pop() {
                self.state.put_surface_u8_dirty(source, width, &source_rows, source_dirty);
              }
              self.recycle_row_bounds(target_rows, target_dirty);
              self.recycle_row_bounds(source_rows, source_dirty);
              return;
            };
            let Some(mut source) = self.state.alpha_surfaces.pop() else {
              self.state.put_surface_u32_dirty(target, width, &target_rows, target_dirty);
              self.recycle_row_bounds(target_rows, target_dirty);
              self.recycle_row_bounds(source_rows, source_dirty);
              return;
            };
            let inverted = kind == 2;
            let (comp_y0, comp_y1) = if width == 0 || target_dirty.is_empty() {
              (usize::MAX, 0)
            } else {
              let height = target.len().min(source.len()) / width;
              (target_dirty.y0.min(height), target_dirty.y1.saturating_add(1).min(height))
            };
            let clear_y0 = if target_dirty.is_empty() {
              source_dirty.y0
            } else if source_dirty.is_empty() {
              target_dirty.y0
            } else {
              target_dirty.y0.min(source_dirty.y0)
            };
            let clear_y1 = if target_dirty.is_empty() {
              if source_dirty.is_empty() { 0 } else { source_dirty.y1.saturating_add(1) }
            } else if source_dirty.is_empty() {
              target_dirty.y1.saturating_add(1)
            } else {
              target_dirty.y1.max(source_dirty.y1).saturating_add(1)
            };
            let dst_clear = self.surface_dirty.last().map_or(!self.bitmap_dirty, DirtyBox::is_empty);
            let will_pool_u32 = self.state.surface_u32_pool_has_room();
            let will_pool_u8 = self.state.surface_u8_pool_has_room();
            let clear_both = will_pool_u32 && will_pool_u8;
            composite_matte_alpha8_over_rows(
              self.active(),
              &mut target,
              &mut source,
              width,
              &target_rows,
              &source_rows,
              comp_y0,
              comp_y1,
              clear_y0,
              clear_y1,
              opacity,
              source_opacity,
              inverted,
              dst_clear,
              clear_both,
            );
            if clear_both {
              self.state.put_surface_u32_cleared(target);
              self.state.put_surface_u8_cleared(source);
            } else {
              if will_pool_u32 {
                self.state.put_surface_u32_dirty(target, width, &target_rows, target_dirty);
              }
              if will_pool_u8 {
                self.state.put_surface_u8_dirty(source, width, &source_rows, source_dirty);
              }
            }
            if opacity != 0 && !target_dirty.is_empty() {
              if !inverted {
                if source_opacity != 0 {
                  self.mark_active_dirty_intersect(comp_y0, comp_y1, &target_rows, &source_rows);
                }
              } else {
                self.mark_active_dirty(target_dirty, &target_rows);
              }
            }
            self.recycle_row_bounds(target_rows, target_dirty);
            self.recycle_row_bounds(source_rows, source_dirty);
            return;
          }
          (SurfaceKind::Alpha, SurfaceKind::Alpha) => {
            let Some(mut target) = self.state.alpha_surfaces.pop() else {
              if let Some(source) = self.state.alpha_surfaces.pop() {
                self.state.put_surface_u8_dirty(source, width, &source_rows, source_dirty);
              }
              self.recycle_row_bounds(target_rows, target_dirty);
              self.recycle_row_bounds(source_rows, source_dirty);
              return;
            };
            let Some(source) = self.state.alpha_surfaces.pop() else {
              self.state.put_surface_u8_dirty(target, width, &target_rows, target_dirty);
              self.recycle_row_bounds(target_rows, target_dirty);
              self.recycle_row_bounds(source_rows, source_dirty);
              return;
            };
            let inverted = kind != 1;
            let (comp_y0, comp_y1) = if width == 0 || target_dirty.is_empty() {
              (usize::MAX, 0)
            } else {
              let height = target.len().min(source.len()) / width;
              (target_dirty.y0.min(height), target_dirty.y1.saturating_add(1).min(height))
            };
            if self.active_is_alpha() && width != 0 && opacity != 0 && !target_dirty.is_empty() {
              if let Some(parent) = self.state.alpha_surfaces.last_mut() {
                let height = parent.len().min(target.len()).min(source.len()) / width;
                let y0 = comp_y0.min(height).min(target_rows.len());
                let y1 = comp_y1.min(height).min(target_rows.len());
                for y in y0..y1 {
                  let bounds = target_rows[y];
                  if bounds.is_empty() {
                    continue;
                  }
                  let x0 = bounds.x0.min(width);
                  let x1 = bounds.x1.saturating_add(1).min(width);
                  if x0 >= x1 {
                    continue;
                  }
                  let start = y * width + x0;
                  let end = y * width + x1;
                  if let (Some(tgt_row), Some(src_row)) = (target.get_mut(start..end), source.get(start..end)) {
                    crate::simd::alpha_matte(tgt_row, src_row, source_opacity, inverted);
                    if let Some(dst_row) = parent.get_mut(start..end) {
                      crate::simd::alpha_composite_over(dst_row, tgt_row, opacity);
                    }
                  }
                }
              }
              if !inverted {
                if source_opacity != 0 {
                  self.mark_active_dirty_intersect(comp_y0, comp_y1, &target_rows, &source_rows);
                }
              } else {
                self.mark_active_dirty(target_dirty, &target_rows);
              }
            }
            self.state.put_surface_u8_dirty(target, width, &target_rows, target_dirty);
            self.state.put_surface_u8_dirty(source, width, &source_rows, source_dirty);
            self.recycle_row_bounds(target_rows, target_dirty);
            self.recycle_row_bounds(source_rows, source_dirty);
            return;
          }
          (SurfaceKind::Alpha, SurfaceKind::Rgba) => {
            if let Some(target) = self.state.alpha_surfaces.pop() {
              self.state.put_surface_u8_dirty(target, width, &target_rows, target_dirty);
            }
            if let Some(source) = self.surfaces.pop() {
              self.state.put_surface_u32_dirty(source, width, &source_rows, source_dirty);
            }
            self.recycle_row_bounds(target_rows, target_dirty);
            self.recycle_row_bounds(source_rows, source_dirty);
            return;
          }
          (SurfaceKind::Alpha | SurfaceKind::Direct | SurfaceKind::Rgba, SurfaceKind::Direct) | (SurfaceKind::Direct, SurfaceKind::Rgba) => {
            if target_kind == SurfaceKind::Rgba {
              if let Some(target) = self.surfaces.pop() {
                self.state.put_surface_u32_dirty(target, width, &target_rows, target_dirty);
              }
            } else if target_kind == SurfaceKind::Alpha {
              if let Some(target) = self.state.alpha_surfaces.pop() {
                self.state.put_surface_u8_dirty(target, width, &target_rows, target_dirty);
              }
            }
            if source_kind == SurfaceKind::Rgba {
              if let Some(source) = self.surfaces.pop() {
                self.state.put_surface_u32_dirty(source, width, &source_rows, source_dirty);
              }
            }
            self.recycle_row_bounds(target_rows, target_dirty);
            self.recycle_row_bounds(source_rows, source_dirty);
            return;
          }
          (SurfaceKind::Rgba, SurfaceKind::Rgba) => {}
        }

        let Some(mut target) = self.surfaces.pop() else {
          return;
        };
        let Some(mut source) = self.surfaces.pop() else {
          self.state.put_surface_u32_dirty(target, width, &target_rows, target_dirty);
          self.recycle_row_bounds(target_rows, target_dirty);
          self.recycle_row_bounds(source_rows, source_dirty);
          return;
        };
        let will_pool = self.state.surface_u32_pool_has_room();
        let (comp_y0, comp_y1) = if width == 0 || target_dirty.is_empty() {
          (usize::MAX, 0)
        } else {
          let height = target.len().min(source.len()) / width;
          (target_dirty.y0.min(height), target_dirty.y1.saturating_add(1).min(height))
        };
        if kind == 1 || kind == 2 {
          let inverted = kind == 2;
          let dst_clear = self.surface_dirty.last().map_or(!self.bitmap_dirty, DirtyBox::is_empty);
          if will_pool {
            crate::simd::composite_matte_alpha_over_rows_hoisted::<true>(
              self.active(),
              &mut target,
              &mut source,
              width,
              &target_rows,
              &source_rows,
              comp_y0,
              comp_y1,
              opacity,
              source_opacity,
              inverted,
              dst_clear,
            );
          } else {
            crate::simd::composite_matte_alpha_over_rows_hoisted::<false>(
              self.active(),
              &mut target,
              &mut source,
              width,
              &target_rows,
              &source_rows,
              comp_y0,
              comp_y1,
              opacity,
              source_opacity,
              inverted,
              dst_clear,
            );
          }
          if opacity != 0 && !target_dirty.is_empty() {
            if !inverted {
              if source_opacity != 0 {
                self.mark_active_dirty_intersect(comp_y0, comp_y1, &target_rows, &source_rows);
              }
            } else {
              self.mark_active_dirty(target_dirty, &target_rows);
            }
          }
        } else {
          let inverted = kind != 3;
          let order = self.comp.channel_order;
          let dst_clear = self.surface_dirty.last().map_or(!self.bitmap_dirty, DirtyBox::is_empty);
          if will_pool {
            composite_matte_luma_over_rows(
              self.active(),
              &mut target,
              &mut source,
              width,
              &target_rows,
              &source_rows,
              comp_y0,
              comp_y1,
              opacity,
              inverted,
              order,
              dst_clear,
              true,
            );
          } else {
            if width != 0 && !target_dirty.is_empty() {
              for y in comp_y0..comp_y1 {
                let Some(bounds) = target_rows.get(y).filter(|bounds| !bounds.is_empty()) else { continue };
                let start = y * width + bounds.x0.min(width);
                let end = y * width + bounds.x1.saturating_add(1).min(width);
                if let (Some(target_row), Some(source_row)) = (target.get_mut(start..end), source.get(start..end)) {
                  apply_matte(target_row, source_row, kind, source_opacity, order);
                }
              }
            }
            composite_over_rows(self.active(), &target, width, &target_rows, target_dirty, opacity);
          }
          if opacity != 0 && !target_dirty.is_empty() {
            if !inverted {
              self.mark_active_dirty_intersect(comp_y0, comp_y1, &target_rows, &source_rows);
            } else {
              self.mark_active_dirty(target_dirty, &target_rows);
            }
          }
        }
        if will_pool {
          self.state.put_surface_u32_cleared(target);
          self.state.put_surface_u32_cleared(source);
        }
        self.recycle_row_bounds(target_rows, target_dirty);
        self.recycle_row_bounds(source_rows, source_dirty);
      }
    }
  }

  fn mark_active_dirty(&mut self, bounds: DirtyBox, rows: &[RowBounds]) {
    if let Some(dirty) = self.surface_dirty.last_mut() {
      dirty.union(bounds);
      if !bounds.is_empty() {
        if let Some(active_rows) = self.surface_rows.last_mut() {
          let limit = active_rows.len().min(rows.len());
          let y0 = bounds.y0.min(limit);
          let y1 = bounds.y1.saturating_add(1).min(limit);
          for (active, &source) in active_rows[y0..y1].iter_mut().zip(&rows[y0..y1]) {
            if !source.is_empty() {
              active.mark(source.x0, source.x1.saturating_add(1));
            }
          }
        }
      }
    } else {
      self.bitmap_dirty = true;
    }
  }

  fn mark_active_dirty_intersect(&mut self, comp_y0: usize, comp_y1: usize, target_rows: &[RowBounds], source_rows: &[RowBounds]) {
    let width = self.width;
    if width == 0 || comp_y0 >= comp_y1 {
      return;
    }
    let y_end = comp_y1.min(target_rows.len()).min(source_rows.len());
    if let Some(dirty) = self.surface_dirty.last_mut() {
      let mut active_rows = self.surface_rows.last_mut();
      for y in comp_y0.min(y_end)..y_end {
        let tb = target_rows[y];
        let sb = source_rows[y];
        if tb.is_empty() || sb.is_empty() {
          continue;
        }
        let ix0 = tb.x0.max(sb.x0).min(width);
        let ix1 = tb.x1.min(sb.x1).saturating_add(1).min(width);
        if ix0 < ix1 {
          dirty.mark_row(y, ix0, ix1);
          if let Some(rows) = active_rows.as_deref_mut() {
            if let Some(active) = rows.get_mut(y) {
              active.mark(ix0, ix1);
            }
          }
        }
      }
    } else {
      for y in comp_y0.min(y_end)..y_end {
        let tb = target_rows[y];
        let sb = source_rows[y];
        if tb.is_empty() || sb.is_empty() {
          continue;
        }
        if tb.x0.max(sb.x0) <= tb.x1.min(sb.x1) {
          self.bitmap_dirty = true;
          return;
        }
      }
    }
  }

  #[inline(never)]
  fn rasterize_mask_coverage(&mut self, geometry: &crate::renderer::frame::Geometry<'_>, coverage: &mut [u8]) {
    let width = self.width;
    let height = self.height;
    let len = width.saturating_mul(height);
    let antialias = self.antialias;
    if geometry.raster_mode.unwrap_or_else(|| mode_s_wins(geometry.raw_contours(), len)) {
      let mut cells = self.state.take_cells(width, height);
      cells.reset();
      cells.fill_contours(geometry.raw_contours());
      cells.sweep_rows(FillRule::NonZero, antialias, |y, row_spans| {
        let row_base = y.saturating_mul(width);
        if let Some(row) = coverage.get_mut(row_base..row_base.saturating_add(width)) {
          for &sp in row_spans {
            let x0 = sp.x0();
            let x1 = x0 + sp.len();
            if x1 <= width {
              row[x0..x1].fill(sp.cov());
            }
          }
        }
      });
      self.state.put_cells(cells);
    } else {
      let mut raster = self.state.take_raster(width, height);
      raster.reset();
      raster.fill_contours(geometry.raw_contours());
      raster.sweep(FillRule::NonZero, antialias, |y, x0, row| {
        let lo = y.saturating_mul(width).saturating_add(x0);
        if let Some(dst) = coverage.get_mut(lo..lo.saturating_add(row.len())) {
          dst.copy_from_slice(row);
        }
      });
      self.state.put_raster(raster);
    }
  }

  #[inline(never)]
  fn accumulate_mask_step(&mut self, geometry: &crate::renderer::frame::Geometry<'_>, mode: u8, inverted: bool, opacity: u8, first: bool, active_dirty: DirtyBox) {
    let width = self.width;
    let len = width.saturating_mul(self.height);
    let has_rows = self.surface_rows.last().is_some();
    if first || self.mask_accumulator.is_none() {
      let initial = if matches!(mode, b'a' | b'f') { 0 } else { 255 };
      if let Some(previous) = self.mask_accumulator.take() {
        self.state.put_u8(previous);
      }
      let acc = if let Some(rows) = self.surface_rows.last() {
        let mut acc = self.state.take_u8_uninit(len);
        fill_mask_rows(&mut acc, width, rows, active_dirty, initial);
        acc
      } else {
        self.state.take_u8(len, initial)
      };
      self.mask_accumulator = Some(acc);
    }
    let mut coverage = if let Some(rows) = self.surface_rows.last() {
      let mut cov = self.state.take_u8_uninit(len);
      clear_mask_rows(&mut cov, width, rows, active_dirty);
      cov
    } else {
      self.state.take_u8(len, 0)
    };
    self.rasterize_mask_coverage(geometry, &mut coverage);
    if let Some(accumulator) = self.mask_accumulator.as_mut() {
      if has_rows {
        if let Some(rows) = self.surface_rows.last() {
          combine_mask_rows(accumulator, &coverage, width, rows, active_dirty, mode, inverted, opacity);
        }
      } else {
        crate::simd::alpha_mask_combine(accumulator, &coverage, mode, inverted, opacity);
      }
    }
    self.state.put_u8(coverage);
  }

  #[inline(never)]
  fn apply_mask_alpha(&mut self, geometry: crate::renderer::frame::Geometry<'_>, mode: u8, inverted: bool, opacity: u8, first: bool, last: bool) {
    self.solid_repeat.reset();
    let len = self.width.saturating_mul(self.height);
    let width = self.width;
    let height = self.height;
    let antialias = self.antialias;
    let active_dirty = self.surface_dirty.last().copied().unwrap_or_else(DirtyBox::empty);
    if active_dirty.is_empty() && !self.surface_dirty.is_empty() {
      if last {
        if let Some(mask) = self.mask_accumulator.take() {
          self.state.put_u8(mask);
        }
      }
      return;
    }
    if first && last {
      if let Some((rx0, ry0, rx1, ry1)) = extract_int_rect(&geometry, width, height) {
        let mut active_rows = self.surface_rows.pop();
        if let Some(alpha_buf) = self.state.alpha_surfaces.last_mut() {
          modulate_single_mask_rect_u8(alpha_buf, width, height, active_rows.as_deref_mut(), active_dirty, rx0, ry0, rx1, ry1, mode, inverted, opacity);
        }
        if let Some(rows) = active_rows {
          self.surface_rows.push(rows);
        }
        return;
      }
      let mut active_rows = self.surface_rows.pop();
      if let Some(rows) = active_rows.as_deref_mut() {
        if geometry.raster_mode.unwrap_or_else(|| mode_s_wins(geometry.raw_contours(), len)) {
          let mut cells = self.state.take_cells(width, height);
          cells.reset();
          cells.fill_contours(geometry.raw_contours());
          if let Some(alpha_buf) = self.state.alpha_surfaces.last_mut() {
            modulate_single_mask_spans_u8(alpha_buf, &mut cells, width, rows, mode, inverted, opacity, antialias);
          }
          self.state.put_cells(cells);
          if let Some(rows) = active_rows {
            self.surface_rows.push(rows);
          }
          return;
        }
      }
      let mut coverage = if let Some(rows) = active_rows.as_deref() {
        let mut coverage = self.state.take_u8_uninit(len);
        clear_mask_rows(&mut coverage, width, rows, active_dirty);
        coverage
      } else {
        self.state.take_u8(len, 0)
      };
      self.rasterize_mask_coverage(&geometry, &mut coverage);
      if let Some(rows) = active_rows {
        if let Some(alpha_buf) = self.state.alpha_surfaces.last_mut() {
          modulate_single_mask_rows_u8(alpha_buf, &mut coverage, width, &rows, active_dirty, mode, inverted, opacity);
        }
        self.surface_rows.push(rows);
      } else if let Some(alpha_buf) = self.state.alpha_surfaces.last_mut() {
        prepare_single_mask(&mut coverage, mode, inverted, opacity);
        crate::simd::alpha_multiply(alpha_buf, &coverage);
      }
      self.state.put_u8(coverage);
      return;
    }
    self.accumulate_mask_step(&geometry, mode, inverted, opacity, first, active_dirty);
    if last {
      if let Some(mask) = self.mask_accumulator.take() {
        if let Some(alpha_buf) = self.state.alpha_surfaces.last_mut() {
          if let Some(rows) = self.surface_rows.last() {
            if width != 0 && !active_dirty.is_empty() {
              let max_h = alpha_buf.len().min(mask.len()) / width;
              let y0 = active_dirty.y0.min(max_h).min(rows.len());
              let y1 = active_dirty.y1.saturating_add(1).min(max_h).min(rows.len());
              for y in y0..y1 {
                let bounds = rows[y];
                if bounds.is_empty() {
                  continue;
                }
                let x0 = bounds.x0.min(width);
                let x1 = bounds.x1.saturating_add(1).min(width);
                if x0 < x1 {
                  let start = y * width + x0;
                  let end = y * width + x1;
                  if let (Some(dst_row), Some(mask_row)) = (alpha_buf.get_mut(start..end), mask.get(start..end)) {
                    crate::simd::alpha_multiply(dst_row, mask_row);
                  }
                }
              }
            }
          } else {
            crate::simd::alpha_multiply(alpha_buf, &mask);
          }
        }
        self.state.put_u8(mask);
      }
    }
  }

  fn apply_mask(&mut self, geometry: crate::renderer::frame::Geometry<'_>, mode: u8, inverted: bool, opacity: u8, first: bool, last: bool) {
    if self.active_is_alpha() {
      self.apply_mask_alpha(geometry, mode, inverted, opacity, first, last);
      return;
    }
    self.solid_repeat.reset();
    let len = self.width.saturating_mul(self.height);
    let active_dirty = self.surface_dirty.last().copied().unwrap_or_else(DirtyBox::empty);
    if active_dirty.is_empty() && !self.surface_dirty.is_empty() {
      if last {
        if let Some(mask) = self.mask_accumulator.take() {
          self.state.put_u8(mask);
        }
      }
      return;
    }
    // A single mask needs no accumulator: its final factor is just its
    // coverage (add/intersect/difference) or inverse coverage (subtract),
    // after inversion and opacity. Restrict modulation to the active
    // layer's tracked row spans instead of scanning the full canvas. Small
    // animated masks on a 720px surface otherwise spend most of the frame
    // initializing, combining, and applying three full-size mask planes.
    if first && last {
      if let Some((rx0, ry0, rx1, ry1)) = extract_int_rect(&geometry, self.width, self.height) {
        let mut active_rows = self.surface_rows.pop();
        let width = self.width;
        let height = self.height;
        modulate_single_mask_rect(self.active(), width, height, active_rows.as_deref_mut(), active_dirty, rx0, ry0, rx1, ry1, mode, inverted, opacity);
        if let Some(rows) = active_rows {
          self.surface_rows.push(rows);
        }
        return;
      }
      let mut active_rows = self.surface_rows.pop();
      if let Some(rows) = active_rows.as_deref_mut() {
        if geometry.raster_mode.unwrap_or_else(|| mode_s_wins(geometry.raw_contours(), len)) {
          let mut cells = self.state.take_cells(self.width, self.height);
          cells.reset();
          cells.fill_contours(geometry.raw_contours());
          let width = self.width;
          let antialias = self.antialias;
          modulate_single_mask_spans(self.active(), &mut cells, width, rows, mode, inverted, opacity, antialias);
          self.state.put_cells(cells);
          if let Some(rows) = active_rows {
            self.surface_rows.push(rows);
          }
          return;
        }
      }
      let mut coverage = if let Some(rows) = active_rows.as_deref() {
        let mut coverage = self.state.take_u8_uninit(len);
        clear_mask_rows(&mut coverage, self.width, rows, active_dirty);
        coverage
      } else {
        self.state.take_u8(len, 0)
      };
      let width = self.width;
      self.rasterize_mask_coverage(&geometry, &mut coverage);
      if let Some(rows) = active_rows {
        modulate_single_mask_rows(self.active(), &mut coverage, width, &rows, active_dirty, mode, inverted, opacity);
        self.surface_rows.push(rows);
      } else {
        prepare_single_mask(&mut coverage, mode, inverted, opacity);
        modulate(self.active(), &coverage);
      }
      self.state.put_u8(coverage);
      return;
    }
    let width = self.width;
    self.accumulate_mask_step(&geometry, mode, inverted, opacity, first, active_dirty);
    if last {
      if let Some(mask) = self.mask_accumulator.take() {
        if let Some(rows) = self.surface_rows.pop() {
          modulate_mask_rows(self.active(), &mask, width, &rows, active_dirty);
          self.surface_rows.push(rows);
        } else {
          modulate(self.active(), &mask);
        }
        self.state.put_u8(mask);
      }
    }
  }
}

#[inline(never)]
fn fill_mask_rows(mask: &mut [u8], width: usize, rows: &[RowBounds], dirty: DirtyBox, value: u8) {
  if width == 0 || dirty.is_empty() {
    return;
  }
  let height = mask.len() / width;
  let y0 = dirty.y0.min(height).min(rows.len());
  let y1 = dirty.y1.saturating_add(1).min(height).min(rows.len());
  for y in y0..y1 {
    let bounds = rows[y];
    if bounds.is_empty() {
      continue;
    }
    let x0 = bounds.x0.min(width);
    let x1 = bounds.x1.saturating_add(1).min(width);
    if x0 < x1 {
      if let Some(row) = mask.get_mut(y * width + x0..y * width + x1) {
        row.fill(value);
      }
    }
  }
}

fn clear_mask_rows(mask: &mut [u8], width: usize, rows: &[RowBounds], dirty: DirtyBox) {
  fill_mask_rows(mask, width, rows, dirty, 0);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn combine_mask_rows(acc: &mut [u8], cov: &[u8], width: usize, rows: &[RowBounds], dirty: DirtyBox, mode: u8, inverted: bool, opacity: u8) {
  if width == 0 || dirty.is_empty() {
    return;
  }
  let height = acc.len().min(cov.len()) / width;
  let y0 = dirty.y0.min(height).min(rows.len());
  let y1 = dirty.y1.saturating_add(1).min(height).min(rows.len());
  for y in y0..y1 {
    let bounds = rows[y];
    if bounds.is_empty() {
      continue;
    }
    let x0 = bounds.x0.min(width);
    let x1 = bounds.x1.saturating_add(1).min(width);
    if x0 < x1 {
      let start = y * width + x0;
      let end = y * width + x1;
      if let (Some(acc_row), Some(cov_row)) = (acc.get_mut(start..end), cov.get(start..end)) {
        crate::simd::alpha_mask_combine(acc_row, cov_row, mode, inverted, opacity);
      }
    }
  }
}

#[inline(never)]
fn modulate_mask_rows(pixels: &mut [u32], mask: &[u8], width: usize, rows: &[RowBounds], dirty: DirtyBox) {
  if width == 0 || dirty.is_empty() {
    return;
  }
  let height = pixels.len().min(mask.len()) / width;
  let y0 = dirty.y0.min(height).min(rows.len());
  let y1 = dirty.y1.saturating_add(1).min(height).min(rows.len());
  for y in y0..y1 {
    let bounds = rows[y];
    if bounds.is_empty() {
      continue;
    }
    let x0 = bounds.x0.min(width);
    let x1 = bounds.x1.saturating_add(1).min(width);
    if x0 < x1 {
      let start = y * width + x0;
      let end = y * width + x1;
      if let (Some(px_row), Some(mask_row)) = (pixels.get_mut(start..end), mask.get(start..end)) {
        modulate(px_row, mask_row);
      }
    }
  }
}

fn prepare_single_mask(mask: &mut [u8], mode: u8, inverted: bool, opacity: u8) {
  if mode != b's' && !inverted && opacity == 255 {
    return;
  }
  for sample in mask {
    *sample = single_mask_factor(*sample, mode, inverted, opacity);
  }
}

/// Detects a single closed, axis-aligned integer-coordinate rectangle contour
/// (with zero translation), returning `(rx0, ry0, rx1, ry1)` clamped to
/// `[0..=width] × [0..=height]`. Every pixel inside has exact coverage 255 and
/// every pixel outside has exact coverage 0, bypassing rasterization and mask
/// plane allocation completely.
fn extract_int_rect(geometry: &Geometry<'_>, width: usize, height: usize) -> Option<(usize, usize, usize, usize)> {
  let tr = geometry.raw_translation();
  if tr.x != 0.0 || tr.y != 0.0 {
    return None;
  }
  let [contour] = geometry.raw_contours() else {
    return None;
  };
  let mut pts = contour.points.as_slice();
  if pts.len() == 5 && pts[4].x == pts[0].x && pts[4].y == pts[0].y {
    pts = &pts[..4];
  }
  if pts.len() != 4 {
    return None;
  }
  let (p0, p1, p2, p3) = (pts[0], pts[1], pts[2], pts[3]);
  let horiz_first = p0.y == p1.y && p1.x == p2.x && p2.y == p3.y && p3.x == p0.x;
  let vert_first = p0.x == p1.x && p1.y == p2.y && p2.x == p3.x && p3.y == p0.y;
  if !horiz_first && !vert_first {
    return None;
  }
  let x0 = p0.x.min(p2.x);
  let x1 = p0.x.max(p2.x);
  let y0 = p0.y.min(p2.y);
  let y1 = p0.y.max(p2.y);
  if !(x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite()) {
    return None;
  }
  if x0 != x0.floor() || x1 != x1.floor() || y0 != y0.floor() || y1 != y1.floor() {
    return None;
  }
  let wf = width as f32;
  let hf = height as f32;
  Some((
    x0.clamp(0.0, wf) as usize,
    y0.clamp(0.0, hf) as usize,
    x1.clamp(0.0, wf) as usize,
    y1.clamp(0.0, hf) as usize,
  ))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn modulate_single_mask_rect(
  pixels: &mut [u32],
  width: usize,
  height: usize,
  rows: Option<&mut [RowBounds]>,
  dirty: DirtyBox,
  rx0: usize,
  ry0: usize,
  rx1: usize,
  ry1: usize,
  mode: u8,
  inverted: bool,
  opacity: u8,
) {
  if width == 0 || height == 0 {
    return;
  }
  let outside = single_mask_factor(0, mode, inverted, opacity);
  let inside = single_mask_factor(255, mode, inverted, opacity);
  let empty_rect = rx0 >= rx1 || ry0 >= ry1;
  let max_h = height.min(pixels.len() / width);
  if let Some(rows) = rows {
    if dirty.is_empty() {
      return;
    }
    let y0 = dirty.y0.min(max_h).min(rows.len());
    let y1 = dirty.y1.saturating_add(1).min(max_h).min(rows.len());
    for (off, bounds) in rows[y0..y1].iter_mut().enumerate() {
      let y = y0 + off;
      if bounds.is_empty() {
        continue;
      }
      let row_x0 = bounds.x0.min(width);
      let row_x1 = bounds.x1.saturating_add(1).min(width);
      if row_x0 >= row_x1 {
        continue;
      }
      if empty_rect || y < ry0 || y >= ry1 {
        modulate_uniform_range(pixels, width, y, row_x0, row_x1, outside);
        if outside == 0 {
          *bounds = RowBounds::empty();
        }
        continue;
      }
      let ix0 = row_x0.max(rx0);
      let ix1 = row_x1.min(rx1);
      if ix0 >= ix1 {
        modulate_uniform_range(pixels, width, y, row_x0, row_x1, outside);
        if outside == 0 {
          *bounds = RowBounds::empty();
        }
        continue;
      }
      if row_x0 < ix0 {
        modulate_uniform_range(pixels, width, y, row_x0, ix0, outside);
      }
      modulate_uniform_range(pixels, width, y, ix0, ix1, inside);
      if ix1 < row_x1 {
        modulate_uniform_range(pixels, width, y, ix1, row_x1, outside);
      }
      if outside == 0 {
        *bounds = if inside != 0 { RowBounds { x0: ix0, x1: ix1 - 1 } } else { RowBounds::empty() };
      }
    }
    return;
  }
  for y in 0..max_h {
    if empty_rect || y < ry0 || y >= ry1 {
      modulate_uniform_range(pixels, width, y, 0, width, outside);
    } else {
      if rx0 > 0 {
        modulate_uniform_range(pixels, width, y, 0, rx0, outside);
      }
      modulate_uniform_range(pixels, width, y, rx0, rx1, inside);
      if rx1 < width {
        modulate_uniform_range(pixels, width, y, rx1, width, outside);
      }
    }
  }
}

#[inline]
fn single_mask_factor(sample: u8, mode: u8, inverted: bool, opacity: u8) -> u8 {
  let contribution = if inverted { 255 - u32::from(sample) } else { u32::from(sample) };
  let contribution = (contribution * u32::from(opacity) + 127) / 255;
  if mode == b's' {
    (255 - contribution) as u8
  } else {
    contribution as u8
  }
}

#[inline(never)]
fn modulate_single_mask_spans(pixels: &mut [u32], cells: &mut super::cells::CellRaster, width: usize, rows: &mut [RowBounds], mode: u8, inverted: bool, opacity: u8, antialias: bool) {
  if width == 0 {
    return;
  }
  let outside = single_mask_factor(0, mode, inverted, opacity);
  let mut cursor_y = usize::MAX;
  let mut cursor = 0usize;
  let mut kept_x0 = usize::MAX;
  let mut kept_x1 = 0usize;
  cells.sweep_span_rows(FillRule::NonZero, antialias, |y, span| {
    let Some(&bounds) = rows.get(y) else {
      return;
    };
    if bounds.is_empty() {
      return;
    }
    let row_x0 = bounds.x0.min(width);
    let row_x1 = bounds.x1.saturating_add(1).min(width);
    if row_x0 >= row_x1 {
      return;
    }
    if cursor_y != y {
      cursor_y = y;
      cursor = row_x0;
      kept_x0 = usize::MAX;
      kept_x1 = 0;
    }
    if let Some((span_x0, span_len, coverage)) = span {
      let span_x1 = span_x0.saturating_add(span_len).min(row_x1);
      let span_x0 = span_x0.max(row_x0).min(span_x1);
      if cursor < span_x0 {
        modulate_uniform_range(pixels, width, y, cursor, span_x0, outside);
      }
      let paint_x0 = cursor.max(span_x0);
      if paint_x0 < span_x1 {
        let factor = single_mask_factor(coverage, mode, inverted, opacity);
        modulate_uniform_range(pixels, width, y, paint_x0, span_x1, factor);
        if factor != 0 {
          kept_x0 = kept_x0.min(paint_x0);
          kept_x1 = kept_x1.max(span_x1);
        }
        cursor = span_x1;
      }
    } else {
      if cursor < row_x1 {
        modulate_uniform_range(pixels, width, y, cursor, row_x1, outside);
      }
      if outside == 0 {
        if let Some(bounds) = rows.get_mut(y) {
          *bounds = if kept_x0 < kept_x1 { RowBounds { x0: kept_x0, x1: kept_x1 - 1 } } else { RowBounds::empty() };
        }
      }
      cursor_y = usize::MAX;
    }
  });
}

#[inline(never)]
fn modulate_uniform_range(pixels: &mut [u32], width: usize, y: usize, x0: usize, x1: usize, factor: u8) {
  if x0 >= x1 || factor == 255 {
    return;
  }
  let lo = y.saturating_mul(width).saturating_add(x0);
  let hi = y.saturating_mul(width).saturating_add(x1);
  let Some(span) = pixels.get_mut(lo..hi) else {
    return;
  };
  if factor == 0 {
    crate::simd::fill_u32_fast(span, 0);
    return;
  }
  let f = u32::from(factor);
  for pixel in span {
    let p = *pixel;
    if p != 0 {
      *pixel = crate::simd::div255_round_pair(p & 0x00ff_00ff, f) | crate::simd::div255_round_pair_hi((p >> 8) & 0x00ff_00ff, f);
    }
  }
}

#[inline(never)]
fn modulate_single_mask_rows(pixels: &mut [u32], mask: &mut [u8], width: usize, rows: &[RowBounds], dirty: DirtyBox, mode: u8, inverted: bool, opacity: u8) {
  if width == 0 || dirty.is_empty() {
    return;
  }
  let height = pixels.len().min(mask.len()) / width;
  let y0 = dirty.y0.min(height).min(rows.len());
  let y1 = dirty.y1.saturating_add(1).min(height).min(rows.len());
  for y in y0..y1 {
    let bounds = rows[y];
    if bounds.is_empty() {
      continue;
    }
    let x0 = bounds.x0.min(width);
    let x1 = bounds.x1.saturating_add(1).min(width);
    if x0 >= x1 {
      continue;
    }
    let start = y * width + x0;
    let end = y * width + x1;
    if let Some(mask_row) = mask.get_mut(start..end) {
      prepare_single_mask(mask_row, mode, inverted, opacity);
    }
    if let (Some(pixel_row), Some(mask_row)) = (pixels.get_mut(start..end), mask.get(start..end)) {
      modulate(pixel_row, mask_row);
    }
  }
}

#[inline(never)]
fn modulate_uniform_range_u8(alpha: &mut [u8], width: usize, y: usize, x0: usize, x1: usize, factor: u8) {
  if x0 >= x1 || factor == 255 {
    return;
  }
  let lo = y.saturating_mul(width).saturating_add(x0);
  let hi = y.saturating_mul(width).saturating_add(x1);
  let Some(span) = alpha.get_mut(lo..hi) else {
    return;
  };
  if factor == 0 {
    span.fill(0);
    return;
  }
  let f = u32::from(factor);
  for sample in span {
    let s = u32::from(*sample);
    if s != 0 {
      *sample = ((s * f + 127) / 255) as u8;
    }
  }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn modulate_single_mask_rect_u8(
  alpha: &mut [u8],
  width: usize,
  height: usize,
  rows: Option<&mut [RowBounds]>,
  dirty: DirtyBox,
  rx0: usize,
  ry0: usize,
  rx1: usize,
  ry1: usize,
  mode: u8,
  inverted: bool,
  opacity: u8,
) {
  if width == 0 || height == 0 {
    return;
  }
  let outside = single_mask_factor(0, mode, inverted, opacity);
  let inside = single_mask_factor(255, mode, inverted, opacity);
  let empty_rect = rx0 >= rx1 || ry0 >= ry1;
  let max_h = height.min(alpha.len() / width);
  if let Some(rows) = rows {
    if dirty.is_empty() {
      return;
    }
    let y0 = dirty.y0.min(max_h).min(rows.len());
    let y1 = dirty.y1.saturating_add(1).min(max_h).min(rows.len());
    for (off, bounds) in rows[y0..y1].iter_mut().enumerate() {
      let y = y0 + off;
      if bounds.is_empty() {
        continue;
      }
      let row_x0 = bounds.x0.min(width);
      let row_x1 = bounds.x1.saturating_add(1).min(width);
      if row_x0 >= row_x1 {
        continue;
      }
      if empty_rect || y < ry0 || y >= ry1 {
        modulate_uniform_range_u8(alpha, width, y, row_x0, row_x1, outside);
        if outside == 0 {
          *bounds = RowBounds::empty();
        }
        continue;
      }
      let ix0 = row_x0.max(rx0);
      let ix1 = row_x1.min(rx1);
      if ix0 >= ix1 {
        modulate_uniform_range_u8(alpha, width, y, row_x0, row_x1, outside);
        if outside == 0 {
          *bounds = RowBounds::empty();
        }
        continue;
      }
      if row_x0 < ix0 {
        modulate_uniform_range_u8(alpha, width, y, row_x0, ix0, outside);
      }
      modulate_uniform_range_u8(alpha, width, y, ix0, ix1, inside);
      if ix1 < row_x1 {
        modulate_uniform_range_u8(alpha, width, y, ix1, row_x1, outside);
      }
      if outside == 0 {
        *bounds = if inside != 0 { RowBounds { x0: ix0, x1: ix1 - 1 } } else { RowBounds::empty() };
      }
    }
    return;
  }
  for y in 0..max_h {
    if empty_rect || y < ry0 || y >= ry1 {
      modulate_uniform_range_u8(alpha, width, y, 0, width, outside);
    } else {
      if rx0 > 0 {
        modulate_uniform_range_u8(alpha, width, y, 0, rx0, outside);
      }
      modulate_uniform_range_u8(alpha, width, y, rx0, rx1, inside);
      if rx1 < width {
        modulate_uniform_range_u8(alpha, width, y, rx1, width, outside);
      }
    }
  }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn modulate_single_mask_spans_u8(alpha: &mut [u8], cells: &mut super::cells::CellRaster, width: usize, rows: &mut [RowBounds], mode: u8, inverted: bool, opacity: u8, antialias: bool) {
  if width == 0 {
    return;
  }
  let outside = single_mask_factor(0, mode, inverted, opacity);
  let mut cursor_y = usize::MAX;
  let mut cursor = 0usize;
  let mut kept_x0 = usize::MAX;
  let mut kept_x1 = 0usize;
  cells.sweep_span_rows(FillRule::NonZero, antialias, |y, span| {
    let Some(&bounds) = rows.get(y) else {
      return;
    };
    if bounds.is_empty() {
      return;
    }
    let row_x0 = bounds.x0.min(width);
    let row_x1 = bounds.x1.saturating_add(1).min(width);
    if row_x0 >= row_x1 {
      return;
    }
    if cursor_y != y {
      cursor_y = y;
      cursor = row_x0;
      kept_x0 = usize::MAX;
      kept_x1 = 0;
    }
    if let Some((span_x0, span_len, coverage)) = span {
      let span_x1 = span_x0.saturating_add(span_len).min(row_x1);
      let span_x0 = span_x0.max(row_x0).min(span_x1);
      if cursor < span_x0 {
        modulate_uniform_range_u8(alpha, width, y, cursor, span_x0, outside);
      }
      let paint_x0 = cursor.max(span_x0);
      if paint_x0 < span_x1 {
        let factor = single_mask_factor(coverage, mode, inverted, opacity);
        modulate_uniform_range_u8(alpha, width, y, paint_x0, span_x1, factor);
        if factor != 0 {
          kept_x0 = kept_x0.min(paint_x0);
          kept_x1 = kept_x1.max(span_x1);
        }
        cursor = span_x1;
      }
    } else {
      if cursor < row_x1 {
        modulate_uniform_range_u8(alpha, width, y, cursor, row_x1, outside);
      }
      if outside == 0 {
        if let Some(bounds) = rows.get_mut(y) {
          *bounds = if kept_x0 < kept_x1 { RowBounds { x0: kept_x0, x1: kept_x1 - 1 } } else { RowBounds::empty() };
        }
      }
      cursor_y = usize::MAX;
    }
  });
}

#[inline(never)]
fn modulate_single_mask_rows_u8(alpha: &mut [u8], mask: &mut [u8], width: usize, rows: &[RowBounds], dirty: DirtyBox, mode: u8, inverted: bool, opacity: u8) {
  if width == 0 || dirty.is_empty() {
    return;
  }
  let height = alpha.len().min(mask.len()) / width;
  let y0 = dirty.y0.min(height).min(rows.len());
  let y1 = dirty.y1.saturating_add(1).min(height).min(rows.len());
  for y in y0..y1 {
    let bounds = rows[y];
    if bounds.is_empty() {
      continue;
    }
    let x0 = bounds.x0.min(width);
    let x1 = bounds.x1.saturating_add(1).min(width);
    if x0 >= x1 {
      continue;
    }
    let start = y * width + x0;
    let end = y * width + x1;
    if let Some(mask_row) = mask.get_mut(start..end) {
      prepare_single_mask(mask_row, mode, inverted, opacity);
    }
    if let (Some(alpha_row), Some(mask_row)) = (alpha.get_mut(start..end), mask.get(start..end)) {
      crate::simd::alpha_multiply(alpha_row, mask_row);
    }
  }
}

fn alpha_color(mut color: crate::math::Color, alpha_only: bool) -> crate::math::Color {
  if alpha_only {
    color.r = 0.0;
    color.g = 0.0;
    color.b = 0.0;
  }
  color
}

fn paint_is_retained(cache: &CovCache, key: u128, paint: Paint<'_>, alpha_only: bool) -> bool {
  if cache.contains_coverage(key) {
    return true;
  }
  let Paint::Gradient(gradient) = paint else {
    return false;
  };
  if !alpha_only {
    return cache.contains(gradient.source_key);
  }
  if gradient.lut.uniform_alpha().is_some() {
    false
  } else {
    cache.contains(gradient.source_key ^ (1u128 << 127))
  }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fill_gradient_alpha_only<const TRACK_ROWS: bool>(
  canvas: &mut Canvas<'_>,
  cache: &mut CovCache,
  key: u128,
  contours: &[crate::geometry::Contour],
  translation: crate::renderer::frame::Point,
  gradient: &GradientPaint,
  map: &GradientMap,
) {
  if let Some(first_alpha) = gradient.lut.uniform_alpha() {
    let color = crate::math::Color {
      r: 0.0,
      g: 0.0,
      b: 0.0,
      a: f32::from(first_alpha) / 255.0 * f32::from(gradient.alpha) / 255.0,
    };
    canvas.fill_translated::<TRACK_ROWS>(cache, key, contours, translation, fill_rule(gradient.rule), color, 1.0);
    return;
  }

  let mut alpha_lut = [0u32; crate::renderer::frame::GRADIENT_LUT_SIZE];
  let plane_key = if gradient.alpha < 255 {
    let k = u32::from(gradient.alpha);
    for (out, &pixel) in alpha_lut.iter_mut().zip(gradient.lut.iter()) {
      *out = ((pixel >> 24) * k / 255) << 24;
    }
    gradient.source_key ^ (1u128 << 127) ^ (u128::from(gradient.alpha) << 32)
  } else {
    for (out, &pixel) in alpha_lut.iter_mut().zip(gradient.lut.iter()) {
      *out = pixel & 0xff00_0000;
    }
    gradient.source_key ^ (1u128 << 127)
  };
  canvas.fill_gradient_translated::<TRACK_ROWS>(cache, key, plane_key, contours, translation, fill_rule(gradient.rule), &alpha_lut, map);
}

fn fill_gradient<const TRACK_ROWS: bool>(
  canvas: &mut Canvas<'_>,
  cache: &mut CovCache,
  key: u128,
  contours: &[crate::geometry::Contour],
  translation: crate::renderer::frame::Point,
  gradient: &GradientPaint,
  map: &GradientMap,
  alpha_only: bool,
) {
  if alpha_only {
    fill_gradient_alpha_only::<TRACK_ROWS>(canvas, cache, key, contours, translation, gradient, map);
    return;
  }
  if gradient.alpha < 255 {
    canvas.fill_gradient_translated_alpha::<TRACK_ROWS>(cache, key, gradient.source_key, contours, translation, fill_rule(gradient.rule), &gradient.lut, map, gradient.alpha);
    return;
  }
  canvas.fill_gradient_translated_with_metadata::<TRACK_ROWS>(
    cache,
    key,
    gradient.source_key,
    contours,
    translation,
    fill_rule(gradient.rule),
    &gradient.lut,
    map,
    gradient.lut.is_opaque(),
  );
}

impl FrameRenderer for CPURenderer {
  fn save_layer(&mut self) {
    self.solid_repeat.reset();
    let depth = self.state.surface_kinds.len();
    let can_direct = if self.active_is_alpha() {
      // Alpha8 matte target: the destination of the upcoming `Composite::Matte`
      // is the RGBA surface directly beneath the top Alpha8 matte source.
      if depth == 1 {
        !self.bitmap_dirty && self.bitmap.is_some()
      } else {
        self.state.surface_kinds[depth - 2] != SurfaceKind::Alpha && self.surface_dirty[depth - 2].is_empty()
      }
    } else if !self.comp_has_luma_matte() {
      // Without luma mattes, `save_layer()` is guaranteed to end with
      // `Composite::Over`; when the active RGBA destination is clean, draw
      // directly into it with zero offscreen allocation or copy.
      if depth == 0 {
        !self.bitmap_dirty && self.bitmap.is_some()
      } else {
        self.surface_dirty[depth - 1].is_empty()
      }
    } else {
      false
    };
    let rows = self.take_row_bounds();
    if can_direct {
      self.state.surface_kinds.push(SurfaceKind::Direct);
      self.surface_dirty.push(DirtyBox::empty());
      self.surface_rows.push(rows);
      return;
    }
    let layer = self.state.take_surface_u32(self.width.saturating_mul(self.height));
    self.surfaces.push(layer);
    self.state.surface_kinds.push(SurfaceKind::Rgba);
    self.surface_dirty.push(DirtyBox::empty());
    self.surface_rows.push(rows);
  }

  fn save_alpha_layer(&mut self) {
    self.solid_repeat.reset();
    let layer = self.state.take_surface_u8(self.width.saturating_mul(self.height));
    let rows = self.take_row_bounds();
    self.state.alpha_surfaces.push(layer);
    self.state.surface_kinds.push(SurfaceKind::Alpha);
    self.surface_dirty.push(DirtyBox::empty());
    self.surface_rows.push(rows);
  }

  fn draw(&mut self, geometry: Geometry<'_>, paint: Paint<'_>) {
    self.draw(geometry, paint);
  }

  fn apply_mask(&mut self, geometry: Geometry<'_>, mode: u8, inverted: bool, opacity: u8, first: bool, last: bool) {
    self.apply_mask(geometry, mode, inverted, opacity, first, last);
  }

  fn end_layer(&mut self, composite: Composite) {
    self.end_layer(composite);
  }

  fn retains_geometry(&self, cache_key: u128) -> bool {
    if self.active_is_alpha() {
      self.state.cov_cache.contains_coverage(cache_key)
    } else {
      self.state.cov_cache.contains(cache_key)
    }
  }

  fn retention_token(&self) -> u64 {
    self.state.cov_cache.retention_token(self.active_is_alpha() || self.alpha_only)
  }
}

#[inline(never)]
fn composite_over_rows(destination: &mut [u32], source: &[u32], width: usize, rows: &[RowBounds], bounds: DirtyBox, opacity: u8) {
  if bounds.is_empty() || width == 0 {
    return;
  }
  let height = destination.len().min(source.len()) / width;
  let y0 = bounds.y0.min(height).min(rows.len());
  let y1 = bounds.y1.saturating_add(1).min(height).min(rows.len());
  #[cfg(target_arch = "aarch64")]
  {
    crate::simd::composite_over_rows_ro_hoisted(destination, source, width, rows, y0, y1, opacity);
    return;
  }
  #[cfg(target_arch = "x86_64")]
  if crate::simd::use_avx2() {
    crate::simd::composite_over_rows_ro_hoisted(destination, source, width, rows, y0, y1, opacity);
    return;
  }
  #[cfg(not(target_arch = "aarch64"))]
  for y in y0..y1 {
    let row_bounds = rows[y];
    if row_bounds.is_empty() {
      continue;
    }
    let x0 = row_bounds.x0.min(width);
    let x1 = row_bounds.x1.saturating_add(1).min(width);
    if x0 >= x1 {
      continue;
    }
    let row = y * width;
    crate::simd::composite_over_span(&mut destination[row + x0..row + x1], &source[row + x0..row + x1], u32::from(opacity));
  }
}

/// Composites dirty rows of `source` into `destination` and immediately zeroes
/// each dirty `source` row while it is still hot in L1D cache, eliminating the
/// second full-surface pass (`put_surface_u32`) before pooling.
#[inline(never)]
fn composite_over_rows_and_clear(destination: &mut [u32], source: &mut [u32], width: usize, rows: &[RowBounds], bounds: DirtyBox, opacity: u8) {
  if width == 0 {
    return;
  }
  let src_height = source.len() / width;
  let dst_height = destination.len() / width;
  let comp_y0 = if bounds.is_empty() { usize::MAX } else { bounds.y0.min(dst_height).min(src_height) };
  let comp_y1 = if bounds.is_empty() { 0 } else { bounds.y1.saturating_add(1).min(dst_height).min(src_height) };
  #[cfg(target_arch = "aarch64")]
  {
    crate::simd::composite_over_rows_hoisted::<true>(destination, source, width, rows, comp_y0, comp_y1, opacity);
    return;
  }
  #[cfg(target_arch = "x86_64")]
  if crate::simd::use_avx2() {
    crate::simd::composite_over_rows_hoisted::<true>(destination, source, width, rows, comp_y0, comp_y1, opacity);
    return;
  }
  #[cfg(not(target_arch = "aarch64"))]
  for (y, &row_bounds) in rows.iter().take(src_height).enumerate() {
    if row_bounds.is_empty() {
      continue;
    }
    let x0 = row_bounds.x0.min(width);
    let x1 = row_bounds.x1.saturating_add(1).min(width);
    if x0 >= x1 {
      continue;
    }
    let row = y * width;
    let lo = row + x0;
    let hi = row + x1;
    let Some(src_row) = source.get_mut(lo..hi) else {
      continue;
    };
    if opacity != 0 && y >= comp_y0 && y < comp_y1 {
      if let Some(dst_row) = destination.get_mut(lo..hi) {
        crate::simd::composite_over_span(dst_row, src_row, u32::from(opacity));
      }
    }
    crate::simd::fill_u32_fast(src_row, 0);
  }
}

/// Clears dirty rows of `pixels` within `bounds.y0..=bounds.y1`.
#[inline(never)]
fn clear_rows_u32(pixels: &mut [u32], width: usize, rows: &[RowBounds], bounds: DirtyBox) {
  if bounds.is_empty() || width == 0 {
    return;
  }
  let height = pixels.len() / width;
  let y0 = bounds.y0.min(height).min(rows.len());
  let y1 = bounds.y1.saturating_add(1).min(height).min(rows.len());
  for y in y0..y1 {
    let row_bounds = rows[y];
    if row_bounds.is_empty() {
      continue;
    }
    let x0 = row_bounds.x0.min(width);
    let x1 = row_bounds.x1.saturating_add(1).min(width);
    if x0 < x1 {
      crate::simd::fill_u32_fast(&mut pixels[y * width + x0..y * width + x1], 0);
    }
  }
}

/// Scales premultiplied RGBA pixels in-place by `opacity` (`1..=254`) across
/// the tracked dirty row spans. Used when ending a zero-copy `Direct` layer.
#[inline(never)]
fn scale_rows_in_place(pixels: &mut [u32], width: usize, rows: &[RowBounds], bounds: DirtyBox, opacity: u8) {
  if bounds.is_empty() || width == 0 || opacity == 255 {
    return;
  }
  if opacity == 0 {
    clear_rows_u32(pixels, width, rows, bounds);
    return;
  }
  let height = pixels.len() / width;
  let y0 = bounds.y0.min(height).min(rows.len());
  let y1 = bounds.y1.saturating_add(1).min(height).min(rows.len());
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    unsafe {
      scale_rows_in_place_neon(pixels, width, rows, y0, y1, opacity);
    }
    return;
  }
  #[cfg(target_arch = "x86_64")]
  {
    if crate::simd::use_avx512() {
      // SAFETY: `use_avx512()` verified AVX2 + AVX-512F/BW/DQ/VL support.
      unsafe {
        scale_rows_in_place_avx512(pixels, width, rows, y0, y1, opacity);
      }
      return;
    }
    if crate::simd::use_avx2() {
      // SAFETY: `use_avx2()` verified AVX2 support.
      unsafe {
        scale_rows_in_place_avx2(pixels, width, rows, y0, y1, opacity);
      }
      return;
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    scale_rows_in_place_wasm(pixels, width, rows, y0, y1, opacity);
    return;
  }
  #[cfg(target_arch = "arm")]
  if arm32_has_neon() {
    // SAFETY: `arm32_has_neon()` verified `HWCAP_NEON` via `getauxval(AT_HWCAP)`.
    unsafe {
      scale_rows_in_place_arm32_neon(pixels, width, rows, y0, y1, opacity);
    }
    return;
  }
  #[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
  {
    let op = u32::from(opacity);
    for y in y0..y1 {
      let row_bounds = rows[y];
      if row_bounds.is_empty() {
        continue;
      }
      let x0 = row_bounds.x0.min(width);
      let x1 = row_bounds.x1.saturating_add(1).min(width);
      if x0 < x1 {
        for px in &mut pixels[y * width + x0..y * width + x1] {
          let p = *px;
          if p != 0 {
            *px = crate::simd::div255_round_pair(p & 0x00ff_00ff, op) | crate::simd::div255_round_pair_hi((p >> 8) & 0x00ff_00ff, op);
          }
        }
      }
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
/// # Safety
///
/// The running CPU must support AVX2 + AVX-512F/BW/DQ/VL (callers check `crate::simd::use_avx512()`). All
/// memory accesses are bounded internally (rows are clamped to `pixels.len() / width`, columns to `width`), so there is no memory
/// precondition.
unsafe fn scale_rows_in_place_avx512(pixels: &mut [u32], width: usize, rows: &[RowBounds], y0: usize, y1: usize, opacity: u8) {
  use core::arch::x86_64::{
    _mm256_castsi256_si128, _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_mullo_epi16, _mm256_packus_epi16, _mm256_permute4x64_epi64,
    _mm256_set1_epi16, _mm256_storeu_si256, _mm256_testz_si256, _mm512_castsi256_si512, _mm512_castsi512_si256, _mm512_cvtepu8_epi16, _mm512_cvtusepi16_epi8,
    _mm512_extracti64x4_epi64, _mm512_inserti64x4, _mm512_loadu_si512, _mm512_mullo_epi16, _mm512_set1_epi16, _mm512_storeu_si512, _mm512_test_epi32_mask,
  };
  let op = u32::from(opacity);
  let op_q = _mm512_set1_epi16(i16::from(opacity));
  let op_q256 = _mm256_set1_epi16(i16::from(opacity));
  let c127_512 = _mm512_set1_epi16(127);
  let c8081_512 = _mm512_set1_epi16(0x8081u16 as i16);
  let c127_256 = _mm256_set1_epi16(127);
  let c8081_256 = _mm256_set1_epi16(0x8081u16 as i16);
  // Re-clamp locally (the dispatcher already does this) so the raw-pointer loop below is in
  // bounds for ANY `y1`: `y < y1 <= pixels.len() / width` and `x1 <= width` => `y * width + x1 <= pixels.len()`.
  let y1 = y1.min(pixels.len() / width.max(1));
  let base = pixels.as_mut_ptr();
  // SAFETY: `y < y1 <= pixels.len() / width` (re-clamped above) and `x0 < x1 <= width` give
  // `y * width + x1 <= pixels.len()`, so every load/store below stays in `pixels`.
  unsafe {
    for y in y0..y1 {
      let row_bounds = rows[y];
      if row_bounds.is_empty() {
        continue;
      }
      let x0 = row_bounds.x0.min(width);
      let x1 = row_bounds.x1.saturating_add(1).min(width);
      if x0 >= x1 {
        continue;
      }
      let mut ptr = base.add(y * width + x0);
      let mut rem = x1 - x0;
      while rem >= 16 {
        let v = _mm512_loadu_si512(ptr.cast());
        if _mm512_test_epi32_mask(v, v) != 0 {
          let lo = div255_round_m512(_mm512_mullo_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(v)), op_q), c127_512, c8081_512);
          let hi = div255_round_m512(_mm512_mullo_epi16(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(v)), op_q), c127_512, c8081_512);
          let packed = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm512_cvtusepi16_epi8(lo)), _mm512_cvtusepi16_epi8(hi));
          _mm512_storeu_si512(ptr.cast(), packed);
        }
        ptr = ptr.add(16);
        rem -= 16;
      }
      if rem >= 8 {
        let v = _mm256_loadu_si256(ptr.cast());
        if _mm256_testz_si256(v, v) == 0 {
          let lo = div255_round_m256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)), op_q256), c127_256, c8081_256);
          let hi = div255_round_m256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(v)), op_q256), c127_256, c8081_256);
          _mm256_storeu_si256(ptr.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(lo, hi)));
        }
        ptr = ptr.add(8);
        rem -= 8;
      }
      while rem > 0 {
        let p = *ptr;
        if p != 0 {
          *ptr = crate::simd::div255_round_pair(p & 0x00ff_00ff, op) | crate::simd::div255_round_pair_hi((p >> 8) & 0x00ff_00ff, op);
        }
        ptr = ptr.add(1);
        rem -= 1;
      }
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
///
/// The running CPU must support AVX2 (callers check `crate::simd::use_avx2()`). All memory accesses are
/// bounded internally (rows are clamped to `pixels.len() / width`, columns to `width`), so there is no memory precondition.
unsafe fn scale_rows_in_place_avx2(pixels: &mut [u32], width: usize, rows: &[RowBounds], y0: usize, y1: usize, opacity: u8) {
  use core::arch::x86_64::{
    _mm256_castsi256_si128, _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_mullo_epi16, _mm256_packus_epi16, _mm256_permute4x64_epi64,
    _mm256_set1_epi16, _mm256_storeu_si256, _mm256_testz_si256,
  };
  let op = u32::from(opacity);
  let op_q = _mm256_set1_epi16(i16::from(opacity));
  let c127 = _mm256_set1_epi16(127);
  let c8081 = _mm256_set1_epi16(0x8081u16 as i16);
  // Re-clamp locally (the dispatcher already does this) so the raw-pointer loop below is in
  // bounds for ANY `y1`: `y < y1 <= pixels.len() / width` and `x1 <= width` => `y * width + x1 <= pixels.len()`.
  let y1 = y1.min(pixels.len() / width.max(1));
  let base = pixels.as_mut_ptr();
  // SAFETY: `y < y1 <= pixels.len() / width` (re-clamped above) and `x0 < x1 <= width` give
  // `y * width + x1 <= pixels.len()`, so every load/store below stays in `pixels`.
  unsafe {
    for y in y0..y1 {
      let row_bounds = rows[y];
      if row_bounds.is_empty() {
        continue;
      }
      let x0 = row_bounds.x0.min(width);
      let x1 = row_bounds.x1.saturating_add(1).min(width);
      if x0 >= x1 {
        continue;
      }
      let mut ptr = base.add(y * width + x0);
      let mut rem = x1 - x0;
      while rem >= 8 {
        let v = _mm256_loadu_si256(ptr.cast());
        if _mm256_testz_si256(v, v) == 0 {
          let lo = div255_round_m256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)), op_q), c127, c8081);
          let hi = div255_round_m256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(v)), op_q), c127, c8081);
          _mm256_storeu_si256(ptr.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(lo, hi)));
        }
        ptr = ptr.add(8);
        rem -= 8;
      }
      while rem > 0 {
        let p = *ptr;
        if p != 0 {
          *ptr = crate::simd::div255_round_pair(p & 0x00ff_00ff, op) | crate::simd::div255_round_pair_hi((p >> 8) & 0x00ff_00ff, op);
        }
        ptr = ptr.add(1);
        rem -= 1;
      }
    }
  }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
/// # Safety
///
/// NEON must be available (architecturally mandatory on aarch64). All memory accesses are bounded
/// internally (rows are clamped to `pixels.len() / width`, columns to `width`), so there is no memory precondition.
unsafe fn scale_rows_in_place_neon(pixels: &mut [u32], width: usize, rows: &[RowBounds], y0: usize, y1: usize, opacity: u8) {
  use core::arch::aarch64::{vdupq_n_u8, vget_low_u8, vld1q_u32, vmaxvq_u32, vmull_high_u8, vmull_u8, vorrq_u32, vreinterpretq_u8_u32, vst1q_u8};
  let op = u32::from(opacity);
  let op_q = vdupq_n_u8(opacity);
  let op_d = vget_low_u8(op_q);
  // Re-clamp locally (the dispatcher already does this) so the raw-pointer loop below is in
  // bounds for ANY `y1`: `y < y1 <= pixels.len() / width` and `x1 <= width` => `y * width + x1 <= pixels.len()`.
  let y1 = y1.min(pixels.len() / width.max(1));
  let base = pixels.as_mut_ptr();
  // SAFETY: `y < y1 <= pixels.len() / width` (re-clamped above) and `x0 < x1 <= width` give
  // `y * width + x1 <= pixels.len()`, so every load/store below stays in `pixels`.
  unsafe {
    for y in y0..y1 {
      let row_bounds = rows[y];
      if row_bounds.is_empty() {
        continue;
      }
      let x0 = row_bounds.x0.min(width);
      let x1 = row_bounds.x1.saturating_add(1).min(width);
      if x0 >= x1 {
        continue;
      }
      let mut ptr = base.add(y * width + x0);
      let mut rem = x1 - x0;
      while rem >= 8 {
        let t0 = vld1q_u32(ptr);
        let t1 = vld1q_u32(ptr.add(4));
        if vmaxvq_u32(vorrq_u32(t0, t1)) != 0 {
          let t0_8 = vreinterpretq_u8_u32(t0);
          let t1_8 = vreinterpretq_u8_u32(t1);
          let sc0 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t0_8), op_d)), vmull_high_u8(t0_8, op_q));
          let sc1 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t1_8), op_d)), vmull_high_u8(t1_8, op_q));
          vst1q_u8(ptr.cast::<u8>(), sc0);
          vst1q_u8(ptr.add(4).cast::<u8>(), sc1);
        }
        ptr = ptr.add(8);
        rem -= 8;
      }
      while rem > 0 {
        let p = *ptr;
        if p != 0 {
          *ptr = crate::simd::div255_round_pair(p & 0x00ff_00ff, op) | crate::simd::div255_round_pair_hi((p >> 8) & 0x00ff_00ff, op);
        }
        ptr = ptr.add(1);
        rem -= 1;
      }
    }
  }
}

/// Exact `(n + 127) / 255` on 8 `u16` lanes for all `n in 0..=65025`
/// (`t = n + 128 <= 65153`, `t + (t >> 8) <= 65407 < 65536`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn div255_round_wasm(n: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
  use core::arch::wasm32::{u16x8_add, u16x8_shr, u16x8_splat};
  let t = u16x8_add(n, u16x8_splat(128));
  u16x8_shr(u16x8_add(t, u16x8_shr(t, 8)), 8)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn scale_px4_wasm(v: core::arch::wasm32::v128, f: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
  use core::arch::wasm32::{u16x8_extmul_high_u8x16, u16x8_extmul_low_u8x16, u8x16_narrow_i16x8};
  let lo = div255_round_wasm(u16x8_extmul_low_u8x16(v, f));
  let hi = div255_round_wasm(u16x8_extmul_high_u8x16(v, f));
  u8x16_narrow_i16x8(lo, hi)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn over_px4_wasm(d: core::arch::wasm32::v128, s: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
  use core::arch::wasm32::{
    i16x8_shuffle, u16x8_add, u16x8_extend_high_u8x16, u16x8_extend_low_u8x16, u16x8_mul, u16x8_shr, u16x8_splat, u16x8_sub, u8x16_narrow_i16x8,
  };
  let c256 = u16x8_splat(256);
  let sl = u16x8_extend_low_u8x16(s);
  let sh = u16x8_extend_high_u8x16(s);
  let dl = u16x8_extend_low_u8x16(d);
  let dh = u16x8_extend_high_u8x16(d);
  let inv_l = u16x8_sub(c256, i16x8_shuffle::<3, 3, 3, 3, 7, 7, 7, 7>(sl, sl));
  let inv_h = u16x8_sub(c256, i16x8_shuffle::<3, 3, 3, 3, 7, 7, 7, 7>(sh, sh));
  let ol = u16x8_add(sl, u16x8_shr(u16x8_mul(dl, inv_l), 8));
  let oh = u16x8_add(sh, u16x8_shr(u16x8_mul(dh, inv_h), 8));
  u8x16_narrow_i16x8(ol, oh)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn scale_rows_in_place_wasm(pixels: &mut [u32], width: usize, rows: &[RowBounds], y0: usize, y1: usize, opacity: u8) {
  use core::arch::wasm32::{u8x16_splat, v128, v128_any_true, v128_load, v128_or, v128_store};
  let op = u32::from(opacity);
  let op_v = u8x16_splat(opacity);
  // Re-clamp locally (the dispatcher already does this) so the raw-pointer loop below is in
  // bounds for ANY `y1`: `y < y1 <= pixels.len() / width` and `x1 <= width` => `y * width + x1 <= pixels.len()`.
  let y1 = y1.min(pixels.len() / width.max(1));
  let base = pixels.as_mut_ptr();
  // SAFETY: `y < y1 <= pixels.len() / width` (re-clamped above) and `x0 < x1 <= width` give
  // `y * width + x1 <= pixels.len()`, so every load/store below stays in `pixels`.
  unsafe {
    for y in y0..y1 {
      let row_bounds = rows[y];
      if row_bounds.is_empty() {
        continue;
      }
      let x0 = row_bounds.x0.min(width);
      let x1 = row_bounds.x1.saturating_add(1).min(width);
      if x0 >= x1 {
        continue;
      }
      let mut ptr = base.add(y * width + x0);
      let mut rem = x1 - x0;
      while rem >= 8 {
        let v0 = v128_load(ptr.cast::<v128>());
        let v1 = v128_load(ptr.add(4).cast::<v128>());
        if v128_any_true(v128_or(v0, v1)) {
          v128_store(ptr.cast::<v128>(), scale_px4_wasm(v0, op_v));
          v128_store(ptr.add(4).cast::<v128>(), scale_px4_wasm(v1, op_v));
        }
        ptr = ptr.add(8);
        rem -= 8;
      }
      if rem >= 4 {
        let v0 = v128_load(ptr.cast::<v128>());
        if v128_any_true(v0) {
          v128_store(ptr.cast::<v128>(), scale_px4_wasm(v0, op_v));
        }
        ptr = ptr.add(4);
        rem -= 4;
      }
      while rem > 0 {
        let p = *ptr;
        if p != 0 {
          *ptr = crate::simd::div255_round_pair(p & 0x00ff_00ff, op) | crate::simd::div255_round_pair_hi((p >> 8) & 0x00ff_00ff, op);
        }
        ptr = ptr.add(1);
        rem -= 1;
      }
    }
  }
}

/// Cached runtime NEON availability on 32-bit ARM (`armv7-linux-androideabi`),
/// queried once via `getauxval(AT_HWCAP=16) & HWCAP_NEON(1<<12)`.
#[cfg(target_arch = "arm")]
#[inline]
fn arm32_has_neon() -> bool {
  // Miri: no getauxval; force the NEON paths so their Rust models are exercised.
  if cfg!(miri) {
    return true;
  }
  use core::sync::atomic::{AtomicU8, Ordering};
  static STATE: AtomicU8 = AtomicU8::new(0);
  match STATE.load(Ordering::Relaxed) {
    2 => true,
    1 => false,
    _ => {
      #[cfg(all(any(target_os = "android", target_os = "linux"), feature = "std"))]
      let has = {
        extern "C" {
          fn getauxval(r#type: usize) -> usize;
        }
        // SAFETY: `getauxval(AT_HWCAP=16)` is a standard Linux/Android Bionic
        // query (API >= 18) with no pointer arguments or memory side effects.
        (unsafe { getauxval(16) } & (1usize << 12)) != 0
      };
      #[cfg(not(all(any(target_os = "android", target_os = "linux"), feature = "std")))]
      let has = false;
      STATE.store(if has { 2 } else { 1 }, Ordering::Relaxed);
      has
    }
  }
}

/// Scales `cnt4 * 4` RGBA8 pixels in-place by `opacity` using ARMv7 hardware NEON
/// (strictly caller-saved `q0`–`q3` / `d0`–`d7`; skips zero 4-pixel chunks).
#[cfg(target_arch = "arm")]
#[inline(never)]
///
/// # Safety
///
/// The running CPU must support NEON (callers check `arm32_has_neon()`, i.e. `HWCAP_NEON`), and `ptr`
/// must be valid for reads and writes of `cnt4 * 4` `u32`s. `cnt4 == 0` is a no-op (the asm loop is
/// do-while, so it is guarded here instead of relying on callers).
unsafe fn scale_span4_arm32_neon(ptr: *mut u32, cnt4: usize, opacity: u8) {
  if cnt4 == 0 {
    return;
  }
  let op = u32::from(opacity);
  // SAFETY: Caller verified `HWCAP_NEON` via `arm32_has_neon()` and guarantees
  // `ptr` has `cnt4 * 4` readable/writable `u32` pixels in bounds. Only
  // caller-saved NEON registers `q0`–`q3` (`d0`–`d7`) are clobbered.
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below. Do-while over `cnt4` (wrapping `subs`):
  // per iteration one 16-byte `vld1` at `ptr`, an all-zero test, and (if non-zero)
  // one 16-byte `vst1` at `ptr`; then `ptr += 16`. Extent: `ptr..ptr + 16*cnt4` bytes.
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(2, "scale_span4_arm32_neon");
    let d6 = m::vdup8(op);
    let mut p = ptr.cast::<u8>();
    let mut cnt = cnt4;
    loop {
      let v = m::vld1_q(p);
      if m::any_nonzero(&v) {
        let mut o = [0u8; 16];
        for k in 0..16 {
          o[k] = m::mul_rsra_rshrn(v[k], d6);
        }
        m::vst1_q(p, o);
      }
      p = p.wrapping_add(16);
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
      "vdup.8 d6, {op}",
      "2:",
      "vld1.32 {{d0, d1}}, [{ptr}]",
      "vorr d2, d0, d1",
      "vmov {t0}, {t1}, d2",
      "orrs {t0}, {t0}, {t1}",
      "beq 3f",
      "vmull.u8 q1, d0, d6",
      "vmull.u8 q2, d1, d6",
      "vrsra.u16 q1, q1, #8",
      "vrsra.u16 q2, q2, #8",
      "vrshrn.i16 d0, q1, #8",
      "vrshrn.i16 d1, q2, #8",
      "vst1.32 {{d0, d1}}, [{ptr}]",
      "3:",
      "add {ptr}, {ptr}, #16",
      "subs {cnt}, {cnt}, #1",
      "bne 2b",
      ptr = inout(reg) ptr => _,
      cnt = inout(reg) cnt4 => _,
      op = in(reg) op,
      t0 = out(reg) _,
      t1 = out(reg) _,
      out("d0") _,
      out("d1") _,
      out("d2") _,
      out("d3") _,
      out("d4") _,
      out("d5") _,
      out("d6") _,
      out("d7") _,
      options(nostack),
    );
  }
}

#[cfg(target_arch = "arm")]
#[inline(never)]
/// # Safety
///
/// The running CPU must support NEON (callers check `arm32_has_neon()`, i.e. `HWCAP_NEON`). All memory
/// accesses are bounded internally (rows are clamped to `pixels.len() / width`, columns to `width`), so there is no memory
/// precondition.
unsafe fn scale_rows_in_place_arm32_neon(pixels: &mut [u32], width: usize, rows: &[RowBounds], y0: usize, y1: usize, opacity: u8) {
  let op = u32::from(opacity);
  // Re-clamp locally (the dispatcher already does this) so the raw-pointer loop below is in
  // bounds for ANY `y1`: `y < y1 <= pixels.len() / width` and `x1 <= width` => `y * width + x1 <= pixels.len()`.
  let y1 = y1.min(pixels.len() / width.max(1));
  let base = pixels.as_mut_ptr();
  // SAFETY: Caller verified `HWCAP_NEON`; `y < y1 <= pixels.len() / width` (re-clamped above)
  // and `x0 < x1 <= width` keep every pixel access strictly in bounds; `cnt4 >= 1` and
  // `cnt4 * 4 <= rem` satisfy `scale_span4_arm32_neon`'s contract.
  unsafe {
    for y in y0..y1 {
      let row_bounds = rows[y];
      if row_bounds.is_empty() {
        continue;
      }
      let x0 = row_bounds.x0.min(width);
      let x1 = row_bounds.x1.saturating_add(1).min(width);
      if x0 >= x1 {
        continue;
      }
      let mut ptr = base.add(y * width + x0);
      let mut rem = x1 - x0;
      let cnt4 = rem >> 2;
      if cnt4 != 0 {
        scale_span4_arm32_neon(ptr, cnt4, opacity);
        ptr = ptr.add(cnt4 << 2);
        rem &= 3;
      }
      while rem > 0 {
        let p = *ptr;
        if p != 0 {
          *ptr = crate::simd::div255_round_pair(p & 0x00ff_00ff, op) | crate::simd::div255_round_pair_hi((p >> 8) & 0x00ff_00ff, op);
        }
        ptr = ptr.add(1);
        rem -= 1;
      }
    }
  }
}

/// Copies dirty rows of `source` into a known-zero `destination` without
/// reading destination pixels or blending.
#[inline(never)]
fn copy_rows(destination: &mut [u32], source: &[u32], width: usize, rows: &[RowBounds], bounds: DirtyBox) {
  if bounds.is_empty() || width == 0 {
    return;
  }
  let height = destination.len().min(source.len()) / width;
  let y0 = bounds.y0.min(height).min(rows.len());
  let y1 = bounds.y1.saturating_add(1).min(height).min(rows.len());
  for y in y0..y1 {
    let row_bounds = rows[y];
    if row_bounds.is_empty() {
      continue;
    }
    let x0 = row_bounds.x0.min(width);
    let x1 = row_bounds.x1.saturating_add(1).min(width);
    if x0 >= x1 {
      continue;
    }
    let lo = y * width + x0;
    let hi = y * width + x1;
    destination[lo..hi].copy_from_slice(&source[lo..hi]);
  }
}

/// Copies dirty rows of `source` into a known-zero `destination` and
/// immediately zeroes each dirty `source` row while it is still hot in L1D.
#[inline(never)]
fn copy_rows_and_clear(destination: &mut [u32], source: &mut [u32], width: usize, rows: &[RowBounds], bounds: DirtyBox) {
  if bounds.is_empty() || width == 0 {
    return;
  }
  let height = destination.len().min(source.len()) / width;
  let y0 = bounds.y0.min(height).min(rows.len());
  let y1 = bounds.y1.saturating_add(1).min(height).min(rows.len());
  for y in y0..y1 {
    let row_bounds = rows[y];
    if row_bounds.is_empty() {
      continue;
    }
    let x0 = row_bounds.x0.min(width);
    let x1 = row_bounds.x1.saturating_add(1).min(width);
    if x0 >= x1 {
      continue;
    }
    let lo = y * width + x0;
    let hi = y * width + x1;
    let dst_row = &mut destination[lo..hi];
    let src_row = &mut source[lo..hi];
    dst_row.copy_from_slice(src_row);
    crate::simd::fill_u32_fast(src_row, 0);
  }
}

/// Exact fixed-point unpremultiplication multipliers: for every `a in 0..=255`
/// and every `c in 0..=255`, `((c * UNPREMULT_RECIP[a]) >> 16) == (c * 255) / a`
/// (with `UNPREMULT_RECIP[0] = 0` and `UNPREMULT_RECIP[255] = 65536`).
const UNPREMULT_RECIP: [u32; 256] = {
  let mut t = [0u32; 256];
  let mut a = 1u32;
  while a < 256 {
    t[a as usize] = ((255u32 << 16) + a - 1) / a;
    a += 1;
  }
  t
};

#[inline(always)]
fn luma_premult_weights_fused(p: u32, low_weight: u32, high_weight: u32) -> u32 {
  let a = (p >> 24) & 0xff;
  if a == 0 {
    return 0;
  }
  let mut low = p & 0xff;
  let mut g = (p >> 8) & 0xff;
  let mut high = (p >> 16) & 0xff;
  if a != 255 {
    let r = UNPREMULT_RECIP[a as usize];
    low = (low * r) >> 16;
    g = (g * r) >> 16;
    high = (high * r) >> 16;
  }
  // Exact `(sum / 1000).min(255)` without hardware division:
  // `sum / 1000 == (sum >> 3) / 125 == (((sum >> 3) * 33555) >> 22)` for all `0..=255_000`.
  let sum = (low * low_weight + g * 587 + high * high_weight).min(255_000);
  ((sum >> 3) * 33555) >> 22
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn luma_over_pixel_scalar(
  dst: &mut u32,
  tgt: &mut u32,
  src: &mut u32,
  low_weight: u32,
  high_weight: u32,
  op: u32,
  dst_clear: bool,
  clear: bool,
  inverted: bool,
) {
  let t = *tgt;
  let s = *src;
  if clear {
    if t != 0 {
      *tgt = 0;
    }
    if s != 0 {
      *src = 0;
    }
  }
  if t == 0 {
    return;
  }
  let luma = luma_premult_weights_fused(s, low_weight, high_weight);
  let factor = if inverted { 255 - luma } else { luma };
  if factor == 0 {
    return;
  }
  let mut m = if factor == 255 {
    t
  } else {
    crate::simd::div255_round_pair(t & 0x00ff_00ff, factor) | crate::simd::div255_round_pair_hi((t >> 8) & 0x00ff_00ff, factor)
  };
  if op != 255 {
    m = crate::simd::div255_round_pair(m & 0x00ff_00ff, op) | crate::simd::div255_round_pair_hi((m >> 8) & 0x00ff_00ff, op);
  }
  if m != 0 {
    if dst_clear {
      *dst = m;
    } else {
      crate::simd::over_px_k255(dst, m);
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
/// # Safety
///
/// The running CPU must support AVX2 + AVX-512F/BW/DQ/VL (callers check `crate::simd::use_avx512()`);
/// `ptr` must be valid for writes of `len` `u32`s.
unsafe fn clear_span_luma_avx512(ptr: *mut u32, len: usize, zero: core::arch::x86_64::__m512i) {
  use core::arch::x86_64::{_mm512_castsi512_si256, _mm512_storeu_si512, _mm256_storeu_si256};
  // SAFETY: Caller guarantees `ptr..ptr.add(len)` is valid for mutable writes and AVX-512 is enabled.
  unsafe {
    let mut i = 0usize;
    while i + 16 <= len {
      _mm512_storeu_si512(ptr.add(i).cast(), zero);
      i += 16;
    }
    if len >= 16 {
      if i < len {
        _mm512_storeu_si512(ptr.add(len - 16).cast(), zero);
      }
      return;
    }
    let z256 = _mm512_castsi512_si256(zero);
    if len >= 8 {
      _mm256_storeu_si256(ptr.cast(), z256);
      _mm256_storeu_si256(ptr.add(len - 8).cast(), z256);
      return;
    }
    while i < len {
      *ptr.add(i) = 0;
      i += 1;
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn div255_round_pair_avx512(
  v: core::arch::x86_64::__m512i,
  f: core::arch::x86_64::__m512i,
  c127: core::arch::x86_64::__m512i,
  c1: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m512i {
  use core::arch::x86_64::{_mm512_add_epi16, _mm512_mullo_epi16, _mm512_srli_epi16};
  let t = _mm512_add_epi16(_mm512_mullo_epi16(v, f), c127);
  _mm512_srli_epi16::<8>(_mm512_add_epi16(_mm512_add_epi16(t, _mm512_srli_epi16::<8>(t)), c1))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
/// # Safety
///
/// The running CPU must support AVX2 + AVX-512F/BW/DQ/VL (callers check `crate::simd::use_avx512()`); `dp`
/// must be valid for reads and writes of 16 `u32`s.
unsafe fn over_pairs_avx512(
  dp: *mut u32,
  m_rb: core::arch::x86_64::__m512i,
  m_ga: core::arch::x86_64::__m512i,
  dst_clear: bool,
  mask_ff00ff: core::arch::x86_64::__m512i,
  alpha_mask: core::arch::x86_64::__m512i,
  c256: core::arch::x86_64::__m512i,
  c255: core::arch::x86_64::__m512i,
) {
  use core::arch::x86_64::{
    _mm512_add_epi16, _mm512_and_si512, _mm512_cmpneq_epu32_mask, _mm512_loadu_si512, _mm512_min_epu16, _mm512_mullo_epi16, _mm512_or_si512, _mm512_slli_epi16, _mm512_slli_epi32,
    _mm512_srli_epi16, _mm512_srli_epi32, _mm512_storeu_si512, _mm512_sub_epi16,
  };
  let m = _mm512_or_si512(m_rb, _mm512_slli_epi16::<8>(m_ga));
  // SAFETY: Caller guarantees `dp..dp.add(16)` is valid for reads and writes and AVX-512 is enabled.
  unsafe {
    if dst_clear || _mm512_cmpneq_epu32_mask(_mm512_and_si512(m, alpha_mask), alpha_mask) == 0 {
      _mm512_storeu_si512(dp.cast(), m);
      return;
    }
    let dv = _mm512_loadu_si512(dp.cast());
    let ma = _mm512_srli_epi32::<16>(m_ga);
    let ma_pair = _mm512_or_si512(ma, _mm512_slli_epi32::<16>(ma));
    let inv = _mm512_sub_epi16(c256, ma_pair);
    let d_rb = _mm512_and_si512(dv, mask_ff00ff);
    let d_ga = _mm512_srli_epi16::<8>(dv);
    let att_rb = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_rb, inv));
    let att_ga = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_ga, inv));
    let out_rb = _mm512_min_epu16(_mm512_add_epi16(m_rb, att_rb), c255);
    let out_ga = _mm512_min_epu16(_mm512_add_epi16(m_ga, att_ga), c255);
    _mm512_storeu_si512(dp.cast(), _mm512_or_si512(out_rb, _mm512_slli_epi16::<8>(out_ga)));
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
/// # Safety
///
/// The running CPU must support AVX2 + AVX-512F/BW/DQ/VL (callers check `crate::simd::use_avx512()`). All
/// memory accesses are bounded internally by `len / width` of each slice and by `width`; the three slices are disjoint `&mut`
/// borrows. No memory precondition.
unsafe fn composite_matte_luma_over_rows_avx512(
  destination: &mut [u32],
  target: &mut [u32],
  source: &mut [u32],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
  low_weight: u32,
  high_weight: u32,
  dst_clear: bool,
  clear: bool,
  inverted: bool,
) {
  use core::arch::x86_64::{
    _mm512_add_epi32, _mm512_and_si512, _mm512_cmpneq_epi32_mask, _mm512_cmpneq_epu32_mask, _mm512_i32gather_epi32, _mm512_loadu_si512, _mm512_madd_epi16, _mm512_min_epu32,
    _mm512_mulhi_epu16, _mm512_mullo_epi32, _mm512_or_si512, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_setzero_si512, _mm512_slli_epi32, _mm512_srli_epi16, _mm512_srli_epi32,
    _mm512_storeu_si512, _mm512_sub_epi32, _mm512_test_epi32_mask,
  };
  let full_op = opacity == 255;
  let op = u32::from(opacity);
  let dst_h = destination.len() / width;
  let tgt_h = target.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(tgt_h).min(src_h);
  let max_rows = tgt_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (0, max_rows)
  } else {
    if op == 0 {
      return;
    }
    (comp_y0.min(comp_end), comp_end)
  };
  if y_start >= y_end {
    return;
  }

  let zero = _mm512_setzero_si512();
  let all_ones = _mm512_set1_epi32(-1);
  let alpha_mask = _mm512_set1_epi32(0xff00_0000u32 as i32);
  let mask_ff00ff = _mm512_set1_epi32(0x00ff_00ff);
  let ff_32 = _mm512_set1_epi32(255);
  let c127_16 = _mm512_set1_epi16(127);
  let c1_16 = _mm512_set1_epi16(1);
  let c255_16 = _mm512_set1_epi16(255);
  let c256_16 = _mm512_set1_epi16(256);
  let op_16 = _mm512_set1_epi16(op as i16);
  let c33555_16 = _mm512_set1_epi16(33555u16 as i16);
  let c255000_32 = _mm512_set1_epi32(255_000);
  let w_lh = _mm512_set1_epi32(((high_weight << 16) | low_weight) as i32);
  let w_g0 = _mm512_set1_epi32(587);
  let low_w_32 = _mm512_set1_epi32(low_weight as i32);
  let g_w_32 = _mm512_set1_epi32(587);
  let high_w_32 = _mm512_set1_epi32(high_weight as i32);
  let recip_ptr: *const i32 = UNPREMULT_RECIP.as_ptr().cast();

  let dst_base = destination.as_mut_ptr();
  let tgt_base = target.as_mut_ptr();
  let src_base = source.as_mut_ptr();

  // SAFETY: Every `row + x` accessed satisfies:
  // - `y < tgt_h` and `tx0 <= tx1 <= width` => `row + tx1 <= target.len()`,
  // - `y < src_h` and `sx0 <= sx1 <= width` => `row + sx1 <= source.len()`,
  // - `y < comp_end <= dst_h` and `x1 <= width` => `row + x1 <= destination.len()`.
  // All three slices are disjoint mutable borrows, and `a in 0..=255` indexes `UNPREMULT_RECIP[256]`.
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
    let do_comp = op != 0 && y >= comp_y0 && y < comp_end && tx0 < tx1;
    if !do_comp {
      if clear {
        if tx0 < tx1 {
          clear_span_luma_avx512(tgt_base.add(row + tx0), tx1 - tx0, zero);
        }
        if sx0 < sx1 {
          clear_span_luma_avx512(src_base.add(row + sx0), sx1 - sx0, zero);
        }
      }
      continue;
    }

    let ix0 = tx0.max(sx0);
    let ix1 = tx1.min(sx1);
    if !inverted {
      if ix0 >= ix1 {
        if clear {
          clear_span_luma_avx512(tgt_base.add(row + tx0), tx1 - tx0, zero);
          if sx0 < sx1 {
            clear_span_luma_avx512(src_base.add(row + sx0), sx1 - sx0, zero);
          }
        }
        continue;
      }
      if clear {
        if tx0 < ix0 {
          clear_span_luma_avx512(tgt_base.add(row + tx0), ix0 - tx0, zero);
        }
        if sx0 < ix0 {
          clear_span_luma_avx512(src_base.add(row + sx0), ix0 - sx0, zero);
        }
      }
    } else if ix0 >= ix1 {
      if dst_clear && full_op {
        core::ptr::copy_nonoverlapping(tgt_base.add(row + tx0), dst_base.add(row + tx0), tx1 - tx0);
      } else {
        crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_base.add(row + tx0), tx1 - tx0), core::slice::from_raw_parts(tgt_base.add(row + tx0), tx1 - tx0), op);
      }
      if clear {
        clear_span_luma_avx512(tgt_base.add(row + tx0), tx1 - tx0, zero);
        if sx0 < sx1 {
          clear_span_luma_avx512(src_base.add(row + sx0), sx1 - sx0, zero);
        }
      }
      continue;
    } else {
      if tx0 < ix0 {
        if dst_clear && full_op {
          core::ptr::copy_nonoverlapping(tgt_base.add(row + tx0), dst_base.add(row + tx0), ix0 - tx0);
        } else {
          crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_base.add(row + tx0), ix0 - tx0), core::slice::from_raw_parts(tgt_base.add(row + tx0), ix0 - tx0), op);
        }
        if clear {
          clear_span_luma_avx512(tgt_base.add(row + tx0), ix0 - tx0, zero);
        }
      }
      if clear && sx0 < ix0 {
        clear_span_luma_avx512(src_base.add(row + sx0), ix0 - sx0, zero);
      }
    }

    let mut x = ix0;
    while x + 16 <= ix1 {
      let off = row + x;
      let dp = dst_base.add(off);
      let tp = tgt_base.add(off);
      let sp = src_base.add(off);
      let tv = _mm512_loadu_si512(tp.cast());
      let sv = _mm512_loadu_si512(sp.cast());
      let t_nz = _mm512_test_epi32_mask(tv, tv);
      let s_nz = _mm512_test_epi32_mask(sv, sv);
      if clear {
        if t_nz != 0 {
          _mm512_storeu_si512(tp.cast(), zero);
        }
        if s_nz != 0 {
          _mm512_storeu_si512(sp.cast(), zero);
        }
      }
      if t_nz != 0 && (inverted || s_nz != 0) {
        let non_opaque = _mm512_cmpneq_epu32_mask(_mm512_and_si512(sv, alpha_mask), alpha_mask);
        let all_full_factor = if non_opaque == 0 {
          if _mm512_cmpneq_epi32_mask(sv, all_ones) == 0 {
            if inverted {
              x += 16;
              continue;
            }
            true
          } else if _mm512_cmpneq_epi32_mask(sv, alpha_mask) == 0 {
            if !inverted {
              x += 16;
              continue;
            }
            true
          } else {
            false
          }
        } else {
          inverted && s_nz == 0
        };

        if all_full_factor {
          if full_op && (dst_clear || _mm512_cmpneq_epu32_mask(_mm512_and_si512(tv, alpha_mask), alpha_mask) == 0) {
            _mm512_storeu_si512(dp.cast(), tv);
          } else {
            let mut m_rb = _mm512_and_si512(tv, mask_ff00ff);
            let mut m_ga = _mm512_srli_epi16::<8>(tv);
            if !full_op {
              m_rb = div255_round_pair_avx512(m_rb, op_16, c127_16, c1_16);
              m_ga = div255_round_pair_avx512(m_ga, op_16, c127_16, c1_16);
            }
            over_pairs_avx512(dp, m_rb, m_ga, dst_clear, mask_ff00ff, alpha_mask, c256_16, c255_16);
          }
        } else {
          let luma = if non_opaque == 0 {
            let s_lh = _mm512_and_si512(sv, mask_ff00ff);
            let s_ga = _mm512_srli_epi16::<8>(sv);
            let sum = _mm512_add_epi32(_mm512_madd_epi16(s_lh, w_lh), _mm512_madd_epi16(s_ga, w_g0));
            let q = _mm512_srli_epi32::<3>(sum);
            _mm512_srli_epi16::<6>(_mm512_mulhi_epu16(q, c33555_16))
          } else {
            let a = _mm512_srli_epi32::<24>(sv);
            let recip = _mm512_i32gather_epi32::<4>(a, recip_ptr.cast());
            let low = _mm512_srli_epi32::<16>(_mm512_mullo_epi32(_mm512_and_si512(sv, ff_32), recip));
            let g = _mm512_srli_epi32::<16>(_mm512_mullo_epi32(_mm512_and_si512(_mm512_srli_epi32::<8>(sv), ff_32), recip));
            let high = _mm512_srli_epi32::<16>(_mm512_mullo_epi32(_mm512_and_si512(_mm512_srli_epi32::<16>(sv), ff_32), recip));
            let sum = _mm512_min_epu32(
              _mm512_add_epi32(
                _mm512_add_epi32(_mm512_mullo_epi32(low, low_w_32), _mm512_mullo_epi32(g, g_w_32)),
                _mm512_mullo_epi32(high, high_w_32),
              ),
              c255000_32,
            );
            let q = _mm512_srli_epi32::<3>(sum);
            _mm512_srli_epi16::<6>(_mm512_mulhi_epu16(q, c33555_16))
          };
          let factor = if inverted { _mm512_sub_epi32(ff_32, luma) } else { luma };
          if _mm512_test_epi32_mask(factor, factor) != 0 {
            let f_pair = _mm512_or_si512(factor, _mm512_slli_epi32::<16>(factor));
            let t_rb = _mm512_and_si512(tv, mask_ff00ff);
            let t_ga = _mm512_srli_epi16::<8>(tv);
            let mut m_rb = div255_round_pair_avx512(t_rb, f_pair, c127_16, c1_16);
            let mut m_ga = div255_round_pair_avx512(t_ga, f_pair, c127_16, c1_16);
            if !full_op {
              m_rb = div255_round_pair_avx512(m_rb, op_16, c127_16, c1_16);
              m_ga = div255_round_pair_avx512(m_ga, op_16, c127_16, c1_16);
            }
            over_pairs_avx512(dp, m_rb, m_ga, dst_clear, mask_ff00ff, alpha_mask, c256_16, c255_16);
          }
        }
      }
      x += 16;
    }

    while x < ix1 {
      let off = row + x;
      luma_over_pixel_scalar(
        &mut *dst_base.add(off),
        &mut *tgt_base.add(off),
        &mut *src_base.add(off),
        low_weight,
        high_weight,
        op,
        dst_clear,
        clear,
        inverted,
      );
      x += 1;
    }

    if !inverted {
      if clear {
        if ix1 < tx1 {
          clear_span_luma_avx512(tgt_base.add(row + ix1), tx1 - ix1, zero);
        }
        if ix1 < sx1 {
          clear_span_luma_avx512(src_base.add(row + ix1), sx1 - ix1, zero);
        }
      }
    } else {
      if ix1 < tx1 {
        if dst_clear && full_op {
          core::ptr::copy_nonoverlapping(tgt_base.add(row + ix1), dst_base.add(row + ix1), tx1 - ix1);
        } else {
          crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_base.add(row + ix1), tx1 - ix1), core::slice::from_raw_parts(tgt_base.add(row + ix1), tx1 - ix1), op);
        }
        if clear {
          clear_span_luma_avx512(tgt_base.add(row + ix1), tx1 - ix1, zero);
        }
      }
      if clear && ix1 < sx1 {
        clear_span_luma_avx512(src_base.add(row + ix1), sx1 - ix1, zero);
      }
    }
  }
  }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
/// # Safety
///
/// The running CPU must support AVX2 (callers check `crate::simd::use_avx2()`); `ptr` must be valid for
/// writes of `len` `u32`s.
unsafe fn clear_span_luma_avx2(ptr: *mut u32, len: usize, zero: core::arch::x86_64::__m256i) {
  use core::arch::x86_64::_mm256_storeu_si256;
  // SAFETY: Caller guarantees `ptr..ptr.add(len)` is valid for mutable writes and AVX2 is enabled.
  unsafe {
    let mut i = 0usize;
    while i + 8 <= len {
      _mm256_storeu_si256(ptr.add(i).cast(), zero);
      i += 8;
    }
    if len >= 8 {
      if i < len {
        _mm256_storeu_si256(ptr.add(len - 8).cast(), zero);
      }
      return;
    }
    while i < len {
      *ptr.add(i) = 0;
      i += 1;
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn div255_round_pair_avx2(
  v: core::arch::x86_64::__m256i,
  f: core::arch::x86_64::__m256i,
  c127: core::arch::x86_64::__m256i,
  c1: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
  use core::arch::x86_64::{_mm256_add_epi16, _mm256_mullo_epi16, _mm256_srli_epi16};
  let t = _mm256_add_epi16(_mm256_mullo_epi16(v, f), c127);
  _mm256_srli_epi16::<8>(_mm256_add_epi16(_mm256_add_epi16(t, _mm256_srli_epi16::<8>(t)), c1))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
/// # Safety
///
/// The running CPU must support AVX2 (callers check `crate::simd::use_avx2()`); `dp` must be valid for
/// reads and writes of 8 `u32`s.
unsafe fn over_pairs_avx2(
  dp: *mut u32,
  m_rb: core::arch::x86_64::__m256i,
  m_ga: core::arch::x86_64::__m256i,
  dst_clear: bool,
  mask_ff00ff: core::arch::x86_64::__m256i,
  alpha_mask: core::arch::x86_64::__m256i,
  c256: core::arch::x86_64::__m256i,
  c255: core::arch::x86_64::__m256i,
) {
  use core::arch::x86_64::{
    _mm256_add_epi16, _mm256_and_si256, _mm256_loadu_si256, _mm256_min_epu16, _mm256_mullo_epi16, _mm256_or_si256, _mm256_slli_epi16, _mm256_slli_epi32, _mm256_srli_epi16,
    _mm256_srli_epi32, _mm256_storeu_si256, _mm256_sub_epi16, _mm256_testc_si256,
  };
  let m = _mm256_or_si256(m_rb, _mm256_slli_epi16::<8>(m_ga));
  // SAFETY: Caller guarantees `dp..dp.add(8)` is valid for reads and writes and AVX2 is enabled.
  unsafe {
    if dst_clear || _mm256_testc_si256(m, alpha_mask) != 0 {
      _mm256_storeu_si256(dp.cast(), m);
      return;
    }
    let dv = _mm256_loadu_si256(dp.cast());
    let ma = _mm256_srli_epi32::<16>(m_ga);
    let ma_pair = _mm256_or_si256(ma, _mm256_slli_epi32::<16>(ma));
    let inv = _mm256_sub_epi16(c256, ma_pair);
    let d_rb = _mm256_and_si256(dv, mask_ff00ff);
    let d_ga = _mm256_srli_epi16::<8>(dv);
    let att_rb = _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_rb, inv));
    let att_ga = _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_ga, inv));
    let out_rb = _mm256_min_epu16(_mm256_add_epi16(m_rb, att_rb), c255);
    let out_ga = _mm256_min_epu16(_mm256_add_epi16(m_ga, att_ga), c255);
    _mm256_storeu_si256(dp.cast(), _mm256_or_si256(out_rb, _mm256_slli_epi16::<8>(out_ga)));
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
/// # Safety
///
/// The running CPU must support AVX2 (callers check `crate::simd::use_avx2()`). All memory accesses are
/// bounded internally by `len / width` of each slice and by `width`; the three slices are disjoint `&mut` borrows. No memory
/// precondition.
unsafe fn composite_matte_luma_over_rows_avx2(
  destination: &mut [u32],
  target: &mut [u32],
  source: &mut [u32],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
  low_weight: u32,
  high_weight: u32,
  dst_clear: bool,
  clear: bool,
  inverted: bool,
) {
  use core::arch::x86_64::{
    _mm256_add_epi32, _mm256_and_si256, _mm256_i32gather_epi32, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_min_epu32, _mm256_mulhi_epu16, _mm256_mullo_epi32, _mm256_or_si256,
    _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setzero_si256, _mm256_slli_epi32, _mm256_srli_epi16, _mm256_srli_epi32, _mm256_storeu_si256, _mm256_sub_epi32, _mm256_testc_si256,
    _mm256_testz_si256,
  };
  let full_op = opacity == 255;
  let op = u32::from(opacity);
  let dst_h = destination.len() / width;
  let tgt_h = target.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(tgt_h).min(src_h);
  let max_rows = tgt_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (0, max_rows)
  } else {
    if op == 0 {
      return;
    }
    (comp_y0.min(comp_end), comp_end)
  };
  if y_start >= y_end {
    return;
  }

  let zero = _mm256_setzero_si256();
  let all_ones = _mm256_set1_epi32(-1);
  let alpha_mask = _mm256_set1_epi32(0xff00_0000u32 as i32);
  let rgb_mask = _mm256_set1_epi32(0x00ff_ffff);
  let mask_ff00ff = _mm256_set1_epi32(0x00ff_00ff);
  let ff_32 = _mm256_set1_epi32(255);
  let c127_16 = _mm256_set1_epi16(127);
  let c1_16 = _mm256_set1_epi16(1);
  let c255_16 = _mm256_set1_epi16(255);
  let c256_16 = _mm256_set1_epi16(256);
  let op_16 = _mm256_set1_epi16(op as i16);
  let c33555_16 = _mm256_set1_epi16(33555u16 as i16);
  let c255000_32 = _mm256_set1_epi32(255_000);
  let w_lh = _mm256_set1_epi32(((high_weight << 16) | low_weight) as i32);
  let w_g0 = _mm256_set1_epi32(587);
  let low_w_32 = _mm256_set1_epi32(low_weight as i32);
  let g_w_32 = _mm256_set1_epi32(587);
  let high_w_32 = _mm256_set1_epi32(high_weight as i32);
  let recip_ptr: *const i32 = UNPREMULT_RECIP.as_ptr().cast();

  let dst_base = destination.as_mut_ptr();
  let tgt_base = target.as_mut_ptr();
  let src_base = source.as_mut_ptr();

  // SAFETY: Same bounds & disjointness invariants as AVX-512 kernel above.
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
    let do_comp = op != 0 && y >= comp_y0 && y < comp_end && tx0 < tx1;
    if !do_comp {
      if clear {
        if tx0 < tx1 {
          clear_span_luma_avx2(tgt_base.add(row + tx0), tx1 - tx0, zero);
        }
        if sx0 < sx1 {
          clear_span_luma_avx2(src_base.add(row + sx0), sx1 - sx0, zero);
        }
      }
      continue;
    }

    let ix0 = tx0.max(sx0);
    let ix1 = tx1.min(sx1);
    if !inverted {
      if ix0 >= ix1 {
        if clear {
          clear_span_luma_avx2(tgt_base.add(row + tx0), tx1 - tx0, zero);
          if sx0 < sx1 {
            clear_span_luma_avx2(src_base.add(row + sx0), sx1 - sx0, zero);
          }
        }
        continue;
      }
      if clear {
        if tx0 < ix0 {
          clear_span_luma_avx2(tgt_base.add(row + tx0), ix0 - tx0, zero);
        }
        if sx0 < ix0 {
          clear_span_luma_avx2(src_base.add(row + sx0), ix0 - sx0, zero);
        }
      }
    } else if ix0 >= ix1 {
      if dst_clear && full_op {
        core::ptr::copy_nonoverlapping(tgt_base.add(row + tx0), dst_base.add(row + tx0), tx1 - tx0);
      } else {
        crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_base.add(row + tx0), tx1 - tx0), core::slice::from_raw_parts(tgt_base.add(row + tx0), tx1 - tx0), op);
      }
      if clear {
        clear_span_luma_avx2(tgt_base.add(row + tx0), tx1 - tx0, zero);
        if sx0 < sx1 {
          clear_span_luma_avx2(src_base.add(row + sx0), sx1 - sx0, zero);
        }
      }
      continue;
    } else {
      if tx0 < ix0 {
        if dst_clear && full_op {
          core::ptr::copy_nonoverlapping(tgt_base.add(row + tx0), dst_base.add(row + tx0), ix0 - tx0);
        } else {
          crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_base.add(row + tx0), ix0 - tx0), core::slice::from_raw_parts(tgt_base.add(row + tx0), ix0 - tx0), op);
        }
        if clear {
          clear_span_luma_avx2(tgt_base.add(row + tx0), ix0 - tx0, zero);
        }
      }
      if clear && sx0 < ix0 {
        clear_span_luma_avx2(src_base.add(row + sx0), ix0 - sx0, zero);
      }
    }

    let mut x = ix0;
    while x + 8 <= ix1 {
      let off = row + x;
      let dp = dst_base.add(off);
      let tp = tgt_base.add(off);
      let sp = src_base.add(off);
      let tv = _mm256_loadu_si256(tp.cast());
      let sv = _mm256_loadu_si256(sp.cast());
      let t_zero = _mm256_testz_si256(tv, tv) != 0;
      let s_zero = _mm256_testz_si256(sv, sv) != 0;
      if clear {
        if !t_zero {
          _mm256_storeu_si256(tp.cast(), zero);
        }
        if !s_zero {
          _mm256_storeu_si256(sp.cast(), zero);
        }
      }
      if !t_zero && (inverted || !s_zero) {
        let all_s_opaque = _mm256_testc_si256(sv, alpha_mask) != 0;
        let all_full_factor = if all_s_opaque {
          if _mm256_testc_si256(sv, all_ones) != 0 {
            if inverted {
              x += 8;
              continue;
            }
            true
          } else if _mm256_testz_si256(sv, rgb_mask) != 0 {
            if !inverted {
              x += 8;
              continue;
            }
            true
          } else {
            false
          }
        } else {
          inverted && s_zero
        };

        if all_full_factor {
          if full_op && (dst_clear || _mm256_testc_si256(tv, alpha_mask) != 0) {
            _mm256_storeu_si256(dp.cast(), tv);
          } else {
            let mut m_rb = _mm256_and_si256(tv, mask_ff00ff);
            let mut m_ga = _mm256_srli_epi16::<8>(tv);
            if !full_op {
              m_rb = div255_round_pair_avx2(m_rb, op_16, c127_16, c1_16);
              m_ga = div255_round_pair_avx2(m_ga, op_16, c127_16, c1_16);
            }
            over_pairs_avx2(dp, m_rb, m_ga, dst_clear, mask_ff00ff, alpha_mask, c256_16, c255_16);
          }
        } else {
          let luma = if all_s_opaque {
            let s_lh = _mm256_and_si256(sv, mask_ff00ff);
            let s_ga = _mm256_srli_epi16::<8>(sv);
            let sum = _mm256_add_epi32(_mm256_madd_epi16(s_lh, w_lh), _mm256_madd_epi16(s_ga, w_g0));
            let q = _mm256_srli_epi32::<3>(sum);
            _mm256_srli_epi16::<6>(_mm256_mulhi_epu16(q, c33555_16))
          } else {
            let a = _mm256_srli_epi32::<24>(sv);
            let recip = _mm256_i32gather_epi32::<4>(recip_ptr, a);
            let low = _mm256_srli_epi32::<16>(_mm256_mullo_epi32(_mm256_and_si256(sv, ff_32), recip));
            let g = _mm256_srli_epi32::<16>(_mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32::<8>(sv), ff_32), recip));
            let high = _mm256_srli_epi32::<16>(_mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32::<16>(sv), ff_32), recip));
            let sum = _mm256_min_epu32(
              _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(low, low_w_32), _mm256_mullo_epi32(g, g_w_32)),
                _mm256_mullo_epi32(high, high_w_32),
              ),
              c255000_32,
            );
            let q = _mm256_srli_epi32::<3>(sum);
            _mm256_srli_epi16::<6>(_mm256_mulhi_epu16(q, c33555_16))
          };
          let factor = if inverted { _mm256_sub_epi32(ff_32, luma) } else { luma };
          if _mm256_testz_si256(factor, factor) == 0 {
            let f_pair = _mm256_or_si256(factor, _mm256_slli_epi32::<16>(factor));
            let t_rb = _mm256_and_si256(tv, mask_ff00ff);
            let t_ga = _mm256_srli_epi16::<8>(tv);
            let mut m_rb = div255_round_pair_avx2(t_rb, f_pair, c127_16, c1_16);
            let mut m_ga = div255_round_pair_avx2(t_ga, f_pair, c127_16, c1_16);
            if !full_op {
              m_rb = div255_round_pair_avx2(m_rb, op_16, c127_16, c1_16);
              m_ga = div255_round_pair_avx2(m_ga, op_16, c127_16, c1_16);
            }
            over_pairs_avx2(dp, m_rb, m_ga, dst_clear, mask_ff00ff, alpha_mask, c256_16, c255_16);
          }
        }
      }
      x += 8;
    }

    while x < ix1 {
      let off = row + x;
      luma_over_pixel_scalar(
        &mut *dst_base.add(off),
        &mut *tgt_base.add(off),
        &mut *src_base.add(off),
        low_weight,
        high_weight,
        op,
        dst_clear,
        clear,
        inverted,
      );
      x += 1;
    }

    if !inverted {
      if clear {
        if ix1 < tx1 {
          clear_span_luma_avx2(tgt_base.add(row + ix1), tx1 - ix1, zero);
        }
        if ix1 < sx1 {
          clear_span_luma_avx2(src_base.add(row + ix1), sx1 - ix1, zero);
        }
      }
    } else {
      if ix1 < tx1 {
        if dst_clear && full_op {
          core::ptr::copy_nonoverlapping(tgt_base.add(row + ix1), dst_base.add(row + ix1), tx1 - ix1);
        } else {
          crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_base.add(row + ix1), tx1 - ix1), core::slice::from_raw_parts(tgt_base.add(row + ix1), tx1 - ix1), op);
        }
        if clear {
          clear_span_luma_avx2(tgt_base.add(row + ix1), tx1 - ix1, zero);
        }
      }
      if clear && ix1 < sx1 {
        clear_span_luma_avx2(src_base.add(row + ix1), sx1 - ix1, zero);
      }
    }
  }
  }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
/// # Safety
///
/// NEON must be available (architecturally mandatory on aarch64); `ptr` must be valid for writes of `len`
/// `u32`s.
unsafe fn clear_span_luma_neon(ptr: *mut u32, len: usize, zero: core::arch::aarch64::uint32x4_t) {
  use core::arch::aarch64::vst1q_u32;
  // SAFETY: Caller guarantees `ptr..ptr.add(len)` is valid for mutable writes and NEON is enabled.
  unsafe {
    let mut i = 0usize;
    while i + 8 <= len {
      vst1q_u32(ptr.add(i), zero);
      vst1q_u32(ptr.add(i + 4), zero);
      i += 8;
    }
    if len >= 4 {
      if i + 4 <= len {
        vst1q_u32(ptr.add(i), zero);
        i += 4;
      }
      if i < len {
        vst1q_u32(ptr.add(len - 4), zero);
      }
      return;
    }
    while i < len {
      *ptr.add(i) = 0;
      i += 1;
    }
  }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn luma_div255_u8_neon(n: core::arch::aarch64::uint16x8_t) -> core::arch::aarch64::uint8x8_t {
  use core::arch::aarch64::{vrshrn_n_u16, vrsraq_n_u16};
  vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(n, n))
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn luma_div255_high_u8_neon(lo: core::arch::aarch64::uint8x8_t, hi: core::arch::aarch64::uint16x8_t) -> core::arch::aarch64::uint8x16_t {
  use core::arch::aarch64::{vrshrn_high_n_u16, vrsraq_n_u16};
  vrshrn_high_n_u16::<8>(lo, vrsraq_n_u16::<8>(hi, hi))
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn luma_over_packed_4_neon(d: core::arch::aarch64::uint8x16_t, s: core::arch::aarch64::uint8x16_t, aidx: core::arch::aarch64::uint8x16_t) -> core::arch::aarch64::uint8x16_t {
  use core::arch::aarch64::{vaddhn_high_u16, vaddhn_u16, vdupq_n_u16, vget_low_u8, vmull_high_u8, vmull_u8, vqaddq_u8, vqtbl1q_u8, vsubq_u8};
  let sa = vqtbl1q_u8(s, aidx);
  let c255 = vdupq_n_u16(255);
  let p_lo = vmull_u8(vget_low_u8(d), vget_low_u8(sa));
  let p_hi = vmull_high_u8(d, sa);
  let sub = vaddhn_high_u16(vaddhn_u16(p_lo, c255), p_hi, c255);
  vqaddq_u8(s, vsubq_u8(d, sub))
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
/// # Safety
///
/// NEON must be available (architecturally mandatory on aarch64). No memory precondition (only a 4-element
/// stack array is loaded).
unsafe fn luma_4_neon(
  sv: core::arch::aarch64::uint32x4_t,
  all_opaque: bool,
  low_w: u32,
  high_w: u32,
  ff_32: core::arch::aarch64::uint32x4_t,
  c255000: core::arch::aarch64::uint32x4_t,
  luma_idx: core::arch::aarch64::uint8x16_t,
) -> core::arch::aarch64::uint8x16_t {
  use core::arch::aarch64::{
    vandq_u32, vgetq_lane_u32, vld1q_u32, vminq_u32, vmlaq_n_u32, vmulq_n_u32, vmulq_u32, vqdmulhq_n_s32, vqtbl1q_u8, vreinterpretq_s32_u32, vreinterpretq_u32_s32,
    vreinterpretq_u8_u32, vshrq_n_u32,
  };
  let mut low = vandq_u32(sv, ff_32);
  let mut g = vandq_u32(vshrq_n_u32::<8>(sv), ff_32);
  let mut high = vandq_u32(vshrq_n_u32::<16>(sv), ff_32);
  let sum = if all_opaque {
    vmlaq_n_u32(vmlaq_n_u32(vmulq_n_u32(low, low_w), g, 587), high, high_w)
  } else {
    let a = vshrq_n_u32::<24>(sv);
    let recips = [
      UNPREMULT_RECIP[vgetq_lane_u32::<0>(a) as usize],
      UNPREMULT_RECIP[vgetq_lane_u32::<1>(a) as usize],
      UNPREMULT_RECIP[vgetq_lane_u32::<2>(a) as usize],
      UNPREMULT_RECIP[vgetq_lane_u32::<3>(a) as usize],
    ];
    // SAFETY: `recips` is a 4-element `[u32; 4]` stack array (exactly one `uint32x4_t`);
    // NEON is enabled by this function's `#[target_feature]`.
    let rv = unsafe { vld1q_u32(recips.as_ptr()) };
    low = vshrq_n_u32::<16>(vmulq_u32(low, rv));
    g = vshrq_n_u32::<16>(vmulq_u32(g, rv));
    high = vshrq_n_u32::<16>(vmulq_u32(high, rv));
    vminq_u32(vmlaq_n_u32(vmlaq_n_u32(vmulq_n_u32(low, low_w), g, 587), high, high_w), c255000)
  };
  // Exact `sum / 1000` for all `0..=255_000` via single `sqdmulh`.
  let luma_u32 = vreinterpretq_u32_s32(vqdmulhq_n_s32(vreinterpretq_s32_u32(sum), 2_147_484));
  vqtbl1q_u8(vreinterpretq_u8_u32(luma_u32), luma_idx)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
/// # Safety
///
/// NEON must be available (architecturally mandatory on aarch64). All memory accesses are bounded
/// internally by `len / width` of each slice and by `width`; the three slices are disjoint `&mut` borrows. No memory
/// precondition.
unsafe fn composite_matte_luma_over_rows_neon(
  destination: &mut [u32],
  target: &mut [u32],
  source: &mut [u32],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
  low_weight: u32,
  high_weight: u32,
  dst_clear: bool,
  clear: bool,
  inverted: bool,
) {
  use core::arch::aarch64::{
    vandq_u32, vdupq_n_u32, vdupq_n_u8, vget_low_u8, vld1q_u32, vld1q_u8, vmaxvq_u32, vminvq_u32, vmull_high_u8, vmull_u8, vorrq_u32, vreinterpretq_u32_u8, vreinterpretq_u8_u32,
    vst1q_u32, vst1q_u8, vsubq_u8,
  };
  let full_op = opacity == 255;
  let op = u32::from(opacity);
  let dst_h = destination.len() / width;
  let tgt_h = target.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(tgt_h).min(src_h);
  let max_rows = tgt_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (0, max_rows)
  } else {
    if op == 0 {
      return;
    }
    (comp_y0.min(comp_end), comp_end)
  };
  if y_start >= y_end {
    return;
  }

  let alpha_idx_arr: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  let luma_idx_arr: [u8; 16] = [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12];
  // SAFETY: Fixed 16-byte stack arrays; NEON is mandatory on aarch64.
  let (aidx, luma_idx) = unsafe { (vld1q_u8(alpha_idx_arr.as_ptr()), vld1q_u8(luma_idx_arr.as_ptr())) };
  let clear_zero = core::hint::black_box(vdupq_n_u32(0));
  let full_u8 = vdupq_n_u8(255);
  let op_q = vdupq_n_u8(op as u8);
  let op_d = vget_low_u8(op_q);
  let ff_32 = vdupq_n_u32(255);
  let c255000 = vdupq_n_u32(255_000);

  let dst_base = destination.as_mut_ptr();
  let tgt_base = target.as_mut_ptr();
  let src_base = source.as_mut_ptr();

  // SAFETY: Same row bounds and disjointness invariants as AVX-512 kernel above.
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
    let do_comp = op != 0 && y >= comp_y0 && y < comp_end && tx0 < tx1;
    if !do_comp {
      if clear {
        if tx0 < tx1 {
          clear_span_luma_neon(tgt_base.add(row + tx0), tx1 - tx0, clear_zero);
        }
        if sx0 < sx1 {
          clear_span_luma_neon(src_base.add(row + sx0), sx1 - sx0, clear_zero);
        }
      }
      continue;
    }

    let ix0 = tx0.max(sx0);
    let ix1 = tx1.min(sx1);
    if !inverted {
      if ix0 >= ix1 {
        if clear {
          clear_span_luma_neon(tgt_base.add(row + tx0), tx1 - tx0, clear_zero);
          if sx0 < sx1 {
            clear_span_luma_neon(src_base.add(row + sx0), sx1 - sx0, clear_zero);
          }
        }
        continue;
      }
      if clear {
        if tx0 < ix0 {
          clear_span_luma_neon(tgt_base.add(row + tx0), ix0 - tx0, clear_zero);
        }
        if sx0 < ix0 {
          clear_span_luma_neon(src_base.add(row + sx0), ix0 - sx0, clear_zero);
        }
      }
    } else if ix0 >= ix1 {
      if dst_clear && full_op {
        core::ptr::copy_nonoverlapping(tgt_base.add(row + tx0), dst_base.add(row + tx0), tx1 - tx0);
      } else {
        crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_base.add(row + tx0), tx1 - tx0), core::slice::from_raw_parts(tgt_base.add(row + tx0), tx1 - tx0), op);
      }
      if clear {
        clear_span_luma_neon(tgt_base.add(row + tx0), tx1 - tx0, clear_zero);
        if sx0 < sx1 {
          clear_span_luma_neon(src_base.add(row + sx0), sx1 - sx0, clear_zero);
        }
      }
      continue;
    } else {
      if tx0 < ix0 {
        if dst_clear && full_op {
          core::ptr::copy_nonoverlapping(tgt_base.add(row + tx0), dst_base.add(row + tx0), ix0 - tx0);
        } else {
          crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_base.add(row + tx0), ix0 - tx0), core::slice::from_raw_parts(tgt_base.add(row + tx0), ix0 - tx0), op);
        }
        if clear {
          clear_span_luma_neon(tgt_base.add(row + tx0), ix0 - tx0, clear_zero);
        }
      }
      if clear && sx0 < ix0 {
        clear_span_luma_neon(src_base.add(row + sx0), ix0 - sx0, clear_zero);
      }
    }

    let mut x = ix0;
    while x + 8 <= ix1 {
      let off = row + x;
      let dp = dst_base.add(off);
      let tp = tgt_base.add(off);
      let sp = src_base.add(off);
      let t0 = vld1q_u32(tp);
      let t1 = vld1q_u32(tp.add(4));
      let s0 = vld1q_u32(sp);
      let s1 = vld1q_u32(sp.add(4));
      let t_any = vmaxvq_u32(vorrq_u32(t0, t1));
      let s_or = vorrq_u32(s0, s1);
      let s_any = vmaxvq_u32(s_or);
      if clear {
        if t_any != 0 {
          vst1q_u32(tp, clear_zero);
          vst1q_u32(tp.add(4), clear_zero);
        }
        if s_any != 0 {
          vst1q_u32(sp, clear_zero);
          vst1q_u32(sp.add(4), clear_zero);
        }
      }
      if t_any != 0 && (inverted || s_any != 0) {
        let s_min = vminvq_u32(vandq_u32(s0, s1));
        let all_s_opaque = s_min >= 0xff00_0000;
        let all_full_factor = if all_s_opaque {
          if s_min == 0xffff_ffff {
            if inverted {
              x += 8;
              continue;
            }
            true
          } else if s_any == 0xff00_0000 {
            if !inverted {
              x += 8;
              continue;
            }
            true
          } else {
            false
          }
        } else {
          inverted && s_any == 0
        };

        if all_full_factor {
          if full_op {
            if dst_clear || vminvq_u32(vandq_u32(t0, t1)) >= 0xff00_0000 {
              vst1q_u32(dp, t0);
              vst1q_u32(dp.add(4), t1);
            } else {
              let d0 = vld1q_u8(dp.cast::<u8>());
              let d1 = vld1q_u8(dp.add(4).cast::<u8>());
              vst1q_u8(dp.cast::<u8>(), luma_over_packed_4_neon(d0, vreinterpretq_u8_u32(t0), aidx));
              vst1q_u8(dp.add(4).cast::<u8>(), luma_over_packed_4_neon(d1, vreinterpretq_u8_u32(t1), aidx));
            }
          } else {
            let t0_8 = vreinterpretq_u8_u32(t0);
            let t1_8 = vreinterpretq_u8_u32(t1);
            let m0 = luma_div255_high_u8_neon(luma_div255_u8_neon(vmull_u8(vget_low_u8(t0_8), op_d)), vmull_high_u8(t0_8, op_q));
            let m1 = luma_div255_high_u8_neon(luma_div255_u8_neon(vmull_u8(vget_low_u8(t1_8), op_d)), vmull_high_u8(t1_8, op_q));
            if dst_clear {
              vst1q_u8(dp.cast::<u8>(), m0);
              vst1q_u8(dp.add(4).cast::<u8>(), m1);
            } else {
              let d0 = vld1q_u8(dp.cast::<u8>());
              let d1 = vld1q_u8(dp.add(4).cast::<u8>());
              vst1q_u8(dp.cast::<u8>(), luma_over_packed_4_neon(d0, m0, aidx));
              vst1q_u8(dp.add(4).cast::<u8>(), luma_over_packed_4_neon(d1, m1, aidx));
            }
          }
        } else {
          let mut f0 = luma_4_neon(s0, all_s_opaque, low_weight, high_weight, ff_32, c255000, luma_idx);
          let mut f1 = luma_4_neon(s1, all_s_opaque, low_weight, high_weight, ff_32, c255000, luma_idx);
          if inverted {
            f0 = vsubq_u8(full_u8, f0);
            f1 = vsubq_u8(full_u8, f1);
          }
          if vmaxvq_u32(vorrq_u32(vreinterpretq_u32_u8(f0), vreinterpretq_u32_u8(f1))) != 0 {
            let t0_8 = vreinterpretq_u8_u32(t0);
            let t1_8 = vreinterpretq_u8_u32(t1);
            let mut m0 = luma_div255_high_u8_neon(luma_div255_u8_neon(vmull_u8(vget_low_u8(t0_8), vget_low_u8(f0))), vmull_high_u8(t0_8, f0));
            let mut m1 = luma_div255_high_u8_neon(luma_div255_u8_neon(vmull_u8(vget_low_u8(t1_8), vget_low_u8(f1))), vmull_high_u8(t1_8, f1));
            if !full_op {
              m0 = luma_div255_high_u8_neon(luma_div255_u8_neon(vmull_u8(vget_low_u8(m0), op_d)), vmull_high_u8(m0, op_q));
              m1 = luma_div255_high_u8_neon(luma_div255_u8_neon(vmull_u8(vget_low_u8(m1), op_d)), vmull_high_u8(m1, op_q));
            }
            if dst_clear || vminvq_u32(vandq_u32(vreinterpretq_u32_u8(m0), vreinterpretq_u32_u8(m1))) >= 0xff00_0000 {
              vst1q_u8(dp.cast::<u8>(), m0);
              vst1q_u8(dp.add(4).cast::<u8>(), m1);
            } else {
              let d0 = vld1q_u8(dp.cast::<u8>());
              let d1 = vld1q_u8(dp.add(4).cast::<u8>());
              vst1q_u8(dp.cast::<u8>(), luma_over_packed_4_neon(d0, m0, aidx));
              vst1q_u8(dp.add(4).cast::<u8>(), luma_over_packed_4_neon(d1, m1, aidx));
            }
          }
        }
      }
      x += 8;
    }

    while x < ix1 {
      let off = row + x;
      luma_over_pixel_scalar(
        &mut *dst_base.add(off),
        &mut *tgt_base.add(off),
        &mut *src_base.add(off),
        low_weight,
        high_weight,
        op,
        dst_clear,
        clear,
        inverted,
      );
      x += 1;
    }

    if !inverted {
      if clear {
        if ix1 < tx1 {
          clear_span_luma_neon(tgt_base.add(row + ix1), tx1 - ix1, clear_zero);
        }
        if ix1 < sx1 {
          clear_span_luma_neon(src_base.add(row + ix1), sx1 - ix1, clear_zero);
        }
      }
    } else {
      if ix1 < tx1 {
        if dst_clear && full_op {
          core::ptr::copy_nonoverlapping(tgt_base.add(row + ix1), dst_base.add(row + ix1), tx1 - ix1);
        } else {
          crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_base.add(row + ix1), tx1 - ix1), core::slice::from_raw_parts(tgt_base.add(row + ix1), tx1 - ix1), op);
        }
        if clear {
          clear_span_luma_neon(tgt_base.add(row + ix1), tx1 - ix1, clear_zero);
        }
      }
      if clear && ix1 < sx1 {
        clear_span_luma_neon(src_base.add(row + ix1), sx1 - ix1, clear_zero);
      }
    }
  }
  }
}

/// Fused Luma / LumaInverted track-matte + source-over composite + optional
/// L1-hot clearing of BOTH `target` and `source` dirty rows in a single pass.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn composite_matte_luma_over_rows(
  destination: &mut [u32],
  target: &mut [u32],
  source: &mut [u32],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
  inverted: bool,
  order: crate::ChannelOrder,
  dst_clear: bool,
  clear: bool,
) {
  if width == 0 {
    return;
  }
  let (low_weight, high_weight) = match order {
    crate::ChannelOrder::Rgba => (299u32, 114u32),
    crate::ChannelOrder::Bgra => (114u32, 299u32),
  };

  #[cfg(target_arch = "x86_64")]
  {
    if crate::simd::use_avx512() {
      // SAFETY: `crate::simd::use_avx512()` guarantees avx2/avx512f/avx512bw/avx512dq/avx512vl.
      unsafe {
        composite_matte_luma_over_rows_avx512(
          destination,
          target,
          source,
          width,
          target_rows,
          source_rows,
          comp_y0,
          comp_y1,
          opacity,
          low_weight,
          high_weight,
          dst_clear,
          clear,
          inverted,
        );
      }
      return;
    }
    if crate::simd::use_avx2() {
      // SAFETY: `crate::simd::use_avx2()` guarantees AVX2 support.
      unsafe {
        composite_matte_luma_over_rows_avx2(
          destination,
          target,
          source,
          width,
          target_rows,
          source_rows,
          comp_y0,
          comp_y1,
          opacity,
          low_weight,
          high_weight,
          dst_clear,
          clear,
          inverted,
        );
      }
      return;
    }
  }

  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe {
      composite_matte_luma_over_rows_neon(
        destination,
        target,
        source,
        width,
        target_rows,
        source_rows,
        comp_y0,
        comp_y1,
        opacity,
        low_weight,
        high_weight,
        dst_clear,
        clear,
        inverted,
      );
    }
    return;
  }

  #[cfg(not(target_arch = "aarch64"))]
  composite_matte_luma_over_rows_scalar(
    destination,
    target,
    source,
    width,
    target_rows,
    source_rows,
    comp_y0,
    comp_y1,
    opacity,
    inverted,
    low_weight,
    high_weight,
    dst_clear,
    clear,
  );
}

#[cfg(any(test, not(target_arch = "aarch64")))]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn composite_matte_luma_over_rows_scalar(
  destination: &mut [u32],
  target: &mut [u32],
  source: &mut [u32],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
  inverted: bool,
  low_weight: u32,
  high_weight: u32,
  dst_clear: bool,
  clear: bool,
) {
  let dst_h = destination.len() / width;
  let tgt_h = target.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(tgt_h).min(src_h);
  let max_rows = tgt_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (0, max_rows)
  } else {
    if opacity == 0 {
      return;
    }
    (comp_y0.min(comp_end), comp_end)
  };
  let op = u32::from(opacity);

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
    let do_comp = opacity != 0 && y >= comp_y0 && y < comp_end && tx0 < tx1;
    if !do_comp {
      if clear {
        if tx0 < tx1 {
          crate::simd::fill_u32_fast(&mut target[row + tx0..row + tx1], 0);
        }
        if sx0 < sx1 {
          crate::simd::fill_u32_fast(&mut source[row + sx0..row + sx1], 0);
        }
      }
      continue;
    }
    let ix0 = tx0.max(sx0);
    let ix1 = tx1.min(sx1);
    if !inverted {
      if ix0 >= ix1 {
        if clear {
          crate::simd::fill_u32_fast(&mut target[row + tx0..row + tx1], 0);
          if sx0 < sx1 {
            crate::simd::fill_u32_fast(&mut source[row + sx0..row + sx1], 0);
          }
        }
        continue;
      }
      if clear {
        if tx0 < ix0 {
          crate::simd::fill_u32_fast(&mut target[row + tx0..row + ix0], 0);
        }
        if sx0 < ix0 {
          crate::simd::fill_u32_fast(&mut source[row + sx0..row + ix0], 0);
        }
      }
    } else if ix0 >= ix1 {
      crate::simd::composite_over_span(&mut destination[row + tx0..row + tx1], &target[row + tx0..row + tx1], op);
      if clear {
        crate::simd::fill_u32_fast(&mut target[row + tx0..row + tx1], 0);
        if sx0 < sx1 {
          crate::simd::fill_u32_fast(&mut source[row + sx0..row + sx1], 0);
        }
      }
      continue;
    } else {
      if tx0 < ix0 {
        crate::simd::composite_over_span(&mut destination[row + tx0..row + ix0], &target[row + tx0..row + ix0], op);
        if clear {
          crate::simd::fill_u32_fast(&mut target[row + tx0..row + ix0], 0);
        }
      }
      if clear && sx0 < ix0 {
        crate::simd::fill_u32_fast(&mut source[row + sx0..row + ix0], 0);
      }
    }

    let dst_row = &mut destination[row + ix0..row + ix1];
    let tgt_row = &mut target[row + ix0..row + ix1];
    let src_row = &mut source[row + ix0..row + ix1];
    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn luma_px_cold(d: &mut u32, t: &mut u32, s: &mut u32, lw: u32, hw: u32, op: u32, dst_clear: bool, clear: bool, inv: bool) {
      luma_over_pixel_scalar(d, t, s, lw, hw, op, dst_clear, clear, inv);
    }
    for ((d, t), s) in dst_row.iter_mut().zip(tgt_row.iter_mut()).zip(src_row.iter_mut()) {
      #[cfg(target_arch = "x86_64")]
      luma_px_cold(d, t, s, low_weight, high_weight, op, dst_clear, clear, inverted);
      #[cfg(not(target_arch = "x86_64"))]
      luma_over_pixel_scalar(d, t, s, low_weight, high_weight, op, dst_clear, clear, inverted);
    }

    if !inverted {
      if clear {
        if ix1 < tx1 {
          crate::simd::fill_u32_fast(&mut target[row + ix1..row + tx1], 0);
        }
        if ix1 < sx1 {
          crate::simd::fill_u32_fast(&mut source[row + ix1..row + sx1], 0);
        }
      }
    } else {
      if ix1 < tx1 {
        crate::simd::composite_over_span(&mut destination[row + ix1..row + tx1], &target[row + ix1..row + tx1], op);
        if clear {
          crate::simd::fill_u32_fast(&mut target[row + ix1..row + tx1], 0);
        }
      }
      if clear && ix1 < sx1 {
        crate::simd::fill_u32_fast(&mut source[row + ix1..row + sx1], 0);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Hoisted fused Alpha8 (`u8`) track-matte + source-over + L1-hot clear kernels
// (AVX-512 16px, AVX2 8px, ARM64 NEON 8px/4px, Scalar fallback).
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn div255_round_m512(
  n: core::arch::x86_64::__m512i,
  c127: core::arch::x86_64::__m512i,
  c8081: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m512i {
  use core::arch::x86_64::{_mm512_add_epi16, _mm512_mulhi_epu16, _mm512_srli_epi16};
  _mm512_srli_epi16::<7>(_mm512_mulhi_epu16(_mm512_add_epi16(n, c127), c8081))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn div255_round_m256(
  n: core::arch::x86_64::__m256i,
  c127: core::arch::x86_64::__m256i,
  c8081: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
  use core::arch::x86_64::{_mm256_add_epi16, _mm256_mulhi_epu16, _mm256_srli_epi16};
  _mm256_srli_epi16::<7>(_mm256_mulhi_epu16(_mm256_add_epi16(n, c127), c8081))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn div255_round_m128(
  n: core::arch::x86_64::__m128i,
  c127: core::arch::x86_64::__m128i,
  c8081: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
  use core::arch::x86_64::{_mm_add_epi16, _mm_mulhi_epu16, _mm_srli_epi16};
  _mm_srli_epi16::<7>(_mm_mulhi_epu16(_mm_add_epi16(n, c127), c8081))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn expand_8_alpha_u16_avx2(f8: core::arch::x86_64::__m128i) -> (core::arch::x86_64::__m256i, core::arch::x86_64::__m256i) {
  use core::arch::x86_64::{_mm256_castsi128_si256, _mm256_inserti128_si256, _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpacklo_epi16, _mm_unpacklo_epi32};
  let f0123 = _mm_unpacklo_epi16(f8, f8);
  let fl = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_unpacklo_epi32(f0123, f0123)), _mm_unpackhi_epi32(f0123, f0123));
  let f4567 = _mm_unpackhi_epi16(f8, f8);
  let fh = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_unpacklo_epi32(f4567, f4567)), _mm_unpackhi_epi32(f4567, f4567));
  (fl, fh)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
/// # Safety
///
/// The running CPU must support AVX2 + AVX-512F/BW/DQ/VL (callers check `crate::simd::use_avx512()`). All
/// memory accesses are bounded internally by `len / width` of each slice and by `width`; the three slices are disjoint `&mut`
/// borrows. No memory precondition.
unsafe fn composite_matte_alpha8_over_rows_avx512<const FAST: bool>(
  destination: &mut [u32],
  target: &mut [u32],
  source: &mut [u8],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  clear_y0: usize,
  clear_y1: usize,
  opacity: u8,
  source_opacity: u8,
  dst_clear: bool,
  clear: bool,
  inverted: bool,
) {
  use core::arch::x86_64::{
    _mm256_add_epi16, _mm256_and_si256, _mm256_castsi256_si128, _mm256_cmpeq_epi32, _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_movemask_epi8,
    _mm256_mullo_epi16, _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_shufflehi_epi16, _mm256_shufflelo_epi16, _mm256_srli_epi16,
    _mm256_storeu_si256, _mm256_sub_epi16, _mm256_testz_si256, _mm512_add_epi16, _mm512_and_si512, _mm512_castsi256_si512, _mm512_castsi512_si128, _mm512_castsi512_si256,
    _mm512_cmpeq_epi32_mask, _mm512_cvtepu8_epi16, _mm512_cvtusepi16_epi8, _mm512_extracti64x4_epi64, _mm512_inserti64x4, _mm512_loadu_si512, _mm512_mullo_epi16,
    _mm512_permutexvar_epi16, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_setzero_si512, _mm512_shufflehi_epi16, _mm512_shufflelo_epi16, _mm512_srli_epi16, _mm512_storeu_si512,
    _mm512_sub_epi16, _mm512_test_epi32_mask, _mm_cmpeq_epi8, _mm_cvtepu8_epi16, _mm_cvtsi64_si128, _mm_loadu_si128, _mm_movemask_epi8, _mm_mullo_epi16, _mm_set1_epi16,
    _mm_set1_epi8, _mm_storeu_si128, _mm_sub_epi16, _mm_testz_si128,
  };
  let clear = if FAST { true } else { clear };
  let inverted = if FAST { false } else { inverted };
  let opacity = if FAST { 255 } else { opacity };
  let source_opacity = if FAST { 255 } else { source_opacity };
  if width == 0 {
    return;
  }
  let dst_h = destination.len() / width;
  let tgt_h = target.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(tgt_h).min(src_h);
  let max_rows = tgt_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (clear_y0.min(max_rows), clear_y1.min(max_rows))
  } else {
    if opacity == 0 || (!inverted && source_opacity == 0) {
      return;
    }
    (comp_y0.min(comp_end), comp_end)
  };
  if y_start >= y_end {
    return;
  }

  const REP4_LO: [i16; 32] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7];
  const REP4_HI: [i16; 32] = [8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15];

  let dst_base = destination.as_mut_ptr();
  let tgt_base = target.as_mut_ptr();
  let src_base = source.as_mut_ptr();
  let zero = _mm512_setzero_si512();
  let zero256 = _mm512_castsi512_si256(zero);
  let zero128 = _mm512_castsi512_si128(zero);
  let ff128 = _mm_set1_epi8(-1);
  let full256 = _mm256_set1_epi16(255);
  let full128 = _mm_set1_epi16(255);
  let c256_512 = _mm512_set1_epi16(256);
  let c256_256 = _mm256_set1_epi16(256);
  let c127_512 = _mm512_set1_epi16(127);
  let c8081_512 = _mm512_set1_epi16(0x8081u16 as i16);
  let c127_256 = _mm256_set1_epi16(127);
  let c8081_256 = _mm256_set1_epi16(0x8081u16 as i16);
  let c127_128 = _mm_set1_epi16(127);
  let c8081_128 = _mm_set1_epi16(0x8081u16 as i16);
  let op_q = _mm512_set1_epi16(i16::from(opacity));
  let op_q256 = _mm256_set1_epi16(i16::from(opacity));
  let src_op_q256 = _mm256_set1_epi16(i16::from(source_opacity));
  let src_op_q128 = _mm_set1_epi16(i16::from(source_opacity));
  let alpha_mask = _mm512_set1_epi32(0xff00_0000u32 as i32);
  let alpha_mask256 = _mm256_set1_epi32(0xff00_0000u32 as i32);
  let op_u32 = u32::from(opacity);
  let src_op_u32 = u32::from(source_opacity);

  // SAFETY: Every `row + x` accessed below satisfies:
  // - `y < tgt_h` and `tx0 <= tx1 <= width` => `y * width + tx1 <= target.len()`,
  // - `y < src_h` and `sx0 <= sx1 <= width` => `y * width + sx1 <= source.len()`,
  // - `y < comp_end <= dst_h` and `x1 <= width` => `y * width + x1 <= destination.len()`.
  // `REP4_LO`/`REP4_HI` are 64-byte static arrays, and all three buffers are disjoint mutable borrows.
  unsafe {
    let rep4_lo = _mm512_loadu_si512(REP4_LO.as_ptr().cast());
    let rep4_hi = _mm512_loadu_si512(REP4_HI.as_ptr().cast());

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
            clear_span_luma_avx512(tgt_base.add(row + tx0), tx1 - tx0, zero);
          }
          if sx0 < sx1 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
          }
        }
        continue;
      }

      let ix0 = tx0.max(sx0);
      let ix1 = tx1.min(sx1);
      if !inverted {
        if ix0 >= ix1 {
          if clear {
            clear_span_luma_avx512(tgt_base.add(row + tx0), tx1 - tx0, zero);
            if sx0 < sx1 {
              core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
            }
          }
          continue;
        }
        if clear {
          if tx0 < ix0 {
            clear_span_luma_avx512(tgt_base.add(row + tx0), ix0 - tx0, zero);
          }
          if sx0 < ix0 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
          }
        }
      } else if source_opacity == 0 || ix0 >= ix1 {
        let len = tx1 - tx0;
        if dst_clear && opacity == 255 {
          core::ptr::copy_nonoverlapping(tgt_base.add(row + tx0), dst_base.add(row + tx0), len);
        } else {
          crate::simd::composite_over_span(
            core::slice::from_raw_parts_mut(dst_base.add(row + tx0), len),
            core::slice::from_raw_parts(tgt_base.add(row + tx0), len),
            op_u32,
          );
        }
        if clear {
          clear_span_luma_avx512(tgt_base.add(row + tx0), len, zero);
          if sx0 < sx1 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
          }
        }
        continue;
      } else {
        if tx0 < ix0 {
          let len = ix0 - tx0;
          if dst_clear && opacity == 255 {
            core::ptr::copy_nonoverlapping(tgt_base.add(row + tx0), dst_base.add(row + tx0), len);
          } else {
            crate::simd::composite_over_span(
              core::slice::from_raw_parts_mut(dst_base.add(row + tx0), len),
              core::slice::from_raw_parts(tgt_base.add(row + tx0), len),
              op_u32,
            );
          }
          if clear {
            clear_span_luma_avx512(tgt_base.add(row + tx0), len, zero);
          }
        }
        if clear && sx0 < ix0 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
        }
      }

      let mut dp = dst_base.add(row + ix0);
      let mut tp = tgt_base.add(row + ix0);
      let mut sp = src_base.add(row + ix0);
      let mut rem = ix1 - ix0;

      while rem >= 16 {
        let t0 = _mm512_loadu_si512(tp.cast());
        let s8 = _mm_loadu_si128(sp.cast());
        let t_nz = _mm512_test_epi32_mask(t0, t0);
        let s_zero = _mm_testz_si128(s8, s8) != 0;
        if clear {
          if t_nz != 0 {
            _mm512_storeu_si512(tp.cast(), zero);
          }
          if !s_zero {
            _mm_storeu_si128(sp.cast(), zero128);
          }
        }
        if t_nz != 0 {
          let s_full = source_opacity == 255 && _mm_movemask_epi8(_mm_cmpeq_epi8(s8, ff128)) == 0xffff;
          let skip_chunk = if !inverted { s_zero } else { s_full };
          if !skip_chunk {
            let factor_full = if !inverted { s_full } else { s_zero };
            if factor_full {
              if opacity == 255 {
                if dst_clear || _mm512_cmpeq_epi32_mask(_mm512_and_si512(t0, alpha_mask), alpha_mask) == 0xffff {
                  _mm512_storeu_si512(dp.cast(), t0);
                } else {
                  let d0 = _mm512_loadu_si512(dp.cast());
                  let t_lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(t0));
                  let t_hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(t0));
                  let inv1_lo = _mm512_sub_epi16(c256_512, _mm512_shufflehi_epi16::<0xff>(_mm512_shufflelo_epi16::<0xff>(t_lo)));
                  let inv1_hi = _mm512_sub_epi16(c256_512, _mm512_shufflehi_epi16::<0xff>(_mm512_shufflelo_epi16::<0xff>(t_hi)));
                  let d_lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(d0));
                  let d_hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(d0));
                  let out_lo = _mm512_add_epi16(t_lo, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_lo, inv1_lo)));
                  let out_hi = _mm512_add_epi16(t_hi, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_hi, inv1_hi)));
                  let packed = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm512_cvtusepi16_epi8(out_lo)), _mm512_cvtusepi16_epi8(out_hi));
                  _mm512_storeu_si512(dp.cast(), packed);
                }
              } else {
                let t_lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(t0));
                let t_hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(t0));
                let sc_lo = div255_round_m512(_mm512_mullo_epi16(t_lo, op_q), c127_512, c8081_512);
                let sc_hi = div255_round_m512(_mm512_mullo_epi16(t_hi, op_q), c127_512, c8081_512);
                if dst_clear {
                  let packed = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm512_cvtusepi16_epi8(sc_lo)), _mm512_cvtusepi16_epi8(sc_hi));
                  _mm512_storeu_si512(dp.cast(), packed);
                } else {
                  let d0 = _mm512_loadu_si512(dp.cast());
                  let inv1_lo = _mm512_sub_epi16(c256_512, _mm512_shufflehi_epi16::<0xff>(_mm512_shufflelo_epi16::<0xff>(sc_lo)));
                  let inv1_hi = _mm512_sub_epi16(c256_512, _mm512_shufflehi_epi16::<0xff>(_mm512_shufflelo_epi16::<0xff>(sc_hi)));
                  let d_lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(d0));
                  let d_hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(d0));
                  let out_lo = _mm512_add_epi16(sc_lo, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_lo, inv1_lo)));
                  let out_hi = _mm512_add_epi16(sc_hi, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_hi, inv1_hi)));
                  let packed = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm512_cvtusepi16_epi8(out_lo)), _mm512_cvtusepi16_epi8(out_hi));
                  _mm512_storeu_si512(dp.cast(), packed);
                }
              }
            } else {
              let mut f16 = _mm256_cvtepu8_epi16(s8);
              if source_opacity != 255 {
                f16 = div255_round_m256(_mm256_mullo_epi16(f16, src_op_q256), c127_256, c8081_256);
              }
              if inverted {
                f16 = _mm256_sub_epi16(full256, f16);
              }
              let f512 = _mm512_castsi256_si512(f16);
              let fl = _mm512_permutexvar_epi16(rep4_lo, f512);
              let fh = _mm512_permutexvar_epi16(rep4_hi, f512);
              let t_lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(t0));
              let t_hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(t0));
              let mut m_lo = div255_round_m512(_mm512_mullo_epi16(t_lo, fl), c127_512, c8081_512);
              let mut m_hi = div255_round_m512(_mm512_mullo_epi16(t_hi, fh), c127_512, c8081_512);
              if opacity != 255 {
                m_lo = div255_round_m512(_mm512_mullo_epi16(m_lo, op_q), c127_512, c8081_512);
                m_hi = div255_round_m512(_mm512_mullo_epi16(m_hi, op_q), c127_512, c8081_512);
              }
              if dst_clear {
                let packed = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm512_cvtusepi16_epi8(m_lo)), _mm512_cvtusepi16_epi8(m_hi));
                _mm512_storeu_si512(dp.cast(), packed);
              } else {
                let d0 = _mm512_loadu_si512(dp.cast());
                let inv1_lo = _mm512_sub_epi16(c256_512, _mm512_shufflehi_epi16::<0xff>(_mm512_shufflelo_epi16::<0xff>(m_lo)));
                let inv1_hi = _mm512_sub_epi16(c256_512, _mm512_shufflehi_epi16::<0xff>(_mm512_shufflelo_epi16::<0xff>(m_hi)));
                let d_lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(d0));
                let d_hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(d0));
                let out_lo = _mm512_add_epi16(m_lo, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_lo, inv1_lo)));
                let out_hi = _mm512_add_epi16(m_hi, _mm512_srli_epi16::<8>(_mm512_mullo_epi16(d_hi, inv1_hi)));
                let packed = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm512_cvtusepi16_epi8(out_lo)), _mm512_cvtusepi16_epi8(out_hi));
                _mm512_storeu_si512(dp.cast(), packed);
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
        let s_bits = core::ptr::read_unaligned(sp.cast::<u64>());
        let t_nz = _mm256_testz_si256(t0, t0) == 0;
        if clear {
          if t_nz {
            _mm256_storeu_si256(tp.cast(), zero256);
          }
          if s_bits != 0 {
            core::ptr::write_unaligned(sp.cast::<u64>(), 0u64);
          }
        }
        if t_nz {
          let s_zero = s_bits == 0;
          let s_full = source_opacity == 255 && s_bits == u64::MAX;
          let skip_chunk = if !inverted { s_zero } else { s_full };
          if !skip_chunk {
            let factor_full = if !inverted { s_full } else { s_zero };
            if factor_full {
              if opacity == 255 {
                if dst_clear || _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(t0, alpha_mask256), alpha_mask256)) == -1 {
                  _mm256_storeu_si256(dp.cast(), t0);
                } else {
                  let d0 = _mm256_loadu_si256(dp.cast());
                  let t_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(t0));
                  let t_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(t0));
                  let inv1_lo = _mm256_sub_epi16(c256_256, _mm256_shufflehi_epi16::<0xff>(_mm256_shufflelo_epi16::<0xff>(t_lo)));
                  let inv1_hi = _mm256_sub_epi16(c256_256, _mm256_shufflehi_epi16::<0xff>(_mm256_shufflelo_epi16::<0xff>(t_hi)));
                  let d_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(d0));
                  let d_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(d0));
                  let out_lo = _mm256_add_epi16(t_lo, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_lo, inv1_lo)));
                  let out_hi = _mm256_add_epi16(t_hi, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_hi, inv1_hi)));
                  _mm256_storeu_si256(dp.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(out_lo, out_hi)));
                }
              } else {
                let t_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(t0));
                let t_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(t0));
                let sc_lo = div255_round_m256(_mm256_mullo_epi16(t_lo, op_q256), c127_256, c8081_256);
                let sc_hi = div255_round_m256(_mm256_mullo_epi16(t_hi, op_q256), c127_256, c8081_256);
                if dst_clear {
                  _mm256_storeu_si256(dp.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(sc_lo, sc_hi)));
                } else {
                  let d0 = _mm256_loadu_si256(dp.cast());
                  let inv1_lo = _mm256_sub_epi16(c256_256, _mm256_shufflehi_epi16::<0xff>(_mm256_shufflelo_epi16::<0xff>(sc_lo)));
                  let inv1_hi = _mm256_sub_epi16(c256_256, _mm256_shufflehi_epi16::<0xff>(_mm256_shufflelo_epi16::<0xff>(sc_hi)));
                  let d_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(d0));
                  let d_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(d0));
                  let out_lo = _mm256_add_epi16(sc_lo, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_lo, inv1_lo)));
                  let out_hi = _mm256_add_epi16(sc_hi, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_hi, inv1_hi)));
                  _mm256_storeu_si256(dp.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(out_lo, out_hi)));
                }
              }
            } else {
              let mut f8 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(s_bits as i64));
              if source_opacity != 255 {
                f8 = div255_round_m128(_mm_mullo_epi16(f8, src_op_q128), c127_128, c8081_128);
              }
              if inverted {
                f8 = _mm_sub_epi16(full128, f8);
              }
              let (fl, fh) = expand_8_alpha_u16_avx2(f8);
              let t_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(t0));
              let t_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(t0));
              let mut m_lo = div255_round_m256(_mm256_mullo_epi16(t_lo, fl), c127_256, c8081_256);
              let mut m_hi = div255_round_m256(_mm256_mullo_epi16(t_hi, fh), c127_256, c8081_256);
              if opacity != 255 {
                m_lo = div255_round_m256(_mm256_mullo_epi16(m_lo, op_q256), c127_256, c8081_256);
                m_hi = div255_round_m256(_mm256_mullo_epi16(m_hi, op_q256), c127_256, c8081_256);
              }
              if dst_clear {
                _mm256_storeu_si256(dp.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(m_lo, m_hi)));
              } else {
                let d0 = _mm256_loadu_si256(dp.cast());
                let inv1_lo = _mm256_sub_epi16(c256_256, _mm256_shufflehi_epi16::<0xff>(_mm256_shufflelo_epi16::<0xff>(m_lo)));
                let inv1_hi = _mm256_sub_epi16(c256_256, _mm256_shufflehi_epi16::<0xff>(_mm256_shufflelo_epi16::<0xff>(m_hi)));
                let d_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(d0));
                let d_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(d0));
                let out_lo = _mm256_add_epi16(m_lo, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_lo, inv1_lo)));
                let out_hi = _mm256_add_epi16(m_hi, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_hi, inv1_hi)));
                _mm256_storeu_si256(dp.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(out_lo, out_hi)));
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
        crate::simd::matte_alpha_over_px(&mut *dp, t, u32::from(s) << 24, op_u32, src_op_u32, inverted);
        dp = dp.add(1);
        tp = tp.add(1);
        sp = sp.add(1);
        rem -= 1;
      }

      if !inverted {
        if clear {
          if ix1 < tx1 {
            clear_span_luma_avx512(tgt_base.add(row + ix1), tx1 - ix1, zero);
          }
          if ix1 < sx1 {
            core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
          }
        }
      } else {
        if ix1 < tx1 {
          let len = tx1 - ix1;
          if dst_clear && opacity == 255 {
            core::ptr::copy_nonoverlapping(tgt_base.add(row + ix1), dst_base.add(row + ix1), len);
          } else {
            crate::simd::composite_over_span(
              core::slice::from_raw_parts_mut(dst_base.add(row + ix1), len),
              core::slice::from_raw_parts(tgt_base.add(row + ix1), len),
              op_u32,
            );
          }
          if clear {
            clear_span_luma_avx512(tgt_base.add(row + ix1), len, zero);
          }
        }
        if clear && ix1 < sx1 {
          core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
        }
      }
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
/// # Safety
///
/// The running CPU must support AVX2 (callers check `crate::simd::use_avx2()`). All memory accesses are
/// bounded internally by `len / width` of each slice and by `width`; the three slices are disjoint `&mut` borrows. No memory
/// precondition.
unsafe fn composite_matte_alpha8_over_rows_avx2<const FAST: bool>(
  destination: &mut [u32],
  target: &mut [u32],
  source: &mut [u8],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  clear_y0: usize,
  clear_y1: usize,
  opacity: u8,
  source_opacity: u8,
  dst_clear: bool,
  clear: bool,
  inverted: bool,
) {
  use core::arch::x86_64::{
    _mm256_add_epi16, _mm256_and_si256, _mm256_castsi256_si128, _mm256_cmpeq_epi32, _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_movemask_epi8,
    _mm256_mullo_epi16, _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setzero_si256, _mm256_shufflehi_epi16, _mm256_shufflelo_epi16,
    _mm256_srli_epi16, _mm256_storeu_si256, _mm256_sub_epi16, _mm256_testz_si256, _mm_cvtepu8_epi16, _mm_cvtsi64_si128, _mm_mullo_epi16, _mm_set1_epi16, _mm_sub_epi16,
  };
  let clear = if FAST { true } else { clear };
  let inverted = if FAST { false } else { inverted };
  let opacity = if FAST { 255 } else { opacity };
  let source_opacity = if FAST { 255 } else { source_opacity };
  if width == 0 {
    return;
  }
  let dst_h = destination.len() / width;
  let tgt_h = target.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(tgt_h).min(src_h);
  let max_rows = tgt_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (clear_y0.min(max_rows), clear_y1.min(max_rows))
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
  let zero = _mm256_setzero_si256();
  let full128 = _mm_set1_epi16(255);
  let c256 = _mm256_set1_epi16(256);
  let c127_256 = _mm256_set1_epi16(127);
  let c8081_256 = _mm256_set1_epi16(0x8081u16 as i16);
  let c127_128 = _mm_set1_epi16(127);
  let c8081_128 = _mm_set1_epi16(0x8081u16 as i16);
  let op_q = _mm256_set1_epi16(i16::from(opacity));
  let src_op_q128 = _mm_set1_epi16(i16::from(source_opacity));
  let alpha_mask = _mm256_set1_epi32(0xff00_0000u32 as i32);
  let op_u32 = u32::from(opacity);
  let src_op_u32 = u32::from(source_opacity);

  // SAFETY: Every `row + x` accessed below lies strictly within the corresponding
  // slice bounds (`tgt_h`, `src_h`, `comp_end <= dst_h`), and all three slices are
  // disjoint mutable borrows.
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
            core::ptr::write_bytes(tgt_base.add(row + tx0), 0, tx1 - tx0);
          }
          if sx0 < sx1 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
          }
        }
        continue;
      }

      let ix0 = tx0.max(sx0);
      let ix1 = tx1.min(sx1);
      if !inverted {
        if ix0 >= ix1 {
          if clear {
            core::ptr::write_bytes(tgt_base.add(row + tx0), 0, tx1 - tx0);
            if sx0 < sx1 {
              core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
            }
          }
          continue;
        }
        if clear {
          if tx0 < ix0 {
            core::ptr::write_bytes(tgt_base.add(row + tx0), 0, ix0 - tx0);
          }
          if sx0 < ix0 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
          }
        }
      } else if source_opacity == 0 || ix0 >= ix1 {
        let len = tx1 - tx0;
        if dst_clear && opacity == 255 {
          core::ptr::copy_nonoverlapping(tgt_base.add(row + tx0), dst_base.add(row + tx0), len);
        } else {
          crate::simd::composite_over_span(
            core::slice::from_raw_parts_mut(dst_base.add(row + tx0), len),
            core::slice::from_raw_parts(tgt_base.add(row + tx0), len),
            op_u32,
          );
        }
        if clear {
          core::ptr::write_bytes(tgt_base.add(row + tx0), 0, len);
          if sx0 < sx1 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
          }
        }
        continue;
      } else {
        if tx0 < ix0 {
          let len = ix0 - tx0;
          if dst_clear && opacity == 255 {
            core::ptr::copy_nonoverlapping(tgt_base.add(row + tx0), dst_base.add(row + tx0), len);
          } else {
            crate::simd::composite_over_span(
              core::slice::from_raw_parts_mut(dst_base.add(row + tx0), len),
              core::slice::from_raw_parts(tgt_base.add(row + tx0), len),
              op_u32,
            );
          }
          if clear {
            core::ptr::write_bytes(tgt_base.add(row + tx0), 0, len);
          }
        }
        if clear && sx0 < ix0 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
        }
      }

      let mut dp = dst_base.add(row + ix0);
      let mut tp = tgt_base.add(row + ix0);
      let mut sp = src_base.add(row + ix0);
      let mut rem = ix1 - ix0;

      while rem >= 8 {
        let t0 = _mm256_loadu_si256(tp.cast());
        let s_bits = core::ptr::read_unaligned(sp.cast::<u64>());
        let t_nz = _mm256_testz_si256(t0, t0) == 0;
        if clear {
          if t_nz {
            _mm256_storeu_si256(tp.cast(), zero);
          }
          if s_bits != 0 {
            core::ptr::write_unaligned(sp.cast::<u64>(), 0u64);
          }
        }
        if t_nz {
          let s_zero = s_bits == 0;
          let s_full = source_opacity == 255 && s_bits == u64::MAX;
          let skip_chunk = if !inverted { s_zero } else { s_full };
          if !skip_chunk {
            let factor_full = if !inverted { s_full } else { s_zero };
            if factor_full {
              if opacity == 255 {
                if dst_clear || _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(t0, alpha_mask), alpha_mask)) == -1 {
                  _mm256_storeu_si256(dp.cast(), t0);
                } else {
                  let d0 = _mm256_loadu_si256(dp.cast());
                  let t_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(t0));
                  let t_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(t0));
                  let inv1_lo = _mm256_sub_epi16(c256, _mm256_shufflehi_epi16::<0xff>(_mm256_shufflelo_epi16::<0xff>(t_lo)));
                  let inv1_hi = _mm256_sub_epi16(c256, _mm256_shufflehi_epi16::<0xff>(_mm256_shufflelo_epi16::<0xff>(t_hi)));
                  let d_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(d0));
                  let d_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(d0));
                  let out_lo = _mm256_add_epi16(t_lo, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_lo, inv1_lo)));
                  let out_hi = _mm256_add_epi16(t_hi, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_hi, inv1_hi)));
                  _mm256_storeu_si256(dp.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(out_lo, out_hi)));
                }
              } else {
                let t_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(t0));
                let t_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(t0));
                let sc_lo = div255_round_m256(_mm256_mullo_epi16(t_lo, op_q), c127_256, c8081_256);
                let sc_hi = div255_round_m256(_mm256_mullo_epi16(t_hi, op_q), c127_256, c8081_256);
                if dst_clear {
                  _mm256_storeu_si256(dp.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(sc_lo, sc_hi)));
                } else {
                  let d0 = _mm256_loadu_si256(dp.cast());
                  let inv1_lo = _mm256_sub_epi16(c256, _mm256_shufflehi_epi16::<0xff>(_mm256_shufflelo_epi16::<0xff>(sc_lo)));
                  let inv1_hi = _mm256_sub_epi16(c256, _mm256_shufflehi_epi16::<0xff>(_mm256_shufflelo_epi16::<0xff>(sc_hi)));
                  let d_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(d0));
                  let d_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(d0));
                  let out_lo = _mm256_add_epi16(sc_lo, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_lo, inv1_lo)));
                  let out_hi = _mm256_add_epi16(sc_hi, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_hi, inv1_hi)));
                  _mm256_storeu_si256(dp.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(out_lo, out_hi)));
                }
              }
            } else {
              let mut f8 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(s_bits as i64));
              if source_opacity != 255 {
                f8 = div255_round_m128(_mm_mullo_epi16(f8, src_op_q128), c127_128, c8081_128);
              }
              if inverted {
                f8 = _mm_sub_epi16(full128, f8);
              }
              let (fl, fh) = expand_8_alpha_u16_avx2(f8);
              let t_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(t0));
              let t_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(t0));
              let mut m_lo = div255_round_m256(_mm256_mullo_epi16(t_lo, fl), c127_256, c8081_256);
              let mut m_hi = div255_round_m256(_mm256_mullo_epi16(t_hi, fh), c127_256, c8081_256);
              if opacity != 255 {
                m_lo = div255_round_m256(_mm256_mullo_epi16(m_lo, op_q), c127_256, c8081_256);
                m_hi = div255_round_m256(_mm256_mullo_epi16(m_hi, op_q), c127_256, c8081_256);
              }
              if dst_clear {
                _mm256_storeu_si256(dp.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(m_lo, m_hi)));
              } else {
                let d0 = _mm256_loadu_si256(dp.cast());
                let inv1_lo = _mm256_sub_epi16(c256, _mm256_shufflehi_epi16::<0xff>(_mm256_shufflelo_epi16::<0xff>(m_lo)));
                let inv1_hi = _mm256_sub_epi16(c256, _mm256_shufflehi_epi16::<0xff>(_mm256_shufflelo_epi16::<0xff>(m_hi)));
                let d_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(d0));
                let d_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(d0));
                let out_lo = _mm256_add_epi16(m_lo, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_lo, inv1_lo)));
                let out_hi = _mm256_add_epi16(m_hi, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d_hi, inv1_hi)));
                _mm256_storeu_si256(dp.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(out_lo, out_hi)));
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
        crate::simd::matte_alpha_over_px(&mut *dp, t, u32::from(s) << 24, op_u32, src_op_u32, inverted);
        dp = dp.add(1);
        tp = tp.add(1);
        sp = sp.add(1);
        rem -= 1;
      }

      if !inverted {
        if clear {
          if ix1 < tx1 {
            core::ptr::write_bytes(tgt_base.add(row + ix1), 0, tx1 - ix1);
          }
          if ix1 < sx1 {
            core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
          }
        }
      } else {
        if ix1 < tx1 {
          let len = tx1 - ix1;
          if dst_clear && opacity == 255 {
            core::ptr::copy_nonoverlapping(tgt_base.add(row + ix1), dst_base.add(row + ix1), len);
          } else {
            crate::simd::composite_over_span(
              core::slice::from_raw_parts_mut(dst_base.add(row + ix1), len),
              core::slice::from_raw_parts(tgt_base.add(row + ix1), len),
              op_u32,
            );
          }
          if clear {
            core::ptr::write_bytes(tgt_base.add(row + ix1), 0, len);
          }
        }
        if clear && ix1 < sx1 {
          core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
        }
      }
    }
  }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn alpha8_div255_round_u8_neon(n: core::arch::aarch64::uint16x8_t) -> core::arch::aarch64::uint8x8_t {
  use core::arch::aarch64::{vrshrn_n_u16, vrsraq_n_u16};
  vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(n, n))
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn alpha8_div255_round_high_u8_neon(lo: core::arch::aarch64::uint8x8_t, hi: core::arch::aarch64::uint16x8_t) -> core::arch::aarch64::uint8x16_t {
  use core::arch::aarch64::{vrshrn_high_n_u16, vrsraq_n_u16};
  vrshrn_high_n_u16::<8>(lo, vrsraq_n_u16::<8>(hi, hi))
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn alpha8_over_packed_4_neon(
  d: core::arch::aarch64::uint8x16_t,
  s: core::arch::aarch64::uint8x16_t,
  aidx: core::arch::aarch64::uint8x16_t,
) -> core::arch::aarch64::uint8x16_t {
  use core::arch::aarch64::{vaddhn_high_u16, vaddhn_u16, vdupq_n_u16, vget_low_u8, vmull_high_u8, vmull_u8, vqaddq_u8, vqtbl1q_u8, vsubq_u8};
  let sa = vqtbl1q_u8(s, aidx);
  let c255 = vdupq_n_u16(255);
  let p_lo = vmull_u8(vget_low_u8(d), vget_low_u8(sa));
  let p_hi = vmull_high_u8(d, sa);
  let sub = vaddhn_high_u16(vaddhn_u16(p_lo, c255), p_hi, c255);
  vqaddq_u8(s, vsubq_u8(d, sub))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
/// # Safety
///
/// NEON must be available (architecturally mandatory on aarch64). All memory accesses are bounded
/// internally by `len / width` of each slice and by `width`; the three slices are disjoint `&mut` borrows. No memory
/// precondition.
unsafe fn composite_matte_alpha8_over_rows_neon<const FAST: bool>(
  destination: &mut [u32],
  target: &mut [u32],
  source: &mut [u8],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  clear_y0: usize,
  clear_y1: usize,
  opacity: u8,
  source_opacity: u8,
  dst_clear: bool,
  clear: bool,
  inverted: bool,
) {
  use core::arch::aarch64::{
    vandq_u32, vcombine_u8, vcreate_u8, vdup_n_u8, vdupq_n_u32, vdupq_n_u8, vget_lane_u64, vget_low_u8, vld1_u8, vld1q_u32, vld1q_u8, vmaxvq_u32, vminvq_u32, vmull_high_u8,
    vmull_u8, vorrq_u32, vqtbl1q_u8, vreinterpret_u64_u8, vreinterpretq_u8_u32, vst1_u8, vst1q_u32, vst1q_u8, vsub_u8,
  };
  let clear = if FAST { true } else { clear };
  let inverted = if FAST { false } else { inverted };
  let opacity = if FAST { 255 } else { opacity };
  let source_opacity = if FAST { 255 } else { source_opacity };
  if width == 0 {
    return;
  }
  let dst_h = destination.len() / width;
  let tgt_h = target.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(tgt_h).min(src_h);
  let max_rows = tgt_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (clear_y0.min(max_rows), clear_y1.min(max_rows))
  } else {
    if opacity == 0 || (!inverted && source_opacity == 0) {
      return;
    }
    (comp_y0.min(comp_end), comp_end)
  };
  if y_start >= y_end {
    return;
  }

  let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  let rep4_lo_arr: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
  let rep4_hi_arr: [u8; 16] = [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7];
  // SAFETY: Fixed 16-byte stack arrays.
  let (aidx, rep4_lo, rep4_hi) = unsafe { (vld1q_u8(alpha_idx.as_ptr()), vld1q_u8(rep4_lo_arr.as_ptr()), vld1q_u8(rep4_hi_arr.as_ptr())) };
  let clear_zero = core::hint::black_box(vdupq_n_u32(0));
  let zero_u8_d = vdup_n_u8(0);
  let full_u8_d = vdup_n_u8(255);
  let op_q = vdupq_n_u8(opacity);
  let op_d = vget_low_u8(op_q);
  let src_op_d = vdup_n_u8(source_opacity);
  let op_u32 = u32::from(opacity);
  let src_op_u32 = u32::from(source_opacity);

  let dst_base = destination.as_mut_ptr();
  let tgt_base = target.as_mut_ptr();
  let src_base = source.as_mut_ptr();

  // SAFETY: Every `row + x` accessed below lies strictly within the corresponding
  // slice bounds (`tgt_h`, `src_h`, `comp_end <= dst_h`), and all three slices are
  // disjoint mutable borrows.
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
            core::ptr::write_bytes(tgt_base.add(row + tx0), 0, tx1 - tx0);
          }
          if sx0 < sx1 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
          }
        }
        continue;
      }

      let ix0 = tx0.max(sx0);
      let ix1 = tx1.min(sx1);
      if !inverted {
        if ix0 >= ix1 {
          if clear {
            core::ptr::write_bytes(tgt_base.add(row + tx0), 0, tx1 - tx0);
            if sx0 < sx1 {
              core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
            }
          }
          continue;
        }
        if clear {
          if tx0 < ix0 {
            core::ptr::write_bytes(tgt_base.add(row + tx0), 0, ix0 - tx0);
          }
          if sx0 < ix0 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
          }
        }
      } else if source_opacity == 0 || ix0 >= ix1 {
        let len = tx1 - tx0;
        if dst_clear && opacity == 255 {
          core::ptr::copy_nonoverlapping(tgt_base.add(row + tx0), dst_base.add(row + tx0), len);
        } else {
          crate::simd::composite_over_span(
            core::slice::from_raw_parts_mut(dst_base.add(row + tx0), len),
            core::slice::from_raw_parts(tgt_base.add(row + tx0), len),
            op_u32,
          );
        }
        if clear {
          core::ptr::write_bytes(tgt_base.add(row + tx0), 0, len);
          if sx0 < sx1 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
          }
        }
        continue;
      } else {
        if tx0 < ix0 {
          let len = ix0 - tx0;
          if dst_clear && opacity == 255 {
            core::ptr::copy_nonoverlapping(tgt_base.add(row + tx0), dst_base.add(row + tx0), len);
          } else {
            crate::simd::composite_over_span(
              core::slice::from_raw_parts_mut(dst_base.add(row + tx0), len),
              core::slice::from_raw_parts(tgt_base.add(row + tx0), len),
              op_u32,
            );
          }
          if clear {
            core::ptr::write_bytes(tgt_base.add(row + tx0), 0, len);
          }
        }
        if clear && sx0 < ix0 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
        }
      }

      let mut dp = dst_base.add(row + ix0);
      let mut tp = tgt_base.add(row + ix0);
      let mut sp = src_base.add(row + ix0);
      let mut rem = ix1 - ix0;

      while rem >= 8 {
        let t0 = vld1q_u32(tp);
        let t1 = vld1q_u32(tp.add(4));
        let mut s8 = vld1_u8(sp);
        let s_bits = vget_lane_u64::<0>(vreinterpret_u64_u8(s8));
        let t_any = vmaxvq_u32(vorrq_u32(t0, t1));
        if clear {
          if t_any != 0 {
            vst1q_u32(tp, clear_zero);
            vst1q_u32(tp.add(4), clear_zero);
          }
          if s_bits != 0 {
            vst1_u8(sp, zero_u8_d);
          }
        }
        if t_any != 0 {
          let s_zero = s_bits == 0;
          let s_full = source_opacity == 255 && s_bits == u64::MAX;
          let skip_chunk = if !inverted { s_zero } else { s_full };
          if !skip_chunk {
            let factor_full = if !inverted { s_full } else { s_zero };
            if factor_full {
              if opacity == 255 {
                if dst_clear || vminvq_u32(vandq_u32(t0, t1)) >= 0xff00_0000 {
                  vst1q_u32(dp, t0);
                  vst1q_u32(dp.add(4), t1);
                } else {
                  let d0 = vld1q_u8(dp.cast::<u8>());
                  let d1 = vld1q_u8(dp.add(4).cast::<u8>());
                  vst1q_u8(dp.cast::<u8>(), alpha8_over_packed_4_neon(d0, vreinterpretq_u8_u32(t0), aidx));
                  vst1q_u8(dp.add(4).cast::<u8>(), alpha8_over_packed_4_neon(d1, vreinterpretq_u8_u32(t1), aidx));
                }
              } else {
                let t0_8 = vreinterpretq_u8_u32(t0);
                let t1_8 = vreinterpretq_u8_u32(t1);
                let sc0 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t0_8), op_d)), vmull_high_u8(t0_8, op_q));
                let sc1 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t1_8), op_d)), vmull_high_u8(t1_8, op_q));
                if dst_clear {
                  vst1q_u8(dp.cast::<u8>(), sc0);
                  vst1q_u8(dp.add(4).cast::<u8>(), sc1);
                } else {
                  let d0 = vld1q_u8(dp.cast::<u8>());
                  let d1 = vld1q_u8(dp.add(4).cast::<u8>());
                  vst1q_u8(dp.cast::<u8>(), alpha8_over_packed_4_neon(d0, sc0, aidx));
                  vst1q_u8(dp.add(4).cast::<u8>(), alpha8_over_packed_4_neon(d1, sc1, aidx));
                }
              }
            } else {
              if source_opacity != 255 {
                s8 = alpha8_div255_round_u8_neon(vmull_u8(s8, src_op_d));
              }
              if inverted {
                s8 = vsub_u8(full_u8_d, s8);
              }
              let s8_q = vcombine_u8(s8, s8);
              let f0 = vqtbl1q_u8(s8_q, rep4_lo);
              let f1 = vqtbl1q_u8(s8_q, rep4_hi);
              let t0_8 = vreinterpretq_u8_u32(t0);
              let t1_8 = vreinterpretq_u8_u32(t1);
              let mut m0 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t0_8), vget_low_u8(f0))), vmull_high_u8(t0_8, f0));
              let mut m1 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t1_8), vget_low_u8(f1))), vmull_high_u8(t1_8, f1));
              if opacity != 255 {
                m0 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(m0), op_d)), vmull_high_u8(m0, op_q));
                m1 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(m1), op_d)), vmull_high_u8(m1, op_q));
              }
              if dst_clear {
                vst1q_u8(dp.cast::<u8>(), m0);
                vst1q_u8(dp.add(4).cast::<u8>(), m1);
              } else {
                let d0 = vld1q_u8(dp.cast::<u8>());
                let d1 = vld1q_u8(dp.add(4).cast::<u8>());
                vst1q_u8(dp.cast::<u8>(), alpha8_over_packed_4_neon(d0, m0, aidx));
                vst1q_u8(dp.add(4).cast::<u8>(), alpha8_over_packed_4_neon(d1, m1, aidx));
              }
            }
          }
        }
        dp = dp.add(8);
        tp = tp.add(8);
        sp = sp.add(8);
        rem -= 8;
      }

      if rem >= 4 {
        let t0 = vld1q_u32(tp);
        let s_bits = core::ptr::read_unaligned(sp.cast::<u32>());
        let t_any = vmaxvq_u32(t0);
        if clear {
          if t_any != 0 {
            vst1q_u32(tp, clear_zero);
          }
          if s_bits != 0 {
            core::ptr::write_unaligned(sp.cast::<u32>(), 0u32);
          }
        }
        if t_any != 0 {
          let s_zero = s_bits == 0;
          let s_full = source_opacity == 255 && s_bits == u32::MAX;
          let skip_chunk = if !inverted { s_zero } else { s_full };
          if !skip_chunk {
            let factor_full = if !inverted { s_full } else { s_zero };
            if factor_full {
              if opacity == 255 {
                if dst_clear || vminvq_u32(t0) >= 0xff00_0000 {
                  vst1q_u32(dp, t0);
                } else {
                  let d0 = vld1q_u8(dp.cast::<u8>());
                  vst1q_u8(dp.cast::<u8>(), alpha8_over_packed_4_neon(d0, vreinterpretq_u8_u32(t0), aidx));
                }
              } else {
                let t0_8 = vreinterpretq_u8_u32(t0);
                let sc0 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t0_8), op_d)), vmull_high_u8(t0_8, op_q));
                if dst_clear {
                  vst1q_u8(dp.cast::<u8>(), sc0);
                } else {
                  let d0 = vld1q_u8(dp.cast::<u8>());
                  vst1q_u8(dp.cast::<u8>(), alpha8_over_packed_4_neon(d0, sc0, aidx));
                }
              }
            } else {
              let mut s8 = vcreate_u8(u64::from(s_bits));
              if source_opacity != 255 {
                s8 = alpha8_div255_round_u8_neon(vmull_u8(s8, src_op_d));
              }
              if inverted {
                s8 = vsub_u8(full_u8_d, s8);
              }
              let f0 = vqtbl1q_u8(vcombine_u8(s8, s8), rep4_lo);
              let t0_8 = vreinterpretq_u8_u32(t0);
              let mut m0 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t0_8), vget_low_u8(f0))), vmull_high_u8(t0_8, f0));
              if opacity != 255 {
                m0 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(m0), op_d)), vmull_high_u8(m0, op_q));
              }
              if dst_clear {
                vst1q_u8(dp.cast::<u8>(), m0);
              } else {
                let d0 = vld1q_u8(dp.cast::<u8>());
                vst1q_u8(dp.cast::<u8>(), alpha8_over_packed_4_neon(d0, m0, aidx));
              }
            }
          }
        }
        dp = dp.add(4);
        tp = tp.add(4);
        sp = sp.add(4);
        rem -= 4;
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
        crate::simd::matte_alpha_over_px(&mut *dp, t, u32::from(s) << 24, op_u32, src_op_u32, inverted);
        dp = dp.add(1);
        tp = tp.add(1);
        sp = sp.add(1);
        rem -= 1;
      }

      if !inverted {
        if clear {
          if ix1 < tx1 {
            core::ptr::write_bytes(tgt_base.add(row + ix1), 0, tx1 - ix1);
          }
          if ix1 < sx1 {
            core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
          }
        }
      } else {
        if ix1 < tx1 {
          let len = tx1 - ix1;
          if dst_clear && opacity == 255 {
            core::ptr::copy_nonoverlapping(tgt_base.add(row + ix1), dst_base.add(row + ix1), len);
          } else {
            crate::simd::composite_over_span(
              core::slice::from_raw_parts_mut(dst_base.add(row + ix1), len),
              core::slice::from_raw_parts(tgt_base.add(row + ix1), len),
              op_u32,
            );
          }
          if clear {
            core::ptr::write_bytes(tgt_base.add(row + ix1), 0, len);
          }
        }
        if clear && ix1 < sx1 {
          core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
        }
      }
    }
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
fn composite_matte_alpha8_over_rows_wasm<const FAST: bool>(
  destination: &mut [u32],
  target: &mut [u32],
  source: &mut [u8],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  clear_y0: usize,
  clear_y1: usize,
  opacity: u8,
  source_opacity: u8,
  dst_clear: bool,
  clear: bool,
  inverted: bool,
) {
  use core::arch::wasm32::{i8x16_shuffle, u16x8_extmul_low_u8x16, u64x2, u8x16_narrow_i16x8, u8x16_splat, u8x16_sub, v128, v128_any_true, v128_load, v128_or, v128_store};
  let clear = if FAST { true } else { clear };
  let inverted = if FAST { false } else { inverted };
  let opacity = if FAST { 255 } else { opacity };
  let source_opacity = if FAST { 255 } else { source_opacity };
  if width == 0 {
    return;
  }
  let dst_h = destination.len() / width;
  let tgt_h = target.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(tgt_h).min(src_h);
  let max_rows = tgt_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (clear_y0.min(max_rows), clear_y1.min(max_rows))
  } else {
    if opacity == 0 || (!inverted && source_opacity == 0) {
      return;
    }
    (comp_y0.min(comp_end), comp_end)
  };
  if y_start >= y_end {
    return;
  }

  let zero_v = u8x16_splat(0);
  let all_ff = u8x16_splat(255);
  let op_v = u8x16_splat(opacity);
  let src_op_v = u8x16_splat(source_opacity);
  let op_u32 = u32::from(opacity);
  let src_op_u32 = u32::from(source_opacity);

  let dst_base = destination.as_mut_ptr();
  let tgt_base = target.as_mut_ptr();
  let src_base = source.as_mut_ptr();

  // SAFETY: Every `row + x` accessed below lies strictly within `destination`, `target`, and `source`,
  // which are disjoint mutable borrows.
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
            core::ptr::write_bytes(tgt_base.add(row + tx0), 0, tx1 - tx0);
          }
          if sx0 < sx1 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
          }
        }
        continue;
      }

      let ix0 = tx0.max(sx0);
      let ix1 = tx1.min(sx1);
      if !inverted {
        if ix0 >= ix1 {
          if clear {
            core::ptr::write_bytes(tgt_base.add(row + tx0), 0, tx1 - tx0);
            if sx0 < sx1 {
              core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
            }
          }
          continue;
        }
        if clear {
          if tx0 < ix0 {
            core::ptr::write_bytes(tgt_base.add(row + tx0), 0, ix0 - tx0);
          }
          if sx0 < ix0 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
          }
        }
      } else if source_opacity == 0 || ix0 >= ix1 {
        if dst_clear && opacity == 255 {
          core::ptr::copy_nonoverlapping(tgt_base.add(row + tx0), dst_base.add(row + tx0), tx1 - tx0);
        } else {
          crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_base.add(row + tx0), tx1 - tx0), core::slice::from_raw_parts(tgt_base.add(row + tx0), tx1 - tx0), op_u32);
        }
        if clear {
          core::ptr::write_bytes(tgt_base.add(row + tx0), 0, tx1 - tx0);
          if sx0 < sx1 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
          }
        }
        continue;
      } else {
        if tx0 < ix0 {
          if dst_clear && opacity == 255 {
            core::ptr::copy_nonoverlapping(tgt_base.add(row + tx0), dst_base.add(row + tx0), ix0 - tx0);
          } else {
            crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_base.add(row + tx0), ix0 - tx0), core::slice::from_raw_parts(tgt_base.add(row + tx0), ix0 - tx0), op_u32);
          }
          if clear {
            core::ptr::write_bytes(tgt_base.add(row + tx0), 0, ix0 - tx0);
          }
        }
        if clear && sx0 < ix0 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
        }
      }

      let mut dp = dst_base.add(row + ix0);
      let mut tp = tgt_base.add(row + ix0);
      let mut sp = src_base.add(row + ix0);
      let mut rem = ix1 - ix0;

      while rem >= 8 {
        let t0 = v128_load(tp.cast::<v128>());
        let t1 = v128_load(tp.add(4).cast::<v128>());
        let s_bits = core::ptr::read_unaligned(sp.cast::<u64>());
        let t_nz = v128_any_true(v128_or(t0, t1));
        if clear {
          if t_nz {
            v128_store(tp.cast::<v128>(), zero_v);
            v128_store(tp.add(4).cast::<v128>(), zero_v);
          }
          if s_bits != 0 {
            core::ptr::write_unaligned(sp.cast::<u64>(), 0u64);
          }
        }
        if t_nz {
          let s_zero = s_bits == 0;
          let s_full = source_opacity == 255 && s_bits == u64::MAX;
          let skip_chunk = if !inverted { s_zero } else { s_full };
          if !skip_chunk {
            let factor_full = if !inverted { s_full } else { s_zero };
            let (m0, m1) = if factor_full {
              if opacity == 255 {
                (t0, t1)
              } else {
                (scale_px4_wasm(t0, op_v), scale_px4_wasm(t1, op_v))
              }
            } else {
              let mut s8 = u64x2(s_bits, 0);
              if source_opacity != 255 {
                s8 = u8x16_narrow_i16x8(div255_round_wasm(u16x8_extmul_low_u8x16(s8, src_op_v)), zero_v);
              }
              if inverted {
                s8 = u8x16_sub(all_ff, s8);
              }
              let f0 = i8x16_shuffle::<0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3>(s8, s8);
              let f1 = i8x16_shuffle::<4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7>(s8, s8);
              let mut m0 = scale_px4_wasm(t0, f0);
              let mut m1 = scale_px4_wasm(t1, f1);
              if opacity != 255 {
                m0 = scale_px4_wasm(m0, op_v);
                m1 = scale_px4_wasm(m1, op_v);
              }
              (m0, m1)
            };
            if dst_clear {
              v128_store(dp.cast::<v128>(), m0);
              v128_store(dp.add(4).cast::<v128>(), m1);
            } else {
              let d0 = v128_load(dp.cast::<v128>());
              let d1 = v128_load(dp.add(4).cast::<v128>());
              v128_store(dp.cast::<v128>(), over_px4_wasm(d0, m0));
              v128_store(dp.add(4).cast::<v128>(), over_px4_wasm(d1, m1));
            }
          }
        }
        dp = dp.add(8);
        tp = tp.add(8);
        sp = sp.add(8);
        rem -= 8;
      }

      if rem >= 4 {
        let t0 = v128_load(tp.cast::<v128>());
        let s_bits = core::ptr::read_unaligned(sp.cast::<u32>());
        let t_nz = v128_any_true(t0);
        if clear {
          if t_nz {
            v128_store(tp.cast::<v128>(), zero_v);
          }
          if s_bits != 0 {
            core::ptr::write_unaligned(sp.cast::<u32>(), 0u32);
          }
        }
        if t_nz {
          let s_zero = s_bits == 0;
          let s_full = source_opacity == 255 && s_bits == u32::MAX;
          let skip_chunk = if !inverted { s_zero } else { s_full };
          if !skip_chunk {
            let factor_full = if !inverted { s_full } else { s_zero };
            let m0 = if factor_full {
              if opacity == 255 { t0 } else { scale_px4_wasm(t0, op_v) }
            } else {
              let mut s8 = u64x2(u64::from(s_bits), 0);
              if source_opacity != 255 {
                s8 = u8x16_narrow_i16x8(div255_round_wasm(u16x8_extmul_low_u8x16(s8, src_op_v)), zero_v);
              }
              if inverted {
                s8 = u8x16_sub(all_ff, s8);
              }
              let f0 = i8x16_shuffle::<0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3>(s8, s8);
              let mut m0 = scale_px4_wasm(t0, f0);
              if opacity != 255 {
                m0 = scale_px4_wasm(m0, op_v);
              }
              m0
            };
            if dst_clear {
              v128_store(dp.cast::<v128>(), m0);
            } else {
              let d0 = v128_load(dp.cast::<v128>());
              v128_store(dp.cast::<v128>(), over_px4_wasm(d0, m0));
            }
          }
        }
        dp = dp.add(4);
        tp = tp.add(4);
        sp = sp.add(4);
        rem -= 4;
      }

      while rem > 0 {
        let tv = *tp;
        let sv = *sp;
        if clear {
          if tv != 0 {
            *tp = 0;
          }
          if sv != 0 {
            *sp = 0;
          }
        }
        crate::simd::matte_alpha_over_px(&mut *dp, tv, u32::from(sv) << 24, op_u32, src_op_u32, inverted);
        dp = dp.add(1);
        tp = tp.add(1);
        sp = sp.add(1);
        rem -= 1;
      }

      if !inverted {
        if clear {
          if ix1 < tx1 {
            core::ptr::write_bytes(tgt_base.add(row + ix1), 0, tx1 - ix1);
          }
          if ix1 < sx1 {
            core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
          }
        }
      } else {
        if ix1 < tx1 {
          if dst_clear && opacity == 255 {
            core::ptr::copy_nonoverlapping(tgt_base.add(row + ix1), dst_base.add(row + ix1), tx1 - ix1);
          } else {
            crate::simd::composite_over_span(core::slice::from_raw_parts_mut(dst_base.add(row + ix1), tx1 - ix1), core::slice::from_raw_parts(tgt_base.add(row + ix1), tx1 - ix1), op_u32);
          }
          if clear {
            core::ptr::write_bytes(tgt_base.add(row + ix1), 0, tx1 - ix1);
          }
        }
        if clear && ix1 < sx1 {
          core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
        }
      }
    }
  }
}

#[cfg(any(test, not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))))]
#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn composite_matte_alpha8_over_rows_scalar(
  destination: &mut [u32],
  target: &mut [u32],
  source: &mut [u8],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  clear_y0: usize,
  clear_y1: usize,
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
    (clear_y0.min(max_rows), clear_y1.min(max_rows))
  } else {
    if opacity == 0 || (!inverted && source_opacity == 0) {
      return;
    }
    (comp_y0.min(comp_end), comp_end)
  };
  if y_start >= y_end {
    return;
  }
  let op = u32::from(opacity);
  let src_op = u32::from(source_opacity);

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
          crate::simd::fill_u32_fast(&mut target[row + tx0..row + tx1], 0);
        }
        if sx0 < sx1 {
          source[row + sx0..row + sx1].fill(0);
        }
      }
      continue;
    }

    let ix0 = tx0.max(sx0);
    let ix1 = tx1.min(sx1);
    if !inverted {
      if ix0 >= ix1 {
        if clear {
          crate::simd::fill_u32_fast(&mut target[row + tx0..row + tx1], 0);
          if sx0 < sx1 {
            source[row + sx0..row + sx1].fill(0);
          }
        }
        continue;
      }
      if clear {
        if tx0 < ix0 {
          crate::simd::fill_u32_fast(&mut target[row + tx0..row + ix0], 0);
        }
        if sx0 < ix0 {
          source[row + sx0..row + ix0].fill(0);
        }
      }
    } else if source_opacity == 0 || ix0 >= ix1 {
      if dst_clear && opacity == 255 {
        destination[row + tx0..row + tx1].copy_from_slice(&target[row + tx0..row + tx1]);
      } else {
        crate::simd::composite_over_span(&mut destination[row + tx0..row + tx1], &target[row + tx0..row + tx1], op);
      }
      if clear {
        crate::simd::fill_u32_fast(&mut target[row + tx0..row + tx1], 0);
        if sx0 < sx1 {
          source[row + sx0..row + sx1].fill(0);
        }
      }
      continue;
    } else {
      if tx0 < ix0 {
        if dst_clear && opacity == 255 {
          destination[row + tx0..row + ix0].copy_from_slice(&target[row + tx0..row + ix0]);
        } else {
          crate::simd::composite_over_span(&mut destination[row + tx0..row + ix0], &target[row + tx0..row + ix0], op);
        }
        if clear {
          crate::simd::fill_u32_fast(&mut target[row + tx0..row + ix0], 0);
        }
      }
      if clear && sx0 < ix0 {
        source[row + sx0..row + ix0].fill(0);
      }
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    fn alpha8_px_cold(d: &mut u32, t: &mut u32, s: &mut u8, op: u32, src_op: u32, inverted: bool, clear: bool) {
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
      crate::simd::matte_alpha_over_px(d, tv, u32::from(sv) << 24, op, src_op, inverted);
    }
    for ((d, t), s) in destination[row + ix0..row + ix1]
      .iter_mut()
      .zip(target[row + ix0..row + ix1].iter_mut())
      .zip(source[row + ix0..row + ix1].iter_mut())
    {
      #[cfg(target_arch = "x86_64")]
      alpha8_px_cold(d, t, s, op, src_op, inverted, clear);
      #[cfg(not(target_arch = "x86_64"))]
      {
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
        crate::simd::matte_alpha_over_px(d, tv, u32::from(sv) << 24, op, src_op, inverted);
      }
    }

    if !inverted {
      if clear {
        if ix1 < tx1 {
          crate::simd::fill_u32_fast(&mut target[row + ix1..row + tx1], 0);
        }
        if ix1 < sx1 {
          source[row + ix1..row + sx1].fill(0);
        }
      }
    } else {
      if ix1 < tx1 {
        if dst_clear && opacity == 255 {
          destination[row + ix1..row + tx1].copy_from_slice(&target[row + ix1..row + tx1]);
        } else {
          crate::simd::composite_over_span(&mut destination[row + ix1..row + tx1], &target[row + ix1..row + tx1], op);
        }
        if clear {
          crate::simd::fill_u32_fast(&mut target[row + ix1..row + tx1], 0);
        }
      }
      if clear && ix1 < sx1 {
        source[row + ix1..row + sx1].fill(0);
      }
    }
  }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn composite_matte_alpha8_over_rows(
  destination: &mut [u32],
  target: &mut [u32],
  source: &mut [u8],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  clear_y0: usize,
  clear_y1: usize,
  opacity: u8,
  source_opacity: u8,
  inverted: bool,
  dst_clear: bool,
  clear: bool,
) {
  if width == 0 {
    return;
  }
  let fast = clear && !inverted && opacity == 255 && source_opacity == 255;
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    unsafe {
      if fast {
        composite_matte_alpha8_over_rows_neon::<true>(destination, target, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, 255, 255, dst_clear, true, false);
      } else {
        composite_matte_alpha8_over_rows_neon::<false>(destination, target, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, opacity, source_opacity, dst_clear, clear, inverted);
      }
    }
    return;
  }
  #[cfg(target_arch = "x86_64")]
  {
    if crate::simd::use_avx512() {
      // SAFETY: `use_avx512()` verified AVX2 + AVX-512F/BW/DQ/VL support.
      unsafe {
        if fast {
          composite_matte_alpha8_over_rows_avx512::<true>(destination, target, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, 255, 255, dst_clear, true, false);
        } else {
          composite_matte_alpha8_over_rows_avx512::<false>(destination, target, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, opacity, source_opacity, dst_clear, clear, inverted);
        }
      }
      return;
    }
    if crate::simd::use_avx2() {
      // SAFETY: `use_avx2()` verified AVX2 support.
      unsafe {
        if fast {
          composite_matte_alpha8_over_rows_avx2::<true>(destination, target, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, 255, 255, dst_clear, true, false);
        } else {
          composite_matte_alpha8_over_rows_avx2::<false>(destination, target, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, opacity, source_opacity, dst_clear, clear, inverted);
        }
      }
      return;
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    if fast {
      composite_matte_alpha8_over_rows_wasm::<true>(destination, target, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, 255, 255, dst_clear, true, false);
    } else {
      composite_matte_alpha8_over_rows_wasm::<false>(destination, target, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, opacity, source_opacity, dst_clear, clear, inverted);
    }
    return;
  }
  #[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
  {
    let _ = fast;
    composite_matte_alpha8_over_rows_scalar(
      destination,
      target,
      source,
      width,
      target_rows,
      source_rows,
      comp_y0,
      comp_y1,
      clear_y0,
      clear_y1,
      opacity,
      source_opacity,
      inverted,
      dst_clear,
      clear,
    );
  }
}

#[inline(always)]
fn modulate_matte_alpha8_px_in_place(dst: &mut u32, s: u8, opacity: u32, source_opacity: u32, inverted: bool) {
  let t = *dst;
  if t == 0 {
    return;
  }
  let mut f = u32::from(s);
  if source_opacity != 255 {
    f = (f * source_opacity + 127) / 255;
  }
  if inverted {
    f = 255 - f;
  }
  if f == 0 || opacity == 0 {
    *dst = 0;
    return;
  }
  let mut m = if f == 255 {
    t
  } else {
    crate::simd::div255_round_pair(t & 0x00ff_00ff, f) | crate::simd::div255_round_pair_hi((t >> 8) & 0x00ff_00ff, f)
  };
  if opacity != 255 {
    m = crate::simd::div255_round_pair(m & 0x00ff_00ff, opacity) | crate::simd::div255_round_pair_hi((m >> 8) & 0x00ff_00ff, opacity);
  }
  *dst = m;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
/// # Safety
///
/// The running CPU must support AVX2 + AVX-512F/BW/DQ/VL (callers check `crate::simd::use_avx512()`). All
/// memory accesses are bounded internally by `len / width` of each slice and by `width`; the two slices are disjoint `&mut`
/// borrows. No memory precondition.
unsafe fn modulate_matte_alpha8_in_place_rows_avx512<const FAST: bool>(
  destination: &mut [u32],
  source: &mut [u8],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  clear_y0: usize,
  clear_y1: usize,
  opacity: u8,
  source_opacity: u8,
  clear: bool,
  inverted: bool,
) {
  use core::arch::x86_64::{
    _mm256_castsi256_si128, _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_mullo_epi16, _mm256_packus_epi16, _mm256_permute4x64_epi64,
    _mm256_set1_epi16, _mm256_storeu_si256, _mm256_sub_epi16, _mm256_testz_si256, _mm512_castsi256_si512, _mm512_castsi512_si128, _mm512_castsi512_si256, _mm512_cvtepu8_epi16,
    _mm512_cvtusepi16_epi8, _mm512_extracti64x4_epi64, _mm512_inserti64x4, _mm512_loadu_si512, _mm512_mullo_epi16, _mm512_permutexvar_epi16, _mm512_set1_epi16,
    _mm512_setzero_si512, _mm512_storeu_si512, _mm512_test_epi32_mask, _mm_cmpeq_epi8, _mm_cvtepu8_epi16, _mm_cvtsi64_si128, _mm_loadu_si128, _mm_movemask_epi8, _mm_mullo_epi16,
    _mm_set1_epi16, _mm_set1_epi8, _mm_storeu_si128, _mm_sub_epi16, _mm_testz_si128,
  };
  let clear = if FAST { true } else { clear };
  let inverted = if FAST { false } else { inverted };
  let opacity = if FAST { 255 } else { opacity };
  let source_opacity = if FAST { 255 } else { source_opacity };
  if width == 0 {
    return;
  }
  let dst_h = destination.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(src_h);
  let max_rows = dst_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (clear_y0.min(max_rows), clear_y1.min(max_rows))
  } else {
    (comp_y0.min(comp_end), comp_end)
  };
  if y_start >= y_end {
    return;
  }

  const REP4_LO: [i16; 32] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7];
  const REP4_HI: [i16; 32] = [8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15];

  let dst_base = destination.as_mut_ptr();
  let src_base = source.as_mut_ptr();
  let zero = _mm512_setzero_si512();
  let zero256 = _mm512_castsi512_si256(zero);
  let zero128 = _mm512_castsi512_si128(zero);
  let ff128 = _mm_set1_epi8(-1);
  let full256 = _mm256_set1_epi16(255);
  let full128 = _mm_set1_epi16(255);
  let c127_512 = _mm512_set1_epi16(127);
  let c8081_512 = _mm512_set1_epi16(0x8081u16 as i16);
  let c127_256 = _mm256_set1_epi16(127);
  let c8081_256 = _mm256_set1_epi16(0x8081u16 as i16);
  let c127_128 = _mm_set1_epi16(127);
  let c8081_128 = _mm_set1_epi16(0x8081u16 as i16);
  let op_q = _mm512_set1_epi16(i16::from(opacity));
  let op_q256 = _mm256_set1_epi16(i16::from(opacity));
  let src_op_q256 = _mm256_set1_epi16(i16::from(source_opacity));
  let src_op_q128 = _mm_set1_epi16(i16::from(source_opacity));
  let op_u32 = u32::from(opacity);
  let src_op_u32 = u32::from(source_opacity);

  // SAFETY: Every `row + x` accessed below satisfies:
  // - `y < dst_h` and `tx0 <= tx1 <= width` => `y * width + tx1 <= destination.len()`,
  // - `y < src_h` and `sx0 <= sx1 <= width` => `y * width + sx1 <= source.len()`.
  // Both slices are disjoint mutable borrows and `REP4_LO`/`REP4_HI` are 64-byte static arrays.
  unsafe {
    let rep4_lo = _mm512_loadu_si512(REP4_LO.as_ptr().cast());
    let rep4_hi = _mm512_loadu_si512(REP4_HI.as_ptr().cast());

    let scale_span = |ptr: *mut u32, len: usize| {
      if opacity == 255 {
        return;
      }
      let mut p = ptr;
      let mut r = len;
      while r >= 16 {
        let v = _mm512_loadu_si512(p.cast());
        if _mm512_test_epi32_mask(v, v) != 0 {
          let lo = div255_round_m512(_mm512_mullo_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(v)), op_q), c127_512, c8081_512);
          let hi = div255_round_m512(_mm512_mullo_epi16(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(v)), op_q), c127_512, c8081_512);
          let packed = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm512_cvtusepi16_epi8(lo)), _mm512_cvtusepi16_epi8(hi));
          _mm512_storeu_si512(p.cast(), packed);
        }
        p = p.add(16);
        r -= 16;
      }
      while r > 0 {
        let v = *p;
        if v != 0 {
          *p = crate::simd::div255_round_pair(v & 0x00ff_00ff, op_u32) | crate::simd::div255_round_pair_hi((v >> 8) & 0x00ff_00ff, op_u32);
        }
        p = p.add(1);
        r -= 1;
      }
    };

    for y in y_start..y_end {
      let (tx0, tx1) = if y < dst_h {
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
        if tx0 < tx1 {
          clear_span_luma_avx512(dst_base.add(row + tx0), tx1 - tx0, zero);
        }
        if clear && sx0 < sx1 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
        }
        continue;
      }

      let ix0 = tx0.max(sx0);
      let ix1 = tx1.min(sx1);
      if !inverted {
        if ix0 >= ix1 {
          clear_span_luma_avx512(dst_base.add(row + tx0), tx1 - tx0, zero);
          if clear && sx0 < sx1 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
          }
          continue;
        }
        if tx0 < ix0 {
          clear_span_luma_avx512(dst_base.add(row + tx0), ix0 - tx0, zero);
        }
        if clear && sx0 < ix0 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
        }
      } else if source_opacity == 0 || ix0 >= ix1 {
        if opacity < 255 {
          scale_span(dst_base.add(row + tx0), tx1 - tx0);
        }
        if clear && sx0 < sx1 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
        }
        continue;
      } else {
        if tx0 < ix0 && opacity < 255 {
          scale_span(dst_base.add(row + tx0), ix0 - tx0);
        }
        if clear && sx0 < ix0 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
        }
      }

      let mut dp = dst_base.add(row + ix0);
      let mut sp = src_base.add(row + ix0);
      let mut rem = ix1 - ix0;

      while rem >= 16 {
        let s8 = _mm_loadu_si128(sp.cast());
        let s_zero = _mm_testz_si128(s8, s8) != 0;
        if clear && !s_zero {
          _mm_storeu_si128(sp.cast(), zero128);
        }
        let s_full = source_opacity == 255 && _mm_movemask_epi8(_mm_cmpeq_epi8(s8, ff128)) == 0xffff;
        let zero_chunk = if !inverted { s_zero } else { s_full };
        if zero_chunk {
          // Write-only zero: no load of `dp`!
          _mm512_storeu_si512(dp.cast(), zero);
        } else {
          let factor_full = if !inverted { s_full } else { s_zero };
          if factor_full {
            // When `opacity == 255` and `factor == 255`, `dp` already holds the
            // exact output — skip both reading and writing `dp` completely!
            if opacity < 255 {
              let t0 = _mm512_loadu_si512(dp.cast());
              if _mm512_test_epi32_mask(t0, t0) != 0 {
                let lo = div255_round_m512(_mm512_mullo_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(t0)), op_q), c127_512, c8081_512);
                let hi = div255_round_m512(_mm512_mullo_epi16(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(t0)), op_q), c127_512, c8081_512);
                let packed = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm512_cvtusepi16_epi8(lo)), _mm512_cvtusepi16_epi8(hi));
                _mm512_storeu_si512(dp.cast(), packed);
              }
            }
          } else {
            let t0 = _mm512_loadu_si512(dp.cast());
            if _mm512_test_epi32_mask(t0, t0) != 0 {
              let mut f16 = _mm256_cvtepu8_epi16(s8);
              if source_opacity != 255 {
                f16 = div255_round_m256(_mm256_mullo_epi16(f16, src_op_q256), c127_256, c8081_256);
              }
              if inverted {
                f16 = _mm256_sub_epi16(full256, f16);
              }
              let f512 = _mm512_castsi256_si512(f16);
              let fl = _mm512_permutexvar_epi16(rep4_lo, f512);
              let fh = _mm512_permutexvar_epi16(rep4_hi, f512);
              let mut m_lo = div255_round_m512(_mm512_mullo_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(t0)), fl), c127_512, c8081_512);
              let mut m_hi = div255_round_m512(_mm512_mullo_epi16(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(t0)), fh), c127_512, c8081_512);
              if opacity != 255 {
                m_lo = div255_round_m512(_mm512_mullo_epi16(m_lo, op_q), c127_512, c8081_512);
                m_hi = div255_round_m512(_mm512_mullo_epi16(m_hi, op_q), c127_512, c8081_512);
              }
              let packed = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm512_cvtusepi16_epi8(m_lo)), _mm512_cvtusepi16_epi8(m_hi));
              _mm512_storeu_si512(dp.cast(), packed);
            }
          }
        }
        dp = dp.add(16);
        sp = sp.add(16);
        rem -= 16;
      }

      if rem >= 8 {
        let s_bits = core::ptr::read_unaligned(sp.cast::<u64>());
        if clear && s_bits != 0 {
          core::ptr::write_unaligned(sp.cast::<u64>(), 0u64);
        }
        let s_zero = s_bits == 0;
        let s_full = source_opacity == 255 && s_bits == u64::MAX;
        let zero_chunk = if !inverted { s_zero } else { s_full };
        if zero_chunk {
          _mm256_storeu_si256(dp.cast(), zero256);
        } else {
          let factor_full = if !inverted { s_full } else { s_zero };
          if factor_full {
            if opacity < 255 {
              let t0 = _mm256_loadu_si256(dp.cast());
              if _mm256_testz_si256(t0, t0) == 0 {
                let lo = div255_round_m256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(t0)), op_q256), c127_256, c8081_256);
                let hi = div255_round_m256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(t0)), op_q256), c127_256, c8081_256);
                _mm256_storeu_si256(dp.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(lo, hi)));
              }
            }
          } else {
            let t0 = _mm256_loadu_si256(dp.cast());
            if _mm256_testz_si256(t0, t0) == 0 {
              let mut f8 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(s_bits as i64));
              if source_opacity != 255 {
                f8 = div255_round_m128(_mm_mullo_epi16(f8, src_op_q128), c127_128, c8081_128);
              }
              if inverted {
                f8 = _mm_sub_epi16(full128, f8);
              }
              let (fl, fh) = expand_8_alpha_u16_avx2(f8);
              let mut m_lo = div255_round_m256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(t0)), fl), c127_256, c8081_256);
              let mut m_hi = div255_round_m256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(t0)), fh), c127_256, c8081_256);
              if opacity != 255 {
                m_lo = div255_round_m256(_mm256_mullo_epi16(m_lo, op_q256), c127_256, c8081_256);
                m_hi = div255_round_m256(_mm256_mullo_epi16(m_hi, op_q256), c127_256, c8081_256);
              }
              _mm256_storeu_si256(dp.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(m_lo, m_hi)));
            }
          }
        }
        dp = dp.add(8);
        sp = sp.add(8);
        rem -= 8;
      }

      while rem > 0 {
        let s = *sp;
        if clear && s != 0 {
          *sp = 0;
        }
        modulate_matte_alpha8_px_in_place(&mut *dp, s, op_u32, src_op_u32, inverted);
        dp = dp.add(1);
        sp = sp.add(1);
        rem -= 1;
      }

      if !inverted {
        if ix1 < tx1 {
          clear_span_luma_avx512(dst_base.add(row + ix1), tx1 - ix1, zero);
        }
        if clear && ix1 < sx1 {
          core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
        }
      } else {
        if ix1 < tx1 && opacity < 255 {
          scale_span(dst_base.add(row + ix1), tx1 - ix1);
        }
        if clear && ix1 < sx1 {
          core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
        }
      }
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
/// # Safety
///
/// The running CPU must support AVX2 (callers check `crate::simd::use_avx2()`). All memory accesses are
/// bounded internally by `len / width` of each slice and by `width`; the two slices are disjoint `&mut` borrows. No memory
/// precondition.
unsafe fn modulate_matte_alpha8_in_place_rows_avx2<const FAST: bool>(
  destination: &mut [u32],
  source: &mut [u8],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  clear_y0: usize,
  clear_y1: usize,
  opacity: u8,
  source_opacity: u8,
  clear: bool,
  inverted: bool,
) {
  use core::arch::x86_64::{
    _mm256_castsi256_si128, _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_mullo_epi16, _mm256_packus_epi16, _mm256_permute4x64_epi64,
    _mm256_set1_epi16, _mm256_setzero_si256, _mm256_storeu_si256, _mm256_testz_si256, _mm_cvtepu8_epi16, _mm_cvtsi64_si128, _mm_mullo_epi16, _mm_set1_epi16, _mm_sub_epi16,
  };
  let clear = if FAST { true } else { clear };
  let inverted = if FAST { false } else { inverted };
  let opacity = if FAST { 255 } else { opacity };
  let source_opacity = if FAST { 255 } else { source_opacity };
  if width == 0 {
    return;
  }
  let dst_h = destination.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(src_h);
  let max_rows = dst_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (clear_y0.min(max_rows), clear_y1.min(max_rows))
  } else {
    (comp_y0.min(comp_end), comp_end)
  };
  if y_start >= y_end {
    return;
  }

  let dst_base = destination.as_mut_ptr();
  let src_base = source.as_mut_ptr();
  let zero = _mm256_setzero_si256();
  let full128 = _mm_set1_epi16(255);
  let c127_256 = _mm256_set1_epi16(127);
  let c8081_256 = _mm256_set1_epi16(0x8081u16 as i16);
  let c127_128 = _mm_set1_epi16(127);
  let c8081_128 = _mm_set1_epi16(0x8081u16 as i16);
  let op_q = _mm256_set1_epi16(i16::from(opacity));
  let src_op_q128 = _mm_set1_epi16(i16::from(source_opacity));
  let op_u32 = u32::from(opacity);
  let src_op_u32 = u32::from(source_opacity);

  // SAFETY: Every `row + x` accessed below lies strictly within `destination` and `source`,
  // which are disjoint mutable borrows.
  unsafe {
    let scale_span = |ptr: *mut u32, len: usize| {
      if opacity == 255 {
        return;
      }
      let mut p = ptr;
      let mut r = len;
      while r >= 8 {
        let v = _mm256_loadu_si256(p.cast());
        if _mm256_testz_si256(v, v) == 0 {
          let lo = div255_round_m256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)), op_q), c127_256, c8081_256);
          let hi = div255_round_m256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(v)), op_q), c127_256, c8081_256);
          _mm256_storeu_si256(p.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(lo, hi)));
        }
        p = p.add(8);
        r -= 8;
      }
      while r > 0 {
        let v = *p;
        if v != 0 {
          *p = crate::simd::div255_round_pair(v & 0x00ff_00ff, op_u32) | crate::simd::div255_round_pair_hi((v >> 8) & 0x00ff_00ff, op_u32);
        }
        p = p.add(1);
        r -= 1;
      }
    };

    for y in y_start..y_end {
      let (tx0, tx1) = if y < dst_h {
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
        if tx0 < tx1 {
          clear_span_luma_avx2(dst_base.add(row + tx0), tx1 - tx0, zero);
        }
        if clear && sx0 < sx1 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
        }
        continue;
      }

      let ix0 = tx0.max(sx0);
      let ix1 = tx1.min(sx1);
      if !inverted {
        if ix0 >= ix1 {
          clear_span_luma_avx2(dst_base.add(row + tx0), tx1 - tx0, zero);
          if clear && sx0 < sx1 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
          }
          continue;
        }
        if tx0 < ix0 {
          clear_span_luma_avx2(dst_base.add(row + tx0), ix0 - tx0, zero);
        }
        if clear && sx0 < ix0 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
        }
      } else if source_opacity == 0 || ix0 >= ix1 {
        if opacity < 255 {
          scale_span(dst_base.add(row + tx0), tx1 - tx0);
        }
        if clear && sx0 < sx1 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
        }
        continue;
      } else {
        if tx0 < ix0 && opacity < 255 {
          scale_span(dst_base.add(row + tx0), ix0 - tx0);
        }
        if clear && sx0 < ix0 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
        }
      }

      let mut dp = dst_base.add(row + ix0);
      let mut sp = src_base.add(row + ix0);
      let mut rem = ix1 - ix0;

      while rem >= 8 {
        let s_bits = core::ptr::read_unaligned(sp.cast::<u64>());
        if clear && s_bits != 0 {
          core::ptr::write_unaligned(sp.cast::<u64>(), 0u64);
        }
        let s_zero = s_bits == 0;
        let s_full = source_opacity == 255 && s_bits == u64::MAX;
        let zero_chunk = if !inverted { s_zero } else { s_full };
        if zero_chunk {
          _mm256_storeu_si256(dp.cast(), zero);
        } else {
          let factor_full = if !inverted { s_full } else { s_zero };
          if factor_full {
            if opacity < 255 {
              let t0 = _mm256_loadu_si256(dp.cast());
              if _mm256_testz_si256(t0, t0) == 0 {
                let lo = div255_round_m256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(t0)), op_q), c127_256, c8081_256);
                let hi = div255_round_m256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(t0)), op_q), c127_256, c8081_256);
                _mm256_storeu_si256(dp.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(lo, hi)));
              }
            }
          } else {
            let t0 = _mm256_loadu_si256(dp.cast());
            if _mm256_testz_si256(t0, t0) == 0 {
              let mut f8 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(s_bits as i64));
              if source_opacity != 255 {
                f8 = div255_round_m128(_mm_mullo_epi16(f8, src_op_q128), c127_128, c8081_128);
              }
              if inverted {
                f8 = _mm_sub_epi16(full128, f8);
              }
              let (fl, fh) = expand_8_alpha_u16_avx2(f8);
              let mut m_lo = div255_round_m256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(t0)), fl), c127_256, c8081_256);
              let mut m_hi = div255_round_m256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(t0)), fh), c127_256, c8081_256);
              if opacity != 255 {
                m_lo = div255_round_m256(_mm256_mullo_epi16(m_lo, op_q), c127_256, c8081_256);
                m_hi = div255_round_m256(_mm256_mullo_epi16(m_hi, op_q), c127_256, c8081_256);
              }
              _mm256_storeu_si256(dp.cast(), _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(m_lo, m_hi)));
            }
          }
        }
        dp = dp.add(8);
        sp = sp.add(8);
        rem -= 8;
      }

      while rem > 0 {
        let s = *sp;
        if clear && s != 0 {
          *sp = 0;
        }
        modulate_matte_alpha8_px_in_place(&mut *dp, s, op_u32, src_op_u32, inverted);
        dp = dp.add(1);
        sp = sp.add(1);
        rem -= 1;
      }

      if !inverted {
        if ix1 < tx1 {
          clear_span_luma_avx2(dst_base.add(row + ix1), tx1 - ix1, zero);
        }
        if clear && ix1 < sx1 {
          core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
        }
      } else {
        if ix1 < tx1 && opacity < 255 {
          scale_span(dst_base.add(row + ix1), tx1 - ix1);
        }
        if clear && ix1 < sx1 {
          core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
        }
      }
    }
  }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
/// # Safety
///
/// NEON must be available (architecturally mandatory on aarch64). All memory accesses are bounded
/// internally by `len / width` of each slice and by `width`; the two slices are disjoint `&mut` borrows. No memory precondition.
unsafe fn modulate_matte_alpha8_in_place_rows_neon<const FAST: bool>(
  destination: &mut [u32],
  source: &mut [u8],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  clear_y0: usize,
  clear_y1: usize,
  opacity: u8,
  source_opacity: u8,
  clear: bool,
  inverted: bool,
) {
  use core::arch::aarch64::{
    vcombine_u8, vcreate_u8, vdup_n_u8, vdupq_n_u32, vdupq_n_u8, vget_lane_u64, vget_low_u8, vld1_u8, vld1q_u32, vld1q_u8, vmaxvq_u32, vmull_high_u8, vmull_u8, vorrq_u32,
    vqtbl1q_u8, vreinterpret_u64_u8, vreinterpretq_u8_u32, vst1_u8, vst1q_u32, vst1q_u8, vsub_u8,
  };
  let clear = if FAST { true } else { clear };
  let inverted = if FAST { false } else { inverted };
  let opacity = if FAST { 255 } else { opacity };
  let source_opacity = if FAST { 255 } else { source_opacity };
  if width == 0 {
    return;
  }
  let dst_h = destination.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(src_h);
  let max_rows = dst_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (clear_y0.min(max_rows), clear_y1.min(max_rows))
  } else {
    (comp_y0.min(comp_end), comp_end)
  };
  if y_start >= y_end {
    return;
  }

  let rep4_lo_arr: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
  let rep4_hi_arr: [u8; 16] = [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7];
  // SAFETY: Fixed 16-byte stack arrays.
  let (rep4_lo, rep4_hi) = unsafe { (vld1q_u8(rep4_lo_arr.as_ptr()), vld1q_u8(rep4_hi_arr.as_ptr())) };
  let clear_zero = core::hint::black_box(vdupq_n_u32(0));
  let zero_u8_d = vdup_n_u8(0);
  let full_u8_d = vdup_n_u8(255);
  let op_q = vdupq_n_u8(opacity);
  let op_d = vget_low_u8(op_q);
  let src_op_d = vdup_n_u8(source_opacity);
  let op_u32 = u32::from(opacity);
  let src_op_u32 = u32::from(source_opacity);

  let dst_base = destination.as_mut_ptr();
  let src_base = source.as_mut_ptr();

  // SAFETY: Every `row + x` accessed below lies strictly within `destination` and `source`,
  // which are disjoint mutable borrows.
  unsafe {
    let scale_span = |ptr: *mut u32, len: usize| {
      if opacity == 255 {
        return;
      }
      let mut p = ptr;
      let mut r = len;
      while r >= 8 {
        let t0 = vld1q_u32(p);
        let t1 = vld1q_u32(p.add(4));
        if vmaxvq_u32(vorrq_u32(t0, t1)) != 0 {
          let t0_8 = vreinterpretq_u8_u32(t0);
          let t1_8 = vreinterpretq_u8_u32(t1);
          let sc0 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t0_8), op_d)), vmull_high_u8(t0_8, op_q));
          let sc1 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t1_8), op_d)), vmull_high_u8(t1_8, op_q));
          vst1q_u8(p.cast::<u8>(), sc0);
          vst1q_u8(p.add(4).cast::<u8>(), sc1);
        }
        p = p.add(8);
        r -= 8;
      }
      while r > 0 {
        let v = *p;
        if v != 0 {
          *p = crate::simd::div255_round_pair(v & 0x00ff_00ff, op_u32) | crate::simd::div255_round_pair_hi((v >> 8) & 0x00ff_00ff, op_u32);
        }
        p = p.add(1);
        r -= 1;
      }
    };

    for y in y_start..y_end {
      let (tx0, tx1) = if y < dst_h {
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
        if tx0 < tx1 {
          core::ptr::write_bytes(dst_base.add(row + tx0), 0, tx1 - tx0);
        }
        if clear && sx0 < sx1 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
        }
        continue;
      }

      let ix0 = tx0.max(sx0);
      let ix1 = tx1.min(sx1);
      if !inverted {
        if ix0 >= ix1 {
          core::ptr::write_bytes(dst_base.add(row + tx0), 0, tx1 - tx0);
          if clear && sx0 < sx1 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
          }
          continue;
        }
        if tx0 < ix0 {
          core::ptr::write_bytes(dst_base.add(row + tx0), 0, ix0 - tx0);
        }
        if clear && sx0 < ix0 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
        }
      } else if source_opacity == 0 || ix0 >= ix1 {
        if opacity < 255 {
          scale_span(dst_base.add(row + tx0), tx1 - tx0);
        }
        if clear && sx0 < sx1 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
        }
        continue;
      } else {
        if tx0 < ix0 && opacity < 255 {
          scale_span(dst_base.add(row + tx0), ix0 - tx0);
        }
        if clear && sx0 < ix0 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
        }
      }

      let mut dp = dst_base.add(row + ix0);
      let mut sp = src_base.add(row + ix0);
      let mut rem = ix1 - ix0;

      while rem >= 8 {
        let mut s8 = vld1_u8(sp);
        let s_bits = vget_lane_u64::<0>(vreinterpret_u64_u8(s8));
        if clear && s_bits != 0 {
          vst1_u8(sp, zero_u8_d);
        }
        let s_zero = s_bits == 0;
        let s_full = source_opacity == 255 && s_bits == u64::MAX;
        let zero_chunk = if !inverted { s_zero } else { s_full };
        if zero_chunk {
          vst1q_u32(dp, clear_zero);
          vst1q_u32(dp.add(4), clear_zero);
        } else {
          let factor_full = if !inverted { s_full } else { s_zero };
          if factor_full {
            if opacity < 255 {
              let t0 = vld1q_u32(dp);
              let t1 = vld1q_u32(dp.add(4));
              if vmaxvq_u32(vorrq_u32(t0, t1)) != 0 {
                let t0_8 = vreinterpretq_u8_u32(t0);
                let t1_8 = vreinterpretq_u8_u32(t1);
                let sc0 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t0_8), op_d)), vmull_high_u8(t0_8, op_q));
                let sc1 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t1_8), op_d)), vmull_high_u8(t1_8, op_q));
                vst1q_u8(dp.cast::<u8>(), sc0);
                vst1q_u8(dp.add(4).cast::<u8>(), sc1);
              }
            }
          } else {
            let t0 = vld1q_u32(dp);
            let t1 = vld1q_u32(dp.add(4));
            if vmaxvq_u32(vorrq_u32(t0, t1)) != 0 {
              if source_opacity != 255 {
                s8 = alpha8_div255_round_u8_neon(vmull_u8(s8, src_op_d));
              }
              if inverted {
                s8 = vsub_u8(full_u8_d, s8);
              }
              let s8_q = vcombine_u8(s8, s8);
              let f0 = vqtbl1q_u8(s8_q, rep4_lo);
              let f1 = vqtbl1q_u8(s8_q, rep4_hi);
              let t0_8 = vreinterpretq_u8_u32(t0);
              let t1_8 = vreinterpretq_u8_u32(t1);
              let mut m0 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t0_8), vget_low_u8(f0))), vmull_high_u8(t0_8, f0));
              let mut m1 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t1_8), vget_low_u8(f1))), vmull_high_u8(t1_8, f1));
              if opacity != 255 {
                m0 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(m0), op_d)), vmull_high_u8(m0, op_q));
                m1 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(m1), op_d)), vmull_high_u8(m1, op_q));
              }
              vst1q_u8(dp.cast::<u8>(), m0);
              vst1q_u8(dp.add(4).cast::<u8>(), m1);
            }
          }
        }
        dp = dp.add(8);
        sp = sp.add(8);
        rem -= 8;
      }

      if rem >= 4 {
        let s_bits = core::ptr::read_unaligned(sp.cast::<u32>());
        if clear && s_bits != 0 {
          core::ptr::write_unaligned(sp.cast::<u32>(), 0u32);
        }
        let s_zero = s_bits == 0;
        let s_full = source_opacity == 255 && s_bits == u32::MAX;
        let zero_chunk = if !inverted { s_zero } else { s_full };
        if zero_chunk {
          vst1q_u32(dp, clear_zero);
        } else {
          let factor_full = if !inverted { s_full } else { s_zero };
          if factor_full {
            if opacity < 255 {
              let t0 = vld1q_u32(dp);
              if vmaxvq_u32(t0) != 0 {
                let t0_8 = vreinterpretq_u8_u32(t0);
                let sc0 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t0_8), op_d)), vmull_high_u8(t0_8, op_q));
                vst1q_u8(dp.cast::<u8>(), sc0);
              }
            }
          } else {
            let t0 = vld1q_u32(dp);
            if vmaxvq_u32(t0) != 0 {
              let mut s8 = vcreate_u8(u64::from(s_bits));
              if source_opacity != 255 {
                s8 = alpha8_div255_round_u8_neon(vmull_u8(s8, src_op_d));
              }
              if inverted {
                s8 = vsub_u8(full_u8_d, s8);
              }
              let f0 = vqtbl1q_u8(vcombine_u8(s8, s8), rep4_lo);
              let t0_8 = vreinterpretq_u8_u32(t0);
              let mut m0 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(t0_8), vget_low_u8(f0))), vmull_high_u8(t0_8, f0));
              if opacity != 255 {
                m0 = alpha8_div255_round_high_u8_neon(alpha8_div255_round_u8_neon(vmull_u8(vget_low_u8(m0), op_d)), vmull_high_u8(m0, op_q));
              }
              vst1q_u8(dp.cast::<u8>(), m0);
            }
          }
        }
        dp = dp.add(4);
        sp = sp.add(4);
        rem -= 4;
      }

      while rem > 0 {
        let s = *sp;
        if clear && s != 0 {
          *sp = 0;
        }
        modulate_matte_alpha8_px_in_place(&mut *dp, s, op_u32, src_op_u32, inverted);
        dp = dp.add(1);
        sp = sp.add(1);
        rem -= 1;
      }

      if !inverted {
        if ix1 < tx1 {
          core::ptr::write_bytes(dst_base.add(row + ix1), 0, tx1 - ix1);
        }
        if clear && ix1 < sx1 {
          core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
        }
      } else {
        if ix1 < tx1 && opacity < 255 {
          scale_span(dst_base.add(row + ix1), tx1 - ix1);
        }
        if clear && ix1 < sx1 {
          core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
        }
      }
    }
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
fn modulate_matte_alpha8_in_place_rows_wasm<const FAST: bool>(
  destination: &mut [u32],
  source: &mut [u8],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  clear_y0: usize,
  clear_y1: usize,
  opacity: u8,
  source_opacity: u8,
  clear: bool,
  inverted: bool,
) {
  use core::arch::wasm32::{i8x16_shuffle, u16x8_extmul_low_u8x16, u64x2, u8x16_narrow_i16x8, u8x16_splat, u8x16_sub, v128, v128_any_true, v128_load, v128_or, v128_store};
  let clear = if FAST { true } else { clear };
  let inverted = if FAST { false } else { inverted };
  let opacity = if FAST { 255 } else { opacity };
  let source_opacity = if FAST { 255 } else { source_opacity };
  if width == 0 {
    return;
  }
  let dst_h = destination.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(src_h);
  let max_rows = dst_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (clear_y0.min(max_rows), clear_y1.min(max_rows))
  } else {
    (comp_y0.min(comp_end), comp_end)
  };
  if y_start >= y_end {
    return;
  }

  let zero_v = u8x16_splat(0);
  let all_ff = u8x16_splat(255);
  let op_v = u8x16_splat(opacity);
  let src_op_v = u8x16_splat(source_opacity);
  let op_u32 = u32::from(opacity);
  let src_op_u32 = u32::from(source_opacity);

  let dst_base = destination.as_mut_ptr();
  let src_base = source.as_mut_ptr();

  // SAFETY: Every `row + x` accessed below lies strictly within `destination` and `source`,
  // which are disjoint mutable borrows.
  unsafe {
    let scale_span = |ptr: *mut u32, len: usize| {
      if opacity == 255 {
        return;
      }
      let mut p = ptr;
      let mut r = len;
      while r >= 8 {
        let t0 = v128_load(p.cast::<v128>());
        let t1 = v128_load(p.add(4).cast::<v128>());
        if v128_any_true(v128_or(t0, t1)) {
          v128_store(p.cast::<v128>(), scale_px4_wasm(t0, op_v));
          v128_store(p.add(4).cast::<v128>(), scale_px4_wasm(t1, op_v));
        }
        p = p.add(8);
        r -= 8;
      }
      if r >= 4 {
        let t0 = v128_load(p.cast::<v128>());
        if v128_any_true(t0) {
          v128_store(p.cast::<v128>(), scale_px4_wasm(t0, op_v));
        }
        p = p.add(4);
        r -= 4;
      }
      while r > 0 {
        let v = *p;
        if v != 0 {
          *p = crate::simd::div255_round_pair(v & 0x00ff_00ff, op_u32) | crate::simd::div255_round_pair_hi((v >> 8) & 0x00ff_00ff, op_u32);
        }
        p = p.add(1);
        r -= 1;
      }
    };

    for y in y_start..y_end {
      let (tx0, tx1) = if y < dst_h {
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
        if tx0 < tx1 {
          core::ptr::write_bytes(dst_base.add(row + tx0), 0, tx1 - tx0);
        }
        if clear && sx0 < sx1 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
        }
        continue;
      }

      let ix0 = tx0.max(sx0);
      let ix1 = tx1.min(sx1);
      if !inverted {
        if ix0 >= ix1 {
          core::ptr::write_bytes(dst_base.add(row + tx0), 0, tx1 - tx0);
          if clear && sx0 < sx1 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
          }
          continue;
        }
        if tx0 < ix0 {
          core::ptr::write_bytes(dst_base.add(row + tx0), 0, ix0 - tx0);
        }
        if clear && sx0 < ix0 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
        }
      } else if source_opacity == 0 || ix0 >= ix1 {
        if opacity < 255 {
          scale_span(dst_base.add(row + tx0), tx1 - tx0);
        }
        if clear && sx0 < sx1 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
        }
        continue;
      } else {
        if tx0 < ix0 && opacity < 255 {
          scale_span(dst_base.add(row + tx0), ix0 - tx0);
        }
        if clear && sx0 < ix0 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
        }
      }

      let mut dp = dst_base.add(row + ix0);
      let mut sp = src_base.add(row + ix0);
      let mut rem = ix1 - ix0;

      while rem >= 8 {
        let s_bits = core::ptr::read_unaligned(sp.cast::<u64>());
        if clear && s_bits != 0 {
          core::ptr::write_unaligned(sp.cast::<u64>(), 0u64);
        }
        let s_zero = s_bits == 0;
        let s_full = source_opacity == 255 && s_bits == u64::MAX;
        let zero_chunk = if !inverted { s_zero } else { s_full };
        if zero_chunk {
          v128_store(dp.cast::<v128>(), zero_v);
          v128_store(dp.add(4).cast::<v128>(), zero_v);
        } else {
          let factor_full = if !inverted { s_full } else { s_zero };
          if factor_full {
            if opacity < 255 {
              let t0 = v128_load(dp.cast::<v128>());
              let t1 = v128_load(dp.add(4).cast::<v128>());
              if v128_any_true(v128_or(t0, t1)) {
                v128_store(dp.cast::<v128>(), scale_px4_wasm(t0, op_v));
                v128_store(dp.add(4).cast::<v128>(), scale_px4_wasm(t1, op_v));
              }
            }
          } else {
            let t0 = v128_load(dp.cast::<v128>());
            let t1 = v128_load(dp.add(4).cast::<v128>());
            if v128_any_true(v128_or(t0, t1)) {
              let mut s8 = u64x2(s_bits, 0);
              if source_opacity != 255 {
                s8 = u8x16_narrow_i16x8(div255_round_wasm(u16x8_extmul_low_u8x16(s8, src_op_v)), zero_v);
              }
              if inverted {
                s8 = u8x16_sub(all_ff, s8);
              }
              let f0 = i8x16_shuffle::<0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3>(s8, s8);
              let f1 = i8x16_shuffle::<4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7>(s8, s8);
              let mut m0 = scale_px4_wasm(t0, f0);
              let mut m1 = scale_px4_wasm(t1, f1);
              if opacity != 255 {
                m0 = scale_px4_wasm(m0, op_v);
                m1 = scale_px4_wasm(m1, op_v);
              }
              v128_store(dp.cast::<v128>(), m0);
              v128_store(dp.add(4).cast::<v128>(), m1);
            }
          }
        }
        dp = dp.add(8);
        sp = sp.add(8);
        rem -= 8;
      }

      if rem >= 4 {
        let s_bits = core::ptr::read_unaligned(sp.cast::<u32>());
        if clear && s_bits != 0 {
          core::ptr::write_unaligned(sp.cast::<u32>(), 0u32);
        }
        let s_zero = s_bits == 0;
        let s_full = source_opacity == 255 && s_bits == u32::MAX;
        let zero_chunk = if !inverted { s_zero } else { s_full };
        if zero_chunk {
          v128_store(dp.cast::<v128>(), zero_v);
        } else {
          let factor_full = if !inverted { s_full } else { s_zero };
          if factor_full {
            if opacity < 255 {
              let t0 = v128_load(dp.cast::<v128>());
              if v128_any_true(t0) {
                v128_store(dp.cast::<v128>(), scale_px4_wasm(t0, op_v));
              }
            }
          } else {
            let t0 = v128_load(dp.cast::<v128>());
            if v128_any_true(t0) {
              let mut s8 = u64x2(u64::from(s_bits), 0);
              if source_opacity != 255 {
                s8 = u8x16_narrow_i16x8(div255_round_wasm(u16x8_extmul_low_u8x16(s8, src_op_v)), zero_v);
              }
              if inverted {
                s8 = u8x16_sub(all_ff, s8);
              }
              let f0 = i8x16_shuffle::<0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3>(s8, s8);
              let mut m0 = scale_px4_wasm(t0, f0);
              if opacity != 255 {
                m0 = scale_px4_wasm(m0, op_v);
              }
              v128_store(dp.cast::<v128>(), m0);
            }
          }
        }
        dp = dp.add(4);
        sp = sp.add(4);
        rem -= 4;
      }

      while rem > 0 {
        let s = *sp;
        if clear && s != 0 {
          *sp = 0;
        }
        modulate_matte_alpha8_px_in_place(&mut *dp, s, op_u32, src_op_u32, inverted);
        dp = dp.add(1);
        sp = sp.add(1);
        rem -= 1;
      }

      if !inverted {
        if ix1 < tx1 {
          core::ptr::write_bytes(dst_base.add(row + ix1), 0, tx1 - ix1);
        }
        if clear && ix1 < sx1 {
          core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
        }
      } else {
        if ix1 < tx1 && opacity < 255 {
          scale_span(dst_base.add(row + ix1), tx1 - ix1);
        }
        if clear && ix1 < sx1 {
          core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
        }
      }
    }
  }
}

/// Modulates 4 RGBA8 pixels in-place at `dp` by packed 4×u8 matte factors `f_bits`
/// using ARMv7 hardware NEON (caller-saved `q0`–`q3` / `d0`–`d7` only).
#[cfg(target_arch = "arm")]
#[inline(never)]
///
/// # Safety
///
/// The running CPU must support NEON (callers check `arm32_has_neon()`, i.e. `HWCAP_NEON`); `dp` must be
/// valid for reads and writes of 4 `u32`s.
unsafe fn modulate_matte4_f_arm32_neon(dp: *mut u32, f_bits: u32) {
  // SAFETY: Caller verified `HWCAP_NEON` via `arm32_has_neon()` and guarantees
  // `dp` has 4 readable/writable `u32` pixels in bounds. Only caller-saved
  // `q0`–`q3` (`d0`–`d7`) are clobbered.
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: one 16-byte `vld1` at `dp`; if any byte is
  // non-zero, one 16-byte `vst1` at `dp`. Extent: `dp..dp + 16` bytes (4 pixels).
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(3, "modulate_matte4_f_arm32_neon");
    let p = dp.cast::<u8>();
    let v = m::vld1_q(p);
    if m::any_nonzero(&v) {
      // `vmov.32 d6[0]` + `vzip.8` + `vzip.16`: d6 = f0x4,f1x4 ; d7 = f2x4,f3x4,
      // i.e. byte `k` of the 16-byte vector is scaled by byte `k / 4` of `f_bits`.
      let fb = f_bits.to_le_bytes();
      let mut o = [0u8; 16];
      for k in 0..16 {
        o[k] = m::mul_rsra_rshrn(v[k], fb[k >> 2]);
      }
      m::vst1_q(p, o);
    }
  }
  #[cfg(not(miri))]
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vld1.32 {{d0, d1}}, [{dp}]",
      "vorr d2, d0, d1",
      "vmov {t0}, {t1}, d2",
      "orrs {t0}, {t0}, {t1}",
      "beq 2f",
      "vmov.32 d6[0], {f}",
      "vmov d7, d6",
      "vzip.8 d6, d7",
      "vmov d7, d6",
      "vzip.16 d6, d7",
      "vmull.u8 q1, d0, d6",
      "vmull.u8 q2, d1, d7",
      "vrsra.u16 q1, q1, #8",
      "vrsra.u16 q2, q2, #8",
      "vrshrn.i16 d0, q1, #8",
      "vrshrn.i16 d1, q2, #8",
      "vst1.32 {{d0, d1}}, [{dp}]",
      "2:",
      dp = in(reg) dp,
      f = in(reg) f_bits,
      t0 = out(reg) _,
      t1 = out(reg) _,
      out("d0") _,
      out("d1") _,
      out("d2") _,
      out("d3") _,
      out("d4") _,
      out("d5") _,
      out("d6") _,
      out("d7") _,
      options(nostack),
    );
  }
}

/// Modulates 4 RGBA8 pixels in-place at `dp` by packed 4×u8 matte factors `f_bits`
/// followed by `opacity` using ARMv7 hardware NEON (caller-saved `q0`–`q3` only).
#[cfg(target_arch = "arm")]
#[inline(never)]
///
/// # Safety
///
/// The running CPU must support NEON (callers check `arm32_has_neon()`, i.e. `HWCAP_NEON`); `dp` must be
/// valid for reads and writes of 4 `u32`s.
unsafe fn modulate_matte4_f_op_arm32_neon(dp: *mut u32, f_bits: u32, opacity: u8) {
  let op = u32::from(opacity);
  // SAFETY: Caller verified `HWCAP_NEON` via `arm32_has_neon()` and guarantees
  // `dp` has 4 readable/writable `u32` pixels in bounds. Only caller-saved
  // `q0`–`q3` (`d0`–`d7`) are clobbered.
  #[cfg(miri)]
  // SAFETY: Miri model of the asm below: one 16-byte `vld1` at `dp`; if any byte is
  // non-zero, one 16-byte `vst1` at `dp`. Extent: `dp..dp + 16` bytes (4 pixels).
  unsafe {
    use crate::renderer::cpu::neon32_model as m;
    m::hit(4, "modulate_matte4_f_op_arm32_neon");
    let p = dp.cast::<u8>();
    let v = m::vld1_q(p);
    if m::any_nonzero(&v) {
      // `vmov.32 d6[0]` + `vzip.8` + `vzip.16`: d6 = f0x4,f1x4 ; d7 = f2x4,f3x4,
      // i.e. byte `k` of the 16-byte vector is scaled by byte `k / 4` of `f_bits`.
      let fb = f_bits.to_le_bytes();
      let mut o = [0u8; 16];
      for k in 0..16 {
        o[k] = m::mul_rsra_rshrn(v[k], fb[k >> 2]);
      }
      // `vdup.8 d6, {op}` second stage.
      let d6 = m::vdup8(op);
      for k in 0..16 {
        o[k] = m::mul_rsra_rshrn(o[k], d6);
      }
      m::vst1_q(p, o);
    }
  }
  #[cfg(not(miri))]
  unsafe {
    core::arch::asm!(
      ".fpu neon",
      "vld1.32 {{d0, d1}}, [{dp}]",
      "vorr d2, d0, d1",
      "vmov {t0}, {t1}, d2",
      "orrs {t0}, {t0}, {t1}",
      "beq 2f",
      "vmov.32 d6[0], {f}",
      "vmov d7, d6",
      "vzip.8 d6, d7",
      "vmov d7, d6",
      "vzip.16 d6, d7",
      "vmull.u8 q1, d0, d6",
      "vmull.u8 q2, d1, d7",
      "vrsra.u16 q1, q1, #8",
      "vrsra.u16 q2, q2, #8",
      "vrshrn.i16 d0, q1, #8",
      "vrshrn.i16 d1, q2, #8",
      "vdup.8 d6, {op}",
      "vmull.u8 q1, d0, d6",
      "vmull.u8 q2, d1, d6",
      "vrsra.u16 q1, q1, #8",
      "vrsra.u16 q2, q2, #8",
      "vrshrn.i16 d0, q1, #8",
      "vrshrn.i16 d1, q2, #8",
      "vst1.32 {{d0, d1}}, [{dp}]",
      "2:",
      dp = in(reg) dp,
      f = in(reg) f_bits,
      op = in(reg) op,
      t0 = out(reg) _,
      t1 = out(reg) _,
      out("d0") _,
      out("d1") _,
      out("d2") _,
      out("d3") _,
      out("d4") _,
      out("d5") _,
      out("d6") _,
      out("d7") _,
      options(nostack),
    );
  }
}

#[cfg(target_arch = "arm")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
/// # Safety
///
/// The running CPU must support NEON (callers check `arm32_has_neon()`, i.e. `HWCAP_NEON`). All memory
/// accesses are bounded internally by `len / width` of each slice and by `width`; the two slices are disjoint `&mut` borrows. No
/// memory precondition.
unsafe fn modulate_matte_alpha8_in_place_rows_arm32_neon<const FAST: bool>(
  destination: &mut [u32],
  source: &mut [u8],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  clear_y0: usize,
  clear_y1: usize,
  opacity: u8,
  source_opacity: u8,
  clear: bool,
  inverted: bool,
) {
  let clear = if FAST { true } else { clear };
  let inverted = if FAST { false } else { inverted };
  let opacity = if FAST { 255 } else { opacity };
  let source_opacity = if FAST { 255 } else { source_opacity };
  if width == 0 {
    return;
  }
  let dst_h = destination.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(src_h);
  let max_rows = dst_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (clear_y0.min(max_rows), clear_y1.min(max_rows))
  } else {
    (comp_y0.min(comp_end), comp_end)
  };
  if y_start >= y_end {
    return;
  }

  let op_u32 = u32::from(opacity);
  let src_op_u32 = u32::from(source_opacity);
  let dst_base = destination.as_mut_ptr();
  let src_base = source.as_mut_ptr();

  // SAFETY: Caller verified `HWCAP_NEON` via `arm32_has_neon()`; every `row + x`
  // accessed below lies strictly within `destination` and `source` (disjoint).
  unsafe {
    let scale_span = |ptr: *mut u32, len: usize| {
      if opacity == 255 {
        return;
      }
      let mut p = ptr;
      let mut r = len;
      let cnt4 = r >> 2;
      if cnt4 != 0 {
        scale_span4_arm32_neon(p, cnt4, opacity);
        p = p.add(cnt4 << 2);
        r &= 3;
      }
      while r > 0 {
        let v = *p;
        if v != 0 {
          *p = crate::simd::div255_round_pair(v & 0x00ff_00ff, op_u32) | crate::simd::div255_round_pair_hi((v >> 8) & 0x00ff_00ff, op_u32);
        }
        p = p.add(1);
        r -= 1;
      }
    };

    for y in y_start..y_end {
      let (tx0, tx1) = if y < dst_h {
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
        if tx0 < tx1 {
          core::ptr::write_bytes(dst_base.add(row + tx0), 0, tx1 - tx0);
        }
        if clear && sx0 < sx1 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
        }
        continue;
      }

      let ix0 = tx0.max(sx0);
      let ix1 = tx1.min(sx1);
      if !inverted {
        if ix0 >= ix1 {
          core::ptr::write_bytes(dst_base.add(row + tx0), 0, tx1 - tx0);
          if clear && sx0 < sx1 {
            core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
          }
          continue;
        }
        if tx0 < ix0 {
          core::ptr::write_bytes(dst_base.add(row + tx0), 0, ix0 - tx0);
        }
        if clear && sx0 < ix0 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
        }
      } else if source_opacity == 0 || ix0 >= ix1 {
        if opacity < 255 {
          scale_span(dst_base.add(row + tx0), tx1 - tx0);
        }
        if clear && sx0 < sx1 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, sx1 - sx0);
        }
        continue;
      } else {
        if tx0 < ix0 && opacity < 255 {
          scale_span(dst_base.add(row + tx0), ix0 - tx0);
        }
        if clear && sx0 < ix0 {
          core::ptr::write_bytes(src_base.add(row + sx0), 0, ix0 - sx0);
        }
      }

      let mut dp = dst_base.add(row + ix0);
      let mut sp = src_base.add(row + ix0);
      let mut rem = ix1 - ix0;

      while rem >= 4 {
        let s_bits = core::ptr::read_unaligned(sp.cast::<u32>());
        if clear && s_bits != 0 {
          core::ptr::write_unaligned(sp.cast::<u32>(), 0u32);
        }
        let s_zero = s_bits == 0;
        let s_full = source_opacity == 255 && s_bits == u32::MAX;
        let zero_chunk = if !inverted { s_zero } else { s_full };
        if zero_chunk {
          dp.write(0);
          dp.add(1).write(0);
          dp.add(2).write(0);
          dp.add(3).write(0);
        } else {
          let factor_full = if !inverted { s_full } else { s_zero };
          if factor_full {
            if opacity < 255 {
              scale_span4_arm32_neon(dp, 1, opacity);
            }
          } else {
            let scaled = if source_opacity == 255 {
              s_bits
            } else {
              crate::simd::div255_round_pair(s_bits & 0x00ff_00ff, src_op_u32) | crate::simd::div255_round_pair_hi((s_bits >> 8) & 0x00ff_00ff, src_op_u32)
            };
            let f_bits = if inverted { !scaled } else { scaled };
            if opacity == 255 {
              modulate_matte4_f_arm32_neon(dp, f_bits);
            } else {
              modulate_matte4_f_op_arm32_neon(dp, f_bits, opacity);
            }
          }
        }
        dp = dp.add(4);
        sp = sp.add(4);
        rem -= 4;
      }

      while rem > 0 {
        let s = *sp;
        if clear && s != 0 {
          *sp = 0;
        }
        modulate_matte_alpha8_px_in_place(&mut *dp, s, op_u32, src_op_u32, inverted);
        dp = dp.add(1);
        sp = sp.add(1);
        rem -= 1;
      }

      if !inverted {
        if ix1 < tx1 {
          core::ptr::write_bytes(dst_base.add(row + ix1), 0, tx1 - ix1);
        }
        if clear && ix1 < sx1 {
          core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
        }
      } else {
        if ix1 < tx1 && opacity < 255 {
          scale_span(dst_base.add(row + ix1), tx1 - ix1);
        }
        if clear && ix1 < sx1 {
          core::ptr::write_bytes(src_base.add(row + ix1), 0, sx1 - ix1);
        }
      }
    }
  }
}

#[cfg(any(test, not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))))]
#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn modulate_matte_alpha8_in_place_rows_scalar(
  destination: &mut [u32],
  source: &mut [u8],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  clear_y0: usize,
  clear_y1: usize,
  opacity: u8,
  source_opacity: u8,
  inverted: bool,
  clear: bool,
) {
  if width == 0 {
    return;
  }
  let dst_h = destination.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(src_h);
  let max_rows = dst_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (clear_y0.min(max_rows), clear_y1.min(max_rows))
  } else {
    (comp_y0.min(comp_end), comp_end)
  };
  if y_start >= y_end {
    return;
  }
  let op = u32::from(opacity);
  let src_op = u32::from(source_opacity);

  for y in y_start..y_end {
    let (tx0, tx1) = if y < dst_h {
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
      if tx0 < tx1 {
        crate::simd::fill_u32_fast(&mut destination[row + tx0..row + tx1], 0);
      }
      if clear && sx0 < sx1 {
        source[row + sx0..row + sx1].fill(0);
      }
      continue;
    }

    let ix0 = tx0.max(sx0);
    let ix1 = tx1.min(sx1);
    if !inverted {
      if ix0 >= ix1 {
        crate::simd::fill_u32_fast(&mut destination[row + tx0..row + tx1], 0);
        if clear && sx0 < sx1 {
          source[row + sx0..row + sx1].fill(0);
        }
        continue;
      }
      if tx0 < ix0 {
        crate::simd::fill_u32_fast(&mut destination[row + tx0..row + ix0], 0);
      }
      if clear && sx0 < ix0 {
        source[row + sx0..row + ix0].fill(0);
      }
    } else if source_opacity == 0 || ix0 >= ix1 {
      if opacity < 255 {
        for px in &mut destination[row + tx0..row + tx1] {
          let p = *px;
          if p != 0 {
            *px = crate::simd::div255_round_pair(p & 0x00ff_00ff, op) | crate::simd::div255_round_pair_hi((p >> 8) & 0x00ff_00ff, op);
          }
        }
      }
      if clear && sx0 < sx1 {
        source[row + sx0..row + sx1].fill(0);
      }
      continue;
    } else {
      if tx0 < ix0 && opacity < 255 {
        for px in &mut destination[row + tx0..row + ix0] {
          let p = *px;
          if p != 0 {
            *px = crate::simd::div255_round_pair(p & 0x00ff_00ff, op) | crate::simd::div255_round_pair_hi((p >> 8) & 0x00ff_00ff, op);
          }
        }
      }
      if clear && sx0 < ix0 {
        source[row + sx0..row + ix0].fill(0);
      }
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    fn mod_alpha8_px_cold(d: &mut u32, s: &mut u8, op: u32, src_op: u32, inverted: bool, clear: bool) {
      let sv = *s;
      if clear && sv != 0 {
        *s = 0;
      }
      modulate_matte_alpha8_px_in_place(d, sv, op, src_op, inverted);
    }
    for (d, s) in destination[row + ix0..row + ix1].iter_mut().zip(source[row + ix0..row + ix1].iter_mut()) {
      #[cfg(target_arch = "x86_64")]
      mod_alpha8_px_cold(d, s, op, src_op, inverted, clear);
      #[cfg(not(target_arch = "x86_64"))]
      {
        let sv = *s;
        if clear && sv != 0 {
          *s = 0;
        }
        modulate_matte_alpha8_px_in_place(d, sv, op, src_op, inverted);
      }
    }

    if !inverted {
      if ix1 < tx1 {
        crate::simd::fill_u32_fast(&mut destination[row + ix1..row + tx1], 0);
      }
      if clear && ix1 < sx1 {
        source[row + ix1..row + sx1].fill(0);
      }
    } else {
      if ix1 < tx1 && opacity < 255 {
        for px in &mut destination[row + ix1..row + tx1] {
          let p = *px;
          if p != 0 {
            *px = crate::simd::div255_round_pair(p & 0x00ff_00ff, op) | crate::simd::div255_round_pair_hi((p >> 8) & 0x00ff_00ff, op);
          }
        }
      }
      if clear && ix1 < sx1 {
        source[row + ix1..row + sx1].fill(0);
      }
    }
  }
}

/// In-place Alpha8 matte modulation directly on a clean destination buffer
/// (`SurfaceKind::Direct`), avoiding a separate 16 MB offscreen `target` copy
/// and skipping `destination` loads/stores entirely wherever the matte is
/// opaque (`s == 255`) and `opacity == 255`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn modulate_matte_alpha8_in_place_rows(
  destination: &mut [u32],
  source: &mut [u8],
  width: usize,
  target_rows: &[RowBounds],
  source_rows: &[RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  clear_y0: usize,
  clear_y1: usize,
  opacity: u8,
  source_opacity: u8,
  inverted: bool,
  clear: bool,
) {
  if width == 0 {
    return;
  }
  let fast = clear && !inverted && opacity == 255 && source_opacity == 255;
  #[cfg(target_arch = "aarch64")]
  {
    // SAFETY: NEON/AdvSIMD is architecturally mandatory on aarch64.
    unsafe {
      if fast {
        modulate_matte_alpha8_in_place_rows_neon::<true>(destination, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, 255, 255, true, false);
      } else {
        modulate_matte_alpha8_in_place_rows_neon::<false>(destination, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, opacity, source_opacity, clear, inverted);
      }
    }
    return;
  }
  #[cfg(target_arch = "x86_64")]
  {
    if crate::simd::use_avx512() {
      // SAFETY: `use_avx512()` verified AVX2 + AVX-512F/BW/DQ/VL support.
      unsafe {
        if fast {
          modulate_matte_alpha8_in_place_rows_avx512::<true>(destination, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, 255, 255, true, false);
        } else {
          modulate_matte_alpha8_in_place_rows_avx512::<false>(destination, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, opacity, source_opacity, clear, inverted);
        }
      }
      return;
    }
    if crate::simd::use_avx2() {
      // SAFETY: `use_avx2()` verified AVX2 support.
      unsafe {
        if fast {
          modulate_matte_alpha8_in_place_rows_avx2::<true>(destination, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, 255, 255, true, false);
        } else {
          modulate_matte_alpha8_in_place_rows_avx2::<false>(destination, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, opacity, source_opacity, clear, inverted);
        }
      }
      return;
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    if fast {
      modulate_matte_alpha8_in_place_rows_wasm::<true>(destination, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, 255, 255, true, false);
    } else {
      modulate_matte_alpha8_in_place_rows_wasm::<false>(destination, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, opacity, source_opacity, clear, inverted);
    }
    return;
  }
  #[cfg(target_arch = "arm")]
  if arm32_has_neon() {
    // SAFETY: `arm32_has_neon()` verified `HWCAP_NEON` via `getauxval(AT_HWCAP)`.
    unsafe {
      if fast {
        modulate_matte_alpha8_in_place_rows_arm32_neon::<true>(destination, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, 255, 255, true, false);
      } else {
        modulate_matte_alpha8_in_place_rows_arm32_neon::<false>(destination, source, width, target_rows, source_rows, comp_y0, comp_y1, clear_y0, clear_y1, opacity, source_opacity, clear, inverted);
      }
    }
    return;
  }
  #[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
  {
    let _ = fast;
    modulate_matte_alpha8_in_place_rows_scalar(
      destination,
      source,
      width,
      target_rows,
      source_rows,
      comp_y0,
      comp_y1,
      clear_y0,
      clear_y1,
      opacity,
      source_opacity,
      inverted,
      clear,
    );
  }
}

#[cfg(test)]
fn composite_over_box(destination: &mut [u32], source: &[u32], width: usize, bounds: DirtyBox, opacity: u8) {
  if bounds.is_empty() || width == 0 {
    return;
  }
  let height = destination.len().min(source.len()) / width;
  let x0 = bounds.x0.min(width);
  let x1 = bounds.x1.saturating_add(1).min(width);
  let y0 = bounds.y0.min(height);
  let y1 = bounds.y1.saturating_add(1).min(height);
  if x0 >= x1 || y0 >= y1 {
    return;
  }
  for y in y0..y1 {
    let row = y * width;
    let src_row = &source[row + x0..row + x1];
    // A DirtyBox has one shared x range, but isolated vector layers can be
    // much narrower on individual rows. Keep the dense SIMD compositor while
    // excluding each row's transparent margins.
    let Some(first) = src_row.iter().position(|&pixel| pixel != 0) else {
      continue;
    };
    let last = src_row.iter().rposition(|&pixel| pixel != 0).unwrap_or(first) + 1;
    crate::simd::composite_over_span(&mut destination[row + x0 + first..row + x0 + last], &src_row[first..last], u32::from(opacity));
  }
}

#[cfg(test)]
mod composite_tests {
  use super::*;

  fn composite_over_box_reference(destination: &mut [u32], source: &[u32], width: usize, bounds: DirtyBox, opacity: u8) {
    if bounds.is_empty() || width == 0 {
      return;
    }
    let height = destination.len().min(source.len()) / width;
    let x0 = bounds.x0.min(width);
    let x1 = bounds.x1.saturating_add(1).min(width);
    let y0 = bounds.y0.min(height);
    let y1 = bounds.y1.saturating_add(1).min(height);
    if x0 >= x1 || y0 >= y1 {
      return;
    }
    for y in y0..y1 {
      let row = y * width;
      crate::simd::composite_over_span(&mut destination[row + x0..row + x1], &source[row + x0..row + x1], u32::from(opacity));
    }
  }

  #[test]
  fn composite_over_box_row_trimming_matches_full_rows() {
    let width = 24;
    let height = 5;
    let bounds = DirtyBox { x0: 2, y0: 1, x1: 21, y1: 4 };
    let mut source = vec![0; width * height];
    source[width + 8] = 0x8040_2010;
    source[width + 16] = 0xff10_2030;
    source[2 * width + 2..2 * width + 22].fill(0x4020_1008);
    source[4 * width + 20] = 0x0101_0000;
    let original: Vec<u32> = (0..width * height).map(|i| 0xff00_0000 | ((i as u32 * 0x0101_01) & 0x00ff_ffff)).collect();
    for opacity in [1, 17, 128, 254, 255] {
      let mut expected = original.clone();
      let mut actual = original.clone();
      composite_over_box_reference(&mut expected, &source, width, bounds, opacity);
      composite_over_box(&mut actual, &source, width, bounds, opacity);
      assert_eq!(actual, expected, "opacity={opacity}");
    }
  }

  #[test]
  fn composite_over_recorded_rows_matches_full_rows() {
    let width = 24;
    let height = 5;
    let bounds = DirtyBox { x0: 2, y0: 1, x1: 21, y1: 4 };
    let mut source = vec![0; width * height];
    source[width + 8] = 0x8040_2010;
    source[width + 16] = 0xff10_2030;
    source[2 * width + 2..2 * width + 22].fill(0x4020_1008);
    source[4 * width + 20] = 0x0101_0000;
    let mut rows = vec![RowBounds::empty(); height];
    for y in 0..height {
      let row = &source[y * width..(y + 1) * width];
      if let Some(first) = row.iter().position(|&pixel| pixel != 0) {
        let last = row.iter().rposition(|&pixel| pixel != 0).unwrap_or(first) + 1;
        rows[y].mark(first, last);
      }
    }
    let original = vec![0xff20_4060; width * height];
    for opacity in [1, 17, 128, 254, 255] {
      let mut expected = original.clone();
      let mut actual = original.clone();
      composite_over_box_reference(&mut expected, &source, width, bounds, opacity);
      composite_over_rows(&mut actual, &source, width, &rows, bounds, opacity);
      assert_eq!(actual, expected, "opacity={opacity}");
    }
  }

  fn next_u32(seed: &mut u64) -> u32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 32) as u32
  }

  fn random_premult(seed: &mut u64) -> u32 {
    let w = next_u32(seed);
    match w & 7 {
      0 => 0,
      1 => 0xff00_0000 | (w & 0x00ff_ffff),
      _ => {
        let a = (w >> 24) & 0xff;
        let r = ((w >> 16) & 0xff).min(a);
        let g = ((w >> 8) & 0xff).min(a);
        let b = (w & 0xff).min(a);
        (a << 24) | (r << 16) | (g << 8) | b
      }
    }
  }

  #[test]
  fn composite_matte_alpha_fused_matches_two_pass_and_clears() {
    use super::super::executor::apply_matte;
    let mut seed = 0x51a7_2026_beef_0001u64;
    for &(w, h) in &[(1usize, 1usize), (7, 4), (16, 5), (33, 6), (65, 5)] {
      let n = w * h;
      let dst_init: Vec<u32> = (0..n).map(|_| random_premult(&mut seed)).collect();
      let mut tgt_init = vec![0u32; n];
      let mut src_init = vec![0u32; n];
      let mut tgt_rows = vec![RowBounds::empty(); h];
      let mut src_rows = vec![RowBounds::empty(); h];
      let mut tgt_dirty = DirtyBox::empty();
      for y in 0..h {
        if y % 3 != 0 || h == 1 {
          let x0 = (next_u32(&mut seed) as usize) % w;
          let x1 = x0 + 1 + ((next_u32(&mut seed) as usize) % (w - x0));
          for x in x0..x1 {
            tgt_init[y * w + x] = random_premult(&mut seed);
          }
          tgt_rows[y].mark(x0, x1);
          tgt_dirty.mark_row(y, x0, x1);
        }
        if y % 2 == 0 || h == 1 {
          let x0 = (next_u32(&mut seed) as usize) % w;
          let x1 = x0 + 1 + ((next_u32(&mut seed) as usize) % (w - x0));
          for x in x0..x1 {
            src_init[y * w + x] = random_premult(&mut seed);
          }
          src_rows[y].mark(x0, x1);
        }
      }
      let comp_y0 = if tgt_dirty.is_empty() { usize::MAX } else { tgt_dirty.y0 };
      let comp_y1 = if tgt_dirty.is_empty() { 0 } else { tgt_dirty.y1 + 1 };
      for &inverted in &[false, true] {
        for &opacity in &[0u8, 1, 63, 128, 254, 255] {
          for &source_opacity in &[0u8, 1, 63, 128, 254, 255] {
            // Reference two-pass
            let mut ref_dst = dst_init.clone();
            let mut ref_tgt = tgt_init.clone();
            if !tgt_dirty.is_empty() {
              for y in comp_y0..comp_y1 {
                if tgt_rows[y].is_empty() {
                  continue;
                }
                let lo = y * w + tgt_rows[y].x0;
                let hi = y * w + tgt_rows[y].x1 + 1;
                apply_matte(&mut ref_tgt[lo..hi], &src_init[lo..hi], if inverted { 2 } else { 1 }, source_opacity, crate::ChannelOrder::Rgba);
              }
            }
            composite_over_rows(&mut ref_dst, &ref_tgt, w, &tgt_rows, tgt_dirty, opacity);

            // Fused with CLEAR = true (both dst_clear = false and dst_clear = true on zero dst)
            let mut dst_c = dst_init.clone();
            let mut tgt_c = tgt_init.clone();
            let mut src_c = src_init.clone();
            crate::simd::composite_matte_alpha_over_rows_hoisted::<true>(
              &mut dst_c,
              &mut tgt_c,
              &mut src_c,
              w,
              &tgt_rows,
              &src_rows,
              comp_y0,
              comp_y1,
              opacity,
              source_opacity,
              inverted,
              false,
            );
            assert_eq!(dst_c, ref_dst, "CLEAR=true w={w} h={h} inv={inverted} op={opacity} src_op={source_opacity}");
            assert!(tgt_c.iter().all(|&p| p == 0), "target not fully cleared w={w} h={h} inv={inverted} op={opacity} src_op={source_opacity}");
            assert!(src_c.iter().all(|&p| p == 0), "source not fully cleared w={w} h={h} inv={inverted} op={opacity} src_op={source_opacity}");

            // Fused with dst_clear = true on a zeroed destination
            let mut ref_dst_zero = vec![0u32; n];
            composite_over_rows(&mut ref_dst_zero, &ref_tgt, w, &tgt_rows, tgt_dirty, opacity);
            let mut dst_z = vec![0u32; n];
            let mut tgt_z = tgt_init.clone();
            let mut src_z = src_init.clone();
            crate::simd::composite_matte_alpha_over_rows_hoisted::<true>(
              &mut dst_z,
              &mut tgt_z,
              &mut src_z,
              w,
              &tgt_rows,
              &src_rows,
              comp_y0,
              comp_y1,
              opacity,
              source_opacity,
              inverted,
              true,
            );
            assert_eq!(dst_z, ref_dst_zero, "dst_clear=true w={w} h={h} inv={inverted} op={opacity} src_op={source_opacity}");
            assert!(tgt_z.iter().all(|&p| p == 0));
            assert!(src_z.iter().all(|&p| p == 0));

            // Fused with CLEAR = false
            let mut dst_nc = dst_init.clone();
            let mut tgt_nc = tgt_init.clone();
            let mut src_nc = src_init.clone();
            crate::simd::composite_matte_alpha_over_rows_hoisted::<false>(
              &mut dst_nc,
              &mut tgt_nc,
              &mut src_nc,
              w,
              &tgt_rows,
              &src_rows,
              comp_y0,
              comp_y1,
              opacity,
              source_opacity,
              inverted,
              false,
            );
            assert_eq!(dst_nc, ref_dst, "CLEAR=false w={w} h={h} inv={inverted} op={opacity} src_op={source_opacity}");
            assert_eq!(tgt_nc, tgt_init);
            assert_eq!(src_nc, src_init);

            // Scalar oracle equivalence
            let mut dst_sc = dst_init.clone();
            let mut tgt_sc = tgt_init.clone();
            let mut src_sc = src_init.clone();
            crate::simd::composite_matte_alpha_over_rows_scalar::<true>(
              &mut dst_sc,
              &mut tgt_sc,
              &mut src_sc,
              w,
              &tgt_rows,
              &src_rows,
              comp_y0,
              comp_y1,
              opacity,
              source_opacity,
              inverted,
            );
            assert_eq!(dst_sc, ref_dst, "scalar CLEAR=true w={w} h={h} inv={inverted} op={opacity} src_op={source_opacity}");
            assert!(tgt_sc.iter().all(|&p| p == 0));
            assert!(src_sc.iter().all(|&p| p == 0));
          }
        }
      }
    }
  }

  #[test]
  fn composite_matte_alpha8_fused_matches_two_pass_and_clears() {
    use super::super::executor::apply_matte;
    let mut seed = 0x51a7_2026_a800_0001u64;
    for &(w, h) in &[(1usize, 1usize), (7, 4), (16, 5), (33, 6), (65, 5)] {
      let n = w * h;
      let dst_init: Vec<u32> = (0..n).map(|_| random_premult(&mut seed)).collect();
      let mut tgt_init = vec![0u32; n];
      let mut src_u32 = vec![0u32; n];
      let mut src_u8 = vec![0u8; n];
      let mut tgt_rows = vec![RowBounds::empty(); h];
      let mut src_rows = vec![RowBounds::empty(); h];
      let mut tgt_dirty = DirtyBox::empty();
      for y in 0..h {
        if y % 3 != 0 || h == 1 {
          let x0 = (next_u32(&mut seed) as usize) % w;
          let x1 = x0 + 1 + ((next_u32(&mut seed) as usize) % (w - x0));
          for x in x0..x1 {
            tgt_init[y * w + x] = random_premult(&mut seed);
          }
          tgt_rows[y].mark(x0, x1);
          tgt_dirty.mark_row(y, x0, x1);
        }
        if y % 2 == 0 || h == 1 {
          let x0 = (next_u32(&mut seed) as usize) % w;
          let x1 = x0 + 1 + ((next_u32(&mut seed) as usize) % (w - x0));
          for x in x0..x1 {
            let p = random_premult(&mut seed);
            src_u32[y * w + x] = p;
            src_u8[y * w + x] = (p >> 24) as u8;
          }
          src_rows[y].mark(x0, x1);
        }
      }
      let comp_y0 = if tgt_dirty.is_empty() { usize::MAX } else { tgt_dirty.y0 };
      let comp_y1 = if tgt_dirty.is_empty() { 0 } else { tgt_dirty.y1 + 1 };
      for &inverted in &[false, true] {
        for &opacity in &[0u8, 1, 63, 128, 254, 255] {
          for &source_opacity in &[0u8, 1, 63, 128, 254, 255] {
            let mut ref_dst = dst_init.clone();
            let mut ref_tgt = tgt_init.clone();
            if !tgt_dirty.is_empty() {
              for y in comp_y0..comp_y1 {
                if tgt_rows[y].is_empty() {
                  continue;
                }
                let lo = y * w + tgt_rows[y].x0;
                let hi = y * w + tgt_rows[y].x1 + 1;
                apply_matte(&mut ref_tgt[lo..hi], &src_u32[lo..hi], if inverted { 2 } else { 1 }, source_opacity, crate::ChannelOrder::Rgba);
              }
            }
            composite_over_rows(&mut ref_dst, &ref_tgt, w, &tgt_rows, tgt_dirty, opacity);

            // Dispatched path with CLEAR = true
            let mut dst_c = dst_init.clone();
            let mut tgt_c = tgt_init.clone();
            let mut src_c = src_u8.clone();
            composite_matte_alpha8_over_rows(&mut dst_c, &mut tgt_c, &mut src_c, w, &tgt_rows, &src_rows, comp_y0, comp_y1, 0, h, opacity, source_opacity, inverted, false, true);
            assert_eq!(dst_c, ref_dst, "alpha8 CLEAR=true w={w} h={h} inv={inverted} op={opacity} src_op={source_opacity}");
            assert!(tgt_c.iter().all(|&p| p == 0), "target not cleared");
            assert!(src_c.iter().all(|&p| p == 0), "source u8 not cleared");

            // Dispatched path with dst_clear = true on zero destination
            let mut ref_dst_zero = vec![0u32; n];
            composite_over_rows(&mut ref_dst_zero, &ref_tgt, w, &tgt_rows, tgt_dirty, opacity);
            let mut dst_z = vec![0u32; n];
            let mut tgt_z = tgt_init.clone();
            let mut src_z = src_u8.clone();
            composite_matte_alpha8_over_rows(&mut dst_z, &mut tgt_z, &mut src_z, w, &tgt_rows, &src_rows, comp_y0, comp_y1, 0, h, opacity, source_opacity, inverted, true, true);
            assert_eq!(dst_z, ref_dst_zero, "alpha8 dst_clear=true w={w} h={h} inv={inverted} op={opacity} src_op={source_opacity}");
            assert!(tgt_z.iter().all(|&p| p == 0));
            assert!(src_z.iter().all(|&p| p == 0));

            // In-place Direct matte path (destination initially holds target)
            let mut dst_ip = tgt_init.clone();
            let mut src_ip = src_u8.clone();
            modulate_matte_alpha8_in_place_rows(&mut dst_ip, &mut src_ip, w, &tgt_rows, &src_rows, comp_y0, comp_y1, 0, h, opacity, source_opacity, inverted, true);
            assert_eq!(dst_ip, ref_dst_zero, "alpha8 in-place w={w} h={h} inv={inverted} op={opacity} src_op={source_opacity}");
            assert!(src_ip.iter().all(|&p| p == 0), "in-place source u8 not cleared");

            // In-place scalar oracle
            let mut dst_ips = tgt_init.clone();
            let mut src_ips = src_u8.clone();
            modulate_matte_alpha8_in_place_rows_scalar(&mut dst_ips, &mut src_ips, w, &tgt_rows, &src_rows, comp_y0, comp_y1, 0, h, opacity, source_opacity, inverted, true);
            assert_eq!(dst_ips, ref_dst_zero, "alpha8 in-place scalar w={w} h={h} inv={inverted} op={opacity} src_op={source_opacity}");
            assert!(src_ips.iter().all(|&p| p == 0));

            // Dispatched path with CLEAR = false
            let mut dst_nc = dst_init.clone();
            let mut tgt_nc = tgt_init.clone();
            let mut src_nc = src_u8.clone();
            composite_matte_alpha8_over_rows(&mut dst_nc, &mut tgt_nc, &mut src_nc, w, &tgt_rows, &src_rows, comp_y0, comp_y1, 0, h, opacity, source_opacity, inverted, false, false);
            assert_eq!(dst_nc, ref_dst, "alpha8 CLEAR=false w={w} h={h} inv={inverted} op={opacity} src_op={source_opacity}");
            assert_eq!(tgt_nc, tgt_init);
            assert_eq!(src_nc, src_u8);

            // Scalar oracle equivalence
            let mut dst_sc = dst_init.clone();
            let mut tgt_sc = tgt_init.clone();
            let mut src_sc = src_u8.clone();
            composite_matte_alpha8_over_rows_scalar(&mut dst_sc, &mut tgt_sc, &mut src_sc, w, &tgt_rows, &src_rows, comp_y0, comp_y1, 0, h, opacity, source_opacity, inverted, false, true);
            assert_eq!(dst_sc, ref_dst, "alpha8 scalar w={w} h={h} inv={inverted} op={opacity} src_op={source_opacity}");
            assert!(tgt_sc.iter().all(|&p| p == 0));
            assert!(src_sc.iter().all(|&p| p == 0));

            // Explicit AVX2 path parity when AVX2 is available (even on AVX-512 hosts)
            #[cfg(target_arch = "x86_64")]
            if crate::simd::use_avx2() {
              let mut dst_a2 = dst_init.clone();
              let mut tgt_a2 = tgt_init.clone();
              let mut src_a2 = src_u8.clone();
              let mut dst_ipa2 = tgt_init.clone();
              let mut src_ipa2 = src_u8.clone();
              // SAFETY: guarded by `crate::simd::use_avx2()`.
              unsafe {
                if !inverted && opacity == 255 && source_opacity == 255 {
                  composite_matte_alpha8_over_rows_avx2::<true>(&mut dst_a2, &mut tgt_a2, &mut src_a2, w, &tgt_rows, &src_rows, comp_y0, comp_y1, 0, h, 255, 255, false, true, false);
                  modulate_matte_alpha8_in_place_rows_avx2::<true>(&mut dst_ipa2, &mut src_ipa2, w, &tgt_rows, &src_rows, comp_y0, comp_y1, 0, h, 255, 255, true, false);
                } else {
                  composite_matte_alpha8_over_rows_avx2::<false>(&mut dst_a2, &mut tgt_a2, &mut src_a2, w, &tgt_rows, &src_rows, comp_y0, comp_y1, 0, h, opacity, source_opacity, false, true, inverted);
                  modulate_matte_alpha8_in_place_rows_avx2::<false>(&mut dst_ipa2, &mut src_ipa2, w, &tgt_rows, &src_rows, comp_y0, comp_y1, 0, h, opacity, source_opacity, true, inverted);
                }
              }
              assert_eq!(dst_a2, ref_dst, "alpha8 avx2 w={w} h={h} inv={inverted} op={opacity} src_op={source_opacity}");
              assert!(tgt_a2.iter().all(|&p| p == 0));
              assert!(src_a2.iter().all(|&p| p == 0));
              assert_eq!(dst_ipa2, ref_dst_zero, "alpha8 in-place avx2 w={w} h={h} inv={inverted} op={opacity} src_op={source_opacity}");
              assert!(src_ipa2.iter().all(|&p| p == 0));
            }
          }
        }
      }
    }
  }

  #[test]
  fn composite_matte_luma_fused_matches_two_pass_and_clears() {
    use super::super::executor::apply_matte;
    let mut seed = 0x77aa_2026_cafe_1234u64;
    for &(w, h) in &[(1usize, 1usize), (7, 4), (16, 5), (33, 6), (37, 6), (65, 8)] {
      let n = w * h;
      let dst_init: Vec<u32> = (0..n).map(|_| random_premult(&mut seed)).collect();
      let mut tgt_init = vec![0u32; n];
      let mut src_init = vec![0u32; n];
      let mut tgt_rows = vec![RowBounds::empty(); h];
      let mut src_rows = vec![RowBounds::empty(); h];
      let mut tgt_dirty = DirtyBox::empty();
      for y in 0..h {
        if y != 1 || h == 1 {
          let x0 = (y * 3) % w;
          let x1 = (x0 + 17 + (y % 3) * 16).min(w);
          for x in x0..x1 {
            tgt_init[y * w + x] = random_premult(&mut seed);
          }
          tgt_rows[y].mark(x0, x1);
          tgt_dirty.mark_row(y, x0, x1);
        }
        if y != 4 || h == 1 {
          let x0 = if y == 0 || y == 2 || y == 3 || y == 5 { 0 } else { (y * 5 + 4) % w };
          let x1 = if y == 0 || y == 2 || y == 3 || y == 5 { w } else { (x0 + 19).min(w) };
          for x in x0..x1 {
            // Cover all fast paths: solid white, solid black, all-opaque color, mixed alpha, zero.
            src_init[y * w + x] = match y {
              0 => 0xffff_ffff,
              2 => 0xff00_0000,
              3 => 0xff00_0000 | (next_u32(&mut seed) & 0x00ff_ffff),
              5 => next_u32(&mut seed), // includes non-premultiplied edge cases
              _ => random_premult(&mut seed),
            };
          }
          src_rows[y].mark(x0, x1);
        }
      }
      let comp_y0 = tgt_dirty.y0;
      let comp_y1 = tgt_dirty.y1 + 1;
      for &order in &[crate::ChannelOrder::Rgba, crate::ChannelOrder::Bgra] {
        for &kind in &[3u8, 4u8] {
          for &opacity in &[0u8, 1, 17, 128, 254, 255] {
            let mut ref_dst = dst_init.clone();
            let mut ref_tgt = tgt_init.clone();
            for y in comp_y0..comp_y1 {
              if tgt_rows[y].is_empty() {
                continue;
              }
              let lo = y * w + tgt_rows[y].x0;
              let hi = y * w + tgt_rows[y].x1 + 1;
              apply_matte(&mut ref_tgt[lo..hi], &src_init[lo..hi], kind, 255, order);
            }
            composite_over_rows(&mut ref_dst, &ref_tgt, w, &tgt_rows, tgt_dirty, opacity);

            // CLEAR = true, dst_clear = false
            let mut dst_c = dst_init.clone();
            let mut tgt_c = tgt_init.clone();
            let mut src_c = src_init.clone();
            composite_matte_luma_over_rows(&mut dst_c, &mut tgt_c, &mut src_c, w, &tgt_rows, &src_rows, comp_y0, comp_y1, opacity, kind != 3, order, false, true);
            assert_eq!(dst_c, ref_dst, "CLEAR=true w={w} h={h} kind={kind} op={opacity}");
            assert!(tgt_c.iter().all(|&p| p == 0), "target not cleared w={w} h={h}");
            assert!(src_c.iter().all(|&p| p == 0), "source not cleared w={w} h={h}");

            // CLEAR = true, dst_clear = true on zero destination
            let mut ref_dst_zero = vec![0u32; n];
            composite_over_rows(&mut ref_dst_zero, &ref_tgt, w, &tgt_rows, tgt_dirty, opacity);
            let mut dst_z = vec![0u32; n];
            let mut tgt_z = tgt_init.clone();
            let mut src_z = src_init.clone();
            composite_matte_luma_over_rows(&mut dst_z, &mut tgt_z, &mut src_z, w, &tgt_rows, &src_rows, comp_y0, comp_y1, opacity, kind != 3, order, true, true);
            assert_eq!(dst_z, ref_dst_zero, "dst_clear=true w={w} h={h} kind={kind} op={opacity}");
            assert!(tgt_z.iter().all(|&p| p == 0));
            assert!(src_z.iter().all(|&p| p == 0));

            // CLEAR = false
            let mut dst_nc = dst_init.clone();
            let mut tgt_nc = tgt_init.clone();
            let mut src_nc = src_init.clone();
            composite_matte_luma_over_rows(&mut dst_nc, &mut tgt_nc, &mut src_nc, w, &tgt_rows, &src_rows, comp_y0, comp_y1, opacity, kind != 3, order, false, false);
            assert_eq!(dst_nc, ref_dst, "CLEAR=false w={w} h={h} kind={kind} op={opacity}");
            assert_eq!(tgt_nc, tgt_init);
            assert_eq!(src_nc, src_init);

            // Explicit AVX2 path parity when AVX2 is available (even on AVX-512 hosts)
            #[cfg(target_arch = "x86_64")]
            if crate::simd::use_avx2() {
              let (lw, hw_w) = match order {
                crate::ChannelOrder::Rgba => (299u32, 114u32),
                crate::ChannelOrder::Bgra => (114u32, 299u32),
              };
              let mut dst_a2 = dst_init.clone();
              let mut tgt_a2 = tgt_init.clone();
              let mut src_a2 = src_init.clone();
              // SAFETY: guarded by `crate::simd::use_avx2()`.
              unsafe {
                composite_matte_luma_over_rows_avx2(&mut dst_a2, &mut tgt_a2, &mut src_a2, w, &tgt_rows, &src_rows, comp_y0, comp_y1, opacity, lw, hw_w, false, true, kind != 3);
              }
              assert_eq!(dst_a2, ref_dst, "avx2 w={w} h={h} kind={kind} op={opacity}");
              assert!(tgt_a2.iter().all(|&p| p == 0));
              assert!(src_a2.iter().all(|&p| p == 0));
            }
          }
        }
      }
    }
  }

  #[test]
  fn single_rect_mask_fast_path_matches_cell_raster() {
    use crate::geometry::Contour;
    use crate::math::Vec2;
    let mut seed = 0x1234_5678_9abc_def0u64;
    let (w, h) = (32usize, 24usize);
    let base: Vec<u32> = (0..w * h).map(|_| random_premult(&mut seed)).collect();
    let base_rows: Vec<RowBounds> = (0..h).map(|y| if y % 5 == 0 { RowBounds::empty() } else { RowBounds { x0: 2, x1: 29 } }).collect();
    let rects = [(4.0f32, 3.0f32, 26.0f32, 19.0f32), (-5.0, -2.0, 14.0, 12.0), (10.0, 10.0, 10.0, 20.0), (40.0, 0.0, 50.0, 10.0)];
    for &(x0, y0, x1, y1) in &rects {
      let contour = Contour {
        points: vec![Vec2::new(x0, y0), Vec2::new(x1, y0), Vec2::new(x1, y1), Vec2::new(x0, y1)],
        anchors: Vec::new(),
        inv_lin: None,
      };
      let contours = [contour];
      let geom = Geometry::translated(&contours, 0, 0.0, 0.0);
      let (rx0, ry0, rx1, ry1) = extract_int_rect(&geom, w, h).expect("rect detected");
      for &mode in &[b'a', b's', b'i', b'f'] {
        for &inverted in &[false, true] {
          for &opacity in &[0u8, 17, 128, 255] {
            let mut expected = base.clone();
            let mut exp_rows = base_rows.clone();
            let mut cells = super::super::cells::CellRaster::new(w, h);
            cells.fill_contours(&contours);
            modulate_single_mask_spans(&mut expected, &mut cells, w, &mut exp_rows, mode, inverted, opacity, true);

            let mut actual = base.clone();
            let mut act_rows = base_rows.clone();
            let mut dirty = DirtyBox::empty();
            dirty.mark_row(0, 0, w);
            dirty.mark_row(h - 1, 0, w);
            modulate_single_mask_rect(&mut actual, w, h, Some(&mut act_rows), dirty, rx0, ry0, rx1, ry1, mode, inverted, opacity);
            assert_eq!(actual, expected, "rect=({x0},{y0},{x1},{y1}) mode={mode} inv={inverted} op={opacity}");
            let act_pairs: Vec<(usize, usize)> = act_rows.iter().map(|r| (r.x0, r.x1)).collect();
            let exp_pairs: Vec<(usize, usize)> = exp_rows.iter().map(|r| (r.x0, r.x1)).collect();
            assert_eq!(act_pairs, exp_pairs, "rows mismatch rect=({x0},{y0},{x1},{y1}) mode={mode} inv={inverted} op={opacity}");
          }
        }
      }
    }
  }
}

fn fill_rule(rule: Rule) -> FillRule {
  match rule {
    Rule::NonZero => FillRule::NonZero,
    Rule::EvenOdd => FillRule::EvenOdd,
  }
}

fn gradient_map(paint: &GradientPaint) -> GradientMap {
  let transform = paint.transform;
  GradientMap {
    inv: crate::math::Mat2x3 {
      a: transform.a,
      b: transform.b,
      c: transform.c,
      d: transform.d,
      tx: transform.tx,
      ty: transform.ty,
      ..crate::math::Mat2x3::IDENTITY
    },
    kind: match paint.kind {
      GradientKind::Linear { sx, sy, dx, dy, inv_len_sq } => GradientMapKind::Linear { sx, sy, dx, dy, inv_len_sq },
      GradientKind::Radial { sx, sy, inv_r } => GradientMapKind::Radial { sx, sy, inv_r },
      GradientKind::Focal { fx, fy, dx, dy, a, r } => GradientMapKind::Focal { fx, fy, dx, dy, a, r },
    },
  }
}

#[cfg(test)]
#[path = "tests/pipeline_equivalence.rs"]
mod tests;

#[cfg(test)]
mod solid_repeat_tests {
  use super::*;

  #[test]
  fn integer_source_over_reaches_a_fixed_point() {
    // Exhaust every effective source channel/alpha. The two extreme input
    // bytes bound every other input under this monotone, nonexpansive map.
    for alpha in 0..=255u32 {
      for source in 0..=alpha {
        let blend = |dst: u32| (source + ((dst * (256 - alpha)) >> 8)).min(255);
        let (mut lo, mut hi) = (0, 255);
        for _ in 0..255 {
          lo = blend(lo);
          hi = blend(hi);
        }
        assert_eq!(blend(lo), lo);
        assert_eq!(blend(hi), hi);
        for byte in lo..=hi {
          assert_eq!(blend(byte), byte);
        }
      }
    }
    // Also exercise the actual scalar/SIMD dispatch with fractional coverage
    // and every starting destination byte, including non-premultiplied data.
    for alpha in [1, 2, 63, 127, 254, 255] {
      for coverage in [1u8, 2, 63, 127, 254, 255] {
        let mut pixels: Vec<u32> = (0..=255u32).map(|v| v * 0x01010101).collect();
        let cov = [coverage; 256];
        for _ in 0..255 {
          crate::simd::fill_span_solid(&mut pixels, &cov, 17, 193, 255, alpha, true);
        }
        let expected = pixels.clone();
        crate::simd::fill_span_solid(&mut pixels, &cov, 17, 193, 255, alpha, true);
        assert_eq!(pixels, expected);
        crate::simd::fill_span_uniform(&mut pixels, coverage, 17, 193, 255, alpha);
        assert_eq!(pixels, expected);
      }
    }
  }

  #[test]
  fn repeated_solids_match_unoptimized_commands_and_reset_at_boundaries() {
    use crate::geometry::rect_contour;
    use crate::math::{Color, Mat2x3, Vec2};
    use crate::renderer::frame::SolidPaint;
    let comp = crate::Composition::parse(br#"{"w":32,"h":32,"fr":60,"ip":0,"op":2,"layers":[]}"#, &crate::Limits::default()).unwrap();
    for retain_coverage in [false, true] {
      let mut actual = [0x80402010; 32 * 32];
      let mut expected = actual;
      let contour = rect_contour(Vec2::new(16.25, 15.75), Vec2::new(21.5, 22.5), 0.0, false, &Mat2x3::IDENTITY, 0.125);
      let contours = [contour];
      let color = Color { r: 0.2, g: 0.7, b: 0.4, a: 0.3 };
      for (pixels, optimize) in [(&mut actual, true), (&mut expected, false)] {
        let mut cpu = CPURenderer::new(comp.clone());
        cpu
          .with_bitmap(pixels, 32, 32, crate::RenderOptions { clear: false, ..Default::default() }, |cpu| {
            for phase in 0..5 {
              if phase == 1 {
                FrameRenderer::save_layer(cpu);
              }
              if phase == 2 {
                FrameRenderer::end_layer(cpu, Composite::Over { opacity: 127 });
              }
              if phase == 3 {
                FrameRenderer::apply_mask(cpu, Geometry::translated(&contours, 2, 0.0, 0.0), b'a', false, 127, true, true);
              }
              for _ in 0..300 {
                if !optimize {
                  cpu.solid_repeat = Default::default();
                }
                if !retain_coverage {
                  cpu.state.cov_cache = Default::default();
                }
                cpu.draw(
                  Geometry::translated(&contours, 1, 0.0, 0.0),
                  Paint::Solid(SolidPaint {
                    rule: Rule::NonZero,
                    rgba: 0,
                    color,
                    opacity: if phase == 4 { 0.25 } else { 1.0 },
                  }),
                );
              }
            }
            Ok(())
          })
          .unwrap();
      }
      assert_eq!(actual, expected);
    }
  }
}

/// Miri differential self-checks for the arm32 asm models (exact-size buffers).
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
  fn backend_arm32_asm_models_match_reference() {
    let mut seed = 0x0bad_cafe_1234_5678u64;
    unsafe {
      for cnt4 in 1usize..=4 {
        for &op in &[0u8, 1, 63, 128, 254, 255] {
          let mut init: Vec<u32> = (0..4 * cnt4).map(|_| premult(&mut seed)).collect();
          init[..4].fill(0); // force one all-zero (skipped-store) chunk
          let mut d = init.clone();
          scale_span4_arm32_neon(d.as_mut_ptr(), cnt4, op);
          for k in 0..d.len() {
            assert_eq!(d[k], scale_px(init[k], u32::from(op)), "scale cnt4={cnt4} op={op} k={k}");
          }
        }
      }
      for _ in 0..64 {
        let init: Vec<u32> = (0..4).map(|_| premult(&mut seed)).collect();
        let f_bits = rnd(&mut seed);
        let op = rnd(&mut seed) as u8;
        let mut d = init.clone();
        modulate_matte4_f_arm32_neon(d.as_mut_ptr(), f_bits);
        let mut e = init.clone();
        modulate_matte4_f_op_arm32_neon(e.as_mut_ptr(), f_bits, op);
        for k in 0..4 {
          let f = (f_bits >> (8 * k)) & 255;
          assert_eq!(d[k], scale_px(init[k], f));
          assert_eq!(e[k], scale_px(scale_px(init[k], f), u32::from(op)));
        }
      }
      let mut z = vec![0u32; 4];
      modulate_matte4_f_op_arm32_neon(z.as_mut_ptr(), 0xffff_ffff, 255);
      assert!(z.iter().all(|&x| x == 0));
    }
  }
}
