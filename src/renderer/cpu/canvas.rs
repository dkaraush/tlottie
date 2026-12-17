use super::*;
use alloc::boxed::Box;
use alloc::vec::Vec;

/// Inclusive rectangle containing every pixel written to a canvas.
/// Pixels outside it remain transparent.
#[derive(Clone, Copy)]
pub(crate) struct DirtyBox {
  pub(crate) x0: usize,
  pub(crate) y0: usize,
  pub(crate) x1: usize,
  pub(crate) y1: usize,
}

impl DirtyBox {
  pub(crate) fn empty() -> DirtyBox {
    DirtyBox {
      x0: usize::MAX,
      y0: usize::MAX,
      x1: 0,
      y1: 0,
    }
  }

  pub(crate) fn is_empty(&self) -> bool {
    self.x0 > self.x1 || self.y0 > self.y1
  }

  /// Marks the half-open column range `[x0, x1)` of row `y`.
  pub(crate) fn mark_row(&mut self, y: usize, x0: usize, x1: usize) {
    if x1 <= x0 {
      return;
    }
    self.x0 = self.x0.min(x0);
    self.x1 = self.x1.max(x1 - 1);
    self.y0 = self.y0.min(y);
    self.y1 = self.y1.max(y);
  }

  pub(crate) fn union(&mut self, other: DirtyBox) {
    if other.is_empty() {
      return;
    }
    self.x0 = self.x0.min(other.x0);
    self.y0 = self.y0.min(other.y0);
    self.x1 = self.x1.max(other.x1);
    self.y1 = self.y1.max(other.y1);
  }
}

#[derive(Clone, Copy)]
pub(crate) struct RowBounds {
  pub(crate) x0: usize,
  pub(crate) x1: usize,
}

impl RowBounds {
  pub(crate) fn empty() -> Self {
    Self { x0: usize::MAX, x1: 0 }
  }

  pub(crate) fn is_empty(self) -> bool {
    self.x0 > self.x1
  }

  pub(crate) fn mark(&mut self, x0: usize, x1: usize) {
    if x1 <= x0 {
      return;
    }
    self.x0 = self.x0.min(x0);
    self.x1 = self.x1.max(x1 - 1);
  }
}

pub(crate) fn mark_row_bounds(rows: &mut Option<&mut [RowBounds]>, y: usize, x0: usize, x1: usize) {
  if let Some(row) = rows.as_deref_mut().and_then(|rows| rows.get_mut(y)) {
    row.mark(x0, x1);
  }
}

pub(crate) struct Canvas<'a> {
  pub(crate) raster_mode: Option<bool>,
  pub(crate) pixels: &'a mut [u32],
  pub(crate) w: usize,
  pub(crate) h: usize,
  pub(crate) antialias: bool,
  pub(crate) raster: Option<Box<Rasterizer>>,
  /// Mode-S sparse cell engine, selected per paint when the contours'
  /// bbox extent exceeds the threshold in `RasterMetrics::sparse`.
  pub(crate) cells: Option<Box<CellRaster>>,
  /// Union of all rows/columns written since creation (fills, gradient
  /// fills, and nested offscreen composites all mark it).
  pub(crate) dirty: DirtyBox,
  /// Optional per-row bounds owned by the active offscreen layer. Recording
  /// them while drawing avoids rediscovering sparse bounds from pixels when
  /// the layer is composited.
  pub(crate) dirty_rows: Option<&'a mut [RowBounds]>,
  /// Uniform-coverage row scratch: mode-S gradient spans synthesize a
  /// constant cov row here so gradient_row's per-pixel math (and its
  /// bit-exactness contract with the cache replay) is reused verbatim.
  pub(crate) row_cov: Vec<u8>,
  /// All-255 coverage row, grown on demand: opaque uniform gradient
  /// spans (the common mode-S case) borrow it instead of re-filling
  /// row_cov per span.
  pub(crate) row_ones: Vec<u8>,
  /// Recycled mode-S span-capture buffer: taken at the top of each
  /// fresh fill, returned unless the buffer moved into a cache entry
  /// (chunky captures become `PlaneData::Spans` verbatim). Avoids a
  /// realloc-growth chain per fresh mode-S paint.
  pub(crate) span_buf: Vec<u64>,
}

impl<'a> Canvas<'a> {
  #[cfg(test)]
  pub(crate) fn with_raster(pixels: &'a mut [u32], w: usize, h: usize, raster: Box<Rasterizer>, cells: Box<CellRaster>, antialias: bool) -> Self {
    Self::with_raster_and_rows(pixels, w, h, raster, cells, antialias, None)
  }

  #[cfg(test)]
  pub(crate) fn with_raster_and_rows(pixels: &'a mut [u32], w: usize, h: usize, raster: Box<Rasterizer>, cells: Box<CellRaster>, antialias: bool, dirty_rows: Option<&'a mut [RowBounds]>) -> Self {
    Canvas {
      raster_mode: None,
      pixels,
      w,
      h,
      antialias,
      raster: Some(raster),
      cells: Some(cells),
      dirty: DirtyBox::empty(),
      dirty_rows,
      row_cov: Vec::new(),
      row_ones: Vec::new(),
      span_buf: Vec::new(),
    }
  }

  #[allow(clippy::too_many_arguments)]
  pub(crate) fn with_single_raster_and_rows(
    pixels: &'a mut [u32],
    w: usize,
    h: usize,
    raster: Option<Box<Rasterizer>>,
    cells: Option<Box<CellRaster>>,
    raster_mode: Option<bool>,
    antialias: bool,
    dirty_rows: Option<&'a mut [RowBounds]>,
    row_cov: Vec<u8>,
    row_ones: Vec<u8>,
    span_buf: Vec<u64>,
  ) -> Self {
    Canvas {
      raster_mode,
      pixels,
      w,
      h,
      antialias,
      raster,
      cells,
      dirty: DirtyBox::empty(),
      dirty_rows,
      row_cov,
      row_ones,
      span_buf,
    }
  }
}

impl Canvas<'_> {
  /// Replays a cached solid [`CovEntry`] directly into `pixels` without
  /// constructing a [`Canvas`] or re-probing [`CovCache`], returning dirty
  /// bounds. On ARM64, opaque `PlaneData::Cov` entries use the hoisted
  /// per-shape NEON loop (`fill_cov_rows_opaque`).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn replay_solid_entry<const TRACK_ROWS: bool>(
    pixels: &mut [u32],
    w: usize,
    h_in: usize,
    dirty_rows: &mut Option<&mut [RowBounds]>,
    e: &CovEntry,
    color: Color,
    opacity: f32,
  ) -> DirtyBox {
    let alpha = (color.a * opacity).clamp(0.0, 1.0);
    if alpha <= 0.0 || w == 0 {
      return DirtyBox::empty();
    }
    let (sr, sg, sb) = (
      (color.r.clamp(0.0, 1.0) * 255.0) as u32,
      (color.g.clamp(0.0, 1.0) * 255.0) as u32,
      (color.b.clamp(0.0, 1.0) * 255.0) as u32,
    );
    let sa = (alpha * 255.0) as u32;
    let h = h_in.min(pixels.len() / w);
    let mut dirty = DirtyBox::empty();
    match &e.data {
      PlaneData::Cov(data) => {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
        {
          let (min_x, max_x, min_y, max_y) = if sa == 255 {
            crate::simd::fill_cov_rows_solid::<true, TRACK_ROWS>(pixels, w, h, &e.rows, data, sr, sg, sb, 255, |y, rx0, rx1| {
              mark_row_bounds(dirty_rows, y, rx0, rx1);
            })
          } else {
            crate::simd::fill_cov_rows_solid::<false, TRACK_ROWS>(pixels, w, h, &e.rows, data, sr, sg, sb, sa, |y, rx0, rx1| {
              mark_row_bounds(dirty_rows, y, rx0, rx1);
            })
          };
          if min_y <= max_y && min_x < max_x {
            dirty.mark_row(min_y, min_x, max_x);
            dirty.mark_row(max_y, min_x, max_x);
          }
          return dirty;
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
        {
          let mut off = 0usize;
          let mut min_x = usize::MAX;
          let mut max_x = 0usize;
          let mut min_y = usize::MAX;
          let mut max_y = 0usize;
          let use_wide = w > 128;
          for &(y, x0, len) in &e.rows {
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
              if TRACK_ROWS {
                mark_row_bounds(dirty_rows, y, x0, x0 + len);
              }
            }
            crate::simd::fill_span_solid(dst_row, cov_row, sr, sg, sb, sa, use_wide);
            off += len;
          }
          if min_y <= max_y && min_x < max_x {
            dirty.mark_row(min_y, min_x, max_x);
            dirty.mark_row(max_y, min_x, max_x);
          }
        }
      }
      PlaneData::Spans(spans) => {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
        {
          let (min_x, max_x, min_y, max_y) = if sa == 255 {
            crate::simd::fill_spans_solid::<true, TRACK_ROWS>(pixels, w, h, spans, sr, sg, sb, 255, |y, rx0, rx1| {
              mark_row_bounds(dirty_rows, y, rx0, rx1);
            })
          } else {
            crate::simd::fill_spans_solid::<false, TRACK_ROWS>(pixels, w, h, spans, sr, sg, sb, sa, |y, rx0, rx1| {
              mark_row_bounds(dirty_rows, y, rx0, rx1);
            })
          };
          if min_y <= max_y && min_x < max_x {
            dirty.mark_row(min_y, min_x, max_x);
            dirty.mark_row(max_y, min_x, max_x);
          }
          return dirty;
        }
        // Long span lists (large canvases) replay through the outlined arm32 loop, whose state
        // stays in registers; short ones keep the inline loop below (no call/closure overhead).
        #[cfg(target_arch = "arm")]
        if sa == 255 && spans.len() >= 256 {
          let (min_x, max_x, min_y, max_y) = crate::simd::fill_spans_opaque_arm32::<TRACK_ROWS>(pixels, w, h, spans, sr, sg, sb, |y, rx0, rx1| {
            mark_row_bounds(dirty_rows, y, rx0, rx1);
          });
          if min_y <= max_y && min_x < max_x {
            dirty.mark_row(min_y, min_x, max_x);
            dirty.mark_row(max_y, min_x, max_x);
          }
          return dirty;
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
        {
          let mut cur_y = usize::MAX;
        let mut row_base = 0usize;
        let mut cur_x0 = usize::MAX;
        let mut cur_x1 = 0usize;
        let mut min_x = usize::MAX;
        let mut max_x = 0usize;
        let mut min_y = usize::MAX;
        let mut max_y = 0usize;
        if sa == 255 {
          let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
          let rb_src = sr | (sb << 16);
          let ga_src = sg | (255 << 16);
          for &s in spans {
            let (y, x0, len, cov) = unpack_span(s);
            if y != cur_y {
              if TRACK_ROWS && cur_y != usize::MAX {
                mark_row_bounds(dirty_rows, cur_y, cur_x0, cur_x1);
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
            crate::simd::fill_span_uniform_opaque_packed(dst_row, cov, solid, rb_src, ga_src);
          }
        } else {
          for &s in spans {
            let (y, x0, len, cov) = unpack_span(s);
            if y != cur_y {
              if TRACK_ROWS && cur_y != usize::MAX {
                mark_row_bounds(dirty_rows, cur_y, cur_x0, cur_x1);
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
            crate::simd::fill_span_uniform(dst_row, cov, sr, sg, sb, sa);
          }
        }
        if TRACK_ROWS && cur_y != usize::MAX {
          mark_row_bounds(dirty_rows, cur_y, cur_x0, cur_x1);
        }
        if min_y <= max_y && min_x < max_x {
          dirty.mark_row(min_y, min_x, max_x);
          dirty.mark_row(max_y, min_x, max_x);
        }
        }
      }
      PlaneData::Src(_) => {}
    }
    dirty
  }

  /// Rasterizes `contours` and blends `color` (straight alpha, 0..=1
  /// components) with `opacity`, premultiplied source-over.
  #[cfg(test)]
  pub(crate) fn fill<const TRACK_ROWS: bool>(&mut self, cache: &mut CovCache, key: u128, contours: &[Contour], rule: crate::model::FillRule, color: Color, opacity: f32) {
    self.fill_translated::<TRACK_ROWS>(cache, key, contours, crate::renderer::frame::Point::default(), rule, color, opacity);
  }

  #[allow(clippy::too_many_arguments)]
  pub(crate) fn fill_translated<const TRACK_ROWS: bool>(
    &mut self,
    cache: &mut CovCache,
    key: u128,
    contours: &[Contour],
    translation: crate::renderer::frame::Point,
    rule: crate::model::FillRule,
    color: Color,
    opacity: f32,
  ) {
    if let Some(e) = cache.get(key) {
      let dirty = Self::replay_solid_entry::<TRACK_ROWS>(self.pixels, self.w, self.h, &mut self.dirty_rows, e, color, opacity);
      self.dirty.union(dirty);
      return;
    }
    self.fill_translated_uncached::<TRACK_ROWS>(cache, key, contours, translation, rule, color, opacity);
  }

  /// Rasterizes and fills a cache-miss solid shape (caller already checked `cache`).
  #[inline]
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn fill_translated_uncached<const TRACK_ROWS: bool>(
    &mut self,
    cache: &mut CovCache,
    key: u128,
    contours: &[Contour],
    translation: crate::renderer::frame::Point,
    rule: crate::model::FillRule,
    color: Color,
    opacity: f32,
  ) {
    self.fill_translated_uncached_impl(cache, key, contours, translation, rule, color, opacity, TRACK_ROWS);
  }

  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn fill_translated_uncached_impl(
    &mut self,
    cache: &mut CovCache,
    key: u128,
    contours: &[Contour],
    translation: crate::renderer::frame::Point,
    rule: crate::model::FillRule,
    color: Color,
    opacity: f32,
    track_rows: bool,
  ) {
    let alpha = (color.a * opacity).clamp(0.0, 1.0);
    if alpha <= 0.0 || contours.is_empty() {
      return;
    }
    let (sr, sg, sb) = (
      (color.r.clamp(0.0, 1.0) * 255.0) as u32,
      (color.g.clamp(0.0, 1.0) * 255.0) as u32,
      (color.b.clamp(0.0, 1.0) * 255.0) as u32,
    );
    // The reference rasterizers quantize paint opacity by truncation.
    // Rounding is visibly biased for animations made from many very faint
    // overlapping shapes (for example 0.68% must become alpha 1, not 2).
    let sa = (alpha * 255.0) as u32;
    let w = self.w;
    let antialias = self.antialias;
    let pixels = &mut *self.pixels;
    let dirty = &mut self.dirty;
    let dirty_rows = &mut self.dirty_rows;
    let rect_capture_skip = !cache.capture_enabled();
    if fill_axis_aligned_rect(pixels, w, self.h, dirty, dirty_rows, track_rows, contours, translation.x, translation.y, antialias, sr, sg, sb, sa, rect_capture_skip) {
      return;
    }
    if self.raster_mode.unwrap_or_else(|| mode_s_wins(contours, w * self.h)) {
      // Mode S: sparse cells — no w×h plane, cost ∝ edge crossings.
      // Invariant: callers pass a cell rasterizer whenever mode S is selected.
      // Degrade to a no-op draw instead of aborting if that ever breaks.
      let Some(cells) = self.cells.as_mut() else {
        return;
      };
      cells.reset();
      cells.fill_contours_translated(contours, translation.x, translation.y);
      let capture = cache.capture_enabled();
      if !capture && matches!(rule, crate::model::FillRule::NonZero) && antialias {
        let rb_src = sr | (sb << 16);
        let ga_src = sg | (255 << 16);
        let (fx0, fx1, fy0, fy1) = if sa == 255 {
          let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
          cells.sweep_solid_nz_aa::<true, true>(pixels, self.h, solid, 255, rb_src, ga_src, |y, rx0, rx1| {
            if track_rows {
              mark_row_bounds(dirty_rows, y, rx0, rx1);
            }
          })
        } else {
          let full_px = crate::simd::div255_round_pair(rb_src, sa) | crate::simd::div255_round_pair_hi(ga_src, sa);
          cells.sweep_solid_nz_aa::<false, true>(pixels, self.h, full_px, sa, rb_src, ga_src, |y, rx0, rx1| {
            if track_rows {
              mark_row_bounds(dirty_rows, y, rx0, rx1);
            }
          })
        };
        if fy0 <= fy1 && fx0 < fx1 {
          dirty.mark_row(fy0, fx0, fx1);
          dirty.mark_row(fy1, fx0, fx1);
        }
        return;
      }
      let mut spans: Vec<u64> = core::mem::take(&mut self.span_buf);
      spans.clear();
      let mut px_total = 0usize;
      let mut overflow = false;
      let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
      let rb_src = sr | (sb << 16);
      let ga_src = sg | (255 << 16);
      let mut min_x = usize::MAX;
      let mut max_x = 0usize;
      let mut min_y = usize::MAX;
      let mut max_y = 0usize;
      cells.sweep_rows(rule, antialias, |y, row_spans| {
        let (Some(&first), Some(&last)) = (row_spans.first(), row_spans.last()) else {
          return;
        };
        let row_base = y.saturating_mul(w);
        let Some(row_px) = pixels.get_mut(row_base..row_base.saturating_add(w)) else {
          return;
        };
        let rx0 = first.x0();
        let rx1 = last.x0().saturating_add(last.len());
        min_x = min_x.min(rx0);
        max_x = max_x.max(rx1);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        if track_rows {
          mark_row_bounds(dirty_rows, y, rx0, rx1);
        }
        if sa == 255 {
          for &span in row_spans {
            let x0 = span.x0();
            let len = span.len();
            if let Some(dst_row) = row_px.get_mut(x0..x0.saturating_add(len)) {
              if capture {
                record_span_cold(&mut spans, &mut px_total, &mut overflow, y, x0, len, span.cov());
              }
              crate::simd::fill_span_uniform_opaque_packed(dst_row, span.cov(), solid, rb_src, ga_src);
            }
          }
        } else {
          for &span in row_spans {
            let x0 = span.x0();
            let len = span.len();
            if let Some(dst_row) = row_px.get_mut(x0..x0.saturating_add(len)) {
              if capture {
                record_span_cold(&mut spans, &mut px_total, &mut overflow, y, x0, len, span.cov());
              }
              crate::simd::fill_span_uniform(dst_row, span.cov(), sr, sg, sb, sa);
            }
          }
        }
      });
      if min_y <= max_y && min_x < max_x {
        dirty.mark_row(min_y, min_x, max_x);
        dirty.mark_row(max_y, min_x, max_x);
      }
      // Chunky span lists cache as spans (denser, uniform replay);
      // fragmented ones as rows (fast row replay).
      if overflow || !capture {
        self.span_buf = spans; // recycle
        return; // uncacheable either way; skip entry construction
      }
      let entry = if spans_fragmented(&spans, px_total) {
        let e = spans_to_cov_entry(&spans);
        self.span_buf = spans; // recycle
        e
      } else {
        CovEntry {
          rows: Vec::new(),
          data: PlaneData::Spans(spans),
        }
      };
      cache.insert(key, entry);
      return;
    }
    let Some(raster) = self.raster.as_mut() else {
      return;
    };
    raster.reset();
    raster.fill_contours_translated(contours, translation.x, translation.y);
    let (row_len, data_len, row_cap, data_cap) = if cache.capture_enabled() { raster.capture_sizes() } else { (0, 0, 0, 0) };
    let grown_bytes = row_cap.saturating_mul(12).saturating_add(data_cap);
    let capture = cache.capture_enabled() && grown_bytes <= COV_ENTRY_MAX;
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "arm", all(target_arch = "wasm32", target_feature = "simd128")))]
    if !capture && matches!(rule, crate::model::FillRule::NonZero) && antialias {
      #[cfg(target_arch = "x86_64")]
      let use_fused = crate::simd::use_avx2();
      #[cfg(not(target_arch = "x86_64"))]
      let use_fused = true;
      if use_fused {
        let (fx0, fx1, fy0, fy1) = raster.sweep_and_fill_solid_nz_aa::<true>(pixels, self.h, sr, sg, sb, sa, |y, rx0, rx1| {
          if track_rows {
            mark_row_bounds(dirty_rows, y, rx0, rx1);
          }
        });
        if fy0 <= fy1 && fx0 < fx1 {
          dirty.mark_row(fy0, fx0, fx1);
          dirty.mark_row(fy1, fx0, fx1);
        }
        return;
      }
    }
    if capture {
      let (alloc_rows, alloc_data) = if w.saturating_mul(self.h) <= 160 * 160 {
        (row_cap, data_cap)
      } else {
        (row_len, data_len)
      };
      #[allow(unused_mut)]
      let mut entry = CovEntry {
        rows: Vec::with_capacity(alloc_rows),
        data: PlaneData::Cov(Vec::with_capacity(alloc_data)),
      };
      #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "arm", all(target_arch = "wasm32", target_feature = "simd128")))]
      if matches!(rule, crate::model::FillRule::NonZero) && antialias {
        #[cfg(target_arch = "x86_64")]
        let use_fused = crate::simd::use_avx2();
        #[cfg(not(target_arch = "x86_64"))]
        let use_fused = true;
        if use_fused {
          if let PlaneData::Cov(data) = &mut entry.data {
            let (fx0, fx1, fy0, fy1) = raster.sweep_and_fill_and_capture_solid_nz_aa::<true>(pixels, self.h, sr, sg, sb, sa, &mut entry.rows, data, |y, rx0, rx1| {
              if track_rows {
                mark_row_bounds(dirty_rows, y, rx0, rx1);
              }
            });
            if fy0 <= fy1 && fx0 < fx1 {
              dirty.mark_row(fy0, fx0, fx1);
              dirty.mark_row(fy1, fx0, fx1);
            }
          }
          cache.insert_sized(key, entry, grown_bytes.saturating_add(64));
          return;
        }
      }
      fill_dense_fallback(
        raster,
        pixels,
        w,
        dirty,
        dirty_rows,
        track_rows,
        rule,
        antialias,
        sr,
        sg,
        sb,
        sa,
        Some((cache, key, entry, grown_bytes.saturating_add(64))),
      );
      return;
    }
    fill_dense_fallback(raster, pixels, w, dirty, dirty_rows, track_rows, rule, antialias, sr, sg, sb, sa, None);
  }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fill_dense_fallback(
  raster: &mut Rasterizer,
  pixels: &mut [u32],
  w: usize,
  dirty: &mut DirtyBox,
  dirty_rows: &mut Option<&mut [RowBounds]>,
  track_rows: bool,
  rule: crate::model::FillRule,
  antialias: bool,
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  capture_out: Option<(&mut CovCache, u128, CovEntry, usize)>,
) {
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  let use_wide = w > 128;
  let mut on_cov_row = |y: usize, x0: usize, cov_row: &[u8]| {
    let lo = y.saturating_mul(w).saturating_add(x0);
    let hi = lo.saturating_add(cov_row.len());
    let Some(dst_row) = pixels.get_mut(lo..hi) else {
      return;
    };
    min_x = min_x.min(x0);
    max_x = max_x.max(x0 + cov_row.len());
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if track_rows {
      mark_row_bounds(dirty_rows, y, x0, x0 + cov_row.len());
    }
    crate::simd::fill_span_solid(dst_row, cov_row, sr, sg, sb, sa, use_wide);
  };
  match capture_out {
    Some((cache, key, mut entry, bytes)) => {
      if let PlaneData::Cov(data) = &mut entry.data {
        raster.sweep_into_cov(rule, antialias, &mut entry.rows, data, on_cov_row);
      }
      if min_y <= max_y && min_x < max_x {
        dirty.mark_row(min_y, min_x, max_x);
        dirty.mark_row(max_y, min_x, max_x);
      }
      cache.insert_sized(key, entry, bytes);
    }
    None => {
      raster.sweep(rule, antialias, &mut on_cov_row);
      if min_y <= max_y && min_x < max_x {
        dirty.mark_row(min_y, min_x, max_x);
        dirty.mark_row(max_y, min_x, max_x);
      }
    }
  }
}

#[cold]
#[inline(never)]
fn record_span_cold(spans: &mut Vec<u64>, px_total: &mut usize, overflow: &mut bool, y: usize, x0: usize, len: usize, cov: u8) {
  if spans.len() < SPAN_CAPTURE_MAX {
    spans.push(pack_span(y, x0, len, cov));
    *px_total += len;
  } else {
    *overflow = true;
  }
}

/// Extracts an axis-aligned rectangle `(x0, y0, x1, y1)` in device space if
/// `contours` is a single closed 4-corner axis-aligned rectangle (4 points, or
/// 5 points with `p[4] == p[0]`) with finite coordinates.
#[inline(always)]
fn extract_axis_aligned_rect(contours: &[Contour], tx: f32, ty: f32) -> Option<(f32, f32, f32, f32)> {
  if contours.len() != 1 {
    return None;
  }
  let pts = contours[0].points.as_slice();
  let (p0, p1, p2, p3) = match pts {
    [a, b, c, d] => (*a, *b, *c, *d),
    [a, b, c, d, e] if *e == *a => (*a, *b, *c, *d),
    _ => return None,
  };
  let finite_check = p0.x + p0.y + p1.x + p1.y + p2.x + p2.y + p3.x + p3.y + tx + ty;
  if !finite_check.is_finite() {
    return None;
  }
  let is_rect = (p0.y == p1.y && p1.x == p2.x && p2.y == p3.y && p3.x == p0.x) || (p0.x == p1.x && p1.y == p2.y && p2.x == p3.x && p3.y == p0.y);
  if !is_rect {
    return None;
  }
  let ax0 = p0.x + tx;
  let ay0 = p0.y + ty;
  let ax2 = p2.x + tx;
  let ay2 = p2.y + ty;
  let (x0, x1) = if ax0 <= ax2 { (ax0, ax2) } else { (ax2, ax0) };
  let (y0, y1) = if ay0 <= ay2 { (ay0, ay2) } else { (ay2, ay0) };
  Some((x0, y0, x1, y1))
}

#[inline(always)]
fn rect_cov_from_area(area: f32, antialias: bool) -> u8 {
  if antialias {
    (area * 255.0 + 0.5) as u8
  } else if area >= 0.5 {
    255
  } else {
    0
  }
}

#[inline(always)]
fn blend_rect_pixel(dst: &mut u32, cov: u8, sr: u32, sg: u32, sb: u32, sa: u32) {
  if cov == 0 {
    return;
  }
  let ca = if sa == 255 { u32::from(cov) } else { crate::simd::div255_round_u8(u32::from(cov), sa) };
  if ca == 0 {
    return;
  }
  if ca == 255 {
    *dst = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  } else {
    let rb_src = sr | (sb << 16);
    let ga_src = sg | (255 << 16);
    let s_rb = crate::simd::div255_round_pair(rb_src, ca);
    let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
    *dst = crate::simd::blend_over_premult_swar(*dst, s_rb, s_ga_hi, 256 - ca);
  }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn fill_rect_partial_row(
  pixels: &mut [u32],
  w: usize,
  y: usize,
  dirty: &mut DirtyBox,
  dirty_rows: &mut Option<&mut [RowBounds]>,
  track_rows: bool,
  ix0_f: usize,
  ix0: usize,
  ix1: usize,
  ix1_f: usize,
  l_cov: u8,
  mid_cov: u8,
  r_cov: u8,
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
) {
  if l_cov == 0 && mid_cov == 0 && r_cov == 0 {
    return;
  }
  let row_lo = y.saturating_mul(w);
  let Some(row) = pixels.get_mut(row_lo..row_lo.saturating_add(w)) else {
    return;
  };
  if l_cov != 0 {
    if let Some(px) = row.get_mut(ix0_f) {
      blend_rect_pixel(px, l_cov, sr, sg, sb, sa);
    }
  }
  if mid_cov != 0 {
    if let Some(span) = row.get_mut(ix0..ix1) {
      if sa == 255 {
        let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
        let rb_src = sr | (sb << 16);
        let ga_src = sg | (255 << 16);
        crate::simd::fill_span_uniform_opaque_packed(span, mid_cov, solid, rb_src, ga_src);
      } else {
        crate::simd::fill_span_uniform(span, mid_cov, sr, sg, sb, sa);
      }
    }
  }
  if r_cov != 0 {
    if let Some(px) = row.get_mut(ix1_f) {
      blend_rect_pixel(px, r_cov, sr, sg, sb, sa);
    }
  }
  let rx0 = if l_cov != 0 {
    ix0_f
  } else if mid_cov != 0 {
    ix0
  } else {
    ix1_f
  };
  let rx1 = if r_cov != 0 {
    ix1_f + 1
  } else if mid_cov != 0 {
    ix1
  } else {
    ix0_f + 1
  };
  dirty.mark_row(y, rx0, rx1);
  if track_rows {
    mark_row_bounds(dirty_rows, y, rx0, rx1);
  }
}

#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
#[allow(clippy::too_many_arguments, unsafe_code)]
/// # Safety
///
/// The running CPU must support AVX-512F/BW/DQ/VL (callers check `crate::simd::use_avx512()`). Stores are
/// confined to `row.get_mut(ix0_int..ix1_int)`; no memory precondition.
unsafe fn fill_rect_opaque_rows_avx512(
  band: &mut [u32],
  w: usize,
  ix0_f: usize,
  ix0_int: usize,
  ix1_int: usize,
  ix1_f: usize,
  l_edge: Option<(u32, u32, u32)>,
  r_edge: Option<(u32, u32, u32)>,
  solid: u32,
) {
  use core::arch::x86_64::{_mm256_storeu_si256, _mm512_castsi512_si128, _mm512_castsi512_si256, _mm512_set1_epi32, _mm512_storeu_si512, _mm_storeu_si128};
  let v512 = _mm512_set1_epi32(solid as i32);
  let v256 = _mm512_castsi512_si256(v512);
  let v128 = _mm512_castsi512_si128(v512);
  let span_len = ix1_int.saturating_sub(ix0_int);
  for row in band.chunks_exact_mut(w) {
    if let Some((s_rb, s_ga_hi, inv)) = l_edge {
      if let Some(px) = row.get_mut(ix0_f) {
        *px = crate::simd::blend_over_premult_swar(*px, s_rb, s_ga_hi, inv);
      }
    }
    if span_len > 0 {
      if let Some(span) = row.get_mut(ix0_int..ix1_int) {
        let ptr = span.as_mut_ptr();
        // SAFETY: Caller verified AVX-512F/BW/DQ/VL; all stores stay within `0..span_len`.
        unsafe {
          if span_len >= 16 {
            let mut p = ptr;
            let end64 = ptr.add(span_len.saturating_sub(64));
            if span_len >= 64 {
              while p <= end64 {
                _mm512_storeu_si512(p.cast(), v512);
                _mm512_storeu_si512(p.add(16).cast(), v512);
                _mm512_storeu_si512(p.add(32).cast(), v512);
                _mm512_storeu_si512(p.add(48).cast(), v512);
                p = p.add(64);
              }
            }
            let end16 = ptr.add(span_len - 16);
            while p < end16 {
              _mm512_storeu_si512(p.cast(), v512);
              p = p.add(16);
            }
            _mm512_storeu_si512(end16.cast(), v512);
          } else if span_len >= 8 {
            _mm256_storeu_si256(ptr.cast(), v256);
            _mm256_storeu_si256(ptr.add(span_len - 8).cast(), v256);
          } else if span_len >= 4 {
            _mm_storeu_si128(ptr.cast(), v128);
            _mm_storeu_si128(ptr.add(span_len - 4).cast(), v128);
          } else {
            for px in span {
              *px = solid;
            }
          }
        }
      }
    }
    if let Some((s_rb, s_ga_hi, inv)) = r_edge {
      if let Some(px) = row.get_mut(ix1_f) {
        *px = crate::simd::blend_over_premult_swar(*px, s_rb, s_ga_hi, inv);
      }
    }
  }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn fill_u32_wasm(dst: &mut [u32], solid: u32) {
  use core::arch::wasm32::{u32x4_splat, v128, v128_store};
  let len = dst.len();
  if len < 4 {
    for px in dst {
      *px = solid;
    }
    return;
  }
  let v = u32x4_splat(solid);
  let ptr = dst.as_mut_ptr();
  // SAFETY: `simd128` is statically enabled and `len >= 4`; every 16-byte
  // `v128_store` stays strictly within `0..len` (with overlapping tail stores).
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

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
fn fill_rect_opaque_rows_wasm(
  band: &mut [u32],
  w: usize,
  ix0_f: usize,
  ix0_int: usize,
  ix1_int: usize,
  ix1_f: usize,
  l_edge: Option<(u32, u32, u32)>,
  r_edge: Option<(u32, u32, u32)>,
  solid: u32,
) {
  use core::arch::wasm32::{u32x4_splat, v128, v128_store};
  let v = u32x4_splat(solid);
  let span_len = ix1_int.saturating_sub(ix0_int);
  for row in band.chunks_exact_mut(w) {
    if let Some((s_rb, s_ga_hi, inv)) = l_edge {
      if let Some(px) = row.get_mut(ix0_f) {
        *px = crate::simd::blend_over_premult_swar(*px, s_rb, s_ga_hi, inv);
      }
    }
    if span_len > 0 {
      if let Some(span) = row.get_mut(ix0_int..ix1_int) {
        if span_len < 4 {
          for px in span {
            *px = solid;
          }
        } else {
          let ptr = span.as_mut_ptr();
          // SAFETY: `simd128` is statically enabled and `span_len >= 4`; every
          // 16-byte `v128_store` stays strictly within `0..span_len`.
          #[allow(unsafe_code)]
          unsafe {
            if span_len <= 8 {
              v128_store(ptr.cast::<v128>(), v);
              v128_store(ptr.add(span_len - 4).cast::<v128>(), v);
            } else {
              let mut i = 0usize;
              while i + 16 <= span_len {
                let p = ptr.add(i);
                v128_store(p.cast::<v128>(), v);
                v128_store(p.add(4).cast::<v128>(), v);
                v128_store(p.add(8).cast::<v128>(), v);
                v128_store(p.add(12).cast::<v128>(), v);
                i += 16;
              }
              while i + 4 <= span_len {
                v128_store(ptr.add(i).cast::<v128>(), v);
                i += 4;
              }
              if i < span_len {
                v128_store(ptr.add(span_len - 4).cast::<v128>(), v);
              }
            }
          }
        }
      }
    }
    if let Some((s_rb, s_ga_hi, inv)) = r_edge {
      if let Some(px) = row.get_mut(ix1_f) {
        *px = crate::simd::blend_over_premult_swar(*px, s_rb, s_ga_hi, inv);
      }
    }
  }
}

#[allow(clippy::too_many_arguments)]
fn fill_rect_opaque_rows(
  band: &mut [u32],
  w: usize,
  ix0_f: usize,
  ix0_int: usize,
  ix1_int: usize,
  ix1_f: usize,
  l_edge: Option<(u32, u32, u32)>,
  r_edge: Option<(u32, u32, u32)>,
  solid: u32,
) {
  #[cfg(all(feature = "cpu", target_arch = "x86_64"))]
  if ix1_int.saturating_sub(ix0_int) >= 16 && crate::simd::use_avx512() {
    // SAFETY: `use_avx512()` verified AVX-512F/BW/DQ/VL via CPUID.
    #[allow(unsafe_code)]
    unsafe {
      fill_rect_opaque_rows_avx512(band, w, ix0_f, ix0_int, ix1_int, ix1_f, l_edge, r_edge, solid);
    }
    return;
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    fill_rect_opaque_rows_wasm(band, w, ix0_f, ix0_int, ix1_int, ix1_f, l_edge, r_edge, solid);
    return;
  }
  #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
  for row in band.chunks_exact_mut(w) {
    if let Some((s_rb, s_ga_hi, inv)) = l_edge {
      if let Some(px) = row.get_mut(ix0_f) {
        *px = crate::simd::blend_over_premult_swar(*px, s_rb, s_ga_hi, inv);
      }
    }
    if let Some(span) = row.get_mut(ix0_int..ix1_int) {
      crate::simd::fill_u32_fast(span, solid);
    }
    if let Some((s_rb, s_ga_hi, inv)) = r_edge {
      if let Some(px) = row.get_mut(ix1_f) {
        *px = crate::simd::blend_over_premult_swar(*px, s_rb, s_ga_hi, inv);
      }
    }
  }
}

/// Direct O(H) axis-aligned solid rectangle rasterizer: bypasses `CellRaster`,
/// `Rasterizer`, and `CovCache` allocation for single closed axis-aligned
/// rectangles (`width >= 2.0 && height >= 2.0`), using exact analytical pixel
/// coverage for AA edges and SIMD uniform/opaque blasts for the interior.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fill_axis_aligned_rect(
  pixels: &mut [u32],
  w: usize,
  h_in: usize,
  dirty: &mut DirtyBox,
  dirty_rows: &mut Option<&mut [RowBounds]>,
  track_rows: bool,
  contours: &[Contour],
  tx: f32,
  ty: f32,
  antialias: bool,
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  allow_small: bool,
) -> bool {
  let Some((x0, y0, x1, y1)) = extract_axis_aligned_rect(contours, tx, ty) else {
    return false;
  };
  if w == 0 || h_in == 0 || w > 65536 {
    return false;
  }
  let h = h_in.min(pixels.len() / w);
  if h == 0 || h > 65536 {
    return false;
  }
  let cx0 = x0.max(0.0);
  let cx1 = x1.min(w as f32);
  let cy0 = y0.max(0.0);
  let cy1 = y1.min(h as f32);
  if !(cx0 < cx1 && cy0 < cy1) {
    // Completely empty or clipped outside viewport.
    return true;
  }
  if sa == 0 {
    return true;
  }
  let rw_f = cx1 - cx0;
  let rh_f = cy1 - cy0;
  // Sub-pixel / narrow slivers (< 2px) fall back to the general rasterizer so
  // opposing edges sharing a single pixel or row stay bit-exact.
  // When `CovCache` capture is enabled (`!allow_small`), let tiny static rects
  // (< 4K px, e.g. LED dot grids) populate `CovCache` so subsequent frames hit
  // `backend.rs`'s single-probe replay without constructing `Canvas`.
  if rw_f < 2.0 || rh_f < 2.0 || (!allow_small && rw_f * rh_f < 4096.0) {
    return false;
  }

  // Since 0.0 <= cx0 < cx1 <= w <= 65536, truncation `as usize` equals `floor`
  // and `as f32` is exact; `cx1 - cx0 >= 2.0` guarantees `ix0 < ix1`.
  let ix0_f = cx0 as usize;
  let left_frac = cx0 - (ix0_f as f32);
  let has_left = left_frac > 0.0;
  let lw = 1.0 - left_frac;
  let ix0 = if has_left { ix0_f + 1 } else { ix0_f };

  let ix1_f = cx1 as usize;
  let right_frac = cx1 - (ix1_f as f32);
  let has_right = right_frac > 0.0;
  let rw = right_frac;
  let ix1 = ix1_f;

  let iy0_f = cy0 as usize;
  let top_frac = cy0 - (iy0_f as f32);
  let has_top = top_frac > 0.0;
  let tw = 1.0 - top_frac;
  let iy0 = if has_top { iy0_f + 1 } else { iy0_f };

  let iy1_f = cy1 as usize;
  let bot_frac = cy1 - (iy1_f as f32);
  let has_bot = bot_frac > 0.0;
  let bw = bot_frac;
  let iy1 = iy1_f;

  // Top AA row (if fractional top edge).
  if has_top {
    let tl_cov = if has_left { rect_cov_from_area(tw * lw, antialias) } else { 0 };
    let t_cov = rect_cov_from_area(tw, antialias);
    let tr_cov = if has_right { rect_cov_from_area(tw * rw, antialias) } else { 0 };
    fill_rect_partial_row(pixels, w, iy0_f, dirty, dirty_rows, track_rows, ix0_f, ix0, ix1, ix1_f, tl_cov, t_cov, tr_cov, sr, sg, sb, sa);
  }

  // Interior rows `iy0..iy1` (guaranteed non-empty since `cy1 - cy0 >= 2.0`).
  let mut l_cov = if has_left { rect_cov_from_area(lw, antialias) } else { 0 };
  let mut r_cov = if has_right { rect_cov_from_area(rw, antialias) } else { 0 };
  let mut ix0_int = ix0;
  let mut ix1_int = ix1;
  if l_cov == 255 {
    ix0_int = ix0_f;
    l_cov = 0;
  }
  if r_cov == 255 {
    ix1_int = ix1_f + 1;
    r_cov = 0;
  }

  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let precompute_edge = |cov: u8| -> Option<(u32, u32, u32)> {
    if cov == 0 {
      return None;
    }
    let ca = if sa == 255 { u32::from(cov) } else { crate::simd::div255_round_u8(u32::from(cov), sa) };
    if ca == 0 {
      return None;
    }
    let s_rb = crate::simd::div255_round_pair(rb_src, ca);
    let s_ga_hi = crate::simd::div255_round_pair_hi(ga_src, ca);
    Some((s_rb, s_ga_hi, 256 - ca))
  };
  let l_edge = precompute_edge(l_cov);
  let r_edge = precompute_edge(r_cov);

  if sa == 255 {
    let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
    if l_edge.is_none() && r_edge.is_none() && ix0_int == 0 && ix1_int == w {
      if let Some(block) = pixels.get_mut(iy0 * w..iy1 * w) {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        fill_u32_wasm(block, solid);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        crate::simd::fill_u32_fast(block, solid);
      }
    } else if let Some(band) = pixels.get_mut(iy0 * w..iy1 * w) {
      fill_rect_opaque_rows(band, w, ix0_f, ix0_int, ix1_int, ix1_f, l_edge, r_edge, solid);
    }
  } else if l_edge.is_none() && r_edge.is_none() && ix0_int == 0 && ix1_int == w {
    if let Some(block) = pixels.get_mut(iy0 * w..iy1 * w) {
      crate::simd::fill_span_uniform(block, 255, sr, sg, sb, sa);
    }
  } else {
    for y in iy0..iy1 {
      let Some(row) = pixels.get_mut(y * w..(y + 1) * w) else {
        break;
      };
      if let Some((s_rb, s_ga_hi, inv)) = l_edge {
        if let Some(px) = row.get_mut(ix0_f) {
          *px = crate::simd::blend_over_premult_swar(*px, s_rb, s_ga_hi, inv);
        }
      }
      if let Some(span) = row.get_mut(ix0_int..ix1_int) {
        crate::simd::fill_span_uniform(span, 255, sr, sg, sb, sa);
      }
      if let Some((s_rb, s_ga_hi, inv)) = r_edge {
        if let Some(px) = row.get_mut(ix1_f) {
          *px = crate::simd::blend_over_premult_swar(*px, s_rb, s_ga_hi, inv);
        }
      }
    }
  }

  let rx0 = if l_edge.is_some() { ix0_f } else { ix0_int };
  let rx1 = if r_edge.is_some() { ix1_f + 1 } else { ix1_int };
  dirty.mark_row(iy0, rx0, rx1);
  dirty.mark_row(iy1 - 1, rx0, rx1);
  if track_rows {
    if let Some(rows) = dirty_rows.as_deref_mut() {
      let lim = iy1.min(rows.len());
      for r in &mut rows[iy0.min(lim)..lim] {
        r.mark(rx0, rx1);
      }
    }
  }

  // Bottom AA row (if fractional bottom edge).
  if has_bot {
    let bl_cov = if has_left { rect_cov_from_area(bw * lw, antialias) } else { 0 };
    let b_cov = rect_cov_from_area(bw, antialias);
    let br_cov = if has_right { rect_cov_from_area(bw * rw, antialias) } else { 0 };
    fill_rect_partial_row(pixels, w, iy1_f, dirty, dirty_rows, track_rows, ix0_f, ix0, ix1, ix1_f, bl_cov, b_cov, br_cov, sr, sg, sb, sa);
  }

  true
}

#[cfg(test)]
mod direct_rect_tests {
  use super::*;
  use crate::math::Vec2;

  fn rect_contour(x0: f32, y0: f32, x1: f32, y1: f32, closed_5: bool, vertical_first: bool) -> Contour {
    let mut points = if vertical_first {
      alloc::vec![Vec2::new(x0, y0), Vec2::new(x0, y1), Vec2::new(x1, y1), Vec2::new(x1, y0)]
    } else {
      alloc::vec![Vec2::new(x0, y0), Vec2::new(x1, y0), Vec2::new(x1, y1), Vec2::new(x0, y1)]
    };
    if closed_5 {
      points.push(points[0]);
    }
    Contour {
      points,
      anchors: Vec::new(),
      inv_lin: None,
    }
  }

  fn max_px_diff(a: &[u32], b: &[u32]) -> i32 {
    a.iter()
      .zip(b.iter())
      .map(|(&p, &q)| {
        let mut m = 0i32;
        for sh in [0, 8, 16, 24] {
          let d = (((p >> sh) & 0xff) as i32 - ((q >> sh) & 0xff) as i32).abs();
          if d > m {
            m = d;
          }
        }
        m
      })
      .max()
      .unwrap_or(0)
  }

  #[test]
  fn direct_rect_matches_rasterizer_within_1_lsb() {
    let cases: &[(f32, f32, f32, f32, f32, f32, bool, bool, bool, f32)] = &[
      (0.0, 0.0, 64.0, 64.0, 0.0, 0.0, false, false, true, 1.0),
      (4.0, 6.0, 50.0, 42.0, 0.0, 0.0, false, false, true, 1.0),
      (4.25, 6.75, 50.6, 42.3, 0.0, 0.0, false, false, true, 1.0),
      (4.25, 6.75, 50.6, 42.3, 1.5, -0.5, true, true, true, 0.65),
      (-10.3, -5.7, 22.4, 70.8, 0.0, 0.0, false, false, true, 0.5),
      (4.25, 6.75, 50.6, 42.3, 0.0, 0.0, false, false, false, 1.0),
      (50.6, 42.3, 4.25, 6.75, 0.0, 0.0, false, true, true, 0.8),
    ];
    let (w, h) = (64usize, 64usize);
    let color = Color { r: 0.82, g: 0.37, b: 0.61, a: 1.0 };
    for &(x0, y0, x1, y1, tx, ty, closed_5, vert_first, aa, opacity) in cases {
      let c = rect_contour(x0, y0, x1, y1, closed_5, vert_first);
      let bg = 0xff33_6699u32;
      let mut px_direct = alloc::vec![bg; w * h];
      let mut px_ref = alloc::vec![bg; w * h];
      let mut rows_direct = alloc::vec![RowBounds::empty(); h];
      let mut dirty_direct = DirtyBox::empty();
      let (sr, sg, sb) = ((color.r * 255.0) as u32, (color.g * 255.0) as u32, (color.b * 255.0) as u32);
      let sa = (opacity * 255.0) as u32;
      let handled = fill_axis_aligned_rect(
        &mut px_direct,
        w,
        h,
        &mut dirty_direct,
        &mut Some(rows_direct.as_mut_slice()),
        true,
        core::slice::from_ref(&c),
        tx,
        ty,
        aa,
        sr,
        sg,
        sb,
        sa,
        true,
      );
      assert!(handled);

      let mut r = Rasterizer::new(w, h);
      r.fill_contours_translated(core::slice::from_ref(&c), tx, ty);
      r.sweep(crate::model::FillRule::NonZero, aa, |y, rx0, cov_row| {
        crate::simd::fill_span_solid(&mut px_ref[y * w + rx0..y * w + rx0 + cov_row.len()], cov_row, sr, sg, sb, sa, false);
      });
      let diff = max_px_diff(&px_direct, &px_ref);
      assert!(diff <= 1, "rect ({x0},{y0})-({x1},{y1}) aa={aa} op={opacity}: max_ch_diff={diff}");
    }
  }
}
