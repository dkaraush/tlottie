//! Direct Alpha8 rendering backend.

use crate::model::FillRule;
use crate::renderer::frame::{Composite, FrameRenderer, Geometry, GradientKind, GradientPaint, Paint, Rule};
use alloc::vec::Vec;

use super::executor::{mark_row_bounds, DirtyBox, RowBounds};
use super::executor::{mode_s_wins, mode_s_wins_solid, pack_span, unpack_span, CovEntry, PlaneData, RenderScratch, SPAN_CAPTURE_MAX};

pub(super) struct Alpha8Renderer<'a> {
  pub(super) pixels: &'a mut [u8],
  pub(super) width: usize,
  pub(super) height: usize,
  pub(super) antialias: bool,
  pub(super) state: &'a mut RenderScratch,
  surfaces: Vec<Vec<u8>>,
  surface_rows: Vec<Vec<RowBounds>>,
  row_bounds_pool: Vec<Vec<RowBounds>>,
  mask: Option<Vec<u8>>,
  gradient_row: Vec<u32>,
  gradient_alpha: Vec<u8>,
}

impl<'a> Alpha8Renderer<'a> {
  pub(super) fn new(pixels: &'a mut [u8], width: usize, height: usize, antialias: bool, clear: bool, state: &'a mut RenderScratch) -> Self {
    if clear {
      pixels.fill(0);
    }
    Self {
      pixels,
      width,
      height,
      antialias,
      state,
      surfaces: Vec::new(),
      surface_rows: Vec::new(),
      row_bounds_pool: Vec::new(),
      mask: None,
      gradient_row: Vec::new(),
      gradient_alpha: Vec::new(),
    }
  }

  fn active(&mut self) -> &mut [u8] {
    self.surfaces.last_mut().map_or(self.pixels, Vec::as_mut_slice)
  }

  fn draw(&mut self, geometry: Geometry<'_>, paint: Paint<'_>) {
    let mut dirty_rows = self.surface_rows.last_mut().map(Vec::as_mut_slice);
    let target = match self.surfaces.last_mut() {
      Some(surface) => surface.as_mut_slice(),
      None => &mut *self.pixels,
    };
    let _ = draw_into_alpha8(
      target,
      self.width,
      self.height,
      self.antialias,
      false,
      self.state,
      &mut dirty_rows,
      &mut self.gradient_row,
      &mut self.gradient_alpha,
      geometry,
      paint,
    );
  }

  fn apply_mask(&mut self, geometry: Geometry<'_>, mode: u8, inverted: bool, opacity: u8, first: bool, last: bool) {
    let len = self.width.saturating_mul(self.height);
    if first || self.mask.is_none() {
      if let Some(old) = self.mask.take() {
        self.state.put_u8(old);
      }
      self.mask = Some(self.state.take_u8(len, if matches!(mode, b'a' | b'f') { 0 } else { 255 }));
    }
    let mut coverage = self.state.take_u8(len, 0);
    let mut raster = self.state.take_raster(self.width, self.height);
    raster.fill_contours(geometry.raw_contours());
    let width = self.width;
    raster.sweep(FillRule::NonZero, self.antialias, |y, x0, row| {
      let start = y.saturating_mul(width).saturating_add(x0);
      if let Some(out) = coverage.get_mut(start..start.saturating_add(row.len())) {
        out.copy_from_slice(row);
      }
    });
    self.state.put_raster(raster);
    if let Some(mask) = self.mask.as_mut() {
      crate::simd::alpha_mask_combine(mask, &coverage, mode, inverted, opacity);
    }
    self.state.put_u8(coverage);
    if last {
      if let Some(mask) = self.mask.take() {
        crate::simd::alpha_multiply(self.active(), &mask);
        self.state.put_u8(mask);
      }
    }
  }

  fn composite_surface(&mut self, source: &[u8], rows: &[RowBounds], opacity: u8) {
    let width = self.width;
    if width == 0 {
      return;
    }
    let mut dirty_rows = self.surface_rows.last_mut().map(Vec::as_mut_slice);
    let target = self.surfaces.last_mut().map_or(&mut *self.pixels, Vec::as_mut_slice);
    let height = target.len().min(source.len()) / width;
    for (y, bounds) in rows.iter().take(height).enumerate() {
      if bounds.is_empty() {
        continue;
      }
      let x0 = bounds.x0.min(width);
      let x1 = bounds.x1.saturating_add(1).min(width);
      let start = y * width + x0;
      let end = y * width + x1;
      if let (Some(target), Some(source)) = (target.get_mut(start..end), source.get(start..end)) {
        composite_over(target, source, opacity);
        mark_row_bounds(&mut dirty_rows, y, x0, x1);
      }
    }
  }

  fn recycle_surface(&mut self, surface: Vec<u8>, rows: Vec<RowBounds>) {
    self.state.put_surface_u8(surface, self.width, &rows);
    self.row_bounds_pool.push(rows);
  }

  pub(super) fn finish(mut self) {
    if let Some(mask) = self.mask.take() {
      self.state.put_u8(mask);
    }
    for (surface, rows) in self.surfaces.drain(..).zip(self.surface_rows.drain(..)) {
      self.state.put_surface_u8(surface, self.width, &rows);
    }
  }
}

impl FrameRenderer for Alpha8Renderer<'_> {
  fn save_layer(&mut self) {
    self.surfaces.push(self.state.take_surface_u8(self.width.saturating_mul(self.height)));
    let mut rows = self.row_bounds_pool.pop().unwrap_or_default();
    rows.clear();
    rows.resize(self.height, RowBounds::empty());
    self.surface_rows.push(rows);
  }

  fn draw(&mut self, geometry: Geometry<'_>, paint: Paint<'_>) {
    self.draw(geometry, paint);
  }

  fn apply_mask(&mut self, geometry: Geometry<'_>, mode: u8, inverted: bool, opacity: u8, first: bool, last: bool) {
    self.apply_mask(geometry, mode, inverted, opacity, first, last);
  }

  fn end_layer(&mut self, composite: Composite) {
    match composite {
      Composite::Over { opacity } => {
        if let Some(source) = self.surfaces.pop() {
          let rows = self.surface_rows.pop().unwrap_or_default();
          self.composite_surface(&source, &rows, opacity);
          self.recycle_surface(source, rows);
        }
      }
      Composite::Matte { kind, opacity, source_opacity } => {
        let Some(mut target) = self.surfaces.pop() else { return };
        let target_rows = self.surface_rows.pop().unwrap_or_default();
        let Some(source) = self.surfaces.pop() else {
          self.recycle_surface(target, target_rows);
          return;
        };
        let source_rows = self.surface_rows.pop().unwrap_or_default();
        let width = self.width;
        if width != 0 {
          let height = target.len().min(source.len()) / width;
          for (y, bounds) in target_rows.iter().take(height).enumerate() {
            if bounds.is_empty() {
              continue;
            }
            let start = y * width + bounds.x0.min(width);
            let end = y * width + bounds.x1.saturating_add(1).min(width);
            if let (Some(target), Some(source)) = (target.get_mut(start..end), source.get(start..end)) {
              crate::simd::alpha_matte(target, source, source_opacity, kind != 1);
            }
          }
        }
        self.composite_surface(&target, &target_rows, opacity);
        self.recycle_surface(target, target_rows);
        self.recycle_surface(source, source_rows);
      }
    }
  }

  fn retains_geometry(&self, cache_key: u128) -> bool {
    self.state.cov_cache.contains_coverage(cache_key)
  }

  fn retention_token(&self) -> u64 {
    self.state.cov_cache.retention_token(true)
  }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_into_alpha8(
  target: &mut [u8],
  width: usize,
  height: usize,
  antialias: bool,
  dst_clear: bool,
  state: &mut RenderScratch,
  dirty_rows: &mut Option<&mut [RowBounds]>,
  gradient_row: &mut Vec<u32>,
  gradient_alpha: &mut Vec<u8>,
  geometry: Geometry<'_>,
  paint: Paint<'_>,
) -> DirtyBox {
  let uniform_alpha = match paint {
    Paint::Solid(solid) => Some(((solid.color.a * solid.opacity).clamp(0.0, 1.0) * 255.0) as u8),
    Paint::Gradient(gradient) => {
      if gradient.alpha == 0 {
        return DirtyBox::empty();
      }
      gradient.lut.uniform_alpha().map(|a| {
        if gradient.alpha == 255 {
          a
        } else {
          ((u32::from(a) * u32::from(gradient.alpha) + 127) / 255) as u8
        }
      })
    }
  };
  if uniform_alpha == Some(0) {
    return DirtyBox::empty();
  }

  let key = geometry.cache_key;
  let translation = geometry.raw_translation();
  let mut draw_dirty = DirtyBox::empty();

  if let Some(entry) = state.cov_cache.get(key) {
    match &entry.data {
      PlaneData::Cov(data) => {
        let mut offset = 0usize;
        for &(y, x0, len) in &entry.rows {
          let (y, x0, len) = (y as usize, x0 as usize, len as usize);
          let start = y.saturating_mul(width).saturating_add(x0);
          if let (Some(row), Some(coverage)) = (target.get_mut(start..start.saturating_add(len)), data.get(offset..offset.saturating_add(len))) {
            mark_row_bounds(dirty_rows, y, x0, x0 + len);
            draw_dirty.mark_row(y, x0, x0 + len);
            blend_paint(row, coverage, y, x0, paint, uniform_alpha, dst_clear, gradient_row, gradient_alpha);
          }
          offset = offset.saturating_add(len);
        }
        return draw_dirty;
      }
      PlaneData::Spans(spans) => {
        for &span in spans {
          let (y, x0, len, coverage) = unpack_span(span);
          let start = y.saturating_mul(width).saturating_add(x0);
          if let Some(row) = target.get_mut(start..start.saturating_add(len)) {
            if blend_uniform_paint(row, coverage, y, x0, paint, uniform_alpha, dst_clear, gradient_row, gradient_alpha) {
              mark_row_bounds(dirty_rows, y, x0, x0 + len);
              draw_dirty.mark_row(y, x0, x0 + len);
            }
          }
        }
        return draw_dirty;
      }
      PlaneData::Src(_) => {}
    }
  }

  let contours = geometry.raw_contours();
  if contours.is_empty() {
    return draw_dirty;
  }

  let rule = fill_rule(match paint {
    Paint::Solid(solid) => solid.rule,
    Paint::Gradient(gradient) => gradient.rule,
  });

  let use_mode_s = geometry.raster_mode.unwrap_or_else(|| {
    let area = width.saturating_mul(height);
    if uniform_alpha.is_some() {
      mode_s_wins_solid(contours, area)
    } else {
      mode_s_wins(contours, area)
    }
  });

  if use_mode_s {
    let mut cells = state.take_cells(width, height);
    cells.fill_contours_translated(contours, translation.x, translation.y);
    let capture = state.cov_cache.capture_enabled();
    let mut spans = Vec::new();
    let mut capture_overflow = false;
    cells.sweep_rows(rule, antialias, |y, row_spans| {
      if row_spans.is_empty() {
        return;
      }
      let row_base = y.saturating_mul(width);
      let Some(row_dst) = target.get_mut(row_base..row_base.saturating_add(width)) else {
        return;
      };
      let mut dirty_x0 = usize::MAX;
      let mut dirty_x1 = 0usize;
      if let Some(alpha) = uniform_alpha {
        if dst_clear {
          if alpha == 255 {
            for &sp in row_spans {
              let x0 = sp.x0();
              let len = sp.len();
              let cov = sp.cov();
              let x1 = x0 + len;
              if x1 <= width && cov != 0 {
                fill_u8_span(&mut row_dst[x0..x1], cov);
                if x0 < dirty_x0 {
                  dirty_x0 = x0;
                }
                if x1 > dirty_x1 {
                  dirty_x1 = x1;
                }
              }
            }
          } else {
            let a = u32::from(alpha);
            for &sp in row_spans {
              let x0 = sp.x0();
              let len = sp.len();
              let cov = sp.cov();
              let x1 = x0 + len;
              let source = ((a * u32::from(cov) + 127) / 255) as u8;
              if x1 <= width && source != 0 {
                fill_u8_span(&mut row_dst[x0..x1], source);
                if x0 < dirty_x0 {
                  dirty_x0 = x0;
                }
                if x1 > dirty_x1 {
                  dirty_x1 = x1;
                }
              }
            }
          }
        } else if alpha == 255 {
          for &sp in row_spans {
            let x0 = sp.x0();
            let len = sp.len();
            let cov = sp.cov();
            let x1 = x0 + len;
            if x1 <= width && cov != 0 {
              if cov == 255 {
                fill_u8_span(&mut row_dst[x0..x1], 255);
              } else if len == 1 {
                let d = &mut row_dst[x0];
                let s = u32::from(cov);
                *d = (s + ((u32::from(*d) * (256 - s)) >> 8)).min(255) as u8;
              } else {
                crate::simd::alpha_blend_uniform(&mut row_dst[x0..x1], cov, 255);
              }
              if x0 < dirty_x0 {
                dirty_x0 = x0;
              }
              if x1 > dirty_x1 {
                dirty_x1 = x1;
              }
            }
          }
        } else {
          let a = u32::from(alpha);
          for &sp in row_spans {
            let x0 = sp.x0();
            let len = sp.len();
            let cov = sp.cov();
            let x1 = x0 + len;
            if x1 <= width {
              let s = (a * u32::from(cov) + 127) / 255;
              if s != 0 {
                if len == 1 {
                  let d = &mut row_dst[x0];
                  *d = (s + ((u32::from(*d) * (256 - s)) >> 8)).min(255) as u8;
                } else {
                  crate::simd::alpha_blend_uniform(&mut row_dst[x0..x1], cov, alpha);
                }
                if x0 < dirty_x0 {
                  dirty_x0 = x0;
                }
                if x1 > dirty_x1 {
                  dirty_x1 = x1;
                }
              }
            }
          }
        }
      } else if let Paint::Gradient(gradient) = paint {
        for &sp in row_spans {
          let x0 = sp.x0();
          let len = sp.len();
          let cov = sp.cov();
          let x1 = x0 + len;
          if x1 <= width {
            sample_gradient_row(gradient_row, len, y, x0, gradient);
            extract_gradient_alpha(gradient_alpha, gradient_row, gradient.alpha);
            blend_solid(&mut row_dst[x0..x1], gradient_alpha, cov, dst_clear);
            if x0 < dirty_x0 {
              dirty_x0 = x0;
            }
            if x1 > dirty_x1 {
              dirty_x1 = x1;
            }
          }
        }
      }
      if dirty_x0 < dirty_x1 {
        mark_row_bounds(dirty_rows, y, dirty_x0, dirty_x1);
        draw_dirty.mark_row(y, dirty_x0, dirty_x1);
      }
      if capture && !capture_overflow {
        if spans.len().saturating_add(row_spans.len()) <= SPAN_CAPTURE_MAX {
          for &sp in row_spans {
            spans.push(pack_span(y, sp.x0(), sp.len(), sp.cov()));
          }
        } else {
          capture_overflow = true;
        }
      }
    });
    state.put_cells(cells);
    if capture && !capture_overflow {
      state.cov_cache.insert(
        key,
        CovEntry {
          rows: Vec::new(),
          data: PlaneData::Spans(spans),
        },
      );
    }
    return draw_dirty;
  }

  let mut raster = state.take_raster(width, height);
  raster.fill_contours_translated(contours, translation.x, translation.y);
  let (row_len, data_len, row_cap, data_cap) = if state.cov_cache.capture_enabled() { raster.capture_sizes() } else { (0, 0, 0, 0) };
  let grown_bytes = row_cap.saturating_mul(12).saturating_add(data_cap);
  let capture = state.cov_cache.capture_enabled() && grown_bytes <= super::executor::COV_ENTRY_MAX;
  let mut entry = if capture {
    let (alloc_rows, alloc_data) = if width.saturating_mul(height) <= 160 * 160 {
      (row_cap, data_cap)
    } else {
      (row_len, data_len)
    };
    CovEntry {
      rows: Vec::with_capacity(alloc_rows),
      data: PlaneData::Cov(Vec::with_capacity(alloc_data)),
    }
  } else {
    CovEntry::default()
  };
  raster.sweep(rule, antialias, |y, x0, coverage| {
    let start = y.saturating_mul(width).saturating_add(x0);
    let Some(row) = target.get_mut(start..start.saturating_add(coverage.len())) else {
      return;
    };
    mark_row_bounds(dirty_rows, y, x0, x0 + coverage.len());
    draw_dirty.mark_row(y, x0, x0 + coverage.len());
    blend_paint(row, coverage, y, x0, paint, uniform_alpha, dst_clear, gradient_row, gradient_alpha);
    if capture {
      entry.rows.push((y as u32, x0 as u32, coverage.len() as u32));
      if let PlaneData::Cov(data) = &mut entry.data {
        data.extend_from_slice(coverage);
      }
    }
  });
  state.put_raster(raster);
  if capture {
    state.cov_cache.insert_sized(key, entry, grown_bytes.saturating_add(64));
  }
  draw_dirty
}

#[inline(always)]
fn fill_u8_span(dst: &mut [u8], val: u8) {
  let len = dst.len();
  if len == 1 {
    dst[0] = val;
  } else if len <= 16 {
    for b in dst {
      *b = val;
    }
  } else {
    dst.fill(val);
  }
}

fn fill_rule(rule: Rule) -> FillRule {
  match rule {
    Rule::NonZero => FillRule::NonZero,
    Rule::EvenOdd => FillRule::EvenOdd,
  }
}

fn blend_solid(destination: &mut [u8], coverage: &[u8], alpha: u8, dst_clear: bool) {
  if dst_clear && alpha == 255 {
    destination.copy_from_slice(coverage);
    return;
  }
  crate::simd::alpha_blend_solid(destination, coverage, alpha);
}

#[allow(clippy::too_many_arguments)]
fn blend_paint(
  destination: &mut [u8],
  coverage: &[u8],
  y: usize,
  x0: usize,
  paint: Paint<'_>,
  uniform_alpha: Option<u8>,
  dst_clear: bool,
  gradient_row: &mut Vec<u32>,
  gradient_alpha: &mut Vec<u8>,
) {
  if let Some(alpha) = uniform_alpha {
    blend_solid(destination, coverage, alpha, dst_clear);
  } else if let Paint::Gradient(gradient) = paint {
    blend_gradient(destination, coverage, y, x0, gradient, gradient_row, gradient_alpha);
  }
}

#[allow(clippy::too_many_arguments)]
fn blend_uniform_paint(
  destination: &mut [u8],
  coverage: u8,
  y: usize,
  x0: usize,
  paint: Paint<'_>,
  uniform_alpha: Option<u8>,
  dst_clear: bool,
  gradient_row: &mut Vec<u32>,
  gradient_alpha: &mut Vec<u8>,
) -> bool {
  if let Some(alpha) = uniform_alpha {
    if dst_clear {
      let source = if alpha == 255 {
        coverage
      } else {
        ((u32::from(alpha) * u32::from(coverage) + 127) / 255) as u8
      };
      if source == 0 {
        return false;
      }
      destination.fill(source);
      return true;
    }
    blend_uniform(destination, coverage, alpha);
    return true;
  }
  if let Paint::Gradient(gradient) = paint {
    sample_gradient_row(gradient_row, destination.len(), y, x0, gradient);
    extract_gradient_alpha(gradient_alpha, gradient_row, gradient.alpha);
    blend_solid(destination, gradient_alpha, coverage, dst_clear);
    return true;
  }
  false
}

fn blend_uniform(destination: &mut [u8], coverage: u8, alpha: u8) {
  crate::simd::alpha_blend_uniform(destination, coverage, alpha);
}

fn composite_over(destination: &mut [u8], source: &[u8], opacity: u8) {
  crate::simd::alpha_composite_over(destination, source, opacity);
}

fn blend_gradient(destination: &mut [u8], coverage: &[u8], y: usize, x0: usize, paint: &GradientPaint, gradient_row: &mut Vec<u32>, gradient_alpha: &mut Vec<u8>) {
  sample_gradient_row(gradient_row, destination.len().min(coverage.len()), y, x0, paint);
  extract_gradient_alpha(gradient_alpha, gradient_row, paint.alpha);
  crate::simd::alpha_blend_product(destination, coverage, gradient_alpha);
}

fn extract_gradient_alpha(out: &mut Vec<u8>, samples: &[u32], alpha: u8) {
  out.clear();
  if alpha == 255 {
    out.extend(samples.iter().map(|sample| (sample >> 24) as u8));
  } else {
    let a = u32::from(alpha);
    out.extend(samples.iter().map(|sample| (((sample >> 24) * a + 127) / 255) as u8));
  }
}

fn sample_gradient_row(out: &mut Vec<u32>, len: usize, y: usize, x0: usize, paint: &GradientPaint) {
  out.resize(len, 0);
  let out = out.as_mut_slice();
  let inv = paint.transform;
  let yf = y as f32 + 0.5;
  let lx0 = inv.a * 0.5 + inv.c * yf + inv.tx;
  let ly0 = inv.b * 0.5 + inv.d * yf + inv.ty;
  match paint.kind {
    GradientKind::Linear { sx, sy, dx, dy, inv_len_sq } => {
      let row_base = ((lx0 - sx) * dx + (ly0 - sy) * dy) * inv_len_sq;
      let dt = (inv.a * dx + inv.b * dy) * inv_len_sq;
      crate::simd::linear_lut_fill(out, paint.lut.as_ref(), row_base, dt, x0 as f32);
    }
    GradientKind::Radial { sx, sy, inv_r } => {
      crate::simd::radial_lut_fill(out, paint.lut.as_ref(), lx0 - sx, ly0 - sy, inv.a, inv.b, inv_r, x0 as f32);
    }
    GradientKind::Focal { fx, fy, dx, dy, a, r } => {
      if a.abs() < 1e-9 {
        out.fill(0);
      } else {
        crate::simd::focal_lut_fill(out, paint.lut.as_ref(), lx0 - fx, ly0 - fy, inv.a, inv.b, dx, dy, a, 1.0 / (2.0 * a), r, x0 as f32);
      }
    }
  }
}
