//! Shape evaluation shared by the frame walker and CPU test oracle.

use super::*;
use alloc::vec::Vec;

pub(crate) struct DynRenderer<'a> {
  pub(crate) inner: &'a mut dyn crate::renderer::frame::FrameRenderer,
  pub(crate) check_inner_status: bool,
}

impl crate::renderer::frame::FrameRenderer for DynRenderer<'_> {
  #[inline(always)]
  fn status(&self) -> Result<()> {
    if !self.check_inner_status {
      return Ok(());
    }
    self.inner.status()
  }

  #[inline]
  fn save_layer(&mut self) {
    self.inner.save_layer();
  }

  #[inline]
  fn save_alpha_layer(&mut self) {
    self.inner.save_alpha_layer();
  }

  #[inline]
  fn draw(&mut self, geometry: crate::renderer::frame::Geometry<'_>, paint: crate::renderer::frame::Paint<'_>) {
    self.inner.draw(geometry, paint);
  }

  #[inline]
  fn apply_mask(&mut self, geometry: crate::renderer::frame::Geometry<'_>, mode: u8, inverted: bool, opacity: u8, first: bool, last: bool) {
    self.inner.apply_mask(geometry, mode, inverted, opacity, first, last);
  }

  #[inline]
  fn end_layer(&mut self, composite: crate::renderer::frame::Composite) {
    self.inner.end_layer(composite);
  }

  #[inline]
  fn retains_geometry(&self, cache_key: u128) -> bool {
    self.inner.retains_geometry(cache_key)
  }

  #[inline]
  fn retention_token(&self) -> u64 {
    self.inner.retention_token()
  }
}

pub(crate) type ActiveRenderer<'a, 'b> = crate::renderer::frame::budget::GuardedRenderer<'a, DynRenderer<'b>>;

pub(crate) struct ShapeWalker<'a> {
  pub(crate) scratch: &'a mut RenderScratch,
  pub(crate) frame: f32,
  pub(crate) clip: &'a ClipQuad,
  pub(crate) curve_tolerance: f32,
  pub(crate) width: usize,
  pub(crate) height: usize,
  pub(crate) antialias: bool,
  pub(crate) color_override: Option<Color>,
  /// Retains complete canonical contours for translation-parametric replay.
  /// Only used with an empty authored clip stack; the rasterizer still clips
  /// translated edges to the target bounds while depositing coverage.
  pub(crate) unbounded: bool,
}

const NO_SIDE_IDX: u32 = u32::MAX;

/// A paint recorded during the walk. `range` indexes the geometry arena;
/// contours are snapshotted only AFTER the whole walk, so path modifiers
/// (trim) that appear later in the tree still affect earlier paints —
/// rlottie mutates paths first and paints afterwards.
///
/// Gradient payloads and dash arrays live in `RenderScratch::pending_gradients`
/// / `pending_dashes` indexed by `u32`, keeping `PendingJob` `Copy` and 56 B
/// (down from 160 B with Drop glue).
#[derive(Clone, Copy)]
enum PendingPaint {
  Solid {
    rule: FillRule,
    color: Color,
    opacity: f32,
  },
  Gradient {
    rule: FillRule,
    grad_idx: u32,
  },
  Stroke {
    color: Color,
    grad_idx: u32,
    opacity: f32,
    hw: f32,
    cap: crate::stroke::Cap,
    join: crate::stroke::Join,
    miter_limit: f32,
    dash_idx: u32,
    dash_offset: f32,
  },
}

#[derive(Clone, Copy)]
pub(crate) struct PendingJob {
  paint: PendingPaint,
  start: usize,
  end: usize,
}

/// Materialized draw operation, executed in reverse walk order
/// (first-listed item paints on top).
pub(crate) enum DrawJob {
  Solid {
    key: u128,
    contours: Vec<Contour>,
    borrowed: Option<usize>,
    rule: FillRule,
    color: Color,
    opacity: f32,
  },
  Gradient {
    key: u128,
    src_key: u128,
    contours: Vec<Contour>,
    borrowed: Option<usize>,
    rule: FillRule,
    lut: GradientLut,
    map: GradientMap,
  },
}

impl ShapeWalker<'_> {
  #[cfg(test)]
  pub(crate) fn walk_shapes(&mut self, shapes: &[Shape], m: Mat2x3, opacity: f32, depth: usize) -> Result<(Vec<(Contour, bool)>, Vec<PendingJob>)> {
    let mut arena: Vec<(Contour, bool)> = Vec::new();
    let mut pending: Vec<PendingJob> = Vec::new();
    self.scratch.pending_gradients.clear();
    self.scratch.pending_dashes.clear();
    let has_anchor_consumer = shapes
      .iter()
      .any(|s| matches!(s, Shape::Stroke(_) | Shape::GradientStroke(_) | Shape::RoundCorners(_)));
    self.walk(shapes, m, opacity, depth, has_anchor_consumer, &mut arena, &mut pending)?;
    Ok((arena, pending))
  }

  /// Evaluates a shape tree and streams every materialized paint job in reverse
  /// walk order. Returns the total flattened points charged during materialization
  /// so coverage-backed layer replay can charge identical point budgets.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn walk_and_eval<'a, 'b>(
    &mut self,
    shapes: &[Shape],
    has_anchor_consumer: bool,
    m: Mat2x3,
    opacity: f32,
    arena: &mut Vec<(Contour, bool)>,
    pending: &mut Vec<PendingJob>,
    allow_src_key: bool,
    recording: bool,
    renderer: &mut ActiveRenderer<'a, 'b>,
    mut on_job: impl FnMut(&mut ActiveRenderer<'a, 'b>, &mut RenderScratch, DrawJob, &[(Contour, bool)]) -> Result<()>,
  ) -> Result<usize> {
    use crate::renderer::frame::FrameRenderer as _;
    arena.clear();
    pending.clear();
    self.scratch.pending_gradients.clear();
    self.scratch.pending_dashes.clear();
    self.walk(shapes, m, opacity, 0, has_anchor_consumer, arena, pending)?;
    if pending.is_empty() {
      renderer.status()?;
      return Ok(0);
    }
    let clip_sig = {
      let h = self.clip_sig();
      (h.h1, h.h2)
    };
    let check_src = !recording && allow_src_key;
    let mut total_points = 0usize;
    for pj in pending.iter().rev() {
      renderer.status()?;
      let (job, pts) = self.materialize_fast(pj, arena, clip_sig, check_src, recording, renderer)?;
      total_points = total_points.saturating_add(pts);
      on_job(renderer, self.scratch, job, arena)?;
    }
    renderer.status()?;
    Ok(total_points)
  }

  #[inline(never)]
  fn clip_single_contour(&mut self, c: &Contour, bbox: BboxResult) -> Result<Vec<Contour>> {
    let copy = self.pooled_copy(c);
    Ok(alloc::vec![self.clip_all_owned_with_bbox(copy, bbox)?])
  }

  #[inline(never)]
  fn clip_slice_contours(&mut self, slice: &[(Contour, bool)]) -> Result<Vec<Contour>> {
    let mut v = Vec::with_capacity(slice.len());
    for (c, _) in slice {
      let copy = self.pooled_copy(c);
      v.push(self.clip_all_owned(copy)?);
    }
    Ok(v)
  }

  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn materialize_fast(
    &mut self,
    pj: &PendingJob,
    arena: &[(Contour, bool)],
    clip_sig: (u64, u64),
    check_src: bool,
    recording: bool,
    renderer: &ActiveRenderer<'_, '_>,
  ) -> Result<(DrawJob, usize)> {
    use crate::renderer::frame::FrameRenderer as _;
    let retained = |key: u128| !recording && renderer.retains_geometry(key);
    let slice = arena.get(pj.start..pj.end.min(arena.len())).unwrap_or(&[]);
    let slice_points = slice.iter().fold(0usize, |n, (c, _)| n.saturating_add(c.points.len()));
    self.scratch.budget.points(slice_points)?;
    let job = match &pj.paint {
      PendingPaint::Solid { rule, color, opacity } => {
        if slice.len() == 1 {
          let (key, clip_noop, bbox) = self.fill_key_single_and_clip_noop(clip_sig, &slice[0].0, *rule);
          if clip_noop {
            return Ok((
              DrawJob::Solid {
                key,
                contours: Vec::new(),
                borrowed: Some(pj.start),
                rule: *rule,
                color: *color,
                opacity: *opacity,
              },
              slice_points,
            ));
          }
          let contours = if retained(key) { Vec::new() } else { self.clip_single_contour(&slice[0].0, bbox)? };
          DrawJob::Solid {
            key,
            contours,
            borrowed: None,
            rule: *rule,
            color: *color,
            opacity: *opacity,
          }
        } else {
          let key = self.fill_key_with_sig(clip_sig, slice, *rule);
          let contours = if retained(key) { Vec::new() } else { self.clip_slice_contours(slice)? };
          DrawJob::Solid {
            key,
            contours,
            borrowed: None,
            rule: *rule,
            color: *color,
            opacity: *opacity,
          }
        }
      }
      PendingPaint::Gradient { rule, grad_idx } => {
        if slice.len() == 1 {
          let (key, clip_noop, bbox) = self.fill_key_single_and_clip_noop(clip_sig, &slice[0].0, *rule);
          let (lut, lut_id, map) = &self.scratch.pending_gradients[*grad_idx as usize];
          let src_key = Self::src_key_of(key, *lut_id, map);
          let lut_c = lut.clone();
          let map_c = map.clone();
          if clip_noop {
            return Ok((
              DrawJob::Gradient {
                key,
                src_key,
                contours: Vec::new(),
                borrowed: Some(pj.start),
                rule: *rule,
                lut: lut_c,
                map: map_c,
              },
              slice_points,
            ));
          }
          let hit = (check_src && retained(src_key)) || retained(key);
          let contours = if hit { Vec::new() } else { self.clip_single_contour(&slice[0].0, bbox)? };
          DrawJob::Gradient {
            key,
            src_key,
            contours,
            borrowed: None,
            rule: *rule,
            lut: lut_c,
            map: map_c,
          }
        } else {
          let key = self.fill_key_with_sig(clip_sig, slice, *rule);
          let (lut, lut_id, map) = &self.scratch.pending_gradients[*grad_idx as usize];
          let src_key = Self::src_key_of(key, *lut_id, map);
          let lut_c = lut.clone();
          let map_c = map.clone();
          let hit = (check_src && retained(src_key)) || retained(key);
          let contours = if hit { Vec::new() } else { self.clip_slice_contours(slice)? };
          DrawJob::Gradient {
            key,
            src_key,
            contours,
            borrowed: None,
            rule: *rule,
            lut: lut_c,
            map: map_c,
          }
        }
      }
      PendingPaint::Stroke {
        color,
        grad_idx,
        opacity,
        hw,
        cap,
        join,
        miter_limit,
        dash_idx,
        dash_offset,
      } => {
        let pattern: &[f32] = if *dash_idx == NO_SIDE_IDX {
          &[]
        } else {
          self.scratch.pending_dashes.get(*dash_idx as usize).map_or(&[], Vec::as_slice)
        };
        let (stroke_key, solo_skip_clip) = if slice.len() == 1 {
          let margin = *hw * miter_limit.max(1.5);
          let (key, skip) = self.stroke_key_single_and_clip_noop(clip_sig, &slice[0].0, slice[0].1, *hw, *cap, *join, *miter_limit, pattern, *dash_offset, margin);
          (key, Some(skip))
        } else {
          (self.stroke_key_with_sig(clip_sig, slice, *hw, *cap, *join, *miter_limit, pattern, *dash_offset), None)
        };
        let grad_info = if *grad_idx == NO_SIDE_IDX {
          None
        } else {
          let (lut, lut_id, map) = &self.scratch.pending_gradients[*grad_idx as usize];
          Some((lut.clone(), Self::src_key_of(stroke_key, *lut_id, map), map.clone()))
        };
        let hit = match &grad_info {
          Some((_, src_key, _)) if check_src => retained(*src_key) || retained(stroke_key),
          _ => retained(stroke_key),
        };
        if hit {
          return Ok((
            match grad_info {
              Some((lut, src_key, map)) => DrawJob::Gradient {
                key: stroke_key,
                src_key,
                contours: Vec::new(),
                borrowed: None,
                rule: FillRule::NonZero,
                lut,
                map,
              },
              None => DrawJob::Solid {
                key: stroke_key,
                contours: Vec::new(),
                borrowed: None,
                rule: FillRule::NonZero,
                color: *color,
                opacity: *opacity,
              },
            },
            slice_points,
          ));
        }
        let contours = self.stroke_slice(slice, *hw, *cap, *join, *miter_limit, *dash_idx, *dash_offset, solo_skip_clip)?;
        match grad_info {
          Some((lut, src_key, map)) => DrawJob::Gradient {
            key: stroke_key,
            src_key,
            contours,
            borrowed: None,
            rule: FillRule::NonZero,
            lut,
            map,
          },
          None => DrawJob::Solid {
            key: stroke_key,
            contours,
            borrowed: None,
            rule: FillRule::NonZero,
            color: *color,
            opacity: *opacity,
          },
        }
      }
    };
    Ok((job, slice_points))
  }

  #[cold]
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn stroke_dashed_contour(
    &mut self,
    contour: &Contour,
    closed: bool,
    dash_idx: u32,
    dash_offset: f32,
    hw: f32,
    cap: crate::stroke::Cap,
    join: crate::stroke::Join,
    miter_limit: f32,
    target: &mut Vec<Contour>,
  ) -> Result<()> {
    let dashed = {
      let pat = self.scratch.pending_dashes.get(dash_idx as usize).map_or(&[][..], Vec::as_slice);
      crate::geometry::dash_polyline_bounded(&contour.points, &contour.anchors, closed, pat, dash_offset, &self.scratch.budget)?
    };
    for (piece, piece_anchors) in dashed {
      stroke_polyline(
        &piece,
        &piece_anchors,
        false,
        hw,
        cap,
        join,
        miter_limit,
        &mut self.scratch.pts_pool,
        &mut self.scratch.stroke_segments,
        &mut self.scratch.stroke_anchors,
        target,
        false,
        &self.scratch.budget,
      )?;
    }
    Ok(())
  }

  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn stroke_slice(
    &mut self,
    slice: &[(Contour, bool)],
    hw: f32,
    cap: crate::stroke::Cap,
    join: crate::stroke::Join,
    miter_limit: f32,
    dash_idx: u32,
    dash_offset: f32,
    solo_skip_clip: Option<bool>,
  ) -> Result<Vec<Contour>> {
    let has_dashes = dash_idx != NO_SIDE_IDX && self.scratch.pending_dashes.get(dash_idx as usize).is_some_and(|p| !p.is_empty());
    let solo = slice.len() == 1 && !has_dashes;
    let mut contours: Vec<Contour> = Vec::new();
    let mut pieces: Vec<Contour> = Vec::new();
    for (contour, closed) in slice {
      let skip_clip = solo_skip_clip.unwrap_or_else(|| {
        let margin = hw * miter_limit.max(1.5);
        self.contour_clip_is_noop_inflated(contour, margin)
      });
      pieces.clear();
      {
        let target = if skip_clip { &mut contours } else { &mut pieces };
        if !has_dashes {
          stroke_polyline(
            &contour.points,
            &contour.anchors,
            *closed,
            hw,
            cap,
            join,
            miter_limit,
            &mut self.scratch.pts_pool,
            &mut self.scratch.stroke_segments,
            &mut self.scratch.stroke_anchors,
            target,
            solo,
            &self.scratch.budget,
          )?;
        } else {
          self.stroke_dashed_contour(contour, *closed, dash_idx, dash_offset, hw, cap, join, miter_limit, target)?;
        }
      }
      if !skip_clip {
        for p in pieces.drain(..) {
          let clipped = self.clip_all_owned(p)?;
          contours.push(clipped);
        }
      }
    }
    Ok(contours)
  }

  #[cfg(test)]
  pub(super) fn render_shape_jobs_cpu(&mut self, canvas: &mut Canvas<'_>, arena: &[(Contour, bool)], pending: &[PendingJob], mut record: Option<&mut Vec<ReplayJob>>) -> Result<()> {
    // Materialize AFTER all modifiers ran, execute in reverse. Fused:
    // materialize is pure per-job (the arena is immutable once the walk
    // finished), so each job's geometry is built, drawn, and freed before
    // the next — nothing forces all jobs' contours to coexist.
    for pj in pending.iter().rev() {
      let contours = match self.materialize(pj, arena, &|_| false)? {
        DrawJob::Solid {
          key,
          contours,
          borrowed,
          rule,
          color,
          opacity,
        } => {
          let geometry = borrowed.and_then(|index| arena.get(index).map(|(contour, _)| core::slice::from_ref(contour))).unwrap_or(&contours);
          canvas.fill::<false>(&mut self.scratch.cov_cache, key, geometry, rule, color, opacity);
          if let Some(rec) = record.as_deref_mut() {
            rec.push(ReplayJob::Solid { key, rule, color, opacity });
          }
          contours
        }
        DrawJob::Gradient {
          key,
          src_key,
          contours,
          borrowed,
          rule,
          lut,
          map,
        } => {
          let geometry = borrowed.and_then(|index| arena.get(index).map(|(contour, _)| core::slice::from_ref(contour))).unwrap_or(&contours);
          canvas.fill_gradient::<false>(&mut self.scratch.cov_cache, key, src_key, geometry, rule, &lut, &map);
          if let Some(rec) = record.as_deref_mut() {
            rec.push(ReplayJob::Gradient {
              key,
              src_key,
              rule,
              lut: lut.clone(),
              map: map.clone(),
            });
          }
          contours
        }
      };
      for c in contours {
        self.scratch.put_pts(c.points);
      }
    }
    Ok(())
  }

  /// Replays a static layer's recorded paints straight from the coverage
  /// cache. Returns false (touching nothing) if any needed cache entry
  /// was evicted — the caller then takes the normal path.
  #[cfg(test)]
  pub(super) fn replay_jobs(&mut self, canvas: &mut Canvas<'_>, jobs: &[ReplayJob]) -> bool {
    let all_present = jobs.iter().all(|j| match j {
      ReplayJob::Solid { key, .. } => self.scratch.cov_cache.contains(*key),
      ReplayJob::Gradient { key, src_key, .. } => self.scratch.cov_cache.contains(*src_key) || self.scratch.cov_cache.contains(*key),
    });
    if !all_present {
      return false;
    }
    self.scratch.cov_cache.pinned = true;
    for j in jobs {
      match j {
        ReplayJob::Solid { key, rule, color, opacity } => {
          canvas.fill::<false>(&mut self.scratch.cov_cache, *key, &[], *rule, *color, *opacity);
        }
        ReplayJob::Gradient { key, src_key, rule, lut, map } => {
          canvas.fill_gradient::<false>(&mut self.scratch.cov_cache, *key, *src_key, &[], *rule, lut, map);
        }
      }
    }
    self.scratch.cov_cache.pinned = false;
    self.scratch.cov_cache.rotate_if_needed();
    true
  }

  #[cfg(test)]
  pub(crate) fn materialize(&mut self, pj: &PendingJob, arena: &[(Contour, bool)], retained: &impl Fn(u128) -> bool) -> Result<DrawJob> {
    let slice = arena.get(pj.start..pj.end.min(arena.len())).unwrap_or(&[]);
    let slice_points = slice.iter().fold(0usize, |n, (c, _)| n.saturating_add(c.points.len()));
    self.scratch.budget.points(slice_points)?;
    Ok(match &pj.paint {
      PendingPaint::Solid { rule, color, opacity } => {
        let key = self.fill_key(slice, *rule);
        let hit = retained(key);
        let borrowed = (!hit && slice.len() == 1 && self.clip_is_noop(&slice[0].0)).then_some(pj.start);
        DrawJob::Solid {
          key,
          contours: if hit || borrowed.is_some() {
            Vec::new() // hit: coverage replays, geometry unneeded
          } else {
            let mut v = Vec::with_capacity(slice.len());
            for (c, _) in slice {
              let copy = self.pooled_copy(c);
              v.push(self.clip_all_owned(copy)?);
            }
            v
          },
          borrowed,
          rule: *rule,
          color: *color,
          opacity: *opacity,
        }
      }
      PendingPaint::Gradient { rule, grad_idx } => {
        let key = self.fill_key(slice, *rule);
        let (lut, lut_id, map) = &self.scratch.pending_gradients[*grad_idx as usize];
        let src_key = Self::src_key_of(key, *lut_id, map);
        let lut_c = lut.clone();
        let map_c = map.clone();
        let hit = retained(key);
        let borrowed = (!hit && slice.len() == 1 && self.clip_is_noop(&slice[0].0)).then_some(pj.start);
        DrawJob::Gradient {
          key,
          src_key,
          contours: if hit || borrowed.is_some() {
            Vec::new()
          } else {
            let mut v = Vec::with_capacity(slice.len());
            for (c, _) in slice {
              let copy = self.pooled_copy(c);
              v.push(self.clip_all_owned(copy)?);
            }
            v
          },
          borrowed,
          rule: *rule,
          lut: lut_c,
          map: map_c,
        }
      }
      PendingPaint::Stroke {
        color,
        grad_idx,
        opacity,
        hw,
        cap,
        join,
        miter_limit,
        dash_idx,
        dash_offset,
      } => {
        let pattern: &[f32] = if *dash_idx == NO_SIDE_IDX {
          &[]
        } else {
          self.scratch.pending_dashes.get(*dash_idx as usize).map_or(&[], Vec::as_slice)
        };
        let stroke_key = self.stroke_key(slice, *hw, *cap, *join, *miter_limit, pattern, *dash_offset);
        let grad_info = if *grad_idx == NO_SIDE_IDX {
          None
        } else {
          let (lut, lut_id, map) = &self.scratch.pending_gradients[*grad_idx as usize];
          Some((lut.clone(), Self::src_key_of(stroke_key, *lut_id, map), map.clone()))
        };
        let hit = retained(stroke_key);
        if hit {
          // Hit: coverage replays from the cache — skip dashing,
          // stroking and clipping wholesale (measured 12-13% of
          // 64px frames spent stroking geometry whose coverage
          // was already cached).
          return Ok(match grad_info {
            Some((lut, src_key, map)) => DrawJob::Gradient {
              key: stroke_key,
              src_key,
              contours: Vec::new(),
              borrowed: None,
              rule: FillRule::NonZero,
              lut,
              map,
            },
            None => DrawJob::Solid {
              key: stroke_key,
              contours: Vec::new(),
              borrowed: None,
              rule: FillRule::NonZero,
              color: *color,
              opacity: *opacity,
            },
          });
        }
        let has_dashes = !pattern.is_empty();
        let solo = slice.len() == 1 && !has_dashes;
        let mut contours: Vec<Contour> = Vec::new();
        let mut pieces: Vec<Contour> = Vec::new();
        for (contour, closed) in slice {
          let margin = hw * miter_limit.max(1.5);
          let skip_clip = self.contour_clip_is_noop_inflated(contour, margin);
          pieces.clear();
          {
            let target = if skip_clip { &mut contours } else { &mut pieces };
            if !has_dashes {
              stroke_polyline(
                &contour.points,
                &contour.anchors,
                *closed,
                *hw,
                *cap,
                *join,
                *miter_limit,
                &mut self.scratch.pts_pool,
                &mut self.scratch.stroke_segments,
                &mut self.scratch.stroke_anchors,
                target,
                solo,
                &self.scratch.budget,
              )?;
            } else {
              let dashed = {
                let pat = self.scratch.pending_dashes.get(*dash_idx as usize).map_or(&[][..], Vec::as_slice);
                crate::geometry::dash_polyline_bounded(&contour.points, &contour.anchors, *closed, pat, *dash_offset, &self.scratch.budget)?
              };
              for (piece, piece_anchors) in dashed {
                stroke_polyline(
                  &piece,
                  &piece_anchors,
                  false,
                  *hw,
                  *cap,
                  *join,
                  *miter_limit,
                  &mut self.scratch.pts_pool,
                  &mut self.scratch.stroke_segments,
                  &mut self.scratch.stroke_anchors,
                  target,
                  false,
                  &self.scratch.budget,
                )?;
              }
            }
          }
          if !skip_clip {
            for p in pieces.drain(..) {
              let clipped = self.clip_all_owned(p)?;
              contours.push(clipped);
            }
          }
        }
        match grad_info {
          Some((lut, src_key, map)) => DrawJob::Gradient {
            key: stroke_key,
            src_key,
            contours,
            borrowed: None,
            rule: FillRule::NonZero,
            lut,
            map,
          },
          None => DrawJob::Solid {
            key: stroke_key,
            contours,
            borrowed: None,
            rule: FillRule::NonZero,
            color: *color,
            opacity: *opacity,
          },
        }
      }
    })
  }

  #[inline]
  fn flatten_and_push_path(&mut self, data: &crate::model::PathData, m: &Mat2x3, closed: bool, scope_need_anchors: bool, arena: &mut Vec<(Contour, bool)>) -> Result<()> {
    let reserved = self.scratch.budget.path(data, m, self.curve_tolerance)?;
    let contour = self.scratch.take_contour();
    let contour = if scope_need_anchors {
      flatten_path_reusing_opt::<true>(data, m, self.curve_tolerance, contour)
    } else {
      flatten_path_reusing_opt::<false>(data, m, self.curve_tolerance, contour)
    };
    self.scratch.budget.finish_expansion(reserved, contour.points.len());
    arena.push((contour, closed));
    Ok(())
  }

  #[cold]
  #[inline(never)]
  fn walk_polystar(&mut self, ps: &crate::model::PolystarShape, m: &Mat2x3, scope_need_anchors: bool, arena: &mut Vec<(Contour, bool)>) -> Result<()> {
    let points = ps.points.eval(self.frame);
    if !points.is_finite() || points.abs() > crate::Limits::default().max_polystar_points {
      return Err(crate::Error::LimitExceeded(crate::Limit::PolystarPoints));
    }
    let data = polystar_path(
      ps.star,
      ps.reversed,
      points,
      ps.position.eval(self.frame),
      ps.rotation.eval(self.frame),
      ps.inner_radius.eval(self.frame),
      ps.outer_radius.eval(self.frame),
      ps.inner_roundness.eval(self.frame),
      ps.outer_roundness.eval(self.frame),
    );
    self.flatten_and_push_path(&data, m, true, scope_need_anchors, arena)
  }

  #[cold]
  #[inline(never)]
  fn walk_round_corners(&mut self, rc: &crate::model::RoundCorners, m: &Mat2x3, scope_start: usize, arena: &mut [(Contour, bool)]) -> Result<()> {
    let radius = rc.radius.eval(self.frame);
    let det = (m.a * m.d - m.b * m.c).abs();
    let radius = radius * det.sqrt();
    if radius > 0.0 {
      if let Some(range) = arena.get_mut(scope_start..) {
        for (contour, closed) in range {
          self.scratch.budget.points(contour.points.len().saturating_mul(4).saturating_add(4))?;
          *contour = round_polyline_corners(contour, *closed, radius);
        }
      }
    }
    Ok(())
  }

  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn walk_repeater(
    &mut self,
    rp: &crate::model::Repeater,
    shapes: &[Shape],
    shape_idx: usize,
    m: Mat2x3,
    scope_start: usize,
    jobs_start: usize,
    arena: &mut Vec<(Contour, bool)>,
    pending: &mut Vec<PendingJob>,
  ) -> Result<()> {
    let copies = rp.copies.eval(self.frame);
    if !copies.is_finite() || copies > crate::Limits::default().max_repeater_copies {
      return Err(crate::Error::LimitExceeded(crate::Limit::RepeaterCopies));
    }
    let copies = copies.max(0.0) as usize;
    let has_later_non_repeater = shapes.get(shape_idx + 1..).is_some_and(|rest| rest.iter().any(|s| !matches!(s, Shape::Repeater(_))));
    if copies <= 1 || (!has_later_non_repeater && self.is_identity_opaque_repeater(rp, pending, jobs_start)) {
      return Ok(());
    }
    let base_contours = arena.len() - scope_start;
    let points = arena.iter().skip(scope_start).fold(0usize, |n, (c, _)| n.saturating_add(c.points.len().max(c.anchors.len())));
    self.scratch.budget.points(points.saturating_mul(copies))?;
    self.scratch.budget.points(base_contours.saturating_mul(copies).saturating_mul(8))?;
    let base_jobs = pending.len().saturating_sub(jobs_start);
    if jobs_start.saturating_add(base_jobs.saturating_mul(copies)) > crate::Limits::default().max_paints_per_layer {
      return Err(crate::Error::LimitExceeded(crate::Limit::PaintsPerLayer));
    }
    self.apply_repeater(rp, m, arena, pending, scope_start, jobs_start);
    Ok(())
  }

  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn eval_pending_gradient(
    &mut self,
    m: &Mat2x3,
    kind: GradientKind,
    start: &crate::property::Property<Vec2>,
    end: &crate::property::Property<Vec2>,
    stops: &crate::property::Property<FloatList>,
    color_count: usize,
    highlight_len: &crate::property::Property<f32>,
    highlight_angle: &crate::property::Property<f32>,
    paint_opacity: f32,
  ) -> Result<u32> {
    let start_p = start.eval(self.frame);
    let end_p = end.eval(self.frame);
    let inv = m.tangent_at(start_p).inverse();
    let lut_res = if let Some(stops) = stops.as_static() {
      self.scratch.lut_for(stops, color_count, paint_opacity)
    } else {
      let mut float_buf = core::mem::take(&mut self.scratch.float_buf);
      let s = stops.eval_ref(self.frame, &mut float_buf, lerp_float_list_into);
      let r = self.scratch.lut_for(s, color_count, paint_opacity);
      if float_buf.0.capacity() <= 4096 {
        self.scratch.float_buf = float_buf;
      }
      r
    };
    let (lut, lut_id) = lut_res?;
    let map = match kind {
      GradientKind::Linear => linear_map(start_p, end_p, inv),
      GradientKind::Radial => radial_map(start_p, end_p, inv, highlight_len.eval(self.frame), highlight_angle.eval(self.frame)),
    };
    let grad_idx = self.scratch.pending_gradients.len() as u32;
    self.scratch.pending_gradients.push((lut, lut_id, map));
    Ok(grad_idx)
  }

  #[inline(never)]
  fn push_dash_pattern(&mut self, dashes: &[DashElement], scale: f32) -> (u32, f32) {
    let (pattern, dash_offset) = self.dash_pattern(dashes, scale);
    if pattern.is_empty() {
      (NO_SIDE_IDX, dash_offset)
    } else {
      let idx = self.scratch.pending_dashes.len() as u32;
      self.scratch.pending_dashes.push(pattern);
      (idx, dash_offset)
    }
  }

  #[inline(never)]
  fn walk_gradient_stroke(
    &mut self,
    gs: &crate::model::GradientStroke,
    m: &Mat2x3,
    opacity: f32,
    scope_start: usize,
    arena_len: usize,
    pending: &mut Vec<PendingJob>,
  ) -> Result<()> {
    if arena_len == scope_start {
      return Ok(());
    }
    let stroke_opacity = (gs.opacity.eval(self.frame) / 100.0).clamp(0.0, 1.0);
    let paint_opacity = opacity * stroke_opacity;
    if opacity_byte(paint_opacity) == 0 {
      return Ok(());
    }
    let width = gs.width.eval(self.frame);
    let scale = stroke_scale(m);
    let hw = 0.5 * width * scale;
    if hw <= 0.0 || !hw.is_finite() {
      return Ok(());
    }
    let grad_idx = self.eval_pending_gradient(m, gs.kind, &gs.start, &gs.end, &gs.stops, gs.color_count, &gs.highlight_len, &gs.highlight_angle, paint_opacity)?;
    let (dash_idx, dash_offset) = if gs.dashes.len() <= 1 {
      (NO_SIDE_IDX, 0.0)
    } else {
      self.push_dash_pattern(&gs.dashes, scale)
    };
    pending.push(PendingJob {
      paint: PendingPaint::Stroke {
        color: Color::BLACK,
        grad_idx,
        opacity: paint_opacity,
        hw,
        cap: gs.cap,
        join: gs.join,
        miter_limit: gs.miter_limit,
        dash_idx,
        dash_offset,
      },
      start: scope_start,
      end: arena_len,
    });
    Ok(())
  }

  /// Forward pass. Geometry goes into `arena` (device space, unclipped);
  /// paints record their scope's arena range; trims mutate the arena
  /// range of their scope eagerly.
  #[allow(clippy::too_many_arguments)]
  fn walk(&mut self, shapes: &[Shape], m: Mat2x3, opacity: f32, depth: usize, scope_need_anchors: bool, arena: &mut Vec<(Contour, bool)>, pending: &mut Vec<PendingJob>) -> Result<()> {
    if depth > MAX_RENDER_DEPTH {
      return Err(crate::Error::LimitExceeded(crate::Limit::NestingDepth));
    }
    let scope_start = arena.len();
    let jobs_start = pending.len();
    let max_paints = crate::Limits::default().max_paints_per_layer;
    let max_shapes = crate::Limits::default().max_shapes_per_layer;
    for (shape_idx, shape) in shapes.iter().enumerate() {
      if pending.len() >= max_paints || arena.len() >= max_shapes {
        return Err(crate::Error::LimitExceeded(crate::Limit::RenderGeometry));
      }
      match shape {
        Shape::Group(g) => {
          let child_anchors = scope_need_anchors || g.has_anchor_consumer;
          if g.transform.is_static_identity {
            self.walk(&g.shapes, m, opacity, depth + 1, child_anchors, arena, pending)?;
          } else {
            let (gm, gop) = transform_at(&g.transform, self.frame);
            let child_m = m.concat(gm);
            self.walk(&g.shapes, child_m, opacity * gop, depth + 1, child_anchors, arena, pending)?;
          }
        }
        Shape::Path(p) => {
          if let Some(data) = p.path.as_static() {
            self.flatten_and_push_path(data, &m, data.closed, scope_need_anchors, arena)?;
          } else {
            let mut path_buf = core::mem::take(&mut self.scratch.path_buf);
            let data = p.path.eval_ref(self.frame, &mut path_buf, lerp_path_data_into);
            let res = self.flatten_and_push_path(data, &m, data.closed, scope_need_anchors, arena);
            if path_buf.vertices.capacity() <= 4096 && path_buf.in_tangents.capacity() <= 4096 && path_buf.out_tangents.capacity() <= 4096 {
              self.scratch.path_buf = path_buf;
            }
            res?;
          }
        }
        Shape::Rect(r) => {
          let pos = r.position.eval(self.frame);
          let size = r.size.eval(self.frame);
          let radius = r.radius.eval(self.frame);
          self.scratch.budget.points(if radius <= 0.0 { 4 } else { 1024 })?;
          let contour = self.scratch.take_contour();
          let contour = if scope_need_anchors {
            rect_contour_reusing::<true>(pos, size, radius, r.reversed, &m, self.curve_tolerance, contour)
          } else {
            rect_contour_reusing::<false>(pos, size, radius, r.reversed, &m, self.curve_tolerance, contour)
          };
          arena.push((contour, true));
        }
        Shape::Ellipse(e) => {
          let pos = e.position.eval(self.frame);
          let size = e.size.eval(self.frame);
          self.scratch.budget.points(512)?;
          let contour = self.scratch.take_contour();
          let contour = if scope_need_anchors {
            ellipse_contour_reusing::<true>(pos, size, e.reversed, &m, self.curve_tolerance, contour)
          } else {
            ellipse_contour_reusing::<false>(pos, size, e.reversed, &m, self.curve_tolerance, contour)
          };
          arena.push((contour, true));
        }
        Shape::Polystar(ps) => {
          self.walk_polystar(ps, &m, scope_need_anchors, arena)?;
        }
        Shape::RoundCorners(rc) => {
          self.walk_round_corners(rc, &m, scope_start, arena)?;
        }
        Shape::Trim(tr) => {
          self.apply_trim(tr, arena, pending, scope_start)?;
        }
        Shape::Repeater(rp) => {
          self.walk_repeater(rp, shapes, shape_idx, m, scope_start, jobs_start, arena, pending)?;
        }
        Shape::Fill(f) => {
          if arena.len() == scope_start {
            continue;
          }
          let color = self.color_override.unwrap_or_else(|| f.color.eval(self.frame));
          let fill_opacity = (f.opacity.eval(self.frame) / 100.0).clamp(0.0, 1.0);
          let paint_opacity = opacity * fill_opacity;
          if opacity_byte(color.a * paint_opacity) == 0 {
            continue;
          }
          pending.push(PendingJob {
            paint: PendingPaint::Solid {
              rule: f.rule,
              color,
              opacity: paint_opacity,
            },
            start: scope_start,
            end: arena.len(),
          });
        }
        Shape::GradientFill(gf) => {
          if arena.len() == scope_start {
            continue;
          }
          let fill_opacity = (gf.opacity.eval(self.frame) / 100.0).clamp(0.0, 1.0);
          let paint_opacity = opacity * fill_opacity;
          if opacity_byte(paint_opacity) == 0 {
            continue;
          }
          let grad_idx = self.eval_pending_gradient(&m, gf.kind, &gf.start, &gf.end, &gf.stops, gf.color_count, &gf.highlight_len, &gf.highlight_angle, paint_opacity)?;
          pending.push(PendingJob {
            paint: PendingPaint::Gradient { rule: gf.rule, grad_idx },
            start: scope_start,
            end: arena.len(),
          });
        }
        Shape::Stroke(st) => {
          if arena.len() == scope_start {
            continue;
          }
          let stroke_opacity = (st.opacity.eval(self.frame) / 100.0).clamp(0.0, 1.0);
          let paint_opacity = opacity * stroke_opacity;
          let color = self.color_override.unwrap_or_else(|| st.color.eval(self.frame));
          if opacity_byte(color.a * paint_opacity) == 0 {
            continue;
          }
          let width = st.width.eval(self.frame);
          let scale = stroke_scale(&m);
          let hw = 0.5 * width * scale;
          if hw <= 0.0 || !hw.is_finite() {
            continue;
          }
          let (dash_idx, dash_offset) = if st.dashes.len() <= 1 {
            (NO_SIDE_IDX, 0.0)
          } else {
            self.push_dash_pattern(&st.dashes, scale)
          };
          pending.push(PendingJob {
            paint: PendingPaint::Stroke {
              color,
              grad_idx: NO_SIDE_IDX,
              opacity: paint_opacity,
              hw,
              cap: st.cap,
              join: st.join,
              miter_limit: st.miter_limit,
              dash_idx,
              dash_offset,
            },
            start: scope_start,
            end: arena.len(),
          });
        }
        Shape::GradientStroke(gs) => {
          self.walk_gradient_stroke(gs, &m, opacity, scope_start, arena.len(), pending)?;
        }
      }
    }
    if pending.len() > crate::Limits::default().max_paints_per_layer || arena.len() > crate::Limits::default().max_shapes_per_layer {
      return Err(crate::Error::LimitExceeded(crate::Limit::RenderGeometry));
    }
    let _ = jobs_start;
    Ok(())
  }

  /// Dash array, rlottie semantics (model::Dash::getDashInfo): values are
  /// consumed POSITIONALLY in file order — the `n` role tags are ignored —
  /// and the LAST value is the offset. An even-length list gets rlottie's
  /// fixup first: the last value moves to the end as the offset and the
  /// second-to-last is duplicated into its place as a synthesized gap
  /// ([d,g] → dash=d, gap=d, offset=g — NOT period d+g).
  fn dash_pattern(&self, dashes: &[DashElement], scale: f32) -> (Vec<f32>, f32) {
    if dashes.len() <= 1 {
      return (Vec::new(), 0.0);
    }
    let mut raw: Vec<f32> = dashes.iter().map(|d| d.value.eval(self.frame) * scale).collect();
    if raw.len() % 2 == 0 {
      let last = raw.last().copied().unwrap_or(0.0);
      let prev = raw.get(raw.len() - 2).copied().unwrap_or(0.0);
      if let Some(slot) = raw.last_mut() {
        *slot = prev; // duplicate previous dash as the missing gap
      }
      raw.push(last); // original last value becomes the offset
    }
    let offset = raw.pop().unwrap_or(0.0);
    for v in raw.iter_mut() {
      *v = v.max(0.0);
    }
    // AE "draw the dash even if dash value is 0" quirk: rlottie
    // (lottieitem.cpp LOTStrokeItem::updateRenderNode) forces the first
    // dash length to 0.1 when it is zero, AFTER scaling. This flips
    // VDasher's mNoLength false so a zero-dash/zero-gap array (`[d:0,o:0]`,
    // e.g. ShibaInu's heart outlines) reaches the `mNoGap → return solid
    // path` branch and renders as a SOLID stroke rather than nothing.
    if let Some(first) = raw.first_mut() {
      if first.abs() < 1e-6 {
        *first = 0.1;
      }
    }
    (raw, offset)
  }

  /// True when a repeater places every copy on the exact same pixels at 100%
  /// opacity and every prior paint in scope is fully opaque, making repeated
  /// copies visually redundant.
  fn is_identity_opaque_repeater(&self, rp: &crate::model::Repeater, pending: &[PendingJob], jobs_start: usize) -> bool {
    let Some(scope_jobs) = pending.get(jobs_start..) else {
      return false;
    };
    if scope_jobs.is_empty() {
      return false;
    }
    let so = (rp.start_opacity.eval(self.frame) / 100.0).clamp(0.0, 1.0);
    let eo = (rp.end_opacity.eval(self.frame) / 100.0).clamp(0.0, 1.0);
    if so < 1.0 || eo < 1.0 {
      return false;
    }
    let rp_pos = rp.transform.position.eval(self.frame);
    let rp_scale = rp.transform.scale.eval(self.frame);
    let rp_rot = rp.transform.rotation.eval(self.frame);
    if rp_pos.x != 0.0 || rp_pos.y != 0.0 || rp_rot != 0.0 || rp_scale.x != 100.0 || rp_scale.y != 100.0 {
      return false;
    }
    scope_jobs.iter().all(|pj| match &pj.paint {
      PendingPaint::Solid { color, opacity, .. } => opacity_byte(color.a * *opacity) == 255,
      PendingPaint::Stroke {
        color,
        grad_idx,
        opacity,
        ..
      } if *grad_idx == NO_SIDE_IDX => opacity_byte(color.a * *opacity) == 255,
      PendingPaint::Gradient { .. } | PendingPaint::Stroke { .. } => false,
    })
  }

  /// Repeater: replaces this scope's geometry with transformed copies and
  /// duplicates this scope's earlier paints per copy.
  fn apply_repeater(&self, rp: &crate::model::Repeater, m: Mat2x3, arena: &mut Vec<(Contour, bool)>, pending: &mut Vec<PendingJob>, scope_start: usize, jobs_start: usize) {
    let copies = rp.copies.eval(self.frame).clamp(0.0, 64.0) as usize;
    if copies <= 1 {
      return;
    }
    let offset = rp.offset.eval(self.frame);
    let so = (rp.start_opacity.eval(self.frame) / 100.0).clamp(0.0, 1.0);
    let eo = (rp.end_opacity.eval(self.frame) / 100.0).clamp(0.0, 1.0);
    // rlottie builds each copy's matrix PARAMETRICALLY with multiplier
    // mult = offset + i (LOTRepeaterTransform::matrix): position and
    // rotation scale linearly, scale is raised to the mult power, the
    // anchor applies once. A matrix power step^k is NOT the same once
    // rotation is nonzero (it spirals; the reference draws a row).
    let rp_anchor = rp.transform.anchor.eval(self.frame);
    let rp_pos = rp.transform.position.eval(self.frame);
    let rp_scale = rp.transform.scale.eval(self.frame);
    let rp_rot = rp.transform.rotation.eval(self.frame);
    let m_inv = m.inverse();
    // Drain the base scope instead of clearing it in place so stacked
    // repeaters do not exponentially clone empty zombie contours and
    // disarmed paint jobs.
    let base_arena: Vec<(Contour, bool)> = arena.drain(scope_start..).collect();
    let base_jobs: Vec<PendingJob> = pending.drain(jobs_start..).collect();
    if base_arena.is_empty() && base_jobs.is_empty() {
      return;
    }
    for i in 0..copies {
      let mult = offset + i as f32;
      let t_local = Mat2x3::translate(rp_pos.x * mult, rp_pos.y * mult)
        .concat(Mat2x3::translate(rp_anchor.x, rp_anchor.y))
        .concat(Mat2x3::scale((rp_scale.x / 100.0).powf(mult), (rp_scale.y / 100.0).powf(mult)))
        .concat(Mat2x3::rotate(rp_rot * mult))
        .concat(Mat2x3::translate(-rp_anchor.x, -rp_anchor.y));
      let t_dev = m.concat(t_local).concat(m_inv);
      let alpha = if copies > 1 { so + (eo - so) * (i as f32 / (copies - 1) as f32) } else { so };
      let block_start = arena.len();
      let shift = block_start - scope_start;
      let is_affine = t_dev.is_affine();
      for (c, cl) in &base_arena {
        let points = if is_affine {
          #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
          {
            crate::geometry::transform_points_affine_wasm(&c.points, &t_dev)
          }
          #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
          {
            let mut pts = Vec::with_capacity(c.points.len());
            for p in &c.points {
              pts.push(Vec2::new(t_dev.a * p.x + t_dev.c * p.y + t_dev.tx, t_dev.b * p.x + t_dev.d * p.y + t_dev.ty));
            }
            pts
          }
        } else {
          transform_points_projective(&c.points, &t_dev)
        };
        let contour = Contour {
          points,
          anchors: c.anchors.clone(),
          // Repeater copies carry an extra device-space
          // conjugated transform; the flatten matrix no
          // longer describes them (device measure).
          inv_lin: None,
        };
        arena.push((contour, *cl));
      }
      for orig in &base_jobs {
        let np = clone_paint(&orig.paint, alpha);
        pending.push(PendingJob {
          paint: np,
          start: orig.start + shift,
          end: if orig.end == usize::MAX { usize::MAX } else { orig.end + shift },
        });
      }
    }
  }

  #[inline(never)]
  fn apply_trim(&self, tr: &crate::model::Trim, arena: &mut Vec<(Contour, bool)>, pending: &mut Vec<PendingJob>, scope_start: usize) -> Result<()> {
    let start_pct = tr.start.eval(self.frame) / 100.0;
    let end_pct = tr.end.eval(self.frame) / 100.0;
    // rlottie LOTTrimData::segment() (lottiemodel.h): offset is
    // fmod(deg,360)/360 and a window pushed past the path end WRAPS,
    // yielding TWO ranges — a "loop" segment with ss > ee.
    let offset = (tr.offset.eval(self.frame) % 360.0) / 360.0;
    let diff = (start_pct - end_pct).abs();
    if diff <= 1e-6 {
      if let Some(geoms) = arena.get_mut(scope_start..) {
        for (c, _) in geoms {
          c.points.clear();
          c.anchors.clear();
        }
      }
      return Ok(());
    }
    if diff >= 1.0 - 1e-6 {
      return Ok(()); // full path
    }
    let points = arena.iter().skip(scope_start).fold(0usize, |n, (c, _)| n.saturating_add(c.points.len()));
    self.scratch.budget.points(points.saturating_mul(2).saturating_add(arena.len().saturating_mul(4)))?;
    let s = start_pct + offset;
    let e = end_pct + offset;
    let noloop = |a: f32, b: f32| (a.min(b), a.max(b));
    let loopf = |a: f32, b: f32| (a.max(b), a.min(b)); // ss > ee marks wrap
    let (ss, ee) = if offset >= 0.0 {
      if s <= 1.0 && e <= 1.0 {
        noloop(s, e)
      } else if s > 1.0 && e > 1.0 {
        noloop(s - 1.0, e - 1.0)
      } else if s > 1.0 {
        loopf(s - 1.0, e)
      } else {
        loopf(s, e - 1.0)
      }
    } else if s >= 0.0 && e >= 0.0 {
      noloop(s, e)
    } else if s < 0.0 && e < 0.0 {
      noloop(1.0 + s, 1.0 + e)
    } else if s < 0.0 {
      loopf(1.0 + s, e)
    } else {
      loopf(s, 1.0 + e)
    };
    let ranges: [(f32, f32); 2] = if ss <= ee { [(ss, ee), (0.0, 0.0)] } else { [(0.0, ee), (ss, 1.0)] };
    let range_count = if ss <= ee { 1 } else { 2 };

    let max_shapes = crate::Limits::default().max_shapes_per_layer;
    let base: Vec<(Contour, bool)> = arena.drain(scope_start..).collect();
    let mut index_map: Vec<usize> = Vec::with_capacity(base.len().saturating_add(1));
    let mut split_occurred = false;

    match tr.mode {
      TrimMode::Simultaneous => {
        for (mut contour, closed) in base {
          index_map.push(arena.len());
          let total = polyline_length(&contour.points, closed, contour.inv_lin);
          if !total.is_finite() {
            return Err(crate::Error::LimitExceeded(crate::Limit::PathCoordinate));
          }
          if closed && range_count == 2 {
            let (pts, anc) = extract_by_length(&contour.points, &contour.anchors, true, ss * total, (1.0 + ee) * total, contour.inv_lin);
            contour.points = pts;
            contour.anchors = anc;
            arena.push((contour, false));
            continue;
          }
          let mut segs = [(0.0f32, 0.0f32); 2];
          let mut n_segs = 0usize;
          for &(lo, hi) in ranges.iter().take(range_count) {
            if hi > lo + 1e-6 {
              segs[n_segs] = (lo * total, hi * total);
              n_segs += 1;
            }
          }
          push_trimmed_contour(contour, closed, &segs[..n_segs], max_shapes, arena, &mut split_occurred)?;
        }
      }
      TrimMode::Individual => {
        let totals: Vec<f32> = base.iter().map(|(c, cl)| polyline_length(&c.points, *cl, c.inv_lin)).collect();
        let grand: f32 = totals.iter().sum();
        if !grand.is_finite() {
          return Err(crate::Error::LimitExceeded(crate::Limit::PathCoordinate));
        }
        if grand <= 1e-6 {
          arena.extend(base);
          return Ok(());
        }
        let mut acc = 0.0f32;
        for (ti, (contour, closed)) in base.into_iter().enumerate() {
          index_map.push(arena.len());
          let total = totals.get(ti).copied().unwrap_or(0.0);
          let mut segs = [(0.0f32, 0.0f32); 2];
          let mut n_segs = 0usize;
          for &(lo, hi) in ranges.iter().take(range_count) {
            let c0 = (lo * grand - acc).clamp(0.0, total);
            let c1 = (hi * grand - acc).clamp(0.0, total);
            if c1 > c0 + 1e-6 {
              segs[n_segs] = (c0, c1);
              n_segs += 1;
            }
          }
          push_trimmed_contour(contour, closed, &segs[..n_segs], max_shapes, arena, &mut split_occurred)?;
          acc += total;
        }
      }
    }
    index_map.push(arena.len());
    if split_occurred {
      let new_end = arena.len();
      for pj in pending.iter_mut() {
        if pj.start >= scope_start {
          pj.start = index_map.get(pj.start - scope_start).copied().unwrap_or(new_end);
        }
        if pj.end != usize::MAX && pj.end >= scope_start {
          pj.end = index_map.get(pj.end - scope_start).copied().unwrap_or(new_end);
        }
      }
    }
    Ok(())
  }

  /// True when clipping is a bit-exact no-op for this contour: its bbox
  /// is inside the viewport AND inside every precomp clip quad (all under
  /// the clippers' own non-strict inside tests, so the Sutherland–Hodgman
  /// passes would return the polygon unchanged). Measured: on precomp-
  /// heavy files 100% of clip calls were fully inside — this one bbox
  /// pass replaces `1 + |clip|` full S-H passes and their allocations.
  #[cfg(test)]
  fn clip_is_noop(&self, c: &Contour) -> bool {
    if self.unbounded {
      return true;
    }
    match contour_bbox_finite(&c.points) {
      BboxResult::Empty => true,
      BboxResult::NonFinite => false,
      BboxResult::Bounds(x0, y0, x1, y1) => {
        let wf = self.width as f32;
        let hf = self.height as f32;
        x0 >= 0.0 && y0 >= 0.0 && x1 <= wf && y1 <= hf && self.clip.iter().all(|q| quad_contains_box(q, x0, y0, x1, y1))
      }
    }
  }

  /// Hash of everything besides the paint's own geometry that determines
  /// coverage: canvas dims + the precomp clip-quad stack.
  pub(super) fn clip_sig(&self) -> Hasher128 {
    let mut h = Hasher128::new();
    h.mix(self.width as u32);
    h.mix(self.height as u32);
    h.mix(u32::from(self.antialias));
    for q in self.clip.iter() {
      for p in q {
        h.mix(p.x.to_bits());
        h.mix(p.y.to_bits());
      }
    }
    h
  }

  /// Source-level coverage key for a fill: exact bits of the UNclipped
  /// arena geometry + rule + clip signature. Coverage is a deterministic
  /// function of these, so a hit can skip snapshot+clip+raster wholesale.
  #[cfg(test)]
  pub(super) fn fill_key(&self, slice: &[(Contour, bool)], rule: FillRule) -> u128 {
    let h = self.clip_sig();
    self.fill_key_with_sig((h.h1, h.h2), slice, rule)
  }

  fn fill_key_with_sig(&self, clip_sig: (u64, u64), slice: &[(Contour, bool)], rule: FillRule) -> u128 {
    let mut h = Hasher128 { h1: clip_sig.0, h2: clip_sig.1 };
    h.mix(1); // paint kind tag: fill
    h.mix(match rule {
      FillRule::NonZero => 1,
      FillRule::EvenOdd => 2,
    });
    for (c, _) in slice {
      hash_points_only(&mut h, &c.points);
      h.mix(c.points.len() as u32);
    }
    h.finish()
  }

  /// Single-pass fused `fill_key` + SIMD `clip_is_noop` for a 1-contour fill.
  fn fill_key_single_and_clip_noop(&self, clip_sig: (u64, u64), c: &Contour, rule: FillRule) -> (u128, bool, BboxResult) {
    let mut h = Hasher128 { h1: clip_sig.0, h2: clip_sig.1 };
    h.mix(1); // paint kind tag: fill
    h.mix(match rule {
      FillRule::NonZero => 1,
      FillRule::EvenOdd => 2,
    });
    if self.unbounded {
      hash_points_only(&mut h, &c.points);
      h.mix(c.points.len() as u32);
      return (h.finish(), true, BboxResult::Empty);
    }
    let bbox = hash_points_and_bbox(&mut h, &c.points);
    h.mix(c.points.len() as u32);
    let clip_noop = match bbox {
      BboxResult::Empty => true,
      BboxResult::NonFinite => false,
      BboxResult::Bounds(x0, y0, x1, y1) => {
        let wf = self.width as f32;
        let hf = self.height as f32;
        x0 >= 0.0 && y0 >= 0.0 && x1 <= wf && y1 <= hf && self.clip.iter().all(|q| quad_contains_box(q, x0, y0, x1, y1))
      }
    };
    (h.finish(), clip_noop, bbox)
  }

  /// Source-plane key: coverage key + LUT id + gradient map bits.
  #[inline]
  fn src_key_of(key: u128, lut_id: u64, map: &GradientMap) -> u128 {
    let mut h = Hasher128::new();
    h.mix(3); // plane kind tag: gradient source
    h.mix_u64(key as u64);
    h.mix_u64((key >> 64) as u64);
    h.mix_u64(lut_id);
    h.mix_u64(map.content_hash());
    h.finish()
  }

  /// Source-level coverage key for a stroke: geometry (points + anchor
  /// flags + closed — all three feed the stroker) + every stroke
  /// parameter + clip signature.
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
  fn stroke_key(&self, slice: &[(Contour, bool)], hw: f32, cap: crate::stroke::Cap, join: crate::stroke::Join, miter_limit: f32, pattern: &[f32], dash_offset: f32) -> u128 {
    let h = self.clip_sig();
    self.stroke_key_with_sig((h.h1, h.h2), slice, hw, cap, join, miter_limit, pattern, dash_offset)
  }

  /// Single-pass fused `stroke_key` + SIMD inflated bbox check for a 1-contour stroke.
  #[allow(clippy::too_many_arguments)]
  fn stroke_key_single_and_clip_noop(
    &self,
    clip_sig: (u64, u64),
    c: &Contour,
    closed: bool,
    hw: f32,
    cap: crate::stroke::Cap,
    join: crate::stroke::Join,
    miter_limit: f32,
    pattern: &[f32],
    dash_offset: f32,
    margin: f32,
  ) -> (u128, bool) {
    let mut h = Hasher128 { h1: clip_sig.0, h2: clip_sig.1 };
    h.mix(2); // paint kind tag: stroke
    h.mix_u64(u64::from(hw.to_bits()) | (u64::from(miter_limit.to_bits()) << 32));
    h.mix(
      match cap {
        crate::stroke::Cap::Butt => 1,
        crate::stroke::Cap::Round => 2,
        crate::stroke::Cap::Square => 3,
      } | (match join {
        crate::stroke::Join::Miter => 1,
        crate::stroke::Join::Round => 2,
        crate::stroke::Join::Bevel => 3,
      } << 4),
    );
    for v in pattern {
      h.mix(v.to_bits());
    }
    h.mix_u64((pattern.len() as u64) | (u64::from(dash_offset.to_bits()) << 32));
    let bbox = if self.unbounded || !margin.is_finite() {
      hash_points_only(&mut h, &c.points);
      BboxResult::NonFinite
    } else {
      hash_points_and_bbox(&mut h, &c.points)
    };
    hash_anchors(&mut h, &c.anchors);
    h.mix_u64((c.anchors.len() as u64) | ((c.points.len() as u64) << 32));
    h.mix(u32::from(closed));
    let skip_clip = if self.unbounded {
      true
    } else if !margin.is_finite() {
      false
    } else {
      match bbox {
        BboxResult::Empty => true,
        BboxResult::NonFinite => false,
        BboxResult::Bounds(x0, y0, x1, y1) => {
          let wf = self.width as f32;
          let hf = self.height as f32;
          let (x0, y0, x1, y1) = (x0 - margin, y0 - margin, x1 + margin, y1 + margin);
          x0 >= 0.0 && y0 >= 0.0 && x1 <= wf && y1 <= hf && self.clip.iter().all(|q| quad_contains_box(q, x0, y0, x1, y1))
        }
      }
    };
    (h.finish(), skip_clip)
  }

  #[allow(clippy::too_many_arguments)]
  fn stroke_key_with_sig(
    &self,
    clip_sig: (u64, u64),
    slice: &[(Contour, bool)],
    hw: f32,
    cap: crate::stroke::Cap,
    join: crate::stroke::Join,
    miter_limit: f32,
    pattern: &[f32],
    dash_offset: f32,
  ) -> u128 {
    let mut h = Hasher128 { h1: clip_sig.0, h2: clip_sig.1 };
    h.mix(2); // paint kind tag: stroke
    h.mix_u64(u64::from(hw.to_bits()) | (u64::from(miter_limit.to_bits()) << 32));
    h.mix(
      match cap {
        crate::stroke::Cap::Butt => 1,
        crate::stroke::Cap::Round => 2,
        crate::stroke::Cap::Square => 3,
      } | (match join {
        crate::stroke::Join::Miter => 1,
        crate::stroke::Join::Round => 2,
        crate::stroke::Join::Bevel => 3,
      } << 4),
    );
    for v in pattern {
      h.mix(v.to_bits());
    }
    h.mix_u64((pattern.len() as u64) | (u64::from(dash_offset.to_bits()) << 32));
    for (c, closed) in slice {
      hash_points_only(&mut h, &c.points);
      hash_anchors(&mut h, &c.anchors);
      h.mix_u64((c.anchors.len() as u64) | ((c.points.len() as u64) << 32));
      h.mix(u32::from(*closed));
    }
    h.finish()
  }

  /// Copies a borrowed arena contour into a pooled buffer (anchors are
  /// not carried: nothing after materialization reads them).
  fn pooled_copy(&mut self, c: &Contour) -> Contour {
    let mut v = self.scratch.pts_pool.pop().unwrap_or_default();
    v.clear();
    v.extend_from_slice(&c.points);
    Contour {
      points: v,
      anchors: Vec::new(),
      inv_lin: None,
    }
  }

  /// clip_is_noop for a source polyline whose derived geometry may
  /// extend up to `margin` beyond it (stroke pieces): tests the inflated
  /// bbox against the same non-strict viewport + quad conditions.
  fn contour_clip_is_noop_inflated(&self, c: &Contour, margin: f32) -> bool {
    if self.unbounded {
      return true;
    }
    if !margin.is_finite() {
      return false;
    }
    match contour_bbox_finite(&c.points) {
      BboxResult::Empty => true,
      BboxResult::NonFinite => false,
      BboxResult::Bounds(x0, y0, x1, y1) => {
        let wf = self.width as f32;
        let hf = self.height as f32;
        let (x0, y0, x1, y1) = (x0 - margin, y0 - margin, x1 + margin, y1 + margin);
        x0 >= 0.0 && y0 >= 0.0 && x1 <= wf && y1 <= hf && self.clip.iter().all(|q| quad_contains_box(q, x0, y0, x1, y1))
      }
    }
  }

  #[cfg(test)]
  pub(super) fn clip_all(&self, c: &Contour) -> Result<Contour> {
    if self.clip_is_noop(c) {
      return Ok(c.clone());
    }
    let wf = self.width as f32;
    let hf = self.height as f32;
    let mut c = c.clone();
    for quad in self.clip.iter() {
      c = clip_to_quad(&c, quad, &self.scratch.budget)?;
    }
    clip_contour(&c, wf, hf, &self.scratch.budget)
  }

  /// clip_all for OWNED temporaries (stroke pieces): moves the contour
  /// through unchanged when nothing clips, skips individual precomp quads
  /// that already enclose the bbox, and skips viewport `clip_contour` when
  /// the contour stays strictly inside `[0..wf, 0..hf]`.
  #[inline(never)]
  fn clip_all_owned(&self, c: Contour) -> Result<Contour> {
    if self.unbounded {
      return Ok(c);
    }
    let bbox = contour_bbox_finite(&c.points);
    self.clip_all_owned_with_bbox(c, bbox)
  }

  fn clip_all_owned_with_bbox(&self, mut c: Contour, bbox: BboxResult) -> Result<Contour> {
    if self.unbounded {
      return Ok(c);
    }
    let wf = self.width as f32;
    let hf = self.height as f32;
    match bbox {
      BboxResult::Empty => Ok(c),
      BboxResult::Bounds(x0, y0, x1, y1) => {
        let in_viewport = x0 >= 0.0 && y0 >= 0.0 && x1 <= wf && y1 <= hf;
        if self.clip.is_empty() {
          return if in_viewport { Ok(c) } else { clip_contour(&c, wf, hf, &self.scratch.budget) };
        }
        let mut clipped_by_quad = false;
        for quad in self.clip.iter() {
          if !quad_contains_box(quad, x0, y0, x1, y1) {
            c = clip_to_quad(&c, quad, &self.scratch.budget)?;
            clipped_by_quad = true;
            if c.points.is_empty() {
              return Ok(c);
            }
          }
        }
        if !clipped_by_quad {
          return if in_viewport { Ok(c) } else { clip_contour(&c, wf, hf, &self.scratch.budget) };
        }
        // After quad clipping, every output vertex lies in the convex hull of
        // the input contour; if strictly inside the viewport (with FP margin),
        // viewport clipping is guaranteed a no-op.
        let eps = 1e-2f32;
        if x0 >= eps && y0 >= eps && x1 <= wf - eps && y1 <= hf - eps {
          return Ok(c);
        }
        clip_contour(&c, wf, hf, &self.scratch.budget)
      }
      BboxResult::NonFinite => {
        for quad in self.clip.iter() {
          c = clip_to_quad(&c, quad, &self.scratch.budget)?;
        }
        clip_contour(&c, wf, hf, &self.scratch.budget)
      }
    }
  }
}

#[derive(Clone, Copy)]
enum BboxResult {
  Empty,
  NonFinite,
  Bounds(f32, f32, f32, f32),
}

#[inline(always)]
fn hash_points_only(h: &mut Hasher128, points: &[Vec2]) {
  for p in points {
    let bits = u64::from(p.x.to_bits()) | (u64::from(p.y.to_bits()) << 32);
    h.mix_u64(bits);
  }
}

#[inline]
fn hash_anchors(h: &mut Hasher128, anchors: &[bool]) {
  if anchors.is_empty() {
    return;
  }
  let mut chunks = anchors.chunks_exact(8);
  for chunk in &mut chunks {
    if let &[a0, a1, a2, a3, a4, a5, a6, a7] = chunk {
      h.mix_u64(u64::from_le_bytes([
        u8::from(a0),
        u8::from(a1),
        u8::from(a2),
        u8::from(a3),
        u8::from(a4),
        u8::from(a5),
        u8::from(a6),
        u8::from(a7),
      ]));
    }
  }
  let mut rem_bits: u64 = 0;
  for (i, &a) in chunks.remainder().iter().enumerate() {
    rem_bits |= u64::from(a) << (i * 8);
  }
  h.mix_u64(rem_bits);
}

/// Computes the exact finite bounding box of `points` using SIMD (SSE2 on
/// x86_64, NEON on aarch64) with zero inner-loop branches.
#[inline]
fn contour_bbox_finite(points: &[Vec2]) -> BboxResult {
  let Some(first) = points.first() else {
    return BboxResult::Empty;
  };
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    use core::arch::x86_64::{_mm_and_si128, _mm_castps_si128, _mm_cmpeq_epi32, _mm_loadu_ps, _mm_max_ps, _mm_min_ps, _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi32, _mm_storeu_ps};
    let init = [first.x, first.y, first.x, first.y];
    // SAFETY: SSE2 is guaranteed by `target_feature = "sse2"`; stack arrays are 4 `f32`s in bounds.
    #[allow(unsafe_code)]
    unsafe {
      let mut vmin = _mm_loadu_ps(init.as_ptr());
      let mut vmax = vmin;
      let exp_mask = _mm_set1_epi32(0x7f80_0000u32 as i32);
      let mut non_finite = _mm_set1_epi32(0);
      let mut chunks = points.chunks_exact(2);
      for chunk in &mut chunks {
        if let &[p0, p1] = chunk {
          let lane = [p0.x, p0.y, p1.x, p1.y];
          let v = _mm_loadu_ps(lane.as_ptr());
          vmin = _mm_min_ps(vmin, v);
          vmax = _mm_max_ps(vmax, v);
          let nf = _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(v), exp_mask), exp_mask);
          non_finite = _mm_or_si128(non_finite, nf);
        }
      }
      if let Some(&r) = chunks.remainder().first() {
        let lane = [r.x, r.y, r.x, r.y];
        let v = _mm_loadu_ps(lane.as_ptr());
        vmin = _mm_min_ps(vmin, v);
        vmax = _mm_max_ps(vmax, v);
        let nf = _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(v), exp_mask), exp_mask);
        non_finite = _mm_or_si128(non_finite, nf);
      }
      if _mm_movemask_epi8(non_finite) != 0 {
        return BboxResult::NonFinite;
      }
      let mut mn = [0.0f32; 4];
      let mut mx = [0.0f32; 4];
      _mm_storeu_ps(mn.as_mut_ptr(), vmin);
      _mm_storeu_ps(mx.as_mut_ptr(), vmax);
      BboxResult::Bounds(mn[0].min(mn[2]), mn[1].min(mn[3]), mx[0].max(mx[2]), mx[1].max(mx[3]))
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    use core::arch::aarch64::{vandq_u32, vceqq_u32, vdupq_n_u32, vld1q_f32, vmaxq_f32, vmaxvq_u32, vminq_f32, vorrq_u32, vreinterpretq_u32_f32, vst1q_f32};
    let init = [first.x, first.y, first.x, first.y];
    // SAFETY: NEON is mandatory on aarch64; stack arrays are 4 `f32`s in bounds.
    #[allow(unsafe_code)]
    unsafe {
      let mut vmin = vld1q_f32(init.as_ptr());
      let mut vmax = vmin;
      let exp_mask = vdupq_n_u32(0x7f80_0000);
      let mut non_finite = vdupq_n_u32(0);
      let mut chunks = points.chunks_exact(2);
      for chunk in &mut chunks {
        if let &[p0, p1] = chunk {
          let lane = [p0.x, p0.y, p1.x, p1.y];
          let v = vld1q_f32(lane.as_ptr());
          vmin = vminq_f32(vmin, v);
          vmax = vmaxq_f32(vmax, v);
          let nf = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), exp_mask), exp_mask);
          non_finite = vorrq_u32(non_finite, nf);
        }
      }
      if let Some(&r) = chunks.remainder().first() {
        let lane = [r.x, r.y, r.x, r.y];
        let v = vld1q_f32(lane.as_ptr());
        vmin = vminq_f32(vmin, v);
        vmax = vmaxq_f32(vmax, v);
        let nf = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), exp_mask), exp_mask);
        non_finite = vorrq_u32(non_finite, nf);
      }
      if vmaxvq_u32(non_finite) != 0 {
        return BboxResult::NonFinite;
      }
      let mut mn = [0.0f32; 4];
      let mut mx = [0.0f32; 4];
      vst1q_f32(mn.as_mut_ptr(), vmin);
      vst1q_f32(mx.as_mut_ptr(), vmax);
      BboxResult::Bounds(mn[0].min(mn[2]), mn[1].min(mn[3]), mx[0].max(mx[2]), mx[1].max(mx[3]))
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    use core::arch::wasm32::{f32x4, f32x4_extract_lane, f32x4_pmax, f32x4_pmin, u32x4_eq, u32x4_splat, v128, v128_and, v128_any_true, v128_load, v128_or};
    let mut vmin = f32x4(first.x, first.y, first.x, first.y);
    let mut vmax = vmin;
    let exp_mask = u32x4_splat(0x7f80_0000);
    let mut non_finite = u32x4_splat(0);
    let mut chunks = points.chunks_exact(2);
    // SAFETY: `simd128` is statically enabled; `Vec2` is `#[repr(C)] { x: f32, y: f32 }`
    // (8 bytes), so each `chunks_exact(2)` slice has 16 readable bytes in bounds.
    #[allow(unsafe_code)]
    unsafe {
      for chunk in &mut chunks {
        let v = v128_load(chunk.as_ptr().cast::<v128>());
        vmin = f32x4_pmin(vmin, v);
        vmax = f32x4_pmax(vmax, v);
        let nf = u32x4_eq(v128_and(v, exp_mask), exp_mask);
        non_finite = v128_or(non_finite, nf);
      }
    }
    if let Some(&r) = chunks.remainder().first() {
      let v = f32x4(r.x, r.y, r.x, r.y);
      vmin = f32x4_pmin(vmin, v);
      vmax = f32x4_pmax(vmax, v);
      let nf = u32x4_eq(v128_and(v, exp_mask), exp_mask);
      non_finite = v128_or(non_finite, nf);
    }
    if v128_any_true(non_finite) {
      return BboxResult::NonFinite;
    }
    BboxResult::Bounds(
      f32x4_extract_lane::<0>(vmin).min(f32x4_extract_lane::<2>(vmin)),
      f32x4_extract_lane::<1>(vmin).min(f32x4_extract_lane::<3>(vmin)),
      f32x4_extract_lane::<0>(vmax).max(f32x4_extract_lane::<2>(vmax)),
      f32x4_extract_lane::<1>(vmax).max(f32x4_extract_lane::<3>(vmax)),
    )
  }
  #[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "wasm32", target_feature = "simd128")
  )))]
  {
    let (mut x0, mut y0, mut x1, mut y1) = (first.x, first.y, first.x, first.y);
    for p in points {
      if !(p.x.is_finite() && p.y.is_finite()) {
        return BboxResult::NonFinite;
      }
      x0 = x0.min(p.x);
      y0 = y0.min(p.y);
      x1 = x1.max(p.x);
      y1 = y1.max(p.y);
    }
    BboxResult::Bounds(x0, y0, x1, y1)
  }
}

/// Fused single-pass `Hasher128::mix_u64` + SIMD bbox & branchless finiteness check.
/// Runs integer hash multiplies in parallel with SSE2/NEON vector min/max/mask.
#[inline]
fn hash_points_and_bbox(h: &mut Hasher128, points: &[Vec2]) -> BboxResult {
  let Some(first) = points.first() else {
    return BboxResult::Empty;
  };
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    use core::arch::x86_64::{_mm_and_si128, _mm_castps_si128, _mm_cmpeq_epi32, _mm_loadu_ps, _mm_max_ps, _mm_min_ps, _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi32, _mm_storeu_ps};
    let init = [first.x, first.y, first.x, first.y];
    // SAFETY: SSE2 is guaranteed by `target_feature = "sse2"`; stack arrays are 4 `f32`s in bounds.
    #[allow(unsafe_code)]
    unsafe {
      let mut vmin = _mm_loadu_ps(init.as_ptr());
      let mut vmax = vmin;
      let exp_mask = _mm_set1_epi32(0x7f80_0000u32 as i32);
      let mut non_finite = _mm_set1_epi32(0);
      let mut chunks = points.chunks_exact(2);
      for chunk in &mut chunks {
        if let &[p0, p1] = chunk {
          let b0 = u64::from(p0.x.to_bits()) | (u64::from(p0.y.to_bits()) << 32);
          let b1 = u64::from(p1.x.to_bits()) | (u64::from(p1.y.to_bits()) << 32);
          h.mix_u64(b0);
          h.mix_u64(b1);
          let lane = [p0.x, p0.y, p1.x, p1.y];
          let v = _mm_loadu_ps(lane.as_ptr());
          vmin = _mm_min_ps(vmin, v);
          vmax = _mm_max_ps(vmax, v);
          let nf = _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(v), exp_mask), exp_mask);
          non_finite = _mm_or_si128(non_finite, nf);
        }
      }
      if let Some(&r) = chunks.remainder().first() {
        let br = u64::from(r.x.to_bits()) | (u64::from(r.y.to_bits()) << 32);
        h.mix_u64(br);
        let lane = [r.x, r.y, r.x, r.y];
        let v = _mm_loadu_ps(lane.as_ptr());
        vmin = _mm_min_ps(vmin, v);
        vmax = _mm_max_ps(vmax, v);
        let nf = _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(v), exp_mask), exp_mask);
        non_finite = _mm_or_si128(non_finite, nf);
      }
      if _mm_movemask_epi8(non_finite) != 0 {
        return BboxResult::NonFinite;
      }
      let mut mn = [0.0f32; 4];
      let mut mx = [0.0f32; 4];
      _mm_storeu_ps(mn.as_mut_ptr(), vmin);
      _mm_storeu_ps(mx.as_mut_ptr(), vmax);
      BboxResult::Bounds(mn[0].min(mn[2]), mn[1].min(mn[3]), mx[0].max(mx[2]), mx[1].max(mx[3]))
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    use core::arch::aarch64::{vandq_u32, vceqq_u32, vdupq_n_u32, vld1q_f32, vmaxq_f32, vmaxvq_u32, vminq_f32, vorrq_u32, vreinterpretq_u32_f32, vst1q_f32};
    let init = [first.x, first.y, first.x, first.y];
    // SAFETY: NEON is mandatory on aarch64; stack arrays are 4 `f32`s in bounds.
    #[allow(unsafe_code)]
    unsafe {
      let mut vmin = vld1q_f32(init.as_ptr());
      let mut vmax = vmin;
      let exp_mask = vdupq_n_u32(0x7f80_0000);
      let mut non_finite = vdupq_n_u32(0);
      let mut chunks = points.chunks_exact(2);
      for chunk in &mut chunks {
        if let &[p0, p1] = chunk {
          let b0 = u64::from(p0.x.to_bits()) | (u64::from(p0.y.to_bits()) << 32);
          let b1 = u64::from(p1.x.to_bits()) | (u64::from(p1.y.to_bits()) << 32);
          h.mix_u64(b0);
          h.mix_u64(b1);
          let lane = [p0.x, p0.y, p1.x, p1.y];
          let v = vld1q_f32(lane.as_ptr());
          vmin = vminq_f32(vmin, v);
          vmax = vmaxq_f32(vmax, v);
          let nf = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), exp_mask), exp_mask);
          non_finite = vorrq_u32(non_finite, nf);
        }
      }
      if let Some(&r) = chunks.remainder().first() {
        let br = u64::from(r.x.to_bits()) | (u64::from(r.y.to_bits()) << 32);
        h.mix_u64(br);
        let lane = [r.x, r.y, r.x, r.y];
        let v = vld1q_f32(lane.as_ptr());
        vmin = vminq_f32(vmin, v);
        vmax = vmaxq_f32(vmax, v);
        let nf = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), exp_mask), exp_mask);
        non_finite = vorrq_u32(non_finite, nf);
      }
      if vmaxvq_u32(non_finite) != 0 {
        return BboxResult::NonFinite;
      }
      let mut mn = [0.0f32; 4];
      let mut mx = [0.0f32; 4];
      vst1q_f32(mn.as_mut_ptr(), vmin);
      vst1q_f32(mx.as_mut_ptr(), vmax);
      BboxResult::Bounds(mn[0].min(mn[2]), mn[1].min(mn[3]), mx[0].max(mx[2]), mx[1].max(mx[3]))
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    use core::arch::wasm32::{f32x4, f32x4_extract_lane, f32x4_pmax, f32x4_pmin, u32x4_eq, u32x4_splat, v128, v128_and, v128_any_true, v128_load, v128_or};
    let mut vmin = f32x4(first.x, first.y, first.x, first.y);
    let mut vmax = vmin;
    let exp_mask = u32x4_splat(0x7f80_0000);
    let mut non_finite = u32x4_splat(0);
    let mut chunks = points.chunks_exact(2);
    // SAFETY: `simd128` is statically enabled; `Vec2` is `#[repr(C)] { x: f32, y: f32 }`
    // (8 bytes), so each `chunks_exact(2)` slice has 16 readable bytes in bounds.
    #[allow(unsafe_code)]
    unsafe {
      for chunk in &mut chunks {
        if let &[p0, p1] = chunk {
          let b0 = u64::from(p0.x.to_bits()) | (u64::from(p0.y.to_bits()) << 32);
          let b1 = u64::from(p1.x.to_bits()) | (u64::from(p1.y.to_bits()) << 32);
          h.mix_u64(b0);
          h.mix_u64(b1);
          let v = v128_load(chunk.as_ptr().cast::<v128>());
          vmin = f32x4_pmin(vmin, v);
          vmax = f32x4_pmax(vmax, v);
          let nf = u32x4_eq(v128_and(v, exp_mask), exp_mask);
          non_finite = v128_or(non_finite, nf);
        }
      }
    }
    if let Some(&r) = chunks.remainder().first() {
      let br = u64::from(r.x.to_bits()) | (u64::from(r.y.to_bits()) << 32);
      h.mix_u64(br);
      let v = f32x4(r.x, r.y, r.x, r.y);
      vmin = f32x4_pmin(vmin, v);
      vmax = f32x4_pmax(vmax, v);
      let nf = u32x4_eq(v128_and(v, exp_mask), exp_mask);
      non_finite = v128_or(non_finite, nf);
    }
    if v128_any_true(non_finite) {
      return BboxResult::NonFinite;
    }
    BboxResult::Bounds(
      f32x4_extract_lane::<0>(vmin).min(f32x4_extract_lane::<2>(vmin)),
      f32x4_extract_lane::<1>(vmin).min(f32x4_extract_lane::<3>(vmin)),
      f32x4_extract_lane::<0>(vmax).max(f32x4_extract_lane::<2>(vmax)),
      f32x4_extract_lane::<1>(vmax).max(f32x4_extract_lane::<3>(vmax)),
    )
  }
  #[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "wasm32", target_feature = "simd128")
  )))]
  {
    let (mut x0, mut y0, mut x1, mut y1) = (first.x, first.y, first.x, first.y);
    let mut all_finite = true;
    for p in points {
      let bits = u64::from(p.x.to_bits()) | (u64::from(p.y.to_bits()) << 32);
      h.mix_u64(bits);
      if !(p.x.is_finite() && p.y.is_finite()) {
        all_finite = false;
      } else {
        x0 = x0.min(p.x);
        y0 = y0.min(p.y);
        x1 = x1.max(p.x);
        y1 = y1.max(p.y);
      }
    }
    if all_finite {
      BboxResult::Bounds(x0, y0, x1, y1)
    } else {
      BboxResult::NonFinite
    }
  }
}

/// Bit-exact SIMD `Vec2` slice lerp (`a + (b - a) * t`) for animated path morphing.
#[inline(never)]
fn lerp_vec2_slice_into(a: &[Vec2], b: &[Vec2], t: f32, dst: &mut Vec<Vec2>) {
  let n = a.len().min(b.len());
  dst.resize(n, Vec2::ZERO);
  let a = a.get(..n).unwrap_or(&[]);
  let b = b.get(..n).unwrap_or(&[]);
  let out = dst.as_mut_slice();
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    use core::arch::x86_64::{_mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps, _mm_sub_ps};
    // SAFETY: SSE2 is guaranteed by `target_feature = "sse2"`; stack arrays are 4 `f32`s in bounds.
    #[allow(unsafe_code)]
    unsafe {
      let vt = _mm_set1_ps(t);
      let mut ac = a.chunks_exact(2);
      let mut bc = b.chunks_exact(2);
      let mut dc = out.chunks_exact_mut(2);
      for ((a2, b2), d2) in ac.by_ref().zip(bc.by_ref()).zip(dc.by_ref()) {
        if let (&[a0, a1], &[b0, b1], [d0, d1]) = (a2, b2, d2) {
          let sa = [a0.x, a0.y, a1.x, a1.y];
          let sb = [b0.x, b0.y, b1.x, b1.y];
          let va = _mm_loadu_ps(sa.as_ptr());
          let vb = _mm_loadu_ps(sb.as_ptr());
          let vr = _mm_add_ps(va, _mm_mul_ps(_mm_sub_ps(vb, va), vt));
          let mut sr = [0.0f32; 4];
          _mm_storeu_ps(sr.as_mut_ptr(), vr);
          *d0 = Vec2::new(sr[0], sr[1]);
          *d1 = Vec2::new(sr[2], sr[3]);
        }
      }
      if let (Some(&ar), Some(&br), Some(dr)) = (ac.remainder().first(), bc.remainder().first(), dc.into_remainder().first_mut()) {
        *dr = Vec2::lerp(ar, br, t);
      }
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    use core::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32, vsubq_f32};
    // SAFETY: NEON is mandatory on aarch64; stack arrays are 4 `f32`s in bounds.
    #[allow(unsafe_code)]
    unsafe {
      let vt = vdupq_n_f32(t);
      let mut ac = a.chunks_exact(2);
      let mut bc = b.chunks_exact(2);
      let mut dc = out.chunks_exact_mut(2);
      for ((a2, b2), d2) in ac.by_ref().zip(bc.by_ref()).zip(dc.by_ref()) {
        if let (&[a0, a1], &[b0, b1], [d0, d1]) = (a2, b2, d2) {
          let sa = [a0.x, a0.y, a1.x, a1.y];
          let sb = [b0.x, b0.y, b1.x, b1.y];
          let va = vld1q_f32(sa.as_ptr());
          let vb = vld1q_f32(sb.as_ptr());
          // Separate sub/mul/add (not FMA) to stay bit-exact with scalar `Vec2::lerp`.
          let vr = vaddq_f32(va, vmulq_f32(vsubq_f32(vb, va), vt));
          let mut sr = [0.0f32; 4];
          vst1q_f32(sr.as_mut_ptr(), vr);
          *d0 = Vec2::new(sr[0], sr[1]);
          *d1 = Vec2::new(sr[2], sr[3]);
        }
      }
      if let (Some(&ar), Some(&br), Some(dr)) = (ac.remainder().first(), bc.remainder().first(), dc.into_remainder().first_mut()) {
        *dr = Vec2::lerp(ar, br, t);
      }
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    use core::arch::wasm32::{f32x4_add, f32x4_mul, f32x4_splat, f32x4_sub, v128, v128_load, v128_store};
    let vt = f32x4_splat(t);
    let mut ac = a.chunks_exact(2);
    let mut bc = b.chunks_exact(2);
    let mut dc = out.chunks_exact_mut(2);
    // SAFETY: `simd128` is statically enabled; `Vec2` is `#[repr(C)] { x: f32, y: f32 }`
    // (8 bytes), so each `chunks_exact(2)` slice has 16 bytes in bounds.
    #[allow(unsafe_code)]
    unsafe {
      for ((a2, b2), d2) in ac.by_ref().zip(bc.by_ref()).zip(dc.by_ref()) {
        let va = v128_load(a2.as_ptr().cast::<v128>());
        let vb = v128_load(b2.as_ptr().cast::<v128>());
        let vr = f32x4_add(va, f32x4_mul(f32x4_sub(vb, va), vt));
        v128_store(d2.as_mut_ptr().cast::<v128>(), vr);
      }
    }
    if let (Some(&ar), Some(&br), Some(dr)) = (ac.remainder().first(), bc.remainder().first(), dc.into_remainder().first_mut()) {
      *dr = Vec2::lerp(ar, br, t);
    }
  }
  #[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "wasm32", target_feature = "simd128")
  )))]
  {
    for ((&p, &q), d) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
      *d = Vec2::lerp(p, q, t);
    }
  }
}

fn lerp_path_data_into(a: &crate::model::PathData, b: &crate::model::PathData, t: f32, out: &mut crate::model::PathData) {
  if a.vertices.len() < 2 || a.vertices.len() != b.vertices.len() {
    a.lerp_into(b, t, out);
    return;
  }
  out.closed = a.closed;
  lerp_vec2_slice_into(&a.vertices, &b.vertices, t, &mut out.vertices);
  lerp_vec2_slice_into(&a.in_tangents, &b.in_tangents, t, &mut out.in_tangents);
  lerp_vec2_slice_into(&a.out_tangents, &b.out_tangents, t, &mut out.out_tangents);
}

/// Bit-exact SIMD `FloatList` lerp (`a + (b - a) * t`) for animated gradient stops.
fn lerp_float_list_into(a: &crate::model::FloatList, b: &crate::model::FloatList, t: f32, out: &mut crate::model::FloatList) {
  if a.0.len() < 4 || a.0.len() != b.0.len() {
    a.lerp_into(b, t, out);
    return;
  }
  let n = a.0.len();
  out.0.resize(n, 0.0);
  let sa = a.0.as_slice();
  let sb = b.0.as_slice();
  let sd = out.0.as_mut_slice();
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    use core::arch::x86_64::{_mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps, _mm_sub_ps};
    // SAFETY: SSE2 is guaranteed by `target_feature = "sse2"`; `chunks_exact(4)` guarantees 4 `f32`s in bounds.
    #[allow(unsafe_code)]
    unsafe {
      let vt = _mm_set1_ps(t);
      let mut ac = sa.chunks_exact(4);
      let mut bc = sb.chunks_exact(4);
      let mut dc = sd.chunks_exact_mut(4);
      for ((a4, b4), d4) in ac.by_ref().zip(bc.by_ref()).zip(dc.by_ref()) {
        let va = _mm_loadu_ps(a4.as_ptr());
        let vb = _mm_loadu_ps(b4.as_ptr());
        let vr = _mm_add_ps(va, _mm_mul_ps(_mm_sub_ps(vb, va), vt));
        _mm_storeu_ps(d4.as_mut_ptr(), vr);
      }
      for ((&x, &y), d) in ac.remainder().iter().zip(bc.remainder().iter()).zip(dc.into_remainder().iter_mut()) {
        *d = x + (y - x) * t;
      }
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    use core::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32, vsubq_f32};
    // SAFETY: NEON is mandatory on aarch64; `chunks_exact(4)` guarantees 4 `f32`s in bounds.
    #[allow(unsafe_code)]
    unsafe {
      let vt = vdupq_n_f32(t);
      let mut ac = sa.chunks_exact(4);
      let mut bc = sb.chunks_exact(4);
      let mut dc = sd.chunks_exact_mut(4);
      for ((a4, b4), d4) in ac.by_ref().zip(bc.by_ref()).zip(dc.by_ref()) {
        let va = vld1q_f32(a4.as_ptr());
        let vb = vld1q_f32(b4.as_ptr());
        let vr = vaddq_f32(va, vmulq_f32(vsubq_f32(vb, va), vt));
        vst1q_f32(d4.as_mut_ptr(), vr);
      }
      for ((&x, &y), d) in ac.remainder().iter().zip(bc.remainder().iter()).zip(dc.into_remainder().iter_mut()) {
        *d = x + (y - x) * t;
      }
    }
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  {
    use core::arch::wasm32::{f32x4_add, f32x4_mul, f32x4_splat, f32x4_sub, v128, v128_load, v128_store};
    let vt = f32x4_splat(t);
    let mut ac = sa.chunks_exact(4);
    let mut bc = sb.chunks_exact(4);
    let mut dc = sd.chunks_exact_mut(4);
    // SAFETY: `simd128` is statically enabled; `chunks_exact(4)` guarantees 4 `f32`s in bounds.
    #[allow(unsafe_code)]
    unsafe {
      for ((a4, b4), d4) in ac.by_ref().zip(bc.by_ref()).zip(dc.by_ref()) {
        let va = v128_load(a4.as_ptr().cast::<v128>());
        let vb = v128_load(b4.as_ptr().cast::<v128>());
        let vr = f32x4_add(va, f32x4_mul(f32x4_sub(vb, va), vt));
        v128_store(d4.as_mut_ptr().cast::<v128>(), vr);
      }
    }
    for ((&x, &y), d) in ac.remainder().iter().zip(bc.remainder().iter()).zip(dc.into_remainder().iter_mut()) {
      *d = x + (y - x) * t;
    }
  }
  #[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "wasm32", target_feature = "simd128")
  )))]
  {
    for ((&x, &y), d) in sa.iter().zip(sb.iter()).zip(sd.iter_mut()) {
      *d = x + (y - x) * t;
    }
  }
}

/// Replaces `arena[idx]` with the trimmed `pieces` (0, 1, or 2 open
/// polylines). Extra pieces are INSERTED right after `idx` so they stay
/// inside every paint range that covered the original contour; recorded
/// job indices past the insertion point are shifted to compensate.
/// Returns the index of the next original entry.
/// Clones a pending paint with opacity scaled (repeater copies).
fn clone_paint(p: &PendingPaint, alpha: f32) -> PendingPaint {
  match *p {
    PendingPaint::Solid { rule, color, opacity } => PendingPaint::Solid {
      rule,
      color,
      opacity: opacity * alpha,
    },
    PendingPaint::Gradient { rule, grad_idx } => PendingPaint::Gradient { rule, grad_idx },
    PendingPaint::Stroke {
      color,
      grad_idx,
      opacity,
      hw,
      cap,
      join,
      miter_limit,
      dash_idx,
      dash_offset,
    } => PendingPaint::Stroke {
      color,
      grad_idx,
      opacity: opacity * alpha,
      hw,
      cap,
      join,
      miter_limit,
      dash_idx,
      dash_offset,
    },
  }
}

/// Scalar stroke-width scale for a (possibly non-uniform) CTM, matching
/// rlottie's getScale() (lottieitem.cpp): |M·(√2,√2)|/2, i.e. the RMS of the
/// mapped axis lengths — NOT the geometric mean det.sqrt(). Equal for
/// uniform scale; diverges exactly where non-uniform-scale strokes did.
fn stroke_scale(m: &Mat2x3) -> f32 {
  if !m.is_affine() {
    // getScale() maps both points through the perspective too.
    let o = m.apply(Vec2::ZERO);
    let p = m.apply(Vec2::new(core::f32::consts::SQRT_2, core::f32::consts::SQRT_2));
    return ((p.x - o.x) * (p.x - o.x) + (p.y - o.y) * (p.y - o.y)).sqrt() * 0.5;
  }
  (((m.a + m.c) * (m.a + m.c) + (m.b + m.d) * (m.b + m.d)) * 0.5).sqrt()
}

fn linear_map(start: Vec2, end: Vec2, inv: Mat2x3) -> GradientMap {
  let dx = end.x - start.x;
  let dy = end.y - start.y;
  let len_sq = dx * dx + dy * dy;
  GradientMap {
    inv,
    kind: GradientMapKind::Linear {
      sx: start.x,
      sy: start.y,
      dx,
      dy,
      inv_len_sq: if len_sq > 1e-9 { 1.0 / len_sq } else { 0.0 },
    },
  }
}

#[cold]
#[inline(never)]
fn transform_points_projective(points: &[Vec2], t_dev: &Mat2x3) -> Vec<Vec2> {
  let mut out = Vec::with_capacity(points.len());
  for p in points {
    out.push(t_dev.apply(*p));
  }
  out
}

fn push_trimmed_contour(mut contour: Contour, closed: bool, segs: &[(f32, f32)], max_shapes: usize, arena: &mut Vec<(Contour, bool)>, split_occurred: &mut bool) -> Result<()> {
  let mut pushed = 0usize;
  for &(c0, c1) in segs {
    let (pts, anc) = extract_by_length(&contour.points, &contour.anchors, closed, c0, c1, contour.inv_lin);
    if pts.len() >= 2 {
      let inv_lin = if pushed == 0 {
        contour.inv_lin
      } else {
        *split_occurred = true;
        None
      };
      arena.push((
        Contour {
          points: pts,
          anchors: anc,
          inv_lin,
        },
        false,
      ));
      pushed += 1;
    }
  }
  if pushed == 0 {
    contour.points.clear();
    contour.anchors.clear();
    arena.push((contour, false));
  }
  if arena.len() > max_shapes {
    return Err(crate::Error::LimitExceeded(crate::Limit::RenderGeometry));
  }
  Ok(())
}

/// Polyline length in rlottie's metric (see geometry::seg_len_rlottie) so
/// trim fractions land where rlottie puts them along curves.
#[inline(never)]
fn polyline_length(points: &[crate::math::Vec2], closed: bool, inv: Option<[f32; 4]>) -> f32 {
  if points.len() < 2 {
    return 0.0;
  }
  let seg_count = if closed { points.len() } else { points.len() - 1 };
  let mut total = 0.0f32;
  for i in 0..seg_count {
    let Some(a) = points.get(i) else { break };
    let Some(b) = points.get(if i + 1 == points.len() { 0 } else { i + 1 }) else {
      break;
    };
    total += crate::geometry::seg_len_measured(b.x - a.x, b.y - a.y, inv);
  }
  total
}

#[cfg(test)]
mod repeater_tests {
  use super::*;
  use crate::{CPURenderer, Composition, Limits, RenderOptions};

  #[test]
  fn identity_opaque_repeater_short_circuits_and_matches_single_draw() {
    let base = r#"{"w":64,"h":64,"fr":60,"ip":0,"op":2,"layers":[{"ty":4,"shapes":[{"ty":"gr","it":[
      {"ty":"rc","p":{"k":[32,32]},"s":{"k":[24,24]}},
      {"ty":"fl","c":{"k":[1,1,1,1]},"o":{"k":100}}
    ]}]}]}"#;
    let repeated = r#"{"w":64,"h":64,"fr":60,"ip":0,"op":2,"layers":[{"ty":4,"shapes":[{"ty":"gr","it":[
      {"ty":"rc","p":{"k":[32,32]},"s":{"k":[24,24]}},
      {"ty":"fl","c":{"k":[1,1,1,1]},"o":{"k":100}},
      {"ty":"rp","c":{"k":15},"o":{"k":0},"tr":{}},
      {"ty":"rp","c":{"k":15},"o":{"k":0},"tr":{}},
      {"ty":"rp","c":{"k":15},"o":{"k":0},"tr":{}}
    ]}]}]}"#;
    let limits = Limits {
      max_repeater_product_per_group: 4096,
      ..Limits::default()
    };
    let comp_base = Composition::parse(base.as_bytes(), &limits).unwrap();
    let comp_rep = Composition::parse(repeated.as_bytes(), &limits).unwrap();

    // Verify walk_shapes keeps 1 contour and 1 pending job instead of 3,375.
    let mut scratch = RenderScratch::default();
    let clip = ClipQuad::default();
    let mut walker = ShapeWalker {
      scratch: &mut scratch,
      frame: 0.0,
      clip: &clip,
      curve_tolerance: 0.125,
      width: 64,
      height: 64,
      antialias: true,
      color_override: None,
      unbounded: false,
    };
    let (arena, pending) = walker.walk_shapes(&comp_rep.layers[0].shapes, Mat2x3::IDENTITY, 1.0, 0).unwrap();
    assert_eq!(arena.len(), 1);
    assert_eq!(pending.len(), 1);

    // Verify pixel-identical output against the unrepeated composition.
    let mut px_base = alloc::vec![0u32; 64 * 64];
    let mut px_rep = alloc::vec![0u32; 64 * 64];
    CPURenderer::new(comp_base).render(0.0, &mut px_base, 64, 64, RenderOptions::default()).unwrap();
    CPURenderer::new(comp_rep).render(0.0, &mut px_rep, 64, 64, RenderOptions::default()).unwrap();
    assert_eq!(px_base, px_rep);
  }

  #[test]
  fn stacked_non_identity_repeaters_drain_zombies() {
    let json = r#"{"w":64,"h":64,"fr":60,"ip":0,"op":2,"layers":[{"ty":4,"shapes":[{"ty":"gr","it":[
      {"ty":"rc","p":{"k":[8,8]},"s":{"k":[4,4]}},
      {"ty":"fl","c":{"k":[1,0,0,1]},"o":{"k":100}},
      {"ty":"rp","c":{"k":3},"o":{"k":0},"tr":{"p":{"k":[10,0]}}},
      {"ty":"rp","c":{"k":4},"o":{"k":0},"tr":{"p":{"k":[0,10]}}}
    ]}]}]}"#;
    let comp = Composition::parse(json.as_bytes(), &Limits::default()).unwrap();
    let mut scratch = RenderScratch::default();
    let clip = ClipQuad::default();
    let mut walker = ShapeWalker {
      scratch: &mut scratch,
      frame: 0.0,
      clip: &clip,
      curve_tolerance: 0.125,
      width: 64,
      height: 64,
      antialias: true,
      color_override: None,
      unbounded: false,
    };
    let (arena, pending) = walker.walk_shapes(&comp.layers[0].shapes, Mat2x3::IDENTITY, 1.0, 0).unwrap();
    // Exact 3 * 4 = 12 contours and 12 jobs, with zero empty zombie entries.
    assert_eq!(arena.len(), 12);
    assert_eq!(pending.len(), 12);
    assert!(arena.iter().all(|(c, _)| !c.points.is_empty()));
    assert!(pending.iter().all(|pj| pj.end > pj.start));
  }
}
