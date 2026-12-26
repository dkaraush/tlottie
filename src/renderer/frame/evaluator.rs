//! Shape evaluation shared by the frame walker and CPU test oracle.

use super::*;
use alloc::vec::Vec;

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

/// A paint recorded during the walk. `range` indexes the geometry arena;
/// contours are snapshotted only AFTER the whole walk, so path modifiers
/// (trim) that appear later in the tree still affect earlier paints —
/// rlottie mutates paths first and paints afterwards.
enum PendingPaint {
  Solid {
    rule: FillRule,
    color: Color,
    opacity: f32,
  },
  Gradient {
    rule: FillRule,
    lut: GradientLut,
    lut_id: u64,
    map: GradientMap,
  },
  Stroke {
    color: Option<Color>,
    lut: Option<(GradientLut, u64, GradientMap)>,
    opacity: f32,
    hw: f32,
    cap: crate::stroke::Cap,
    join: crate::stroke::Join,
    miter_limit: f32,
    pattern: Vec<f32>,
    dash_offset: f32,
  },
}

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
  pub(crate) fn walk_shapes(&mut self, shapes: &[Shape], m: Mat2x3, opacity: f32, depth: usize) -> Result<(Vec<(Contour, bool)>, Vec<PendingJob>)> {
    let mut arena: Vec<(Contour, bool)> = Vec::new();
    let mut pending: Vec<PendingJob> = Vec::new();
    self.walk(shapes, m, opacity, depth, &mut arena, &mut pending)?;
    Ok((arena, pending))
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
      PendingPaint::Gradient { rule, lut, lut_id, map } => {
        let key = self.fill_key(slice, *rule);
        let src_key = Self::src_key_of(key, *lut_id, map);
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
          lut: lut.clone(),
          map: map.clone(),
        }
      }
      PendingPaint::Stroke {
        color,
        lut,
        opacity,
        hw,
        cap,
        join,
        miter_limit,
        pattern,
        dash_offset,
      } => {
        let stroke_key = self.stroke_key(slice, *hw, *cap, *join, *miter_limit, pattern, *dash_offset);
        let gradient_keys = lut.as_ref().map(|(_, lut_id, map)| Self::src_key_of(stroke_key, *lut_id, map));
        let hit = retained(stroke_key);
        if hit {
          // Hit: coverage replays from the cache — skip dashing,
          // stroking and clipping wholesale (measured 12-13% of
          // 64px frames spent stroking geometry whose coverage
          // was already cached).
          return Ok(match lut {
            Some((lut, _lut_id, map)) => DrawJob::Gradient {
              key: stroke_key,
              src_key: gradient_keys.unwrap_or(stroke_key),
              contours: Vec::new(),
              borrowed: None,
              rule: FillRule::NonZero,
              lut: lut.clone(),
              map: map.clone(),
            },
            None => DrawJob::Solid {
              key: stroke_key,
              contours: Vec::new(),
              borrowed: None,
              rule: FillRule::NonZero,
              color: color.unwrap_or(Color::BLACK),
              opacity: *opacity,
            },
          });
        }
        let solo = slice.len() == 1 && pattern.is_empty();
        let mut contours: Vec<Contour> = Vec::new();
        let mut pieces: Vec<Contour> = Vec::new();
        for (contour, closed) in slice {
          // Every stroke emission (segment rect, join wedge or
          // miter tip, cap) stays within hw·max(miter_limit, √2)
          // of the source polyline, so ONE inflated-bbox test on
          // the source proves every piece clip-free — replacing
          // thousands of per-piece bbox scans (measured 12% of
          // stroke-heavy 64px frames).
          let margin = hw * miter_limit.max(1.5);
          let skip_clip = self.contour_clip_is_noop_inflated(contour, margin);
          pieces.clear();
          {
            let target = if skip_clip { &mut contours } else { &mut pieces };
            if pattern.is_empty() {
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
              crate::geometry::dash_polyline_into(
                &contour.points,
                &contour.anchors,
                *closed,
                pattern,
                *dash_offset,
                &self.scratch.budget,
                &mut self.scratch.dash_pieces,
                &mut self.scratch.dash_piece_pool,
              )?;
              for (piece, piece_anchors) in &self.scratch.dash_pieces {
                stroke_polyline(
                  piece,
                  piece_anchors,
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
              // Return the piece buffers for reuse by the next contour/frame.
              for mut piece in self.scratch.dash_pieces.drain(..) {
                piece.0.clear();
                piece.1.clear();
                self.scratch.dash_piece_pool.push(piece);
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
        match lut {
          Some((lut, _lut_id, map)) => DrawJob::Gradient {
            key: stroke_key,
            src_key: gradient_keys.unwrap_or(stroke_key),
            contours,
            borrowed: None,
            rule: FillRule::NonZero,
            lut: lut.clone(),
            map: map.clone(),
          },
          None => DrawJob::Solid {
            key: stroke_key,
            contours,
            borrowed: None,
            rule: FillRule::NonZero,
            color: color.unwrap_or(Color::BLACK),
            opacity: *opacity,
          },
        }
      }
    })
  }

  /// Forward pass. Geometry goes into `arena` (device space, unclipped);
  /// paints record their scope's arena range; trims mutate the arena
  /// range of their scope eagerly.
  #[allow(clippy::too_many_arguments)]
  fn walk(&mut self, shapes: &[Shape], m: Mat2x3, opacity: f32, depth: usize, arena: &mut Vec<(Contour, bool)>, pending: &mut Vec<PendingJob>) -> Result<()> {
    if depth > MAX_RENDER_DEPTH {
      return Err(crate::Error::LimitExceeded(crate::Limit::NestingDepth));
    }
    let scope_start = arena.len();
    let jobs_start = pending.len();
    for (shape_idx, shape) in shapes.iter().enumerate() {
      if pending.len() >= crate::Limits::default().max_paints_per_layer || arena.len() >= crate::Limits::default().max_shapes_per_layer {
        return Err(crate::Error::LimitExceeded(crate::Limit::RenderGeometry));
      }
      match shape {
        Shape::Group(g) => {
          let (gm, gop) = transform_at(&g.transform, self.frame);
          let child_m = m.concat(gm);
          self.walk(&g.shapes, child_m, opacity * gop, depth + 1, arena, pending)?;
        }
        Shape::Path(p) => {
          if let Some(data) = p.path.static_value() {
            let reserved = self.scratch.budget.path(&data, &m, self.curve_tolerance)?;
            let closed = data.closed;
            let contour = self.scratch.take_contour();
            let contour = flatten_path_reusing(data, &m, self.curve_tolerance, contour);
            self.scratch.budget.finish_expansion(reserved, contour.points.len());
            arena.push((contour, closed));
          } else {
            let data = p.path.eval(self.frame);
            let reserved = self.scratch.budget.path(&data, &m, self.curve_tolerance)?;
            let closed = data.closed;
            let contour = self.scratch.take_contour();
            let contour = flatten_path_reusing(&data, &m, self.curve_tolerance, contour);
            self.scratch.budget.finish_expansion(reserved, contour.points.len());
            arena.push((contour, closed));
          }
        }
        Shape::Rect(r) => {
          let pos = r.position.eval(self.frame);
          let size = r.size.eval(self.frame);
          let radius = r.radius.eval(self.frame);
          self.scratch.budget.points(if radius <= 0.0 { 4 } else { 1024 })?;
          arena.push((rect_contour(pos, size, radius, r.reversed, &m, self.curve_tolerance), true));
        }
        Shape::Ellipse(e) => {
          let pos = e.position.eval(self.frame);
          let size = e.size.eval(self.frame);
          self.scratch.budget.points(512)?;
          arena.push((ellipse_contour(pos, size, e.reversed, &m, self.curve_tolerance), true));
        }
        Shape::Polystar(ps) => {
          let points = ps.points.eval(self.frame);
          if !points.is_finite() || points.abs() > crate::Limits::default().max_polystar_points {
            return Err(crate::Error::LimitExceeded(crate::Limit::PolystarPoints));
          }
          let data = polystar_path(
            ps.star,
            ps.reversed,
            ps.points.eval(self.frame),
            ps.position.eval(self.frame),
            ps.rotation.eval(self.frame),
            ps.inner_radius.eval(self.frame),
            ps.outer_radius.eval(self.frame),
            ps.inner_roundness.eval(self.frame),
            ps.outer_roundness.eval(self.frame),
          );
          let reserved = self.scratch.budget.path(&data, &m, self.curve_tolerance)?;
          let contour = self.scratch.take_contour();
          let contour = flatten_path_reusing(&data, &m, self.curve_tolerance, contour);
          self.scratch.budget.finish_expansion(reserved, contour.points.len());
          arena.push((contour, true));
        }
        Shape::RoundCorners(rc) => {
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
        }
        Shape::Trim(tr) => {
          self.apply_trim(tr, arena, pending, scope_start)?;
        }
        Shape::Repeater(rp) => {
          let copies = rp.copies.eval(self.frame);
          if !copies.is_finite() || copies > crate::Limits::default().max_repeater_copies {
            return Err(crate::Error::LimitExceeded(crate::Limit::RepeaterCopies));
          }
          let copies = copies.max(0.0) as usize;
          let has_later_non_repeater = shapes.get(shape_idx + 1..).is_some_and(|rest| rest.iter().any(|s| !matches!(s, Shape::Repeater(_))));
          if copies <= 1 || (!has_later_non_repeater && self.is_identity_opaque_repeater(rp, pending, jobs_start)) {
            continue;
          }
          let base_contours = arena.len() - scope_start;
          // `apply_repeater` clones BOTH lists per copy, and they can differ
          // in length (a collapsed trim empties `points`), so charge the
          // longer one rather than assuming the point count covers the clone.
          let points = arena.iter().skip(scope_start).fold(0usize, |n, (c, _)| n.saturating_add(c.points.len().max(c.anchors.len())));
          self.scratch.budget.points(points.saturating_mul(copies))?;
          // Every copied arena entry also carries a fixed `Contour` footprint
          // (two Vec headers + linearization cache, ~64 bytes = 8 point slots)
          // even when its point list is empty (authored 0-vertex paths or
          // trim-cleared geometry), which would otherwise let a parser-legal
          // 10k-contour scope × 64 copies balloon the arena to tens of MB
          // before the next check fires.
          self.scratch.budget.points(base_contours.saturating_mul(copies).saturating_mul(8))?;
          let base_jobs = pending.len().saturating_sub(jobs_start);
          if jobs_start.saturating_add(base_jobs.saturating_mul(copies)) > crate::Limits::default().max_paints_per_layer {
            return Err(crate::Error::LimitExceeded(crate::Limit::PaintsPerLayer));
          }
          self.apply_repeater(rp, m, arena, pending, scope_start, jobs_start);
        }
        Shape::Fill(f) => {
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
            // rlottie: a paint covers only geometry that
            // precedes it in the walk (verified: a fill/stroke
            // listed before a path or nested group does NOT
            // paint that later geometry).
            end: arena.len(), // resolved at scope end
          });
        }
        Shape::GradientFill(gf) => {
          // Gradient geometry stays in local space; pixels are
          // pulled back through the inverse CTM at fill time. The
          // samplers are affine: under the perspective of a 3D layer
          // they use its tangent at the gradient's start.
          let fill_opacity = (gf.opacity.eval(self.frame) / 100.0).clamp(0.0, 1.0);
          let paint_opacity = opacity * fill_opacity;
          if opacity_byte(paint_opacity) == 0 {
            continue;
          }
          let start_p = gf.start.eval(self.frame);
          let end_p = gf.end.eval(self.frame);
          let inv = m.tangent_at(start_p).inverse();
          let stops = gf.stops.eval(self.frame);
          let (lut, lut_id) = self.scratch.lut_for(&stops, gf.color_count, paint_opacity)?;
          let map = match gf.kind {
            GradientKind::Linear => linear_map(start_p, end_p, inv),
            GradientKind::Radial => radial_map(start_p, end_p, inv, gf.highlight_len.eval(self.frame), gf.highlight_angle.eval(self.frame)),
          };
          pending.push(PendingJob {
            paint: PendingPaint::Gradient { rule: gf.rule, lut, lut_id, map },
            start: scope_start,
            // rlottie: a paint covers only geometry that
            // precedes it in the walk (verified: a fill/stroke
            // listed before a path or nested group does NOT
            // paint that later geometry).
            end: arena.len(),
          });
        }
        Shape::Stroke(st) => {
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
          let (pattern, dash_offset) = self.dash_pattern(&st.dashes, scale);
          pending.push(PendingJob {
            paint: PendingPaint::Stroke {
              color: Some(color),
              lut: None,
              opacity: paint_opacity,
              hw,
              cap: st.cap,
              join: st.join,
              miter_limit: st.miter_limit,
              pattern,
              dash_offset,
            },
            start: scope_start,
            // rlottie: a paint covers only geometry that
            // precedes it in the walk (verified: a fill/stroke
            // listed before a path or nested group does NOT
            // paint that later geometry).
            end: arena.len(),
          });
        }
        Shape::GradientStroke(gs) => {
          let stroke_opacity = (gs.opacity.eval(self.frame) / 100.0).clamp(0.0, 1.0);
          let paint_opacity = opacity * stroke_opacity;
          if opacity_byte(paint_opacity) == 0 {
            continue;
          }
          let width = gs.width.eval(self.frame);
          let scale = stroke_scale(&m);
          let hw = 0.5 * width * scale;
          if hw <= 0.0 || !hw.is_finite() {
            continue;
          }
          let start_p = gs.start.eval(self.frame);
          let end_p = gs.end.eval(self.frame);
          let inv = m.tangent_at(start_p).inverse();
          let stops = gs.stops.eval(self.frame);
          let (lut, lut_id) = self.scratch.lut_for(&stops, gs.color_count, paint_opacity)?;
          let map = match gs.kind {
            GradientKind::Linear => linear_map(start_p, end_p, inv),
            GradientKind::Radial => radial_map(start_p, end_p, inv, gs.highlight_len.eval(self.frame), gs.highlight_angle.eval(self.frame)),
          };
          let (pattern, dash_offset) = self.dash_pattern(&gs.dashes, scale);
          pending.push(PendingJob {
            paint: PendingPaint::Stroke {
              color: None,
              lut: Some((lut, lut_id, map)),
              opacity: opacity * stroke_opacity,
              hw,
              cap: gs.cap,
              join: gs.join,
              miter_limit: gs.miter_limit,
              pattern,
              dash_offset,
            },
            start: scope_start,
            // rlottie: a paint covers only geometry that
            // precedes it in the walk (verified: a fill/stroke
            // listed before a path or nested group does NOT
            // paint that later geometry).
            end: arena.len(),
          });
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
    let mut raw: Vec<f32> = dashes.iter().map(|d| d.value.eval(self.frame) * scale).collect();
    if raw.len() <= 1 {
      return (Vec::new(), 0.0);
    }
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
        color: Some(color),
        lut: None,
        opacity,
        ..
      } => opacity_byte(color.a * *opacity) == 255,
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
      for (c, cl) in &base_arena {
        let contour = Contour {
          points: c.points.iter().map(|p| t_dev.apply(*p)).collect(),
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
          // Anchors are one flag per point; keeping them on an emptied
          // contour leaves bytes that later clones (repeaters) would copy
          // without any point count to charge them against.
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
    // Fractional ranges along the path; two when the window wraps.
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
            // Closed path: the wrapped window is one continuous
            // piece across the seam; extract_by_length wraps.
            let (pts, anc) = extract_by_length(&contour.points, &contour.anchors, true, ss * total, (1.0 + ee) * total, contour.inv_lin);
            contour.points = pts;
            contour.anchors = anc;
            arena.push((contour, false));
            continue;
          }
          let mut pushed = 0usize;
          for &(lo, hi) in ranges.iter().take(range_count) {
            if hi > lo + 1e-6 {
              let (pts, anc) = extract_by_length(&contour.points, &contour.anchors, closed, lo * total, hi * total, contour.inv_lin);
              if pts.len() >= 2 {
                if pushed == 0 {
                  arena.push((
                    Contour {
                      points: pts,
                      anchors: anc,
                      inv_lin: contour.inv_lin,
                    },
                    false,
                  ));
                } else {
                  split_occurred = true;
                  arena.push((
                    Contour {
                      points: pts,
                      anchors: anc,
                      inv_lin: None,
                    },
                    false,
                  ));
                }
                pushed += 1;
              }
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
        }
      }
      TrimMode::Individual => {
        let totals: Vec<f32> = base.iter().map(|(c, cl)| polyline_length(&c.points, *cl, c.inv_lin)).collect();
        let grand: f32 = totals.iter().sum();
        // Lengths are non-negative: a finite sum also guarantees every
        // contour length is finite before it becomes a clamp bound.
        if !grand.is_finite() {
          return Err(crate::Error::LimitExceeded(crate::Limit::PathCoordinate));
        }
        if grand <= 1e-6 {
          arena.extend(base);
          return Ok(());
        }
        let mut acc = 0.0f32;
        for (ti, (mut contour, closed)) in base.into_iter().enumerate() {
          index_map.push(arena.len());
          let total = totals.get(ti).copied().unwrap_or(0.0);
          let mut pushed = 0usize;
          for &(lo, hi) in ranges.iter().take(range_count) {
            let c0 = (lo * grand - acc).clamp(0.0, total);
            let c1 = (hi * grand - acc).clamp(0.0, total);
            if c1 > c0 + 1e-6 {
              let (pts, anc) = extract_by_length(&contour.points, &contour.anchors, closed, c0, c1, contour.inv_lin);
              if pts.len() >= 2 {
                if pushed == 0 {
                  arena.push((
                    Contour {
                      points: pts,
                      anchors: anc,
                      inv_lin: contour.inv_lin,
                    },
                    false,
                  ));
                } else {
                  split_occurred = true;
                  arena.push((
                    Contour {
                      points: pts,
                      anchors: anc,
                      inv_lin: None,
                    },
                    false,
                  ));
                }
                pushed += 1;
              }
            }
          }
          if pushed == 0 {
            contour.points.clear();
            contour.anchors.clear();
            arena.push((contour, false));
          }
          acc += total;
          if arena.len() > max_shapes {
            return Err(crate::Error::LimitExceeded(crate::Limit::RenderGeometry));
          }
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
  fn clip_is_noop(&self, c: &Contour) -> bool {
    if self.unbounded {
      return true;
    }
    let wf = self.width as f32;
    let hf = self.height as f32;
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in &c.points {
      // NaN/inf must take the slow path: min/max ignore NaN, but the
      // clippers' `>= 0.0` comparisons treat NaN as OUTSIDE and cut.
      if !(p.x.is_finite() && p.y.is_finite()) {
        return false;
      }
      x0 = x0.min(p.x);
      y0 = y0.min(p.y);
      x1 = x1.max(p.x);
      y1 = y1.max(p.y);
    }
    c.points.is_empty() || (x0 >= 0.0 && y0 >= 0.0 && x1 <= wf && y1 <= hf && self.clip.iter().all(|q| quad_contains_box(q, x0, y0, x1, y1)))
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
  pub(super) fn fill_key(&self, slice: &[(Contour, bool)], rule: FillRule) -> u128 {
    let mut h = self.clip_sig();
    h.mix(1); // paint kind tag: fill
    h.mix(match rule {
      FillRule::NonZero => 1,
      FillRule::EvenOdd => 2,
    });
    for (c, _) in slice {
      for p in &c.points {
        h.mix(p.x.to_bits());
        h.mix(p.y.to_bits());
      }
      h.mix(c.points.len() as u32);
    }
    h.finish()
  }

  /// Source-plane key: coverage key + LUT id + gradient map bits.
  fn src_key_of(key: u128, lut_id: u64, map: &GradientMap) -> u128 {
    let mut h = Hasher128::new();
    h.mix(3); // plane kind tag: gradient source
    h.mix(key as u32);
    h.mix((key >> 32) as u32);
    h.mix((key >> 64) as u32);
    h.mix((key >> 96) as u32);
    h.mix(lut_id as u32);
    h.mix((lut_id >> 32) as u32);
    let mh = map.content_hash();
    h.mix(mh as u32);
    h.mix((mh >> 32) as u32);
    h.finish()
  }

  /// Source-level coverage key for a stroke: geometry (points + anchor
  /// flags + closed — all three feed the stroker) + every stroke
  /// parameter + clip signature.
  #[allow(clippy::too_many_arguments)]
  fn stroke_key(&self, slice: &[(Contour, bool)], hw: f32, cap: crate::stroke::Cap, join: crate::stroke::Join, miter_limit: f32, pattern: &[f32], dash_offset: f32) -> u128 {
    let mut h = self.clip_sig();
    h.mix(2); // paint kind tag: stroke
    h.mix(hw.to_bits());
    h.mix(miter_limit.to_bits());
    h.mix(match cap {
      crate::stroke::Cap::Butt => 1,
      crate::stroke::Cap::Round => 2,
      crate::stroke::Cap::Square => 3,
    });
    h.mix(match join {
      crate::stroke::Join::Miter => 1,
      crate::stroke::Join::Round => 2,
      crate::stroke::Join::Bevel => 3,
    });
    for v in pattern {
      h.mix(v.to_bits());
    }
    h.mix(pattern.len() as u32);
    h.mix(dash_offset.to_bits());
    for (c, closed) in slice {
      for p in &c.points {
        h.mix(p.x.to_bits());
        h.mix(p.y.to_bits());
      }
      let mut bits: u32 = 0;
      for (i, &a) in c.anchors.iter().enumerate() {
        bits = (bits << 1) | u32::from(a);
        if i % 32 == 31 {
          h.mix(bits);
          bits = 0;
        }
      }
      h.mix(bits);
      h.mix(c.anchors.len() as u32);
      h.mix(c.points.len() as u32);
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
    let wf = self.width as f32;
    let hf = self.height as f32;
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in &c.points {
      if !(p.x.is_finite() && p.y.is_finite()) {
        return false;
      }
      x0 = x0.min(p.x);
      y0 = y0.min(p.y);
      x1 = x1.max(p.x);
      y1 = y1.max(p.y);
    }
    if c.points.is_empty() {
      return true;
    }
    let (x0, y0, x1, y1) = (x0 - margin, y0 - margin, x1 + margin, y1 + margin);
    x0 >= 0.0 && y0 >= 0.0 && x1 <= wf && y1 <= hf && self.clip.iter().all(|q| quad_contains_box(q, x0, y0, x1, y1))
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
  /// through unchanged when nothing clips — the borrowing variant clones
  /// every piece, which the profiler showed as pure allocator churn.
  fn clip_all_owned(&self, c: Contour) -> Result<Contour> {
    if self.unbounded || self.clip_is_noop(&c) {
      return Ok(c);
    }
    let wf = self.width as f32;
    let hf = self.height as f32;
    let mut c = c;
    for quad in self.clip.iter() {
      c = clip_to_quad(&c, quad, &self.scratch.budget)?;
    }
    clip_contour(&c, wf, hf, &self.scratch.budget)
  }
}

/// Replaces `arena[idx]` with the trimmed `pieces` (0, 1, or 2 open
/// polylines). Extra pieces are INSERTED right after `idx` so they stay
/// inside every paint range that covered the original contour; recorded
/// job indices past the insertion point are shifted to compensate.
/// Returns the index of the next original entry.
/// Clones a pending paint with opacity scaled (repeater copies).
fn clone_paint(p: &PendingPaint, alpha: f32) -> PendingPaint {
  match p {
    PendingPaint::Solid { rule, color, opacity } => PendingPaint::Solid {
      rule: *rule,
      color: *color,
      opacity: opacity * alpha,
    },
    PendingPaint::Gradient { rule, lut, lut_id, map } => PendingPaint::Gradient {
      rule: *rule,
      lut: lut.clone(),
      lut_id: *lut_id,
      map: map.clone(),
    },
    PendingPaint::Stroke {
      color,
      lut,
      opacity,
      hw,
      cap,
      join,
      miter_limit,
      pattern,
      dash_offset,
    } => PendingPaint::Stroke {
      color: *color,
      lut: lut.clone(),
      opacity: opacity * alpha,
      hw: *hw,
      cap: *cap,
      join: *join,
      miter_limit: *miter_limit,
      pattern: pattern.clone(),
      dash_offset: *dash_offset,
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

/// Polyline length in rlottie's metric (see geometry::seg_len_rlottie) so
/// trim fractions land where rlottie puts them along curves.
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
