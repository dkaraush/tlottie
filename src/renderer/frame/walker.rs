//! Unstable renderer-neutral evaluated-frame pipeline.
//!
//! Renderer calls borrow the walker's temporary geometry and are consumed
//! synchronously. Renderers decide independently what, if anything, to
//! retain or cache.

#![allow(missing_docs)]

#[cfg(not(feature = "std"))]
use crate::compat::FloatExt as _;
use crate::error::{Error, Result};
use crate::geometry::{clip_contour, clip_to_quad, flatten_path, rect_contour, Contour};
use crate::limits::Limits;
use crate::math::{Color, Mat2x3, Vec2};
use crate::model::{shapes_have_multiple_visible_paints, shapes_static, Composition, FillRule, Layer, LayerKind};
use crate::renderer::cpu::executor::{
  layer_matrix_at, opacity_byte, parent_chain_matrix, ActiveRenderer, ClipQuad, DrawJob, DynRenderer, GradientMap, GradientMapKind, RenderCtx, RenderScratch, ShapeWalker, MAX_PRECOMP_DEPTH,
};
use alloc::vec::Vec;

use super::renderer::*;

/// Stateful evaluator that streams one frame into a renderer.
#[derive(Default)]
pub struct FrameWalker {
  scratch: RenderScratch,
  static_jobs: StaticJobCache,
  replay_cache: LayerReplayCache,
  pixel_costs: crate::compat::FastMap<u128, super::budget::DrawCost>,
  costs_size: (u32, u32),
  /// The caller retains this frame's whole output (static composition), so
  /// cross-frame caches would never be read: skip filling them.
  pub(crate) bypass: bool,
}

const STATIC_JOB_CACHE_BYTES: usize = 1024 * 1024;
const STATIC_JOB_ENTRY_BYTES: usize = 256 * 1024;
const STATIC_JOB_CACHE_ENTRIES: usize = 256;

/// Zero-contour layer replay cache backed by the renderer's retained coverage
/// cache. Stores only coverage keys + paints (no `Vec<Contour>`), so ~1,500+
/// layer-frames fit inside 512 KB and replay both static and animated layers
/// on subsequent loops without walking, interpolating, flattening, or hashing.
const REPLAY_CACHE_BYTES_SMALL: usize = 512 * 1024;
const REPLAY_CACHE_BYTES_LARGE: usize = 256 * 1024;
const REPLAY_CACHE_ENTRIES: usize = 4096;
const REPLAY_CACHE_INITIAL_ENTRIES: usize = 64;

struct ReplayContext {
  layer: usize,
  frame: u32,
  opacity: u32,
  matrix: [u32; 9],
  color: [u32; 5],
  clip: Vec<[u32; 8]>,
}

impl ReplayContext {
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn new(layer: &Layer, frame_bits: u32, matrix: &Mat2x3, opacity: f32, color: Option<Color>, clip: &ClipQuad) -> Self {
    let color = match color {
      Some(color) => [1, color.r.to_bits(), color.g.to_bits(), color.b.to_bits(), color.a.to_bits()],
      None => [0; 5],
    };
    Self {
      layer: layer as *const Layer as usize,
      frame: frame_bits,
      opacity: opacity.to_bits(),
      matrix: [
        matrix.a.to_bits(),
        matrix.b.to_bits(),
        matrix.c.to_bits(),
        matrix.d.to_bits(),
        matrix.tx.to_bits(),
        matrix.ty.to_bits(),
        matrix.px.to_bits(),
        matrix.py.to_bits(),
        matrix.pw.to_bits(),
      ],
      color,
      clip: if clip.is_empty() {
        Vec::new()
      } else {
        clip
          .iter()
          .map(|quad| {
            [
              quad[0].x.to_bits(),
              quad[0].y.to_bits(),
              quad[1].x.to_bits(),
              quad[1].y.to_bits(),
              quad[2].x.to_bits(),
              quad[2].y.to_bits(),
              quad[3].x.to_bits(),
              quad[3].y.to_bits(),
            ]
          })
          .collect()
      },
    }
  }

  #[inline]
  fn matches(&self, layer: &Layer, frame_bits: u32, matrix: &Mat2x3, opacity: f32, color: Option<Color>, clip: &ClipQuad) -> bool {
    if self.layer != layer as *const Layer as usize || self.frame != frame_bits || self.opacity != opacity.to_bits() || self.clip.len() != clip.len() {
      return false;
    }
    if self.matrix[0] != matrix.a.to_bits()
      || self.matrix[1] != matrix.b.to_bits()
      || self.matrix[2] != matrix.c.to_bits()
      || self.matrix[3] != matrix.d.to_bits()
      || self.matrix[4] != matrix.tx.to_bits()
      || self.matrix[5] != matrix.ty.to_bits()
      || self.matrix[6] != matrix.px.to_bits()
      || self.matrix[7] != matrix.py.to_bits()
      || self.matrix[8] != matrix.pw.to_bits()
    {
      return false;
    }
    match color {
      None => {
        if self.color[0] != 0 {
          return false;
        }
      }
      Some(c) => {
        if self.color[0] != 1
          || self.color[1] != c.r.to_bits()
          || self.color[2] != c.g.to_bits()
          || self.color[3] != c.b.to_bits()
          || self.color[4] != c.a.to_bits()
        {
          return false;
        }
      }
    }
    if !clip.is_empty() {
      for (saved, quad) in self.clip.iter().zip(clip.iter()) {
        if *saved
          != [
            quad[0].x.to_bits(),
            quad[0].y.to_bits(),
            quad[1].x.to_bits(),
            quad[1].y.to_bits(),
            quad[2].x.to_bits(),
            quad[2].y.to_bits(),
            quad[3].x.to_bits(),
            quad[3].y.to_bits(),
          ]
        {
          return false;
        }
      }
    }
    true
  }
}

#[inline]
fn replay_signature(layer: &Layer, frame_bits: u32, matrix: &Mat2x3, opacity: f32, color: Option<Color>, clip: &ClipQuad) -> u128 {
  let mut lo = 0xcbf2_9ce4_8422_2325u64;
  let mut hi = 0x9e37_79b9_7f4a_7c15u64;
  let mut mix = |word: u64| {
    lo = (lo ^ word).wrapping_mul(0x100_0000_01b3);
    hi ^= lo.rotate_left(17).wrapping_add(word);
    hi = hi.wrapping_mul(0x9e37_79b1_85eb_ca87);
  };
  mix(layer as *const Layer as usize as u64);
  mix(u64::from(frame_bits) | (u64::from(opacity.to_bits()) << 32));
  mix(u64::from(matrix.a.to_bits()) | (u64::from(matrix.b.to_bits()) << 32));
  mix(u64::from(matrix.c.to_bits()) | (u64::from(matrix.d.to_bits()) << 32));
  mix(u64::from(matrix.tx.to_bits()) | (u64::from(matrix.ty.to_bits()) << 32));
  if !matrix.is_affine() {
    mix(u64::from(matrix.px.to_bits()) | (u64::from(matrix.py.to_bits()) << 32));
    mix(u64::from(matrix.pw.to_bits()));
  }
  if let Some(c) = color {
    mix(1 | (u64::from(c.r.to_bits()) << 32));
    mix(u64::from(c.g.to_bits()) | (u64::from(c.b.to_bits()) << 32));
    mix(u64::from(c.a.to_bits()));
  }
  for quad in clip {
    for p in quad {
      mix(u64::from(p.x.to_bits()) | (u64::from(p.y.to_bits()) << 32));
    }
  }
  (u128::from(hi) << 64) | u128::from(lo)
}

enum ReplayPaint {
  Solid(SolidPaint),
  Gradient(alloc::boxed::Box<GradientPaint>),
}

struct ReplayJob {
  key_lo: u64,
  key_hi: u64,
  check_src: bool,
  /// Memo of this key's resident `GuardedRenderer::pixel_costs` entry (fits in
  /// existing padding). Valid for the entry's lifetime: `pixel_costs` is only
  /// cleared on canvas-size change or error, both of which also clear this cache.
  cost_memo: core::cell::Cell<u32>,
  paint: ReplayPaint,
}

impl ReplayJob {
  #[inline]
  fn new(key: u128, check_src: bool, paint: ReplayPaint) -> Self {
    Self {
      key_lo: key as u64,
      key_hi: (key >> 64) as u64,
      check_src,
      cost_memo: core::cell::Cell::new(super::budget::COST_MEMO_NONE),
      paint,
    }
  }

  #[inline]
  fn key(&self) -> u128 {
    u128::from(self.key_lo) | (u128::from(self.key_hi) << 64)
  }

  #[inline]
  fn check_key(&self) -> u128 {
    if self.check_src {
      if let ReplayPaint::Gradient(g) = &self.paint {
        return g.source_key;
      }
    }
    self.key()
  }
}

/// Inline single-job storage avoids `Vec` heap allocation + `realloc` on the
/// majority of shape layers (which emit a single solid or gradient paint).
enum ReplayJobs {
  Empty,
  One(ReplayJob),
  Many(Vec<ReplayJob>),
}

impl ReplayJobs {
  #[inline(never)]
  fn push(&mut self, job: ReplayJob) {
    match core::mem::replace(self, ReplayJobs::Empty) {
      ReplayJobs::Empty => *self = ReplayJobs::One(job),
      ReplayJobs::One(first) => {
        let mut v = Vec::with_capacity(4);
        v.push(first);
        v.push(job);
        *self = ReplayJobs::Many(v);
      }
      ReplayJobs::Many(mut v) => {
        v.push(job);
        *self = ReplayJobs::Many(v);
      }
    }
  }

  #[inline]
  fn is_empty(&self) -> bool {
    matches!(self, ReplayJobs::Empty)
  }

  #[inline]
  fn as_slice(&self) -> &[ReplayJob] {
    match self {
      ReplayJobs::Empty => &[],
      ReplayJobs::One(job) => core::slice::from_ref(job),
      ReplayJobs::Many(v) => v.as_slice(),
    }
  }

  fn heap_bytes(&self) -> usize {
    let slice_bytes = match self {
      ReplayJobs::Empty | ReplayJobs::One(_) => 0,
      ReplayJobs::Many(v) => v.capacity().saturating_mul(core::mem::size_of::<ReplayJob>()),
    };
    let grad_bytes = self
      .as_slice()
      .iter()
      .filter(|j| matches!(j.paint, ReplayPaint::Gradient(_)))
      .count()
      .saturating_mul(core::mem::size_of::<GradientPaint>());
    slice_bytes.saturating_add(grad_bytes)
  }
}

struct ReplayLayer {
  context: ReplayContext,
  jobs: ReplayJobs,
  points: u32,
  bytes: usize,
  validated_token: core::cell::Cell<u64>,
}

/// Accumulates conservative device-space contour bounds while evaluating a
/// non-inverted track-matte source so its target can be skipped when empty or
/// clipped tightly to the source's pixel bounds.
#[derive(Clone, Copy)]
struct BboxAccum {
  x0: f32,
  y0: f32,
  x1: f32,
  y1: f32,
  has_draw: bool,
  unknown: bool,
}

impl BboxAccum {
  #[inline]
  fn empty() -> Self {
    Self {
      x0: f32::INFINITY,
      y0: f32::INFINITY,
      x1: f32::NEG_INFINITY,
      y1: f32::NEG_INFINITY,
      has_draw: false,
      unknown: false,
    }
  }

  #[inline]
  fn mark_contours(&mut self, contours: &[Contour], tx: f32, ty: f32) {
    let mut any_pt = false;
    for c in contours {
      for p in &c.points {
        let x = p.x + tx;
        let y = p.y + ty;
        if x.is_finite() && y.is_finite() {
          if x < self.x0 {
            self.x0 = x;
          }
          if y < self.y0 {
            self.y0 = y;
          }
          if x > self.x1 {
            self.x1 = x;
          }
          if y > self.y1 {
            self.y1 = y;
          }
          any_pt = true;
        } else {
          self.unknown = true;
        }
      }
    }
    if any_pt {
      self.has_draw = true;
    }
  }

  #[inline]
  fn mark_bbox(&mut self, bbox: [f32; 4]) {
    if bbox[0] <= bbox[2] && bbox[1] <= bbox[3] && bbox[0].is_finite() && bbox[1].is_finite() && bbox[2].is_finite() && bbox[3].is_finite() {
      self.has_draw = true;
      if bbox[0] < self.x0 {
        self.x0 = bbox[0];
      }
      if bbox[1] < self.y0 {
        self.y0 = bbox[1];
      }
      if bbox[2] > self.x1 {
        self.x1 = bbox[2];
      }
      if bbox[3] > self.y1 {
        self.y1 = bbox[3];
      }
    } else {
      self.has_draw = true;
      self.unknown = true;
    }
  }

  #[inline]
  fn to_array(&self) -> [f32; 4] {
    if self.unknown || !self.has_draw || self.x0 > self.x1 || self.y0 > self.y1 {
      [1.0, 1.0, 0.0, 0.0]
    } else {
      [self.x0, self.y0, self.x1, self.y1]
    }
  }
}

#[inline]
fn contours_bbox(contours: &[Contour]) -> Option<[f32; 4]> {
  let mut x0 = f32::INFINITY;
  let mut y0 = f32::INFINITY;
  let mut x1 = f32::NEG_INFINITY;
  let mut y1 = f32::NEG_INFINITY;
  for c in contours {
    for p in &c.points {
      if p.x < x0 {
        x0 = p.x;
      }
      if p.y < y0 {
        y0 = p.y;
      }
      if p.x > x1 {
        x1 = p.x;
      }
      if p.y > y1 {
        y1 = p.y;
      }
    }
  }
  if x0 <= x1 && y0 <= y1 && x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() {
    Some([x0, y0, x1, y1])
  } else {
    None
  }
}

#[derive(Default)]
struct LayerReplayCache {
  env: (usize, u64, u32, u32, bool, bool, u32),
  entries: crate::compat::FastMap<u128, ReplayLayer>,
  /// Side table of device-space contour bboxes ONLY for layers recorded while
  /// probing a non-inverted matte source (empty on non-matte compositions so
  /// `ReplayLayer` stays compact for higher cache density).
  matte_bboxes: crate::compat::FastMap<u128, [f32; 4]>,
  bytes: usize,
  max_bytes: usize,
}

impl LayerReplayCache {
  #[inline]
  fn sync_env(&mut self, comp: &Composition, width: u32, height: u32, options: crate::RenderOptions, bypass: bool) {
    let comp_sig = (u64::from(comp.width) << 32)
      ^ u64::from(comp.height)
      ^ (comp.layers.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
      ^ (comp.assets.len() as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
      ^ u64::from(comp.in_point.to_bits())
      ^ (u64::from(comp.out_point.to_bits()) << 32);
    let env = (comp as *const Composition as usize, comp_sig, width, height, options.antialias, !options.alpha_only, options.curve_tolerance.to_bits());
    if self.env != env {
      self.entries.clear();
      self.matte_bboxes.clear();
      self.bytes = 0;
      self.env = env;
    }
    let px = (width as usize).saturating_mul(height as usize);
    self.max_bytes = if bypass {
      0
    } else if px <= 160 * 160 {
      REPLAY_CACHE_BYTES_SMALL
    } else {
      REPLAY_CACHE_BYTES_LARGE
    };
  }

  #[inline]
  fn has_room(&self) -> bool {
    self.entries.len() < REPLAY_CACHE_ENTRIES && self.bytes < self.max_bytes
  }

  #[allow(clippy::too_many_arguments)]
  fn try_replay(
    &self,
    sig: u128,
    layer: &Layer,
    frame_bits: u32,
    matrix: &Mat2x3,
    opacity: f32,
    color: Option<Color>,
    clip: &ClipQuad,
    scratch: &RenderScratch,
    bbox_out: Option<&mut BboxAccum>,
    renderer: &mut ActiveRenderer<'_, '_>,
  ) -> Result<bool> {
    if self.entries.is_empty() {
      return Ok(false);
    }
    let Some(entry) = self.entries.get(&sig) else {
      return Ok(false);
    };
    if !entry.context.matches(layer, frame_bits, matrix, opacity, color, clip) {
      return Ok(false);
    }
    let jobs = entry.jobs.as_slice();
    let tok = renderer.retention_token();
    if tok == 0 || entry.validated_token.get() != tok {
      if !jobs.iter().all(|j| renderer.retains_geometry(j.check_key())) {
        return Ok(false);
      }
      if tok != 0 {
        entry.validated_token.set(tok);
      }
    }
    if entry.points > 0 {
      scratch.budget.points(entry.points as usize)?;
    }
    if let Some(bbox) = bbox_out {
      if !jobs.is_empty() {
        if let Some(&b) = self.matte_bboxes.get(&sig) {
          bbox.mark_bbox(b);
        } else {
          bbox.has_draw = true;
          bbox.unknown = true;
        }
      }
    }
    for job in jobs {
      renderer.status()?;
      match &job.paint {
        ReplayPaint::Solid(paint) => renderer.draw_replay(job.key(), &job.cost_memo, Paint::Solid(*paint)),
        ReplayPaint::Gradient(paint) => renderer.draw_replay(job.key(), &job.cost_memo, Paint::Gradient(paint)),
      }
    }
    renderer.status()?;
    Ok(true)
  }

  fn insert(&mut self, sig: u128, context: ReplayContext, mut jobs: ReplayJobs, matte_bbox: Option<[f32; 4]>, points: usize) {
    if !self.has_room() || jobs.is_empty() {
      return;
    }
    if let ReplayJobs::Many(v) = &mut jobs {
      if v.capacity() > v.len().saturating_mul(2) {
        v.shrink_to_fit();
      }
    }
    let bytes = core::mem::size_of::<ReplayLayer>()
      .saturating_add(context.clip.capacity().saturating_mul(core::mem::size_of::<[u32; 8]>()))
      .saturating_add(jobs.heap_bytes())
      .saturating_add(64);
    if self.bytes.saturating_add(bytes) > self.max_bytes {
      return;
    }
    if let Some(prev) = self.entries.remove(&sig) {
      self.bytes = self.bytes.saturating_sub(prev.bytes);
    }
    self.bytes = self.bytes.saturating_add(bytes);
    if self.entries.is_empty() {
      // Start the table at a typical sticker's distinct layer states:
      // doubling from empty rehashed and copied every entry into fresh
      // pages at 3, 6, 12, 24... frames of an animated layer, each a spike
      // as large as a whole small-canvas frame. 64 entries keeps peak RSS
      // unchanged (128 measured +40 KB per 320-720 px instance).
      self.entries.reserve(REPLAY_CACHE_INITIAL_ENTRIES);
    }
    if let Some(b) = matte_bbox {
      if self.matte_bboxes.len() < 128 {
        self.matte_bboxes.insert(sig, b);
      }
    }
    self.entries.insert(
      sig,
      ReplayLayer {
        context,
        jobs,
        points: points.min(u32::MAX as usize) as u32,
        bytes,
        validated_token: core::cell::Cell::new(0),
      },
    );
  }
}

#[derive(Clone)]
enum CachedPaint {
  Solid(SolidPaint),
  Gradient(GradientPaint),
}

#[derive(Clone)]
struct CachedJob {
  key: u128,
  contours: Vec<Contour>,
  paint: CachedPaint,
}

impl CachedJob {
  fn replay(&self, tx: f32, ty: f32, layer_alpha: f32, renderer: &mut ActiveRenderer<'_, '_>) {
    let key = translated_key(self.key, tx, ty);
    let geometry = Geometry::translated(&self.contours, key, tx, ty);
    match &self.paint {
      CachedPaint::Solid(paint) => {
        let mut paint = *paint;
        // An animated layer opacity recorded a 1.0 paint; re-apply the
        // current fraction (the coverage is geometry-only, so this stays a cheap
        // per-frame solid blend over the covered pixels — byte-exact fold).
        if layer_alpha < 1.0 {
          paint.opacity = layer_alpha;
        }
        draw_guarded(renderer, geometry, Paint::Solid(paint));
      }
      CachedPaint::Gradient(paint) => {
        let mut paint = paint.clone();
        paint.transform.tx -= paint.transform.a * tx + paint.transform.c * ty;
        paint.transform.ty -= paint.transform.b * tx + paint.transform.d * ty;
        paint.source_key = translated_key(paint.source_key, tx, ty);
        paint.alpha = opacity_byte(layer_alpha) as u8;
        draw_guarded(renderer, geometry, Paint::Gradient(&paint));
      }
    }
  }
}

fn translated_key(key: u128, tx: f32, ty: f32) -> u128 {
  if tx == 0.0 && ty == 0.0 {
    return key;
  }
  let mut lo = key as u64;
  let mut hi = (key >> 64) as u64;
  for word in [tx.to_bits(), ty.to_bits()] {
    lo = (lo ^ u64::from(word)).wrapping_mul(0x100_0000_01b3);
    hi ^= lo.rotate_left(17).wrapping_add(u64::from(word));
    hi = hi.wrapping_mul(0x9e37_79b1_85eb_ca87);
  }
  (u128::from(hi) << 64) | u128::from(lo)
}

#[derive(Clone)]
struct StaticContext {
  composition: usize,
  layer: usize,
  matrix: [u32; 9],
  opacity: u32,
  color: [u32; 5],
  width: usize,
  height: usize,
  antialias: bool,
  curve_tolerance: u32,
  clip: Vec<[u32; 8]>,
  /// Layer opacity is animated: the paint is frozen at 100% and the current
  /// frame's opacity is re-applied at replay.
  dynamic: bool,
}

impl StaticContext {
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn new(
    comp: &Composition,
    layer: &Layer,
    matrix: Mat2x3,
    opacity: f32,
    color: Option<Color>,
    width: usize,
    height: usize,
    antialias: bool,
    curve_tolerance: f32,
    clip: &ClipQuad,
    dynamic: bool,
  ) -> Self {
    let color = match color {
      Some(color) => [1, color.r.to_bits(), color.g.to_bits(), color.b.to_bits(), color.a.to_bits()],
      None => [0; 5],
    };
    Self {
      composition: comp as *const Composition as usize,
      layer: layer as *const Layer as usize,
      matrix: [
        matrix.a.to_bits(),
        matrix.b.to_bits(),
        matrix.c.to_bits(),
        matrix.d.to_bits(),
        matrix.tx.to_bits(),
        matrix.ty.to_bits(),
        matrix.px.to_bits(),
        matrix.py.to_bits(),
        matrix.pw.to_bits(),
      ],
      opacity: opacity.to_bits(),
      color,
      width,
      height,
      antialias,
      curve_tolerance: curve_tolerance.to_bits(),
      clip: clip
        .iter()
        .map(|quad| {
          [
            quad[0].x.to_bits(),
            quad[0].y.to_bits(),
            quad[1].x.to_bits(),
            quad[1].y.to_bits(),
            quad[2].x.to_bits(),
            quad[2].y.to_bits(),
            quad[3].x.to_bits(),
            quad[3].y.to_bits(),
          ]
        })
        .collect(),
      dynamic,
    }
  }

  fn signature(&self) -> u128 {
    let mut lo = 0xcbf2_9ce4_8422_2325u64;
    let mut hi = 0x9e37_79b9_7f4a_7c15u64;
    let mut mix = |word: u64| {
      lo = (lo ^ word).wrapping_mul(0x100_0000_01b3);
      hi ^= lo.rotate_left(17).wrapping_add(word);
      hi = hi.wrapping_mul(0x9e37_79b1_85eb_ca87);
    };
    for word in [
      self.composition as u64,
      self.layer as u64,
      self.width as u64,
      self.height as u64,
      self.antialias as u64,
      self.curve_tolerance as u64,
      self.opacity as u64,
    ] {
      mix(word);
    }
    for &word in &self.matrix {
      mix(u64::from(word));
    }
    for &word in &self.color {
      mix(u64::from(word));
    }
    for quad in &self.clip {
      for &word in quad {
        mix(u64::from(word));
      }
    }
    (u128::from(hi) << 64) | u128::from(lo)
  }
}

impl PartialEq for StaticContext {
  fn eq(&self, other: &Self) -> bool {
    self.composition == other.composition
      && self.layer == other.layer
      && self.matrix == other.matrix
      && self.opacity == other.opacity
      && self.color == other.color
      && self.width == other.width
      && self.height == other.height
      && self.antialias == other.antialias
      && self.curve_tolerance == other.curve_tolerance
      && self.clip == other.clip
      && self.dynamic == other.dynamic
  }
}

struct CachedLayerJobs {
  context: StaticContext,
  jobs: Vec<CachedJob>,
  bytes: usize,
  /// Jobs were painted frozen at 100% because the layer opacity animates; every
  /// replay must re-apply the current frame's layer opacity on top.
  apply_layer_alpha: bool,
}

struct StaticJobCache {
  entries: crate::compat::FastMap<u128, CachedLayerJobs>,
  seen: crate::compat::FastSet<u128>,
  rejected: crate::compat::FastSet<u128>,
  static_flags: crate::compat::FastMap<(usize, usize), bool>,
  static_fast_comp: usize,
  static_fast: [(usize, bool); 64],
  bytes: usize,
  bypass: bool,
  #[cfg(test)]
  hits: usize,
}

impl Default for StaticJobCache {
  fn default() -> Self {
    Self {
      entries: Default::default(),
      seen: Default::default(),
      rejected: Default::default(),
      static_flags: Default::default(),
      static_fast_comp: 0,
      static_fast: [(0, false); 64],
      bytes: 0,
      bypass: false,
      #[cfg(test)]
      hits: 0,
    }
  }
}

impl StaticJobCache {
  #[inline]
  fn layer_is_static(&mut self, composition: &Composition, layer: &Layer) -> bool {
    let comp_ptr = composition as *const Composition as usize;
    let layer_ptr = layer as *const Layer as usize;
    if self.static_fast_comp != comp_ptr {
      self.static_fast_comp = comp_ptr;
      self.static_fast = [(0, false); 64];
    }
    let slot = ((layer_ptr >> 6) ^ (layer_ptr >> 12)) & 63;
    let entry = self.static_fast[slot];
    if entry.0 == layer_ptr {
      return entry.1;
    }
    let key = (comp_ptr, layer_ptr);
    let is_static = if let Some(&cached) = self.static_flags.get(&key) {
      cached
    } else {
      let computed = shapes_static(&layer.shapes);
      if !self.bypass && self.static_flags.len() < 2048 {
        self.static_flags.insert(key, computed);
      }
      computed
    };
    self.static_fast[slot] = (layer_ptr, is_static);
    is_static
  }

  fn replay(&mut self, signature: u128, context: &StaticContext, tx: f32, ty: f32, layer_alpha: f32, mut bbox_out: Option<&mut BboxAccum>, renderer: &mut ActiveRenderer<'_, '_>) -> bool {
    if self.entries.is_empty() {
      return false;
    }
    let Some(entry) = self.entries.get(&signature) else {
      return false;
    };
    // A hash collision is a miss, never an incorrect replay.
    if entry.context != *context {
      return false;
    }
    // Frozen-at-100% layers (animated layer opacity) pick up the current frame's
    // opacity here; baked layers replay at 1.0 and keep their paint opacity.
    let alpha = if entry.apply_layer_alpha { layer_alpha } else { 1.0 };
    for job in &entry.jobs {
      if renderer.status().is_err() {
        break;
      }
      if let Some(bbox) = bbox_out.as_deref_mut() {
        bbox.mark_contours(&job.contours, tx, ty);
      }
      job.replay(tx, ty, alpha, renderer);
    }
    #[cfg(test)]
    {
      self.hits += 1;
    }
    true
  }

  fn should_record(&mut self, signature: u128) -> bool {
    if self.bypass {
      return false;
    }
    if !self.rejected.is_empty() && self.rejected.contains(&signature) {
      return false;
    }
    if !self.seen.is_empty() && self.seen.remove(&signature) {
      return true;
    }
    if self.seen.len() >= STATIC_JOB_CACHE_ENTRIES {
      self.seen.clear();
    }
    self.seen.insert(signature);
    false
  }

  fn insert(&mut self, signature: u128, context: StaticContext, jobs: Vec<CachedJob>) {
    let bytes = static_jobs_bytes(&context, &jobs);
    if bytes > STATIC_JOB_ENTRY_BYTES {
      self.reject(signature);
      return;
    }
    if let Some(previous) = self.entries.remove(&signature) {
      self.bytes = self.bytes.saturating_sub(previous.bytes);
    }
    if self.entries.len() >= STATIC_JOB_CACHE_ENTRIES || self.bytes.saturating_add(bytes) > STATIC_JOB_CACHE_BYTES {
      self.reject(signature);
      return;
    }
    self.bytes = self.bytes.saturating_add(bytes);
    let apply_layer_alpha = context.dynamic;
    self.entries.insert(
      signature,
      CachedLayerJobs {
        context,
        jobs,
        bytes,
        apply_layer_alpha,
      },
    );
  }

  fn reject(&mut self, signature: u128) {
    if self.rejected.len() >= STATIC_JOB_CACHE_ENTRIES {
      self.rejected.clear();
    }
    self.rejected.insert(signature);
  }
}

fn static_jobs_bytes(context: &StaticContext, jobs: &Vec<CachedJob>) -> usize {
  let mut bytes = core::mem::size_of::<CachedLayerJobs>()
    .saturating_add(context.clip.capacity().saturating_mul(core::mem::size_of::<[u32; 8]>()))
    .saturating_add(jobs.capacity().saturating_mul(core::mem::size_of::<CachedJob>()));
  let mut gradient_luts: Vec<*const [u32; GRADIENT_LUT_SIZE]> = Vec::new();
  for job in jobs {
    bytes = bytes.saturating_add(job.contours.capacity().saturating_mul(core::mem::size_of::<Contour>()));
    for contour in &job.contours {
      bytes = bytes
        .saturating_add(contour.points.capacity().saturating_mul(core::mem::size_of::<Vec2>()))
        .saturating_add(contour.anchors.capacity().saturating_mul(core::mem::size_of::<bool>()));
    }
    if let CachedPaint::Gradient(paint) = &job.paint {
      let ptr = paint.lut.as_ptr();
      if !gradient_luts.contains(&ptr) {
        gradient_luts.push(ptr);
        bytes = bytes.saturating_add(core::mem::size_of::<[u32; GRADIENT_LUT_SIZE]>());
      }
    }
  }
  bytes.saturating_add(gradient_luts.capacity().saturating_mul(core::mem::size_of::<*const [u32; GRADIENT_LUT_SIZE]>()))
}

impl FrameWalker {
  /// Evaluates `composition` at `frame_index` and synchronously streams its
  /// renderer-neutral drawing operations into `renderer`.
  pub fn render(&mut self, composition: &Composition, frame_index: f32, width: u32, height: u32, options: crate::RenderOptions, renderer: &mut impl FrameRenderer) -> Result<()> {
    super::budget::validate_model(composition)?;
    self.render_validated_dyn(composition, frame_index, width, height, options, renderer, true)
  }

  #[inline]
  pub(crate) fn render_validated(&mut self, composition: &Composition, frame_index: f32, width: u32, height: u32, options: crate::RenderOptions, renderer: &mut impl FrameRenderer) -> Result<()> {
    self.render_validated_dyn(composition, frame_index, width, height, options, renderer, false)
  }

  #[cold]
  #[inline(never)]
  fn reset_on_error(&mut self) {
    *self = Self::default();
  }

  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn render_validated_dyn(
    &mut self,
    composition: &Composition,
    frame_index: f32,
    width: u32,
    height: u32,
    options: crate::RenderOptions,
    renderer: &mut dyn FrameRenderer,
    check_inner_status: bool,
  ) -> Result<()> {
    super::budget::canvas_size(width, height)?;
    if self.costs_size != (width, height) {
      self.pixel_costs.clear();
      self.costs_size = (width, height);
    }
    self.replay_cache.sync_env(composition, width, height, options, self.bypass);
    self.static_jobs.bypass = self.bypass;
    self.scratch.budget = super::budget::Budget::default();
    let empty_costs = crate::compat::FastMap::with_hasher(self.pixel_costs.hasher().clone());
    let mut dyn_renderer = DynRenderer {
      inner: renderer,
      check_inner_status,
    };
    let mut guarded = super::budget::GuardedRenderer::new(&mut dyn_renderer, width, height, core::mem::replace(&mut self.pixel_costs, empty_costs));
    guarded.memo_costs = !self.bypass;
    let result = walk_frame(composition, frame_index, width, height, options, self, &mut guarded);
    let result = result.and_then(|()| guarded.status());
    if result.is_ok() {
      self.pixel_costs = guarded.pixel_costs;
      self.scratch.trim_geometry_pools();
    } else {
      self.reset_on_error();
    }
    result
  }
}

/// Evaluates one frame and synchronously invokes `renderer` without
/// allocating an owned operation or contour list.
pub fn walk_frame_into(comp: &Composition, frame_index: f32, width: u32, height: u32, options: crate::RenderOptions, renderer: &mut impl FrameRenderer) -> Result<()> {
  let mut walker = FrameWalker::default();
  walker.render(comp, frame_index, width, height, options, renderer)
}

#[inline]
fn draw_guarded(renderer: &mut ActiveRenderer<'_, '_>, geometry: Geometry<'_>, paint: Paint<'_>) {
  renderer.draw(geometry, paint);
}

fn walk_frame(comp: &Composition, frame_index: f32, width: u32, height: u32, options: crate::RenderOptions, walker: &mut FrameWalker, renderer: &mut ActiveRenderer<'_, '_>) -> Result<()> {
  let limits = Limits::default();
  if width == 0 || height == 0 || width > limits.max_dimension || height > limits.max_dimension {
    return Err(Error::InvalidLottie {
      offset: 0,
      what: "render size out of range",
    });
  }

  let max_frame = comp.frame_count().saturating_sub(1) as f32;
  let frame_in_range = if frame_index.is_finite() { frame_index.clamp(0.0, max_frame) } else { 0.0 };
  let frame = comp.in_point + frame_in_range;
  let base = Mat2x3::scale(width as f32 / comp.width.max(1) as f32, height as f32 / comp.height.max(1) as f32);

  let FrameWalker { scratch, static_jobs, replay_cache, .. } = walker;
  let ctx = RenderCtx {
    comp,
    continuous: frame_in_range.fract() != 0.0,
    #[cfg(test)]
    antialias: options.antialias,
    curve_tolerance: options.curve_tolerance,
  };
  ctx.collect_layers(
    scratch,
    static_jobs,
    replay_cache,
    width as usize,
    height as usize,
    options.antialias,
    !options.alpha_only,
    false,
    &comp.layers,
    base,
    frame,
    1.0,
    None,
    &Vec::new(),
    0,
    None,
    renderer,
  )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrecompNeed {
  Empty,
  Direct,
  Isolate,
}

const MAX_DEFERRED_DRAWS: usize = 32;
const MAX_DEFERRED_PTS: usize = 4096;

enum DeferredPaint {
  Solid(SolidPaint),
  Gradient(alloc::boxed::Box<GradientPaint>),
}

struct DeferredDraw {
  key: u128,
  contours: Vec<Contour>,
  borrowed: Option<usize>,
  bbox_i: [i32; 4],
  bbox_f: [f32; 4],
  paint: DeferredPaint,
}

fn layer_uses_luma_matte(comp: &Composition, layer: &Layer, depth: usize) -> bool {
  if depth > MAX_PRECOMP_DEPTH {
    return true;
  }
  if layer.kind != LayerKind::Precomp {
    return false;
  }
  let Some(asset) = layer.asset_index.and_then(|index| comp.assets.get(index)) else {
    return false;
  };
  for child in &asset.layers {
    if matches!(child.matte, Some(3 | 4)) {
      return true;
    }
    if child.kind == LayerKind::Precomp && layer_uses_luma_matte(comp, child, depth + 1) {
      return true;
    }
  }
  false
}

fn rule_of(rule: FillRule) -> Rule {
  match rule {
    FillRule::NonZero => Rule::NonZero,
    FillRule::EvenOdd => Rule::EvenOdd,
  }
}

fn gradient_paint_from_map(rule: FillRule, lut: GradientLut, map: &GradientMap, src_key: u128) -> GradientPaint {
  GradientPaint {
    rule: rule_of(rule),
    lut,
    transform: GradientTransform {
      a: map.inv.a,
      b: map.inv.b,
      c: map.inv.c,
      d: map.inv.d,
      tx: map.inv.tx,
      ty: map.inv.ty,
    },
    kind: match map.kind {
      GradientMapKind::Linear { sx, sy, dx, dy, inv_len_sq } => GradientKind::Linear { sx, sy, dx, dy, inv_len_sq },
      GradientMapKind::Radial { sx, sy, inv_r } => GradientKind::Radial { sx, sy, inv_r },
      GradientMapKind::Focal { fx, fy, dx, dy, a, r } => GradientKind::Focal { fx, fy, dx, dy, a, r },
    },
    source_key: src_key,
    alpha: 255,
  }
}

fn premul_rgba(color: Color, opacity: f32) -> u32 {
  let a = (color.a * opacity).clamp(0.0, 1.0);
  // Match Canvas::fill exactly: straight channels and paint alpha truncate
  // independently, then premultiplication uses rounded byte division.
  let ai = (a * 255.0) as u32;
  let premul = |channel: f32| {
    let straight = (channel.clamp(0.0, 1.0) * 255.0) as u32;
    (straight * ai + 127) / 255
  };
  let ri = premul(color.r);
  let gi = premul(color.g);
  let bi = premul(color.b);
  crate::pixel::pack_premultiplied_rgba(ri.min(255), gi.min(255), bi.min(255), ai.min(255))
}

fn geometry_key(contours: &[Contour], rule: Rule, width: usize, height: usize, antialias: bool) -> u128 {
  let mut lo = 0xcbf2_9ce4_8422_2325u64;
  let mut hi = 0x9e37_79b9_7f4a_7c15u64;
  for contour in contours {
    for point in &contour.points {
      for word in [point.x.to_bits(), point.y.to_bits()] {
        lo = (lo ^ u64::from(word)).wrapping_mul(0x100_0000_01b3);
        hi ^= lo.rotate_left(17).wrapping_add(u64::from(word));
        hi = hi.wrapping_mul(0x9e37_79b1_85eb_ca87);
      }
    }
  }
  lo ^= match rule {
    Rule::NonZero => 0,
    Rule::EvenOdd => 1,
  };
  for word in [width as u64, height as u64, u64::from(antialias)] {
    lo = (lo ^ word).wrapping_mul(0x100_0000_01b3);
    hi ^= lo.rotate_left(17).wrapping_add(word);
    hi = hi.wrapping_mul(0x9e37_79b1_85eb_ca87);
  }
  (u128::from(hi) << 64) | u128::from(lo)
}

impl RenderCtx<'_> {
  #[inline]
  fn precomp_child_frame(&self, layer: &Layer, frame: f32) -> f32 {
    let sr = if layer.time_stretch.abs() > 1e-6 { layer.time_stretch } else { 1.0 };
    let quant = |v: f32| if self.continuous { v } else { v.trunc() };
    match &layer.time_remap {
      Some(tm) => {
        let dur = (self.comp.out_point - self.comp.in_point - 1.0).max(0.0);
        let fr = self.comp.frame_rate.max(1e-6);
        let pos = if dur > 0.0 { (tm.eval(frame) * fr / dur).clamp(0.0, 1.0) } else { 0.0 };
        quant(pos * dur / sr)
      }
      None => quant((frame - layer.start_time) / sr),
    }
  }

  /// Classifies whether a translucent precomp needs an offscreen isolation
  /// surface at `frame`: `Empty` skips rendering completely, `Direct` folds
  /// opacity directly into the single visible child without double isolation,
  /// and `Isolate` allocates an offscreen surface.
  #[inline(never)]
  fn precomp_isolation_need(&self, layer: &Layer, frame: f32) -> PrecompNeed {
    let Some(asset) = layer.asset_index.and_then(|index| self.comp.assets.get(index)) else {
      return PrecompNeed::Empty;
    };
    let child_frame = self.precomp_child_frame(layer, frame);
    let layers = &asset.layers;
    let mut visible_count = 0usize;
    let mut only_child: Option<(&Layer, u32)> = None;
    for (idx, child) in layers.iter().enumerate() {
      if layers.get(idx + 1).is_some_and(|next| next.matte.is_some()) || !self.layer_visible(child, child_frame) {
        continue;
      }
      if matches!(child.kind, LayerKind::Null | LayerKind::Other(_)) && child.masks.is_empty() {
        continue;
      }
      if child.kind == LayerKind::Shape && child.shapes.is_empty() && child.masks.is_empty() {
        continue;
      }
      let child_op = if child.transform.is_static_identity {
        1.0
      } else {
        (child.transform.opacity.eval(child_frame) / 100.0).clamp(0.0, 1.0)
      };
      let child_op_byte = opacity_byte(child_op);
      if child_op_byte == 0 {
        continue;
      }
      if let Some(kind) = child.matte {
        let Some(src) = idx.checked_sub(1).and_then(|j| layers.get(j)) else {
          continue;
        };
        if !self.layer_visible(src, child_frame) {
          continue;
        }
        if kind == 1 {
          let src_op = if src.transform.is_static_identity {
            1.0
          } else {
            (src.transform.opacity.eval(child_frame) / 100.0).clamp(0.0, 1.0)
          };
          if opacity_byte(src_op) == 0 {
            continue;
          }
        }
      }
      visible_count += 1;
      if visible_count > 1 {
        return PrecompNeed::Isolate;
      }
      only_child = Some((child, child_op_byte));
    }
    let Some((child, child_op_byte)) = only_child else {
      return PrecompNeed::Empty;
    };
    if child_op_byte == 255 {
      return PrecompNeed::Direct;
    }
    if child.masks.is_empty() && child.matte.is_none() {
      match child.kind {
        LayerKind::Solid => return PrecompNeed::Direct,
        LayerKind::Shape if !shapes_have_multiple_visible_paints(&child.shapes, child_frame) => return PrecompNeed::Direct,
        _ => {}
      }
    }
    PrecompNeed::Isolate
  }

  #[allow(clippy::too_many_arguments)]
  fn collect_layers(
    &self,
    scratch: &mut RenderScratch,
    static_jobs: &mut StaticJobCache,
    replay_cache: &mut LayerReplayCache,
    width: usize,
    height: usize,
    antialias: bool,
    allow_src_key: bool,
    alpha_target: bool,
    layers: &[Layer],
    base: Mat2x3,
    frame: f32,
    opacity: f32,
    inherited_color: Option<Color>,
    clip: &ClipQuad,
    precomp_depth: usize,
    mut bbox_out: Option<&mut BboxAccum>,
    renderer: &mut ActiveRenderer<'_, '_>,
  ) -> Result<()> {
    if precomp_depth > MAX_PRECOMP_DEPTH {
      return Err(Error::LimitExceeded(crate::Limit::NestingDepth));
    }
    renderer.status()?;
    // 4-slot stack cache for `parent_chain_matrix` within this layer list:
    // sibling layers in character rigs share the same parent index, avoiding
    // repeated O(N) parent lookups and duplicate `sincosf` evaluations.
    let mut parent_cache = [(0i32, Mat2x3::IDENTITY); 4];
    let mut parent_cache_len = 0usize;
    let mut parent_cache_next = 0usize;
    let mut resolve_parent = |layer: &Layer| -> Mat2x3 {
      let Some(pid) = layer.parent else {
        return Mat2x3::IDENTITY;
      };
      for &(k, m) in &parent_cache[..parent_cache_len] {
        if k == pid {
          return m;
        }
      }
      let m = parent_chain_matrix(layers, layer, frame);
      if parent_cache_len < parent_cache.len() {
        parent_cache[parent_cache_len] = (pid, m);
        parent_cache_len += 1;
      } else {
        parent_cache[parent_cache_next] = (pid, m);
        parent_cache_next = (parent_cache_next + 1) & 3;
      }
      m
    };
    for (idx, layer) in layers.iter().enumerate().rev() {
      renderer.status()?;
      // Match rlottie's adjacent-matte behavior: `td` alone does not hide
      // a layer. Only an actual consumer directly below (`idx + 1`) marks it as matte-only.
      if layers.get(idx + 1).is_some_and(|next| next.matte.is_some()) || !self.layer_visible(layer, frame) {
        continue;
      }
      // Fast-skip non-drawing Null/Other layers (when unmasked) before touching
      // opacity, transforms, or parent chains.
      if matches!(layer.kind, LayerKind::Null | LayerKind::Other(_)) && layer.masks.is_empty() {
        continue;
      }
      let is_static_id = layer.transform.is_static_identity && !layer.auto_orient;
      let layer_opacity = if is_static_id {
        1.0
      } else {
        (layer.transform.opacity.eval(frame) / 100.0).clamp(0.0, 1.0)
      };
      let combined_opacity = opacity * layer_opacity;
      let group_opacity = opacity_byte(combined_opacity);
      if group_opacity == 0 {
        continue;
      }
      let m = if is_static_id {
        if layer.parent.is_some() {
          base.concat(resolve_parent(layer))
        } else {
          base
        }
      } else {
        let layer_m = layer_matrix_at(layer, frame);
        if layer.parent.is_some() {
          base.concat(resolve_parent(layer)).concat(layer_m)
        } else {
          base.concat(layer_m)
        }
      };
      if let Some(kind) = layer.matte {
        let Some(src) = idx.checked_sub(1).and_then(|j| layers.get(j)) else {
          continue;
        };
        // A track-matte consumer is transparent while its source layer is
        // outside [ip, op). Evaluating an inactive source leaks stale matte
        // artwork after its authored lifetime (real files use consecutive
        // matte sources to hand content off between frame ranges).
        if !self.layer_visible(src, frame) {
          continue;
        }
        let src_is_static_id = src.transform.is_static_identity && !src.auto_orient;
        let src_opacity = if src_is_static_id {
          1.0
        } else {
          (src.transform.opacity.eval(frame) / 100.0).clamp(0.0, 1.0)
        };
        let src_op_byte = opacity_byte(src_opacity);
        // Alpha matte with zero source opacity hides the consumer completely;
        // inverted alpha matte with zero source opacity is a no-op (factor=255).
        if kind == 1 && src_op_byte == 0 {
          continue;
        }
        if !(kind == 2 && src_op_byte == 0) {
          let use_alpha_source = alpha_target || ((kind == 1 || kind == 2) && !layer_uses_luma_matte(self.comp, src, 0));
          if use_alpha_source {
            renderer.save_alpha_layer();
          } else {
            renderer.save_layer();
          }
          let source_matrix = if src_is_static_id {
            if src.parent.is_some() {
              base.concat(resolve_parent(src))
            } else {
              base
            }
          } else {
            let src_m = layer_matrix_at(src, frame);
            if src.parent.is_some() {
              base.concat(resolve_parent(src)).concat(src_m)
            } else {
              base.concat(src_m)
            }
          };
          let non_inverted = kind == 1 || kind == 3;
          let mut src_bbox = BboxAccum::empty();
          // A matte source's layer opacity applies to its flattened result, not
          // independently to every child of a precomp. Carry it into the fused
          // matte composite instead of distributing it through the source tree.
          self.collect_layer_content(
            scratch,
            static_jobs,
            replay_cache,
            width,
            height,
            antialias,
            allow_src_key && !use_alpha_source,
            use_alpha_source,
            src,
            source_matrix,
            frame,
            1.0,
            inherited_color,
            clip,
            precomp_depth,
            1.0,
            false,
            if non_inverted { Some(&mut src_bbox) } else { None },
            renderer,
          )?;
          self.collect_masks(scratch, width, height, src, source_matrix, frame, clip, renderer)?;
          let mut skip_target = false;
          let mut clipped_target_quad: Option<ClipQuad> = None;
          if non_inverted {
            if !src_bbox.has_draw && !src_bbox.unknown {
              skip_target = true;
            } else if !src_bbox.unknown {
              let wf = width as f32;
              let hf = height as f32;
              let qx0 = src_bbox.x0.floor().clamp(0.0, wf);
              let qy0 = src_bbox.y0.floor().clamp(0.0, hf);
              let qx1 = src_bbox.x1.ceil().clamp(0.0, wf);
              let qy1 = src_bbox.y1.ceil().clamp(0.0, hf);
              if qx0 >= qx1 || qy0 >= qy1 {
                skip_target = true;
              } else if width.max(height) >= 512 && (qx1 - qx0) * (qy1 - qy0) < 0.85 * wf * hf {
                let mut tc = clip.clone();
                tc.push([Vec2::new(qx0, qy0), Vec2::new(qx1, qy0), Vec2::new(qx1, qy1), Vec2::new(qx0, qy1)]);
                clipped_target_quad = Some(tc);
              }
            }
          }
          if alpha_target {
            renderer.save_alpha_layer();
          } else {
            renderer.save_layer();
          }
          if !skip_target {
            let target_clip = clipped_target_quad.as_ref().unwrap_or(clip);
            self.collect_layer_content(
              scratch,
              static_jobs,
              replay_cache,
              width,
              height,
              antialias,
              allow_src_key,
              alpha_target,
              layer,
              m,
              frame,
              1.0,
              inherited_color,
              target_clip,
              precomp_depth,
              1.0,
              false,
              bbox_out.as_deref_mut(),
              renderer,
            )?;
            self.collect_masks(scratch, width, height, layer, m, frame, target_clip, renderer)?;
          } else if !layer.masks.is_empty() {
            // Preserve mask-count DoS limit check even when matte source is empty.
            if layer.masks.len() > Limits::default().max_masks_per_layer {
              return Err(Error::LimitExceeded(crate::Limit::MasksPerLayer));
            }
          }
          renderer.end_layer(Composite::Matte {
            kind,
            opacity: group_opacity as u8,
            source_opacity: src_op_byte as u8,
          });
          continue;
        }
      }
      let mut complex_precomp = false;
      if layer.kind == LayerKind::Precomp && group_opacity < 255 {
        match self.precomp_isolation_need(layer, frame) {
          PrecompNeed::Empty if layer.masks.is_empty() => continue,
          PrecompNeed::Empty => complex_precomp = false,
          PrecompNeed::Direct => {
            // Only fold an animated precomp opacity at small resolutions if it
            // is static; otherwise keep the child isolated at 100% so its
            // gradient LUT / coverage cache entries stay reusable across frames.
            complex_precomp = width.max(height) < 512 && !layer.transform.opacity.is_static();
          }
          PrecompNeed::Isolate => complex_precomp = true,
        }
      }
      // Layer opacity applies to the flattened result of a shape layer.
      // Folding it into every fill/stroke makes overlapping paints more
      // opaque than authored (notably cloud shading made from several
      // overlapping white shapes).
      let translucent_shape = if group_opacity < 255 && layer.kind == LayerKind::Shape {
        shapes_have_multiple_visible_paints(&layer.shapes, frame)
      } else {
        false
      };
      // Disjoint-bbox & single-draw opacity folding: when an unmasked
      // translucent shape layer has multiple authored paints, check if the
      // evaluated paints are pairwise disjoint (or <= 1 paint). If so, fold
      // `combined_opacity` directly into each paint and skip the offscreen
      // surface completely.
      if translucent_shape && layer.masks.is_empty() && width.max(height) >= 512 {
        self.collect_translucent_shape(
          scratch,
          static_jobs,
          replay_cache,
          width,
          height,
          antialias,
          allow_src_key,
          alpha_target,
          layer,
          m,
          frame,
          combined_opacity,
          group_opacity as u8,
          inherited_color,
          clip,
          bbox_out.as_deref_mut(),
          renderer,
        )?;
        continue;
      }
      let isolate = !layer.masks.is_empty() || translucent_shape || (group_opacity < 255 && complex_precomp);
      if isolate {
        if alpha_target {
          renderer.save_alpha_layer();
        } else {
          renderer.save_layer();
        }
      }
      // A single paint can absorb a *constant* layer opacity into its fill and
      // still replay a static flattened job (byte-exact, baked LUT). When the
      // layer opacity animates, the folded paint changes every frame and the
      // static-job cache never hits. Freeze the fill at 100% (constant →
      // geometry + gradient source stay cached) and re-apply the current alpha on
      // *every* emission: cache hits, record frames and the deferred loop all
      // thread `combined_opacity` straight into the paint (SolidPaint.opacity /
      // GradientPaint.alpha) — no offscreen surface, byte-exact fold.
      // Small-icon regime: the frozen canonical replay wins there; above 224 the
      // per-pixel gradient re-composite outweighs the saved walk (measured on
      // NeonEmoji), so bake the opacity and stay byte-close to baseline.
      let dynamic_translucent = !isolate
        && group_opacity < 255
        && layer.kind == LayerKind::Shape
        && !layer.transform.opacity.is_static()
        && layer.transform.geometry_static()
        && static_jobs.layer_is_static(self.comp, layer)
        && clip.is_empty()
        && width.max(height) <= 224;
      let decorrelated_alpha = if dynamic_translucent { combined_opacity } else { 1.0 };
      self.collect_layer_content(
        scratch,
        static_jobs,
        replay_cache,
        width,
        height,
        antialias,
        allow_src_key,
        alpha_target,
        layer,
        m,
        frame,
        if isolate {
          1.0
        } else if dynamic_translucent {
          1.0
        } else {
          combined_opacity
        },
        inherited_color,
        clip,
        precomp_depth,
        decorrelated_alpha,
        dynamic_translucent,
        bbox_out.as_deref_mut(),
        renderer,
      )?;
      if !layer.masks.is_empty() {
        self.collect_masks(scratch, width, height, layer, m, frame, clip, renderer)?;
      }
      if isolate {
        renderer.end_layer(Composite::Over { opacity: group_opacity as u8 });
      }
    }
    Ok(())
  }

  /// Evaluates an unmasked translucent multi-paint shape layer without
  /// eagerly pushing an offscreen surface. If all emitted paints have pairwise
  /// disjoint bounding boxes (or at most 1 paint is emitted), folds
  /// `combined_opacity` directly into each paint and avoids offscreen
  /// allocation, compositing, and clearing.
  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn collect_translucent_shape(
    &self,
    scratch: &mut RenderScratch,
    static_jobs: &mut StaticJobCache,
    replay_cache: &mut LayerReplayCache,
    width: usize,
    height: usize,
    antialias: bool,
    allow_src_key: bool,
    alpha_target: bool,
    layer: &Layer,
    m: Mat2x3,
    frame: f32,
    combined_opacity: f32,
    group_opacity: u8,
    inherited_color: Option<Color>,
    clip: &ClipQuad,
    mut bbox_out: Option<&mut BboxAccum>,
    renderer: &mut ActiveRenderer<'_, '_>,
  ) -> Result<()> {
    renderer.status()?;
    if layer.shapes.len() > Limits::default().max_shapes_per_layer {
      return Err(Error::LimitExceeded(crate::Limit::ShapesPerLayer));
    }
    let color_override = layer.color_override.or(inherited_color);
    let layer_static = static_jobs.layer_is_static(self.comp, layer);
    let replay_frame_bits = if layer_static { 0 } else { frame.to_bits() };
    let can_replay = !replay_cache.entries.is_empty() || replay_cache.has_room();
    let direct_sig = if can_replay {
      Some(replay_signature(layer, replay_frame_bits, &m, combined_opacity, color_override, clip))
    } else {
      None
    };
    if let Some(dsig) = direct_sig {
      if replay_cache.try_replay(dsig, layer, replay_frame_bits, &m, combined_opacity, color_override, clip, scratch, bbox_out.as_deref_mut(), renderer)? {
        return Ok(());
      }
    }
    // Check if an earlier pass already proved this layer overlaps and cached it
    // at opacity 1.0; if so, replay inside an isolated layer immediately.
    let iso_sig = if can_replay {
      Some(replay_signature(layer, replay_frame_bits, &m, 1.0, color_override, clip))
    } else {
      None
    };
    if let Some(isig) = iso_sig {
      if !replay_cache.entries.is_empty() && replay_cache.entries.contains_key(&isig) {
        if alpha_target {
          renderer.save_alpha_layer();
        } else {
          renderer.save_layer();
        }
        let hit = replay_cache.try_replay(isig, layer, replay_frame_bits, &m, 1.0, color_override, clip, scratch, bbox_out.as_deref_mut(), renderer)?;
        if hit {
          renderer.end_layer(Composite::Over { opacity: group_opacity });
          return Ok(());
        }
        // Cache entry existed but coverage was evicted; continue into the
        // already-opened isolated layer via `collect_layer_content`.
        self.collect_layer_content(
          scratch,
          static_jobs,
          replay_cache,
          width,
          height,
          antialias,
          allow_src_key,
          alpha_target,
          layer,
          m,
          frame,
          1.0,
          inherited_color,
          clip,
          0,
          1.0,
          false,
          bbox_out,
          renderer,
        )?;
        renderer.end_layer(Composite::Over { opacity: group_opacity });
        return Ok(());
      }
    }

    let mut walker = ShapeWalker {
      scratch,
      frame,
      clip,
      curve_tolerance: self.curve_tolerance,
      width,
      height,
      antialias,
      color_override,
      unbounded: false,
    };
    let mut arena = core::mem::take(&mut walker.scratch.shape_arena);
    let mut pending = core::mem::take(&mut walker.scratch.shape_pending);
    let mut deferred: Vec<DeferredDraw> = Vec::new();
    let mut deferred_pts = 0usize;
    let mut spilled = false;
    let mut record_replay_iso = iso_sig.is_some() && replay_cache.has_room();
    let mut replay_jobs_iso = ReplayJobs::Empty;
    let mut layer_bbox = BboxAccum::empty();

    let mut on_job = |renderer: &mut ActiveRenderer<'_, '_>, scratch: &mut RenderScratch, job: DrawJob, arena: &[(Contour, bool)]| -> Result<()> {
      if spilled {
        return emit_draw_job(scratch, job, arena, renderer, None, &mut record_replay_iso, &mut replay_jobs_iso, allow_src_key, true, Some(&mut layer_bbox));
      }
      let (key, contours, borrowed, paint, is_opaque_grad) = match job {
        DrawJob::Solid {
          key,
          contours,
          borrowed,
          rule,
          color,
          opacity,
          ..
        } => {
          let paint = DeferredPaint::Solid(SolidPaint {
            rule: rule_of(rule),
            rgba: premul_rgba(color, opacity),
            color,
            opacity,
          });
          (key, contours, borrowed, paint, true)
        }
        DrawJob::Gradient {
          key,
          src_key,
          contours,
          borrowed,
          rule,
          lut,
          map,
          ..
        } => {
          let gradient = gradient_paint_from_map(rule, lut, &map, src_key);
          (key, contours, borrowed, DeferredPaint::Gradient(alloc::boxed::Box::new(gradient)), true)
        }
      };
      let geom = borrowed.and_then(|i| arena.get(i).map(|(c, _)| core::slice::from_ref(c))).unwrap_or(&contours);
      let pts: usize = geom.iter().map(|c| c.points.len()).sum();
      let bbox_opt = if geom.is_empty() { None } else { contours_bbox(geom) };
      let mut can_buffer = is_opaque_grad && deferred.len() < MAX_DEFERRED_DRAWS && deferred_pts.saturating_add(pts) <= MAX_DEFERRED_PTS;
      let mut bbox_i = [0i32; 4];
      let mut bbox_f = [1.0f32, 1.0, 0.0, 0.0];
      if let Some(bf) = bbox_opt {
        bbox_f = bf;
        bbox_i = [
          (bf[0].floor() as i32).saturating_sub(1),
          (bf[1].floor() as i32).saturating_sub(1),
          (bf[2].ceil() as i32).saturating_add(1),
          (bf[3].ceil() as i32).saturating_add(1),
        ];
        if can_buffer {
          for prev in &deferred {
            if bbox_i[0] < prev.bbox_i[2] && prev.bbox_i[0] < bbox_i[2] && bbox_i[1] < prev.bbox_i[3] && prev.bbox_i[1] < bbox_i[3] {
              can_buffer = false;
              break;
            }
          }
        }
      } else if geom.is_empty() && !renderer.retains_geometry(key) {
        scratch.recycle_contours(contours);
        return Ok(());
      } else {
        can_buffer = false;
      }

      if can_buffer {
        deferred_pts = deferred_pts.saturating_add(pts);
        deferred.push(DeferredDraw {
          key,
          contours,
          borrowed,
          bbox_i,
          bbox_f,
          paint,
        });
        return Ok(());
      }

      spilled = true;
      if alpha_target {
        renderer.save_alpha_layer();
      } else {
        renderer.save_layer();
      }
      for d in deferred.drain(..) {
        emit_deferred_draw(scratch, d, arena, renderer, 1.0, 255, &mut record_replay_iso, &mut replay_jobs_iso, allow_src_key, Some(&mut layer_bbox));
      }
      emit_deferred_draw(
        scratch,
        DeferredDraw {
          key,
          contours,
          borrowed,
          bbox_i,
          bbox_f,
          paint,
        },
        arena,
        renderer,
        1.0,
        255,
        &mut record_replay_iso,
        &mut replay_jobs_iso,
        allow_src_key,
        Some(&mut layer_bbox),
      );
      Ok(())
    };
    let collect_res = walker.walk_and_eval(&layer.shapes, layer.has_anchor_consumer, m, 1.0, &mut arena, &mut pending, allow_src_key, false, renderer, &mut on_job);

    if collect_res.is_ok() {
      if spilled {
        renderer.end_layer(Composite::Over { opacity: group_opacity });
      } else if !deferred.is_empty() {
        let mut record_replay_direct = direct_sig.is_some() && replay_cache.has_room();
        let mut replay_jobs_direct = ReplayJobs::Empty;
        for d in deferred.drain(..) {
          emit_deferred_draw(
            walker.scratch,
            d,
            &arena,
            renderer,
            combined_opacity,
            group_opacity,
            &mut record_replay_direct,
            &mut replay_jobs_direct,
            allow_src_key,
            Some(&mut layer_bbox),
          );
        }
        if record_replay_direct && !replay_jobs_direct.is_empty() {
          if let Some(dsig) = direct_sig {
            let ctx = ReplayContext::new(layer, replay_frame_bits, &m, combined_opacity, color_override, clip);
            replay_cache.insert(dsig, ctx, replay_jobs_direct, bbox_out.as_ref().map(|_| layer_bbox.to_array()), collect_res.as_ref().copied().unwrap_or(0));
          }
        }
      }
    } else {
      for d in deferred.drain(..) {
        walker.scratch.recycle_contours(d.contours);
      }
      if spilled {
        renderer.end_layer(Composite::Over { opacity: group_opacity });
      }
    }

    for (contour, _) in arena.drain(..) {
      walker.scratch.put_contour(contour);
    }
    pending.clear();
    if arena.capacity() <= 1024 {
      walker.scratch.shape_arena = arena;
    }
    if pending.capacity() <= 1024 {
      walker.scratch.shape_pending = pending;
    }
    let total_points = collect_res?;
    if spilled && record_replay_iso && !replay_jobs_iso.is_empty() {
      if let Some(isig) = iso_sig {
        let ctx = ReplayContext::new(layer, replay_frame_bits, &m, 1.0, color_override, clip);
        replay_cache.insert(isig, ctx, replay_jobs_iso, bbox_out.as_ref().map(|_| layer_bbox.to_array()), total_points);
      }
    }
    if let Some(out) = bbox_out {
      if layer_bbox.has_draw {
        out.mark_bbox(layer_bbox.to_array());
      } else if layer_bbox.unknown {
        out.unknown = true;
      }
    }
    renderer.status()
  }

  #[allow(clippy::too_many_arguments)]
  fn collect_layer_content(
    &self,
    scratch: &mut RenderScratch,
    static_jobs: &mut StaticJobCache,
    replay_cache: &mut LayerReplayCache,
    width: usize,
    height: usize,
    antialias: bool,
    allow_src_key: bool,
    alpha_target: bool,
    layer: &Layer,
    m: Mat2x3,
    frame: f32,
    content_opacity: f32,
    inherited_color: Option<Color>,
    clip: &ClipQuad,
    precomp_depth: usize,
    layer_alpha: f32,
    dynamic_layer: bool,
    mut bbox_out: Option<&mut BboxAccum>,
    renderer: &mut ActiveRenderer<'_, '_>,
  ) -> Result<()> {
    renderer.status()?;
    if opacity_byte(content_opacity) == 0 {
      return Ok(());
    }
    let color_override = layer.color_override.or(inherited_color);
    match layer.kind {
      LayerKind::Shape => {
        // A device translation does not change static local contours or paint.
        // Retain one canonical (tx=ty=0) job list and supply the exact current
        // translation to the renderer. Clipped layers remain exact-context
        // cached because their clipped contour topology can change as they move.
        if layer.shapes.len() > Limits::default().max_shapes_per_layer {
          return Err(Error::LimitExceeded(crate::Limit::ShapesPerLayer));
        }
        let layer_static = static_jobs.layer_is_static(self.comp, layer);
        // Zero-contour coverage-backed replay: check BEFORE constructing
        // `StaticContext` so hits skip both the shape walk and `StaticContext`
        // hashing/allocation.
        let replay_frame_bits = if layer_static { 0 } else { frame.to_bits() };
        let replay_sig = if !dynamic_layer && (!replay_cache.entries.is_empty() || replay_cache.has_room()) {
          Some(replay_signature(layer, replay_frame_bits, &m, content_opacity, color_override, clip))
        } else {
          None
        };
        if let Some(rsig) = replay_sig {
          if replay_cache.try_replay(rsig, layer, replay_frame_bits, &m, content_opacity, color_override, clip, scratch, bbox_out.as_deref_mut(), renderer)? {
            return Ok(());
          }
        }
        let static_context = layer_static.then(|| {
          StaticContext::new(
            self.comp,
            layer,
            m,
            content_opacity,
            color_override,
            width,
            height,
            antialias,
            self.curve_tolerance,
            clip,
            dynamic_layer,
          )
        });
        let signature = static_context.as_ref().map(StaticContext::signature);
        let replay_hit = if let (Some(context), Some(signature)) = (static_context.as_ref(), signature) {
          static_jobs.replay(signature, context, 0.0, 0.0, layer_alpha, bbox_out.as_deref_mut(), renderer)
        } else {
          false
        };
        if replay_hit {
          return renderer.status();
        }
        // Dynamic layers rebuild and store the frozen canonical job on every miss so
        // they always emit with this frame's opacity; baked layers defer to the cap.
        let record = signature.is_some_and(|signature| dynamic_layer || static_jobs.should_record(signature));
        let mut record_replay = !record && replay_sig.is_some() && replay_cache.has_room();
        let mut replay_jobs = ReplayJobs::Empty;
        let mut layer_bbox = BboxAccum::empty();
        let track_bbox = bbox_out.is_some();
        let mut walker = ShapeWalker {
          scratch,
          frame,
          clip,
          curve_tolerance: self.curve_tolerance,
          width,
          height,
          antialias,
          color_override,
          unbounded: false,
        };
        let mut arena = core::mem::take(&mut walker.scratch.shape_arena);
        let mut pending = core::mem::take(&mut walker.scratch.shape_pending);
        let mut recorded = record.then(Vec::new);
        let emit = !record;
        let mut on_job = |renderer: &mut ActiveRenderer<'_, '_>, scratch: &mut RenderScratch, job: DrawJob, arena: &[(Contour, bool)]| -> Result<()> {
          emit_draw_job(
            scratch,
            job,
            arena,
            renderer,
            recorded.as_mut(),
            &mut record_replay,
            &mut replay_jobs,
            allow_src_key,
            emit,
            if track_bbox { Some(&mut layer_bbox) } else { None },
          )
        };
        let collect_res = walker
          .walk_and_eval(&layer.shapes, layer.has_anchor_consumer, m, content_opacity, &mut arena, &mut pending, allow_src_key, record, renderer, &mut on_job)
          .map(|pts| (recorded, pts));
        for (contour, _) in arena.drain(..) {
          walker.scratch.put_contour(contour);
        }
        pending.clear();
        if arena.capacity() <= 1024 {
          walker.scratch.shape_arena = arena;
        }
        if pending.capacity() <= 1024 {
          walker.scratch.shape_pending = pending;
        }
        let (recorded, total_points) = collect_res?;
        if record_replay && !replay_jobs.is_empty() {
          if let Some(rsig) = replay_sig {
            let ctx = ReplayContext::new(layer, replay_frame_bits, &m, content_opacity, color_override, clip);
            replay_cache.insert(rsig, ctx, replay_jobs, if track_bbox { Some(layer_bbox.to_array()) } else { None }, total_points);
          }
        }
        if let (Some(context), Some(signature), Some(jobs)) = (static_context, signature, recorded) {
          for job in &jobs {
            renderer.status()?;
            if let Some(out) = bbox_out.as_deref_mut() {
              out.mark_contours(&job.contours, 0.0, 0.0);
            }
            job.replay(0.0, 0.0, if dynamic_layer { layer_alpha } else { 1.0 }, renderer);
          }
          static_jobs.insert(signature, context, jobs);
        } else if let Some(out) = bbox_out {
          if layer_bbox.has_draw {
            out.mark_bbox(layer_bbox.to_array());
          } else if layer_bbox.unknown {
            out.unknown = true;
          }
        }
      }
      LayerKind::Solid => {
        if let Some((sw, sh, color)) = layer.solid {
          let color = color_override.unwrap_or(color);
          let contour = rect_contour(Vec2::new(sw * 0.5, sh * 0.5), Vec2::new(sw, sh), 0.0, false, &m, self.curve_tolerance);
          let contours = core::slice::from_ref(&contour);
          if let Some(out) = bbox_out {
            out.mark_contours(contours, 0.0, 0.0);
          }
          let key = geometry_key(contours, Rule::NonZero, width, height, antialias);
          draw_guarded(
            renderer,
            Geometry::new(contours, key),
            Paint::Solid(SolidPaint {
              rule: Rule::NonZero,
              rgba: premul_rgba(color, content_opacity),
              color,
              opacity: content_opacity,
            }),
          );
        }
      }
      LayerKind::Precomp => {
        let Some(asset) = layer.asset_index.and_then(|index| self.comp.assets.get(index)) else {
          return Ok(());
        };
        let mut child_clip: ClipQuad = clip.clone();
        if let Some((w, h)) = layer.precomp_size {
          child_clip.push([m.apply(Vec2::new(0.0, 0.0)), m.apply(Vec2::new(w, 0.0)), m.apply(Vec2::new(w, h)), m.apply(Vec2::new(0.0, h))]);
        }
        let child_frame = self.precomp_child_frame(layer, frame);
        self.collect_layers(
          scratch,
          static_jobs,
          replay_cache,
          width,
          height,
          antialias,
          allow_src_key,
          alpha_target,
          &asset.layers,
          m,
          child_frame,
          content_opacity,
          color_override,
          &child_clip,
          precomp_depth + 1,
          bbox_out,
          renderer,
        )?;
      }
      LayerKind::Null | LayerKind::Other(_) => {}
    }
    Ok(())
  }

  #[inline(never)]
  #[allow(clippy::too_many_arguments)]
  fn collect_masks(&self, scratch: &mut RenderScratch, width: usize, height: usize, layer: &Layer, matrix: Mat2x3, frame: f32, clip: &ClipQuad, renderer: &mut ActiveRenderer<'_, '_>) -> Result<()> {
    renderer.status()?;
    if layer.masks.len() > Limits::default().max_masks_per_layer {
      return Err(Error::LimitExceeded(crate::Limit::MasksPerLayer));
    }
    let masks = layer.masks.iter().filter(|mask| matches!(mask.mode, b'a' | b's' | b'i' | b'f')).collect::<Vec<_>>();
    let count = masks.len();
    for (index, mask) in masks.into_iter().enumerate() {
      renderer.status()?;
      let data = mask.path.eval(frame);
      if data.vertices.len() > Limits::default().max_mask_path_points {
        return Err(Error::LimitExceeded(crate::Limit::MaskPathPoints));
      }
      let reserved = scratch.budget.path(&data, &matrix, self.curve_tolerance)?;
      let mut contour = flatten_path(&data, &matrix, self.curve_tolerance);
      scratch.budget.finish_expansion(reserved, contour.points.len());
      for quad in clip {
        contour = clip_to_quad(&contour, quad, &scratch.budget)?;
      }
      contour = clip_contour(&contour, width as f32, height as f32, &scratch.budget)?;
      let contours = core::slice::from_ref(&contour);
      renderer.apply_mask(
        Geometry::new(contours, geometry_key(contours, Rule::NonZero, width, height, false)),
        mask.mode,
        mask.invert,
        ((mask.opacity.eval(frame) / 100.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        index == 0,
        index + 1 == count,
      );
    }
    renderer.status()
  }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn emit_deferred_draw(
  scratch: &mut RenderScratch,
  draw: DeferredDraw,
  arena: &[(Contour, bool)],
  renderer: &mut ActiveRenderer<'_, '_>,
  fold_opacity: f32,
  fold_alpha: u8,
  record_replay: &mut bool,
  replay_jobs: &mut ReplayJobs,
  allow_src_key: bool,
  bbox_out: Option<&mut BboxAccum>,
) {
  let geometry = draw.borrowed.and_then(|index| arena.get(index).map(|(contour, _)| core::slice::from_ref(contour))).unwrap_or(&draw.contours);
  if let Some(bbox) = bbox_out {
    if draw.bbox_f[0] <= draw.bbox_f[2] {
      bbox.mark_bbox(draw.bbox_f);
    } else if !geometry.is_empty() {
      bbox.mark_contours(geometry, 0.0, 0.0);
    } else {
      bbox.has_draw = true;
      bbox.unknown = true;
    }
  }
  match draw.paint {
    DeferredPaint::Solid(mut paint) => {
      if fold_opacity < 1.0 {
        paint.opacity *= fold_opacity;
        paint.rgba = premul_rgba(paint.color, paint.opacity);
      }
      draw_guarded(renderer, Geometry::new(geometry, draw.key), Paint::Solid(paint));
      if *record_replay {
        if renderer.retains_geometry(draw.key) {
          replay_jobs.push(ReplayJob::new(draw.key, false, ReplayPaint::Solid(paint)));
        } else {
          *record_replay = false;
          *replay_jobs = ReplayJobs::Empty;
        }
      }
    }
    DeferredPaint::Gradient(mut gradient) => {
      if fold_alpha < 255 {
        gradient.alpha = fold_alpha;
      }
      draw_guarded(renderer, Geometry::new(geometry, draw.key), Paint::Gradient(&gradient));
      if *record_replay {
        if allow_src_key && renderer.retains_geometry(gradient.source_key) {
          replay_jobs.push(ReplayJob::new(draw.key, true, ReplayPaint::Gradient(gradient)));
        } else if renderer.retains_geometry(draw.key) {
          replay_jobs.push(ReplayJob::new(draw.key, false, ReplayPaint::Gradient(gradient)));
        } else {
          *record_replay = false;
          *replay_jobs = ReplayJobs::Empty;
        }
      }
    }
  }
  scratch.recycle_contours(draw.contours);
}

#[cold]
#[inline(never)]
fn record_static_job(scratch: &mut RenderScratch, record: &mut Vec<CachedJob>, key: u128, geometry: &[Contour], paint: CachedPaint) -> Result<()> {
  for c in geometry {
    scratch.budget.points(c.points.len())?;
  }
  record.push(CachedJob {
    key,
    contours: geometry.to_vec(),
    paint,
  });
  Ok(())
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_draw_job(
  scratch: &mut RenderScratch,
  job: DrawJob,
  arena: &[(Contour, bool)],
  renderer: &mut ActiveRenderer<'_, '_>,
  mut record: Option<&mut Vec<CachedJob>>,
  record_replay: &mut bool,
  replay_jobs: &mut ReplayJobs,
  allow_src_key: bool,
  emit: bool,
  bbox_out: Option<&mut BboxAccum>,
) -> Result<()> {
  match job {
    DrawJob::Solid {
      key,
      contours,
      borrowed,
      rule,
      color,
      opacity,
      ..
    } => {
      let geometry = borrowed.and_then(|index| arena.get(index).map(|(contour, _)| core::slice::from_ref(contour))).unwrap_or(&contours);
      if let Some(bbox) = bbox_out {
        if !geometry.is_empty() {
          bbox.mark_contours(geometry, 0.0, 0.0);
        } else if renderer.retains_geometry(key) {
          bbox.has_draw = true;
          bbox.unknown = true;
        }
      }
      let paint = SolidPaint {
        rule: rule_of(rule),
        rgba: premul_rgba(color, opacity),
        color,
        opacity,
      };
      if let Some(record) = record.as_deref_mut() {
        record_static_job(scratch, record, key, geometry, CachedPaint::Solid(paint))?;
      }
      if emit {
        draw_guarded(renderer, Geometry::new(geometry, key), Paint::Solid(paint));
        if *record_replay {
          if renderer.retains_geometry(key) {
            replay_jobs.push(ReplayJob::new(key, false, ReplayPaint::Solid(paint)));
          } else {
            *record_replay = false;
            *replay_jobs = ReplayJobs::Empty;
          }
        }
      }
      scratch.recycle_contours(contours);
    }
    DrawJob::Gradient {
      key,
      src_key,
      contours,
      borrowed,
      rule,
      lut,
      map,
      ..
    } => {
      let geometry = borrowed.and_then(|index| arena.get(index).map(|(contour, _)| core::slice::from_ref(contour))).unwrap_or(&contours);
      if let Some(bbox) = bbox_out {
        if !geometry.is_empty() {
          bbox.mark_contours(geometry, 0.0, 0.0);
        } else if renderer.retains_geometry(key) || (allow_src_key && renderer.retains_geometry(src_key)) {
          bbox.has_draw = true;
          bbox.unknown = true;
        }
      }
      let gradient = gradient_paint_from_map(rule, lut, &map, src_key);
      if let Some(record) = record.as_deref_mut() {
        record_static_job(scratch, record, key, geometry, CachedPaint::Gradient(gradient.clone()))?;
      }
      if emit {
        draw_guarded(renderer, Geometry::new(geometry, key), Paint::Gradient(&gradient));
        if *record_replay {
          if allow_src_key && renderer.retains_geometry(src_key) {
            replay_jobs.push(ReplayJob::new(key, true, ReplayPaint::Gradient(alloc::boxed::Box::new(gradient))));
          } else if renderer.retains_geometry(key) {
            replay_jobs.push(ReplayJob::new(key, false, ReplayPaint::Gradient(alloc::boxed::Box::new(gradient))));
          } else {
            *record_replay = false;
            *replay_jobs = ReplayJobs::Empty;
          }
        }
      }
      scratch.recycle_contours(contours);
    }
  }
  Ok(())
}

#[cfg(test)]
#[path = "tests/walker.rs"]
mod tests;
