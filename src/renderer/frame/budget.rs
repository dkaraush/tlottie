//! Concrete per-frame resource limits. Charge before expanding geometry or
//! invoking a backend, including when commands replay from a cache.
use super::renderer::*;
#[cfg(not(feature = "std"))]
use crate::compat::FloatExt as _;
use crate::{Error, Limit, Limits, Result};
use core::cell::Cell;

#[derive(Default)]
pub(crate) struct Budget {
  points: Cell<usize>,
  layers: Cell<usize>,
  dash_bytes: Cell<usize>,
}

impl Budget {
  pub(crate) fn charge(counter: &Cell<usize>, amount: usize, maximum: usize, limit: Limit) -> Result<()> {
    let remaining = maximum.saturating_sub(counter.get());
    if amount > remaining {
      return Err(Error::LimitExceeded(limit));
    }
    counter.set(counter.get() + amount);
    Ok(())
  }
  pub(crate) fn points(&self, amount: usize) -> Result<()> {
    Self::charge(&self.points, amount, Limits::default().max_render_points, Limit::RenderGeometry)
  }
  pub(crate) fn dash_output(&self, points: usize, new_piece: bool) -> Result<()> {
    // Account for geometrically grown point/anchor buffers and for the
    // outer Vec's two Vec headers per piece, even on whole-element dashes.
    let headers = if new_piece {
      core::mem::size_of::<(alloc::vec::Vec<crate::math::Vec2>, alloc::vec::Vec<bool>)>()
    } else {
      0
    };
    let bytes = points
      .max(if new_piece { 4 } else { 0 })
      .saturating_mul(core::mem::size_of::<crate::math::Vec2>() + 1)
      .saturating_add(headers)
      .saturating_mul(2);
    Self::charge(&self.dash_bytes, bytes, Limits::default().max_render_dash_bytes, Limit::RenderMemory)
  }
  pub(crate) fn layers(&self, amount: usize) -> Result<()> {
    Self::charge(&self.layers, amount, Limits::default().max_precomp_expansion, Limit::PrecompExpansion)
  }
  pub(crate) fn path(&self, data: &crate::model::PathData, matrix: &crate::math::Mat2x3, tolerance: f32) -> Result<usize> {
    use crate::math::Vec2;
    let limits = Limits::default();
    let n = data.vertices.len();
    if n.max(data.in_tangents.len()).max(data.out_tangents.len()) > limits.max_path_points {
      return Err(Error::LimitExceeded(Limit::PathPoints));
    }
    // Reserve the flattener's proven maximum before any expansion. Usually
    // this fits without examining coordinates or calculating subdivisions.
    // Refund unused capacity after flattening. Near the allocation limit,
    // retain the precise preflight so valid complex paths still fit.
    let segments = if data.closed { n } else { n.saturating_sub(1) };
    let maximum = segments.saturating_mul(crate::geometry::MAX_SEGS).saturating_add(1);
    if maximum <= Limits::default().max_render_points.saturating_sub(self.points.get()) {
      self.points(maximum)?;
      return Ok(maximum);
    }
    let mut points = 1usize;
    let segments = if data.closed { n } else { n.saturating_sub(1) };
    for i in 0..segments {
      let j = if i + 1 == n { 0 } else { i + 1 };
      let p0 = data.vertices.get(i).copied().unwrap_or(Vec2::ZERO);
      let p1 = data.vertices.get(j).copied().unwrap_or(Vec2::ZERO);
      let t0 = data.out_tangents.get(i).copied().unwrap_or(Vec2::ZERO);
      let t1 = data.in_tangents.get(j).copied().unwrap_or(Vec2::ZERO);
      let a = matrix.apply(p0);
      let b = matrix.apply(Vec2::new(p0.x + t0.x, p0.y + t0.y));
      let c = matrix.apply(Vec2::new(p1.x + t1.x, p1.y + t1.y));
      let d = matrix.apply(p1);
      if [a, b, c, d].iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
        return Err(Error::LimitExceeded(Limit::PathCoordinate));
      }
      let count = if t0.x == 0.0 && t0.y == 0.0 && t1.x == 0.0 && t1.y == 0.0 {
        1
      } else {
        crate::geometry::cubic_segments(a, b, c, d, tolerance)
      };
      points = points.saturating_add(count);
    }
    self.points(points)?;
    Ok(points)
  }
  pub(crate) fn finish_expansion(&self, reserved: usize, actual: usize) {
    debug_assert!(actual <= reserved);
    self.points.set(self.points.get().saturating_sub(reserved.saturating_sub(actual.max(1))));
  }
}

fn canvas_memory_limit(width: u32, height: u32) -> u64 {
  // Scale with area so every resolution allows the same surface nesting.
  // Use u128 to avoid overflow before clamping. The limit and every byte
  // estimate compared against it are `u64`, never `usize`: on 32-bit targets
  // (armv7, wasm32) a `usize` clamp makes the limit `usize::MAX`, which a
  // saturated `usize` estimate can never exceed, disabling the check.
  let reference_area = 720u128 * 720;
  let area = u128::from(width) * u128::from(height);
  ((Limits::default().max_render_bytes as u128 * area) / reference_area).min(u64::MAX as u128) as u64
}

pub(crate) fn canvas_size(width: u32, height: u32) -> Result<usize> {
  let limits = Limits::default();
  if width == 0 || height == 0 || width > limits.max_dimension || height > limits.max_dimension {
    return Err(Error::LimitExceeded(Limit::CompositionSize));
  }
  let pixels = (width as usize).checked_mul(height as usize).ok_or(Error::LimitExceeded(Limit::RenderMemory))?;
  // Allow for the dense raster, mask planes, fallback bitmap and pooled
  // planes before any renderer-side allocation (including Alpha8 fallback).
  if pixels as u64 > canvas_memory_limit(width, height) / 32 {
    return Err(Error::LimitExceeded(Limit::RenderMemory));
  }
  Ok(pixels)
}

/// Bounds belong to the same immutable geometry key as retained coverage.
/// Packed into 8 bytes: bit 63 = sparse raster mode, low 63 bits = pixel cost.
#[derive(Clone, Copy)]
pub(crate) struct DrawCost(u64);

impl DrawCost {
  const SPARSE_BIT: u64 = 1u64 << 63;
  const MAX_PIXELS: u64 = Self::SPARSE_BIT - 1;

  #[inline(always)]
  fn new(pixels: usize, sparse: bool) -> Self {
    let clamped = (pixels as u64).min(Self::MAX_PIXELS);
    Self(clamped | if sparse { Self::SPARSE_BIT } else { 0 })
  }

  #[inline(always)]
  fn pixels(self) -> usize {
    (self.0 & Self::MAX_PIXELS).min(usize::MAX as u64) as usize
  }

  #[inline(always)]
  fn sparse(self) -> bool {
    (self.0 & Self::SPARSE_BIT) != 0
  }
}

/// Bounded resident capacity for `GuardedRenderer::pixel_costs` (~112 KB max).
/// Once full, the map freezes instead of clearing so periodic loops keep hitting
/// their resident entries instead of thrashing at 0% hit rate.
const PIXEL_COSTS_CAP: usize = 4096;

pub(crate) struct GuardedRenderer<'a, R> {
  inner: &'a mut R,
  width: usize,
  height: usize,
  depth: usize,
  pixels: Cell<usize>,
  pixel_limit: usize,
  memory_limit: u64,
  error: Option<Error>,
  pub(crate) pixel_costs: crate::compat::FastMap<u128, DrawCost>,
  /// When false, costs are computed without being memoized (same charge).
  pub(crate) memo_costs: bool,
}
impl<'a, R: FrameRenderer> GuardedRenderer<'a, R> {
  pub(crate) fn new(inner: &'a mut R, width: u32, height: u32, pixel_costs: crate::compat::FastMap<u128, DrawCost>) -> Self {
    Self {
      inner,
      width: width as usize,
      height: height as usize,
      depth: 0,
      pixels: Cell::new(0),
      // Pixel visits grow with output area for the same authored scene.
      // Scale the allowance with the canvas area above the small-canvas floor.
      pixel_limit: ((Limits::default().max_render_pixels as u64).saturating_mul((width as u64 * height as u64).max(64 * 64)) / (64 * 64)).min(usize::MAX as u64) as usize,
      memory_limit: canvas_memory_limit(width, height),
      error: None,
      pixel_costs,
      memo_costs: true,
    }
  }
  fn accept(&mut self, result: Result<()>) -> bool {
    if self.error.is_some() {
      return false;
    }
    match result {
      Ok(()) => true,
      Err(error) => {
        self.error = Some(error);
        false
      }
    }
  }
  fn pixels(&self, times: usize) -> Result<()> {
    Budget::charge(&self.pixels, self.width.saturating_mul(self.height).saturating_mul(times), self.pixel_limit, Limit::RenderPixels)
  }
  fn geometry(&mut self, geometry: &mut Geometry<'_>, weight: usize) -> Result<()> {
    let translation = geometry.raw_translation();
    if !translation.x.is_finite() || !translation.y.is_finite() {
      return Err(Error::LimitExceeded(Limit::PathCoordinate));
    }
    let contours = geometry.raw_contours();
    if contours.is_empty() || !self.memo_costs || self.pixel_costs.len() >= PIXEL_COSTS_CAP {
      if !self.pixel_costs.is_empty() {
        if let Some(&cost) = self.pixel_costs.get(&geometry.cache_key) {
          geometry.raster_mode = Some(cost.sparse());
          return Budget::charge(&self.pixels, cost.pixels().saturating_mul(weight), self.pixel_limit, Limit::RenderPixels);
        }
      }
      if contours.is_empty() {
        geometry.raster_mode = Some(false);
        return Budget::charge(&self.pixels, self.width.saturating_mul(self.height).saturating_mul(weight), self.pixel_limit, Limit::RenderPixels);
      }
      let metrics = crate::geometry::RasterMetrics::new(contours);
      if !metrics.perim.is_finite() {
        return Err(Error::LimitExceeded(Limit::PathCoordinate));
      }
      let sparse = metrics.sparse(self.width.saturating_mul(self.height));
      geometry.raster_mode = Some(sparse);
      let (x0, y0, x1, y1) = (metrics.x0 + translation.x, metrics.y0 + translation.y, metrics.x1 + translation.x, metrics.y1 + translation.y);
      if metrics.points > 0 && [x0, y0, x1, y1].iter().any(|v| !v.is_finite()) {
        return Err(Error::LimitExceeded(Limit::PathCoordinate));
      }
      let pixels = if x0 <= x1 && y0 <= y1 {
        let w = (x1.ceil().clamp(0.0, self.width as f32) - x0.floor().clamp(0.0, self.width as f32)).max(0.0) as usize;
        let h = (y1.ceil().clamp(0.0, self.height as f32) - y0.floor().clamp(0.0, self.height as f32)).max(0.0) as usize;
        let perim = metrics.perim.max(0.0).min(usize::MAX as f32) as usize;
        w.saturating_mul(h).max(perim)
      } else {
        self.width.saturating_mul(self.height)
      };
      return Budget::charge(&self.pixels, pixels.saturating_mul(weight), self.pixel_limit, Limit::RenderPixels);
    }
    self.pixel_costs.try_reserve(1).map_err(|_| Error::LimitExceeded(Limit::RenderMemory))?;
    if let Some(&cost) = self.pixel_costs.get(&geometry.cache_key) {
      geometry.raster_mode = Some(cost.sparse());
      return Budget::charge(&self.pixels, cost.pixels().saturating_mul(weight), self.pixel_limit, Limit::RenderPixels);
    }
    let metrics = crate::geometry::RasterMetrics::new(contours);
    if !metrics.perim.is_finite() {
      return Err(Error::LimitExceeded(Limit::PathCoordinate));
    }
    let sparse = metrics.sparse(self.width.saturating_mul(self.height));
    geometry.raster_mode = Some(sparse);
    let (x0, y0, x1, y1) = (metrics.x0 + translation.x, metrics.y0 + translation.y, metrics.x1 + translation.x, metrics.y1 + translation.y);
    if metrics.points > 0 && [x0, y0, x1, y1].iter().any(|v| !v.is_finite()) {
      return Err(Error::LimitExceeded(Limit::PathCoordinate));
    }
    let pixels = if x0 <= x1 && y0 <= y1 {
      let w = (x1.ceil().clamp(0.0, self.width as f32) - x0.floor().clamp(0.0, self.width as f32)).max(0.0) as usize;
      let h = (y1.ceil().clamp(0.0, self.height as f32) - y0.floor().clamp(0.0, self.height as f32)).max(0.0) as usize;
      let perim = metrics.perim.max(0.0).min(usize::MAX as f32) as usize;
      let pixels = w.saturating_mul(h).max(perim);
      self.pixel_costs.insert(geometry.cache_key, DrawCost::new(pixels, sparse));
      pixels
    } else {
      self.width.saturating_mul(self.height)
    };
    Budget::charge(&self.pixels, pixels.saturating_mul(weight), self.pixel_limit, Limit::RenderPixels)
  }
}
/// "No memo" sentinel for replay cost memos (see `GuardedRenderer::draw_replay`).
pub(crate) const COST_MEMO_NONE: u32 = u32::MAX;
const COST_MEMO_SPARSE: u32 = 1 << 31;

impl<R: FrameRenderer> GuardedRenderer<'_, R> {
  #[inline(always)]
  fn paint_weight(paint: &Paint<'_>) -> usize {
    match paint {
      Paint::Solid(_) => 1,
      Paint::Gradient(gradient) => match gradient.kind {
        GradientKind::Linear { .. } => 2,
        GradientKind::Radial { .. } => 4,
        GradientKind::Focal { .. } => 8,
      },
    }
  }

  /// Zero-contour cached replay draw. Charges exactly what `draw` would for
  /// `Geometry::new(&[], key)`, but memoizes the resident `pixel_costs` entry
  /// in `memo` so later replays skip the hash lookup. Entries are immutable
  /// once inserted and only disappear when the owner clears both this map and
  /// the replay cache holding `memo`.
  #[inline]
  pub(crate) fn draw_replay(&mut self, key: u128, memo: &Cell<u32>, paint: Paint<'_>) {
    if self.error.is_some() {
      return;
    }
    let weight = Self::paint_weight(&paint);
    let mut geometry = Geometry::new(&[], key);
    let m = memo.get();
    let result = if m != COST_MEMO_NONE {
      geometry.raster_mode = Some(m & COST_MEMO_SPARSE != 0);
      Budget::charge(&self.pixels, ((m & !COST_MEMO_SPARSE) as usize).saturating_mul(weight), self.pixel_limit, Limit::RenderPixels)
    } else {
      self.replay_cost_slow(&mut geometry, memo, weight)
    };
    if self.accept(result) {
      self.inner.draw(geometry, paint);
    }
  }

  #[inline(never)]
  fn replay_cost_slow(&mut self, geometry: &mut Geometry<'_>, memo: &Cell<u32>, weight: usize) -> Result<()> {
    if let Some(&cost) = self.pixel_costs.get(&geometry.cache_key) {
      let pixels = cost.pixels();
      if pixels < (COST_MEMO_SPARSE - 1) as usize {
        memo.set(pixels as u32 | if cost.sparse() { COST_MEMO_SPARSE } else { 0 });
      }
      geometry.raster_mode = Some(cost.sparse());
      return Budget::charge(&self.pixels, pixels.saturating_mul(weight), self.pixel_limit, Limit::RenderPixels);
    }
    self.geometry(geometry, weight)
  }
}

impl<R: FrameRenderer> FrameRenderer for GuardedRenderer<'_, R> {
  #[inline(always)]
  fn status(&self) -> Result<()> {
    match &self.error {
      Some(error) => Err(error.clone()),
      None => self.inner.status(),
    }
  }
  fn save_layer(&mut self) {
    let bytes = (self.width as u64).saturating_mul(self.height as u64).saturating_mul(32 + 4 * (self.depth as u64 + 1));
    let result = if bytes > self.memory_limit {
      Err(Error::LimitExceeded(Limit::RenderMemory))
    } else {
      self.pixels(1)
    };
    if self.accept(result) {
      self.depth += 1;
      self.inner.save_layer();
    }
  }
  fn save_alpha_layer(&mut self) {
    let bytes = (self.width as u64).saturating_mul(self.height as u64).saturating_mul(32 + 4 * (self.depth as u64 + 1));
    let result = if bytes > self.memory_limit {
      Err(Error::LimitExceeded(Limit::RenderMemory))
    } else {
      self.pixels(1)
    };
    if self.accept(result) {
      self.depth += 1;
      self.inner.save_alpha_layer();
    }
  }
  #[inline]
  fn draw(&mut self, mut geometry: Geometry<'_>, paint: Paint<'_>) {
    if self.error.is_some() {
      return;
    }
    let weight = Self::paint_weight(&paint);
    let result = self.geometry(&mut geometry, weight);
    if self.accept(result) {
      self.inner.draw(geometry, paint);
    }
  }
  fn apply_mask(&mut self, mut geometry: Geometry<'_>, mode: u8, inverted: bool, opacity: u8, first: bool, last: bool) {
    if self.error.is_some() {
      return;
    }
    let result = self.geometry(&mut geometry, 1).and_then(|()| self.pixels(3));
    if self.accept(result) {
      self.inner.apply_mask(geometry, mode, inverted, opacity, first, last);
    }
  }
  fn end_layer(&mut self, composite: Composite) {
    let result = self.pixels(3);
    if self.accept(result) {
      self.depth = self.depth.saturating_sub(match composite {
        Composite::Over { .. } => 1,
        Composite::Matte { .. } => 2,
      });
      self.inner.end_layer(composite);
    }
  }
  fn retains_geometry(&self, key: u128) -> bool {
    self.inner.retains_geometry(key)
  }
  fn retention_token(&self) -> u64 {
    self.inner.retention_token()
  }
}

impl Budget {
  pub(crate) fn property<T>(&self, property: &crate::property::Property<T>) -> Result<()> {
    if let crate::property::Property::Animated(timeline) = property {
      let n = timeline.rest.len().saturating_add(1);
      if n > Limits::default().max_keyframes {
        return Err(Error::LimitExceeded(Limit::Keyframes));
      }
    }
    Ok(())
  }
  fn values<T>(&self, property: &crate::property::Property<T>, mut check: impl FnMut(&T) -> Result<()>) -> Result<()> {
    self.property(property)?;
    match property {
      crate::property::Property::Static(value) => check(value),
      crate::property::Property::Animated(timeline) => {
        for key in core::iter::once(&timeline.first).chain(&timeline.rest) {
          check(&key.value)?;
          if let Some(end) = &key.end {
            check(end)?;
          }
        }
        Ok(())
      }
    }
  }
  pub(crate) fn path_property(&self, property: &crate::property::Property<crate::model::PathData>) -> Result<()> {
    self.values(property, |p| {
      let n = p.vertices.len().max(p.in_tangents.len()).max(p.out_tangents.len());
      if n > Limits::default().max_path_points {
        return Err(Error::LimitExceeded(Limit::PathPoints));
      }
      Ok(())
    })
  }
  fn stops(&self, property: &crate::property::Property<crate::model::FloatList>) -> Result<()> {
    self.values(property, |p| {
      if p.0.len() > Limits::default().max_gradient_stop_values {
        return Err(Error::LimitExceeded(Limit::GradientStopValues));
      }
      Ok(())
    })
  }
  pub(crate) fn transform(&self, transform: &crate::model::Transform) -> Result<()> {
    self.property(&transform.anchor)?;
    self.property(&transform.scale)?;
    self.property(&transform.rotation)?;
    if let Some(rotation) = &transform.rotation_3d {
      self.property(&rotation.x)?;
      self.property(&rotation.y)?;
    }
    self.property(&transform.opacity)?;
    self.property(&transform.skew)?;
    self.property(&transform.skew_axis)?;
    match &transform.position {
      crate::model::Position::Combined(p) => self.property(p),
      crate::model::Position::Split { x, y } => {
        self.property(x)?;
        self.property(y)
      }
    }
  }
  fn dashes(&self, dashes: &[crate::model::DashElement]) -> Result<()> {
    if dashes.len() > Limits::default().max_dash_elements {
      return Err(Error::LimitExceeded(Limit::DashElements));
    }
    for dash in dashes {
      self.property(&dash.value)?;
    }
    Ok(())
  }
  pub(crate) fn shape_tree(&self, shapes: &[crate::model::Shape], depth: usize) -> Result<()> {
    if depth > crate::composition::parse::MAX_GROUP_DEPTH {
      return Err(Error::LimitExceeded(Limit::NestingDepth));
    }
    for shape in shapes {
      self.shape(shape)?;
      if let crate::model::Shape::Group(group) = shape {
        self.shape_tree(&group.shapes, depth + 1)?;
      }
    }
    Ok(())
  }
  pub(crate) fn shape(&self, shape: &crate::model::Shape) -> Result<()> {
    use crate::model::Shape;
    macro_rules! props { ($s:ident, $($field:ident),+) => { $(self.property(&$s.$field)?;)+ }; }
    match shape {
      Shape::Group(g) => self.transform(&g.transform)?,
      Shape::Path(p) => self.path_property(&p.path)?,
      Shape::Rect(r) => {
        props!(r, position, size, radius);
      }
      Shape::Ellipse(e) => {
        props!(e, position, size);
      }
      Shape::Polystar(p) => {
        props!(p, points, position, rotation, inner_radius, outer_radius, inner_roundness, outer_roundness);
      }
      Shape::RoundCorners(r) => {
        props!(r, radius);
      }
      Shape::Trim(t) => {
        props!(t, start, end, offset);
      }
      Shape::Repeater(r) => {
        props!(r, copies, offset, start_opacity, end_opacity);
        self.transform(&r.transform)?;
      }
      Shape::Fill(f) => {
        props!(f, color, opacity);
      }
      Shape::Stroke(s) => {
        props!(s, color, opacity, width);
        self.dashes(&s.dashes)?;
      }
      Shape::GradientFill(g) => {
        props!(g, start, end, opacity, highlight_len, highlight_angle);
        self.stops(&g.stops)?;
      }
      Shape::GradientStroke(g) => {
        props!(g, start, end, opacity, highlight_len, highlight_angle, width);
        self.stops(&g.stops)?;
        self.dashes(&g.dashes)?;
      }
    }
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  #[derive(Default)]
  struct Sink {
    saves: usize,
    draws: usize,
  }
  impl FrameRenderer for Sink {
    fn save_layer(&mut self) {
      self.saves += 1;
    }
    fn draw(&mut self, _: Geometry<'_>, _: Paint<'_>) {
      self.draws += 1;
    }
    fn apply_mask(&mut self, _: Geometry<'_>, _: u8, _: bool, _: u8, _: bool, _: bool) {}
    fn end_layer(&mut self, _: Composite) {}
  }
  #[test]
  fn nested_surfaces_stop_before_backend_allocation() {
    let mut sink = Sink::default();
    let mut guarded = GuardedRenderer::new(&mut sink, 1024, 1024, Default::default());
    for _ in 0..100 {
      guarded.save_layer();
    }
    assert_eq!(guarded.status(), Err(Error::LimitExceeded(Limit::RenderMemory)));
    assert!(sink.saves < 100);
  }
  #[test]
  fn canvas_sizes_preserve_the_surface_nesting_limit() {
    let mut counts = alloc::vec::Vec::new();
    for (width, height) in [(64, 64), (320, 320), (720, 720), (2000, 2000), (4000, 1000), (1000, 4000), (8192, 8192)] {
      assert_eq!(canvas_size(width, height), Ok(width as usize * height as usize));
      let mut sink = Sink::default();
      let mut guarded = GuardedRenderer::new(&mut sink, width, height, Default::default());
      for _ in 0..100 {
        guarded.save_layer();
      }
      assert_eq!(guarded.status(), Err(Error::LimitExceeded(Limit::RenderMemory)));
      assert!(sink.saves >= 2, "a 2K canvas must allow a second nested surface");
      assert!(sink.saves < 100, "surface nesting must still be bounded");
      counts.push(sink.saves);
    }
    assert!(counts.windows(2).all(|pair| pair[0] == pair[1]));
    assert_eq!(canvas_size(0, 2000), Err(Error::LimitExceeded(Limit::CompositionSize)));
    assert_eq!(canvas_size(Limits::default().max_dimension + 1, 2000), Err(Error::LimitExceeded(Limit::CompositionSize)));
  }

  #[test]
  fn canvas_memory_scaling_does_not_wrap() {
    assert_eq!(canvas_memory_limit(u32::MAX, u32::MAX), u64::MAX);
  }
  #[test]
  fn cached_geometry_still_consumes_pixel_budget() {
    let mut sink = Sink::default();
    let mut guarded = GuardedRenderer::new(&mut sink, 128, 128, Default::default());
    let paint = Paint::Solid(SolidPaint {
      rule: Rule::NonZero,
      rgba: u32::MAX,
      color: crate::math::Color::BLACK,
      opacity: 1.0,
    });
    let allowed = guarded.pixel_limit / (128 * 128);
    for _ in 0..allowed + 1 {
      guarded.draw(Geometry::new(&[], 1), paint);
    }
    assert_eq!(guarded.status(), Err(Error::LimitExceeded(Limit::RenderPixels)));
    assert_eq!(sink.draws, allowed);
  }

  #[test]
  fn cached_coverage_counts_pixels_equally_for_every_paint() {
    use crate::geometry::Contour;
    use crate::math::Vec2;
    // A later frame can replay retained coverage with another paint kind.
    // Pixel visits are concrete counts, independent of paint complexity.
    let contours = [Contour {
      points: alloc::vec![Vec2::new(0.0, 0.0), Vec2::new(128.0, 0.0), Vec2::new(128.0, 128.0), Vec2::new(0.0, 128.0)],
      ..Contour::default()
    }];
    let mut sink = Sink::default();
    let mut guarded = GuardedRenderer::new(&mut sink, 128, 128, Default::default());
    guarded.draw(
      Geometry::new(&contours, 1),
      Paint::Solid(SolidPaint {
        rule: Rule::NonZero,
        rgba: u32::MAX,
        color: crate::math::Color::BLACK,
        opacity: 1.0,
      }),
    );
    assert_eq!(guarded.status(), Ok(()));
    let costs = guarded.pixel_costs;
    let base_draws = Limits::default().max_render_pixels / (64 * 64);
    for (kind, weight) in [
      (
        GradientKind::Linear {
          sx: 0.0,
          sy: 0.0,
          dx: 1.0,
          dy: 1.0,
          inv_len_sq: 0.5,
        },
        2,
      ),
      (GradientKind::Radial { sx: 0.0, sy: 0.0, inv_r: 1.0 }, 4),
      (
        GradientKind::Focal {
          fx: 0.0,
          fy: 0.0,
          dx: 1.0,
          dy: 0.0,
          a: 1.0,
          r: 1.0,
        },
        8,
      ),
    ] {
      let expected_draws = base_draws / weight;
      let gradient = GradientPaint {
        rule: Rule::NonZero,
        lut: GradientLut::new([u32::MAX; GRADIENT_LUT_SIZE], Some(255)),
        transform: GradientTransform {
          a: 1.0,
          b: 0.0,
          c: 0.0,
          d: 1.0,
          tx: 0.0,
          ty: 0.0,
        },
        kind,
        source_key: 0,
        alpha: 255,
      };
      let mut sink = Sink::default();
      let mut guarded = GuardedRenderer::new(&mut sink, 128, 128, costs.clone());
      for _ in 0..=expected_draws {
        guarded.draw(Geometry::new(&[], 1), Paint::Gradient(&gradient));
      }
      assert_eq!(guarded.status(), Err(Error::LimitExceeded(Limit::RenderPixels)));
      assert_eq!(sink.draws, expected_draws);
    }
  }
}

#[cfg(feature = "cpu")]
pub(crate) fn parent_matrix(layers: &[crate::model::Layer], layer: &crate::model::Layer, frame: f32, budget: &Budget) -> Result<crate::math::Mat2x3> {
  use crate::math::Mat2x3;
  let mut chain = [Mat2x3::IDENTITY; 128];
  let mut depth = 0usize;
  let mut parent = layer.parent;
  while let Some(index) = parent {
    let Some(layer) = layers.iter().find(|layer| layer.index == index) else { break };
    let Some(slot) = chain.get_mut(depth) else {
      return Err(Error::LimitExceeded(Limit::ParentChainDepth));
    };
    budget.transform(&layer.transform)?;
    *slot = crate::renderer::cpu::executor::transform_at(&layer.transform, frame).0;
    depth += 1;
    parent = layer.parent;
  }
  let mut matrix = Mat2x3::IDENTITY;
  for transform in chain.iter().take(depth).rev() {
    matrix = matrix.concat(*transform);
  }
  Ok(matrix)
}

/// Expanded shapes (one per precomp instance) a frame may walk. Every walked
/// shape costs evaluation time but no point/pixel budget, so cap the total.
/// The fixture maximum is ~92k expanded shapes; this allows >5x that
/// (worst case measured ~1 us per walked shape, i.e. ~0.5 s per frame).
#[cfg(feature = "cpu")]
const MAX_EXPANDED_SHAPES: usize = 1 << 19;

/// Inspect immutable property sizes and expanded model work once, independently
/// of parser validation (tests and embedders may bypass parser limits).
#[cfg(feature = "cpu")]
pub(crate) fn validate_model(comp: &crate::Composition) -> Result<()> {
  let limits = Limits::default();
  if comp.assets.len() > limits.max_assets {
    return Err(Error::LimitExceeded(Limit::Assets));
  }
  let (focal, strokes) = crate::parse::expanded_gradient_paints(comp)?;
  if focal > limits.max_focal_radial_gradient_expansion {
    return Err(Error::LimitExceeded(Limit::FocalRadialGradientExpansion));
  }
  if strokes > limits.max_expanded_gradient_strokes {
    return Err(Error::LimitExceeded(Limit::ExpandedGradientStrokes));
  }
  // Per-layer checks depend only on the immutable layer, not on the precomp
  // instance, so each asset's layer list is inspected once. Re-inspecting it
  // per instance made validation O(expanded layers x shapes per layer)
  // (hundreds of millions of shape checks from a sub-MiB file). The expanded
  // layer count, the expanded shape count and the nesting depth are still
  // charged for every instance: every frame walks each expanded shape.
  struct Expansion {
    inspected: alloc::vec::Vec<bool>,
    asset_shapes: alloc::vec::Vec<usize>,
    shapes: usize,
  }
  fn shape_count(shapes: &[crate::model::Shape]) -> usize {
    shapes.iter().fold(0usize, |n, shape| {
      let nested = match shape {
        crate::model::Shape::Group(group) => shape_count(&group.shapes),
        _ => 0,
      };
      n.saturating_add(1).saturating_add(nested)
    })
  }
  fn layers(comp: &crate::Composition, items: &[crate::model::Layer], resources: &Budget, depth: usize, asset: Option<usize>, expansion: &mut Expansion) -> Result<()> {
    if depth > crate::renderer::cpu::executor::MAX_PRECOMP_DEPTH {
      return Err(Error::LimitExceeded(Limit::NestingDepth));
    }
    resources.layers(items.len())?;
    let inspect = match asset {
      None => true,
      Some(index) => expansion.inspected.get_mut(index).is_some_and(|seen| !core::mem::replace(seen, true)),
    };
    // Counted before recursing so self-referencing assets see their own count.
    let own_shapes = if inspect {
      let count = items.iter().fold(0usize, |n, layer| n.saturating_add(shape_count(&layer.shapes)));
      if let Some(slot) = asset.and_then(|index| expansion.asset_shapes.get_mut(index)) {
        *slot = count;
      }
      count
    } else {
      asset.and_then(|index| expansion.asset_shapes.get(index)).copied().unwrap_or(0)
    };
    expansion.shapes = expansion.shapes.saturating_add(own_shapes);
    if expansion.shapes > MAX_EXPANDED_SHAPES {
      return Err(Error::LimitExceeded(Limit::PrecompExpansion));
    }
    for layer in items {
      if inspect {
        resources.transform(&layer.transform)?;
        if let Some(tm) = &layer.time_remap {
          resources.property(tm)?;
        }
        parent_matrix(items, layer, 0.0, resources)?;
        resources.shape_tree(&layer.shapes, 0)?;
        if layer.masks.len() > Limits::default().max_masks_per_layer {
          return Err(Error::LimitExceeded(Limit::MasksPerLayer));
        }
        for mask in &layer.masks {
          resources.path_property(&mask.path)?;
          resources.property(&mask.opacity)?;
        }
      }
      if layer.kind == crate::model::LayerKind::Precomp {
        if let Some((index, asset)) = layer.asset_index.and_then(|index| comp.assets.get(index).map(|asset| (index, asset))) {
          layers(comp, &asset.layers, resources, depth + 1, Some(index), expansion)?;
        }
      }
    }
    Ok(())
  }
  let mut expansion = Expansion {
    inspected: alloc::vec::Vec::new(),
    asset_shapes: alloc::vec::Vec::new(),
    shapes: 0,
  };
  let assets = comp.assets.len();
  expansion.inspected.try_reserve_exact(assets).map_err(|_| Error::LimitExceeded(Limit::RenderMemory))?;
  expansion.asset_shapes.try_reserve_exact(assets).map_err(|_| Error::LimitExceeded(Limit::RenderMemory))?;
  expansion.inspected.resize(assets, false);
  expansion.asset_shapes.resize(assets, 0);
  layers(comp, &comp.layers, &Budget::default(), 0, None, &mut expansion)
}
