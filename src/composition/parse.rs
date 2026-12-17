//! Lottie JSON → model parser.
//!
//! Strategy: a single forward pass per object; values needed out of order
//! (e.g. a property's `k` whose interpretation depends on shape, a shape
//! item's `ty`) get their byte position recorded and are re-parsed from a
//! forked cursor afterwards. Field order therefore never matters.
//!
//! Unsupported shape/layer types are skipped silently for now; the
//! supported-feature report lands with a later phase.

#[cfg(not(feature = "std"))]
use crate::compat::FloatExt as _;
use crate::composition::options::{LayerColorReplacement, ParseOptions, SourceColorReplacement};
use crate::error::{Error, JsonErrorKind, Limit, Result};
use crate::json::Cursor;
use crate::limits::Limits;
use crate::math::{Color, Vec2};
use crate::model::{
  Asset, Composition, DashElement, EllipseShape, Fill, FillRule, FloatList, GradientFill, GradientKind, GradientStroke, Group, Layer, LayerKind, Mask, PathData, PathShape, PolystarShape, Position,
  RectShape, Repeater, RoundCorners, Shape, Stroke, Transform, Trim, TrimMode,
};
use crate::property::{Easing, Keyframe, Lerp, Property, Timeline};
use crate::stroke::{Cap, Join};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

// Production parsing always enforces resource limits. Tests can bypass them
// on their own thread to exercise the renderer independently, without disabling
// the separate parser regressions or affecting concurrently running tests.
#[inline]
fn limits_check() -> bool {
  #[cfg(test)]
  {
    TEST_LIMITS_CHECK.with(core::cell::Cell::get)
  }
  #[cfg(not(test))]
  {
    true
  }
}

#[cfg(test)]
std::thread_local! {
  static TEST_LIMITS_CHECK: core::cell::Cell<bool> = const { core::cell::Cell::new(true) };
}

#[cfg(test)]
pub(crate) fn with_limits_check<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
  struct Reset(bool);
  impl Drop for Reset {
    fn drop(&mut self) {
      TEST_LIMITS_CHECK.with(|flag| flag.set(self.0));
    }
  }
  let _reset = Reset(TEST_LIMITS_CHECK.with(|flag| flag.replace(enabled)));
  f()
}

/// Maximum nesting of `gr` shape groups (separate from raw JSON depth).
pub(crate) const MAX_GROUP_DEPTH: usize = 65;

// ---------------------------------------------------------------------------
// Object / array walking helpers
// ---------------------------------------------------------------------------

#[cold]
#[inline(never)]
fn invalid(c: &Cursor<'_>, what: &'static str) -> Error {
  Error::InvalidLottie { offset: c.pos(), what }
}

#[cold]
#[inline(never)]
fn json_err(c: &Cursor<'_>, kind: JsonErrorKind) -> Error {
  Error::Json { offset: c.pos(), kind }
}

#[cold]
#[inline(never)]
fn unexpected_byte_or_eof(c: &Cursor<'_>, b: Option<u8>) -> Error {
  match b {
    Some(b) => json_err(c, JsonErrorKind::UnexpectedByte(b)),
    None => json_err(c, JsonErrorKind::UnexpectedEof),
  }
}

#[cold]
#[inline(never)]
fn skip_array_tail(c: &mut Cursor<'_>) -> Result<()> {
  loop {
    c.skip_value()?;
    c.skip_ws();
    match c.bump() {
      Some(b',') => {}
      Some(b']') => return Ok(()),
      other => return Err(unexpected_byte_or_eof(c, other)),
    }
  }
}

/// Iterates fields of a JSON object. The callback must consume each value
/// (parse it or `skip_value`).
fn for_each_field<'a>(c: &mut Cursor<'a>, mut f: impl FnMut(&mut Cursor<'a>, &'a [u8]) -> Result<()>) -> Result<()> {
  for_each_field_until(c, |c, key| {
    f(c, key)?;
    Ok(false)
  })?;
  Ok(())
}

/// A true callback result suspends the object before consuming its value.
#[inline]
fn for_each_field_until<'a>(c: &mut Cursor<'a>, mut f: impl FnMut(&mut Cursor<'a>, &'a [u8]) -> Result<bool>) -> Result<bool> {
  let mut first = true;
  while let Some(key) = c.next_object_key(&mut first)? {
    if f(c, key)? {
      return Ok(true);
    }
  }
  Ok(false)
}

#[derive(Default)]
struct SeenFields(u64);

impl SeenFields {
  #[inline(always)]
  fn first(&mut self, bit: u32) -> bool {
    debug_assert!(bit < 64);
    let mask = 1u64 << bit;
    let first = self.0 & mask == 0;
    self.0 |= mask;
    first
  }
}

macro_rules! match_once {
  ($seen:ident, $key:expr, { $($field:literal => $body:block $(,)?) * _ => $fallback:block $(,)? }) => {
    match_once!(@build $seen, $key, 0u32, (), $($field => $body,)* _ => $fallback)
  };
  (@build $seen:ident, $key:expr, $bit:expr, ($($arms:tt)*), _ => $fallback:block) => {{
    match $key {
      $($arms)*
      _ => $fallback,
    }
  }};
  (@build $seen:ident, $key:expr, $bit:expr, ($($arms:tt)*), $field:literal => $body:block, $($rest:tt)*) => {
    match_once!(@build $seen, $key, (($bit) + 1u32), (
      $($arms)*
      $field if $seen.first($bit) => $body,
    ), $($rest)*)
  };
}

macro_rules! parse_object_once {
  ($cursor:expr, |$value:ident, $key:ident| { $($field:literal => $body:block $(,)?) * _ => $fallback:block $(,)? }) => {{
    let mut seen = SeenFields::default();
    for_each_field($cursor, |$value, $key| {
      match_once!(seen, $key, { $($field => $body,)* _ => $fallback });
      Ok(())
    })
  }};
}

/// Iterates elements of a JSON array. The callback must consume each element.
#[inline]
fn for_each_element<'a>(c: &mut Cursor<'a>, mut f: impl FnMut(&mut Cursor<'a>) -> Result<()>) -> Result<()> {
  let mut first = true;
  while c.next_array_elem(&mut first)? {
    f(c)?;
  }
  Ok(())
}

// ---------------------------------------------------------------------------
// Scalar value parsers
// ---------------------------------------------------------------------------

#[cold]
#[inline(never)]
fn parse_f32_slow(c: &mut Cursor<'_>) -> Result<f32> {
  let value = c.parse_f64()? as f32;
  if limits_check() && !value.is_finite() {
    return Err(json_err(c, JsonErrorKind::BadNumber));
  }
  Ok(value)
}

#[inline(never)]
fn parse_f32(c: &mut Cursor<'_>) -> Result<f32> {
  if let Some(value) = c.parse_f32_fast() {
    return Ok(value);
  }
  parse_f32_slow(c)
}

#[cold]
#[inline(never)]
fn parse_scalar_array(c: &mut Cursor<'_>) -> Result<f32> {
  c.bump();
  c.skip_ws();
  if c.consume_if(b']') {
    return Err(invalid(c, "empty scalar array"));
  }
  let value = parse_f32(c)?;
  c.skip_ws();
  match c.bump() {
    Some(b']') => Ok(value),
    Some(b',') => {
      // Extra scalar-array components are ignored by the model; validate
      // them as JSON without paying number parsing costs for huge tails.
      skip_array_tail(c)?;
      Ok(value)
    }
    other => Err(unexpected_byte_or_eof(c, other)),
  }
}

/// Number, or array whose first element is a number (`[12.5]`), as scalars
/// appear both ways in Lottie.
#[inline]
fn parse_scalar(c: &mut Cursor<'_>) -> Result<f32> {
  c.skip_ws();
  if let Some(value) = c.parse_f32_fast() {
    return Ok(value);
  }
  if c.peek() == Some(b'[') {
    return parse_scalar_array(c);
  }
  parse_f32_slow(c)
}

/// `[x, y, ...]` (extra components ignored).
#[inline(never)]
fn parse_vec2(c: &mut Cursor<'_>) -> Result<Vec2> {
  if let Some((x, y)) = c.parse_vec2_fast() {
    return Ok(Vec2::new(x, y));
  }
  parse_vec2_slow(c, false)
}

#[cold]
#[inline(never)]
fn parse_vec2_slow(c: &mut Cursor<'_>, allow_empty: bool) -> Result<Vec2> {
  c.skip_ws();
  c.expect(b'[')?;
  c.skip_ws();
  if c.consume_if(b']') {
    return if allow_empty { Ok(Vec2::ZERO) } else { Err(invalid(c, "expected [x, y]")) };
  }
  let x = parse_f32(c)?;
  c.skip_ws();
  match c.bump() {
    Some(b',') => {
      c.skip_ws();
      let y = parse_f32(c)?;
      c.skip_ws();
      match c.bump() {
        Some(b']') => Ok(Vec2::new(x, y)),
        Some(b',') => {
          // Vec2 tails (e.g. 3D `[x, y, 0]`) are ignored. `skip_value` still
          // validates JSON structure without str::parse on huge tails.
          skip_array_tail(c)?;
          Ok(Vec2::new(x, y))
        }
        other => Err(unexpected_byte_or_eof(c, other)),
      }
    }
    Some(b']') => Ok(Vec2::new(x, x)),
    other => Err(unexpected_byte_or_eof(c, other)),
  }
}

/// `[r, g, b]` or `[r, g, b, a]`, components 0..=1 (255-scale tolerated).
#[inline(never)]
fn parse_color(c: &mut Cursor<'_>) -> Result<Color> {
  c.skip_ws();
  c.expect(b'[')?;
  c.skip_ws();
  if c.consume_if(b']') {
    return Err(invalid(c, "color needs at least 3 components"));
  }
  let r = parse_f32(c)?;
  c.skip_ws();
  match c.bump() {
    Some(b',') => {}
    Some(b']') => return Err(invalid(c, "color needs at least 3 components")),
    other => return Err(unexpected_byte_or_eof(c, other)),
  }
  c.skip_ws();
  let g = parse_f32(c)?;
  c.skip_ws();
  match c.bump() {
    Some(b',') => {}
    Some(b']') => return Err(invalid(c, "color needs at least 3 components")),
    other => return Err(unexpected_byte_or_eof(c, other)),
  }
  c.skip_ws();
  let b = parse_f32(c)?;
  c.skip_ws();
  match c.bump() {
    Some(b']') => {}
    Some(b',') => {
      // 4th component (alpha) is validated as a number then discarded (matching
      // rlottie getValue(LottieColor)); any further components are skipped.
      c.skip_ws();
      let _ = parse_f32(c)?;
      c.skip_ws();
      match c.bump() {
        Some(b']') => {}
        Some(b',') => skip_array_tail(c)?,
        other => return Err(unexpected_byte_or_eof(c, other)),
      }
    }
    other => return Err(unexpected_byte_or_eof(c, other)),
  }
  // rlottie takes components as-is (no 0..255 rescale heuristic — real
  // files carry rounding artifacts like 1.0001); clamp to the valid range.
  // The 4th array component is DISCARDED (rlottie getValue(LottieColor)
  // reads only rgb; paint alpha flows exclusively from the `o` property —
  // SunEmoji mouths carry a=0.52 that the reference never applies).
  Ok(Color {
    r: r.clamp(0.0, 1.0),
    g: g.clamp(0.0, 1.0),
    b: b.clamp(0.0, 1.0),
    a: 1.0,
  })
}

fn parse_f32_list(c: &mut Cursor<'_>, max_len: usize, limit: Limit) -> Result<FloatList> {
  c.skip_ws();
  c.expect(b'[')?;
  c.skip_ws();
  if c.consume_if(b']') {
    return Ok(FloatList(Vec::new()));
  }
  let check = limits_check();
  // Fast stack-buffered path for <= 32 floats (most gradient stop arrays):
  // single exact allocation with zero reallocs and zero power-of-2 slack.
  let mut stack = [0.0f32; 32];
  let mut stack_len = 0usize;
  let mut out: Option<Vec<f32>> = None;
  loop {
    c.skip_ws();
    let cur_len = match &out {
      Some(v) => v.len(),
      None => stack_len,
    };
    if check && cur_len >= max_len {
      return Err(Error::LimitExceeded(limit));
    }
    let val = if let Some(v) = c.parse_f32_fast() {
      v
    } else {
      parse_f32_slow(c)?
    };
    if let Some(v) = &mut out {
      if v.len() == v.capacity() {
        c.reserve(v, 1)?;
      }
      v.push(val);
    } else if let Some(slot) = stack.get_mut(stack_len) {
      *slot = val;
      stack_len += 1;
    } else {
      let mut v = Vec::new();
      c.reserve(&mut v, 64)?;
      v.extend_from_slice(&stack);
      v.push(val);
      out = Some(v);
    }
    if c.consume_if(b',') {
      continue;
    }
    if c.consume_if(b']') {
      return Ok(FloatList(match out {
        Some(v) => v,
        None => c.alloc_vec_from_slice(stack.get(..stack_len).unwrap_or(&[]))?,
      }));
    }
    c.skip_ws();
    match c.bump() {
      Some(b',') => {}
      Some(b']') => {
        return Ok(FloatList(match out {
          Some(v) => v,
          None => c.alloc_vec_from_slice(stack.get(..stack_len).unwrap_or(&[]))?,
        }));
      }
      Some(b) => return Err(unexpected_byte_or_eof(c, Some(b))),
      None => return Err(unexpected_byte_or_eof(c, None)),
    }
  }
}

#[inline(never)]
fn parse_bool(c: &mut Cursor<'_>) -> Result<bool> {
  c.skip_ws();
  match c.peek() {
    Some(b't') | Some(b'f') => {
      let pos = c.pos();
      c.skip_value()?;
      // skip_value validated the keyword; length tells which it was.
      Ok(c.pos() - pos == 4)
    }
    Some(b'0'..=b'9' | b'-') => Ok(parse_f32(c)? != 0.0),
    _ => Err(invalid(c, "expected boolean")),
  }
}

// rlottie treats empty tangent entries as zero-length handles (corners).
fn parse_vec2_list_with_hint(c: &mut Cursor<'_>, limits: &Limits, allow_empty: bool, hint: usize) -> Result<Vec<Vec2>> {
  c.skip_ws();
  c.expect(b'[')?;
  c.skip_ws();
  if c.consume_if(b']') {
    return Ok(Vec::new());
  }
  let check = limits_check();
  let max_pts = limits.max_path_points;
  let max_coord = limits.max_path_coordinate_abs;

  // When a sibling array's length (`hint`) is already known, pre-reserve exact
  // capacity directly; otherwise buffer up to 32 points on the stack (96.6% of
  // real Lottie paths) so the final Vec is allocated once at exact length with
  // zero reallocs and zero power-of-2 slack.
  let mut stack = [Vec2::ZERO; 32];
  let mut stack_len = 0usize;
  let mut out: Option<Vec<Vec2>> = if hint > 0 {
    let mut v = Vec::new();
    let min_elem_bytes = if allow_empty { 3 } else { 4 };
    let pre = hint.min(max_pts).min(c.remaining_len() / min_elem_bytes);
    if pre > 0 {
      c.allocate(pre.saturating_mul(core::mem::size_of::<Vec2>()))?;
      v.try_reserve_exact(pre).map_err(|_| Error::LimitExceeded(Limit::ParseMemory))?;
    }
    Some(v)
  } else {
    None
  };
  loop {
    let cur_len = match &out {
      Some(v) => v.len(),
      None => stack_len,
    };
    if check && cur_len >= max_pts {
      return Err(Error::LimitExceeded(Limit::PathPoints));
    }
    let point = if let Some((x, y)) = c.parse_vec2_fast() {
      Vec2::new(x, y)
    } else {
      parse_vec2_slow(c, allow_empty)?
    };
    if check && (point.x.abs() > max_coord || point.y.abs() > max_coord) {
      return Err(Error::LimitExceeded(Limit::PathCoordinate));
    }
    if let Some(v) = &mut out {
      if v.len() == v.capacity() {
        c.reserve(v, 1)?;
      }
      v.push(point);
    } else if let Some(slot) = stack.get_mut(stack_len) {
      *slot = point;
      stack_len += 1;
    } else {
      let mut v = Vec::new();
      c.reserve(&mut v, 64)?;
      v.extend_from_slice(&stack);
      v.push(point);
      out = Some(v);
    }
    if c.consume_if(b',') {
      continue;
    }
    if c.consume_if(b']') {
      return match out {
        Some(v) => Ok(v),
        None => c.alloc_vec_from_slice(stack.get(..stack_len).unwrap_or(&[])),
      };
    }
    c.skip_ws();
    match c.bump() {
      Some(b',') => c.skip_ws(),
      Some(b']') => {
        return match out {
          Some(v) => Ok(v),
          None => c.alloc_vec_from_slice(stack.get(..stack_len).unwrap_or(&[])),
        };
      }
      Some(b) => return Err(unexpected_byte_or_eof(c, Some(b))),
      None => return Err(unexpected_byte_or_eof(c, None)),
    }
  }
}

/// Path contour object, optionally array-wrapped for keyframe values.
fn parse_path_value(c: &mut Cursor<'_>, limits: &Limits) -> Result<PathData> {
  c.skip_ws();
  if c.peek() == Some(b'[') {
    let mut path: Option<PathData> = None;
    for_each_element(c, |c| {
      if path.is_none() {
        path = Some(parse_path_object(c, limits)?);
      } else {
        c.skip_value()?;
      }
      Ok(())
    })?;
    return path.ok_or_else(|| invalid(c, "empty path keyframe value"));
  }
  parse_path_object(c, limits)
}

fn parse_path_object(c: &mut Cursor<'_>, limits: &Limits) -> Result<PathData> {
  let mut data = PathData::default();
  parse_object_once!(c, |c, key| {
    b"v" => {
      let hint = data.in_tangents.len().max(data.out_tangents.len());
      data.vertices = parse_vec2_list_with_hint(c, limits, false, hint)?;
    },
    b"i" => {
      let hint = data.vertices.len().max(data.out_tangents.len());
      data.in_tangents = parse_vec2_list_with_hint(c, limits, true, hint)?;
    },
    b"o" => {
      let hint = data.vertices.len().max(data.in_tangents.len());
      data.out_tangents = parse_vec2_list_with_hint(c, limits, true, hint)?;
    },
    b"c" => { data.closed = parse_bool(c)?; },
    _ => { c.skip_value()?; },
  })?;
  let n = data.vertices.len();
  // Tolerate missing/short tangent arrays by padding with zeros (= corners).
  let missing_in = n.saturating_sub(data.in_tangents.len());
  let missing_out = n.saturating_sub(data.out_tangents.len());
  if missing_in > 0 {
    c.reserve(&mut data.in_tangents, missing_in)?;
    data.in_tangents.resize(n, Vec2::ZERO);
  } else if data.in_tangents.len() > n {
    data.in_tangents.truncate(n);
  }
  if missing_out > 0 {
    c.reserve(&mut data.out_tangents, missing_out)?;
    data.out_tangents.resize(n, Vec2::ZERO);
  } else if data.out_tangents.len() > n {
    data.out_tangents.truncate(n);
  }
  Ok(data)
}

// ---------------------------------------------------------------------------
// Properties (static or keyframed)
// ---------------------------------------------------------------------------

/// Named value parsers for `parse_property` (concrete function pointers avoid
/// closure-per-callsite monomorphization).
fn parse_scalar_val(c: &mut Cursor<'_>, _limits: &Limits) -> Result<f32> {
  parse_scalar(c)
}

fn parse_vec2_val(c: &mut Cursor<'_>, _limits: &Limits) -> Result<Vec2> {
  if let Some((x, y)) = c.parse_vec2_fast() {
    return Ok(Vec2::new(x, y));
  }
  parse_vec2_slow(c, false)
}

fn parse_color_val(c: &mut Cursor<'_>, _limits: &Limits) -> Result<Color> {
  parse_color(c)
}

fn parse_grad_stops_val(c: &mut Cursor<'_>, limits: &Limits) -> Result<FloatList> {
  parse_f32_list(c, limits.max_gradient_stop_values, Limit::GradientStopValues)
}

struct KeyframeMeta {
  t: f32,
  easing: Easing,
  spatial: Option<[f32; 4]>,
}

enum KfEvent {
  Start,
  End,
  Finish(KeyframeMeta),
}

/// Parses a property object `{a, k, ...}`. Whether `k` is static or animated
/// is decided by its own shape (array of objects = keyframes), not by `a`.
///
/// The hot static-property path stays direct (zero `dyn` dispatch) while the
/// heavy animated-keyframe path delegates to non-generic `walk_keyframe_array`.
#[inline(never)]
fn parse_prop<T: Lerp + PartialEq, F: Fn(&mut Cursor<'_>, &Limits) -> Result<T> + Copy>(
  c: &mut Cursor<'_>,
  limits: &Limits,
  parse_val: F,
  parse_val_fn: fn(&mut Cursor<'_>, &Limits) -> Result<T>,
) -> Result<Property<T>> {
  c.skip_ws();
  if c.consume_static_prop_prefix() {
    let property = parse_prop_k(c, limits, parse_val, parse_val_fn)?;
    if c.consume_if(b'}') {
      return Ok(property);
    }
    while c.next_remaining_key()?.is_some() {
      c.skip_value()?;
    }
    return Ok(property);
  }
  let mut property: Option<Property<T>> = None;
  parse_object_once!(c, |c, key| {
    b"k" => { property = Some(parse_prop_k(c, limits, parse_val, parse_val_fn)?); },
    _ => { c.skip_value()?; },
  })?;
  property.ok_or_else(|| invalid(c, "property missing k"))
}

#[inline]
fn parse_prop_k<T: Lerp + PartialEq, F: Fn(&mut Cursor<'_>, &Limits) -> Result<T> + Copy>(
  kc: &mut Cursor<'_>,
  limits: &Limits,
  parse_val: F,
  parse_val_fn: fn(&mut Cursor<'_>, &Limits) -> Result<T>,
) -> Result<Property<T>> {
  kc.skip_ws();
  if kc.peek() == Some(b'[') && kc.peek_after_ws(1) == Some(b'{') {
    let property = parse_keyframes_fn(kc, limits, parse_val_fn)?;
    if matches!(property, Property::Animated(_)) {
      kc.mark_animated_property();
    }
    return Ok(property);
  }
  Ok(Property::Static(parse_val(kc, limits)?))
}

#[inline(never)]
fn parse_prop_scalar(c: &mut Cursor<'_>, limits: &Limits) -> Result<Property<f32>> {
  parse_prop(c, limits, parse_scalar_val, parse_scalar_val)
}

#[inline(never)]
fn parse_prop_vec2(c: &mut Cursor<'_>, limits: &Limits) -> Result<Property<Vec2>> {
  parse_prop(c, limits, parse_vec2_val, parse_vec2_val)
}

#[inline(never)]
fn parse_prop_color(c: &mut Cursor<'_>, limits: &Limits) -> Result<Property<Color>> {
  parse_prop(c, limits, parse_color_val, parse_color_val)
}

#[inline(never)]
fn parse_prop_path(c: &mut Cursor<'_>, limits: &Limits) -> Result<Property<PathData>> {
  parse_prop(c, limits, parse_path_value, parse_path_value)
}

#[inline(never)]
fn parse_prop_grad_stops(c: &mut Cursor<'_>, limits: &Limits) -> Result<Property<FloatList>> {
  parse_prop(c, limits, parse_grad_stops_val, parse_grad_stops_val)
}

#[cfg(test)]
fn parse_keyframes<T: Lerp + PartialEq, F: Fn(&mut Cursor<'_>) -> Result<T> + Copy>(c: &mut Cursor<'_>, limits: &Limits, parse_val: F) -> Result<Property<T>> {
  parse_keyframes_with(c, limits, |c| parse_val(c))
}

#[inline(never)]
fn walk_keyframe_array(c: &mut Cursor<'_>, limits: &Limits, on_event: &mut dyn FnMut(&mut Cursor<'_>, KfEvent) -> Result<()>) -> Result<()> {
  let mut count = 0usize;
  let check = limits_check();
  for_each_element(c, |c| {
    if check && count >= limits.max_keyframes {
      return Err(Error::LimitExceeded(Limit::Keyframes));
    }
    let meta = parse_one_keyframe_meta(c, on_event)?;
    count += 1;
    on_event(c, KfEvent::Finish(meta))
  })
}

/// Parses `[{t, s, e?, i, o, h?}, ...]` directly into a non-empty Timeline
/// in a single pass without intermediate keyframe buffers.
#[inline(never)]
fn parse_keyframes_fn<T: Lerp + PartialEq>(c: &mut Cursor<'_>, limits: &Limits, parse_val: fn(&mut Cursor<'_>, &Limits) -> Result<T>) -> Result<Property<T>> {
  parse_keyframes_with(c, limits, |c| parse_val(c, limits))
}

#[inline(always)]
fn parse_keyframes_with<T: Lerp + PartialEq>(c: &mut Cursor<'_>, limits: &Limits, parse_val: impl Fn(&mut Cursor<'_>) -> Result<T>) -> Result<Property<T>> {
  let mut first: Option<Keyframe<T>> = None;
  let mut rest: Vec<Keyframe<T>> = Vec::new();
  let mut sorted = true;
  let mut cur_val: Option<T> = None;
  let mut cur_end: Option<T> = None;

  walk_keyframe_array(c, limits, &mut |c, ev| match ev {
    KfEvent::Start => {
      cur_val = Some(parse_val(c)?);
      Ok(())
    }
    KfEvent::End => {
      cur_end = Some(parse_val(c)?);
      Ok(())
    }
    KfEvent::Finish(meta) => {
      let val = cur_val.take();
      let end = cur_end.take();
      if let Some(first_kf) = first.as_ref() {
        let prev = rest.last().unwrap_or(first_kf);
        if !(prev.t <= meta.t) {
          sorted = false;
        }
        let value = match val {
          Some(v) => v,
          None => {
            let inherited = prev.end.as_ref().unwrap_or(&prev.value);
            // This allocation amplification is independent of the authored
            // keyframe/point caps. Charge before cloning, even when those
            // structural checks are disabled.
            c.charge_inherited_keyframe_bytes(inherited.clone_heap_bytes(), limits.max_inherited_keyframe_bytes)?;
            inherited.clone()
          }
        };
        c.reserve(&mut rest, 1)?;
        rest.push(Keyframe {
          t: meta.t,
          value,
          end,
          easing: meta.easing,
          spatial: meta.spatial,
        });
      } else {
        let value = val.ok_or_else(|| invalid(c, "first keyframe has no value"))?;
        c.allocate(core::mem::size_of::<Keyframe<T>>())?;
        first = Some(Keyframe {
          t: meta.t,
          value,
          end,
          easing: meta.easing,
          spatial: meta.spatial,
        });
      }
      Ok(())
    }
  })?;

  // Keyframes stay in FILE ORDER — rlottie never sorts them. Some real
  // files carry non-monotonic time lists (e.g. palindromic 39,36,..,36,39)
  // which rlottie's front/back checks collapse to a constant; sorting
  // would invent an animation the reference never plays.
  let first = first.ok_or_else(|| invalid(c, "empty keyframe list"))?;
  if timeline_is_constant(&first, &rest) {
    return Ok(Property::Static(first.value));
  }
  Ok(Property::Animated(Timeline { first, rest, sorted }))
}

fn timeline_is_constant<T: PartialEq>(first: &Keyframe<T>, rest: &[Keyframe<T>]) -> bool {
  if first.spatial.is_some() {
    return false;
  }
  let value = &first.value;
  if first.end.as_ref().is_some_and(|end| end != value) {
    return false;
  }
  rest
    .iter()
    .all(|keyframe| keyframe.spatial.is_none() && &keyframe.value == value && keyframe.end.as_ref().is_none_or(|end| end == value))
}

#[inline(never)]
fn parse_one_keyframe_meta(c: &mut Cursor<'_>, on_event: &mut dyn FnMut(&mut Cursor<'_>, KfEvent) -> Result<()>) -> Result<KeyframeMeta> {
  let mut t = 0.0f32;
  let mut hold = false;
  let mut o = (Easing::LINEAR.ox, Easing::LINEAR.oy);
  let mut i = (Easing::LINEAR.ix, Easing::LINEAR.iy);
  let mut to: Option<Vec2> = None;
  let mut ti: Option<Vec2> = None;
  parse_object_once!(c, |c, key| {
    b"t" => { t = parse_f32(c)?; },
    b"s" => { on_event(c, KfEvent::Start)?; },
    b"e" => { on_event(c, KfEvent::End)?; },
    b"h" => { hold = parse_bool(c)?; },
    b"o" => { o = parse_easing_handle(c)?; },
    b"i" => { i = parse_easing_handle(c)?; },
    b"to" => { to = parse_vec2(c).ok(); },
    b"ti" => { ti = parse_vec2(c).ok(); },
    _ => { c.skip_value()?; },
  })?;
  let easing = if hold {
    Easing::HOLD
  } else {
    let [ox, oy, ix, iy] = c.intern_easing([o.0, o.1, i.0, i.1])?;
    Easing { ox, oy, ix, iy, hold: false }
  };
  let spatial = match (to, ti) {
    (Some(t0), Some(t1)) if t0 != Vec2::ZERO || t1 != Vec2::ZERO => Some([t0.x, t0.y, t1.x, t1.y]),
    (Some(t0), None) if t0 != Vec2::ZERO => Some([t0.x, t0.y, 0.0, 0.0]),
    (None, Some(t1)) if t1 != Vec2::ZERO => Some([0.0, 0.0, t1.x, t1.y]),
    _ => None,
  };
  Ok(KeyframeMeta { t, easing, spatial })
}

/// `{x: n|[n], y: n|[n]}` easing handle.
#[inline(never)]
fn parse_easing_handle(c: &mut Cursor<'_>) -> Result<(f32, f32)> {
  let mut x = 0.0f32;
  let mut y = 0.0f32;
  parse_object_once!(c, |c, key| {
    b"x" => { x = parse_scalar(c)?; },
    b"y" => { y = parse_scalar(c)?; },
    _ => { c.skip_value()?; },
  })?;
  // X (time axis) is NOT clamped: AE exports overshoot/anticipation
  // handles with x outside [0,1] and rlottie's VInterpolator uses them
  // verbatim; clamping shifted eased progress on fast segments (TONEmoji
  // coin 12% oversize). Y stays bounded only against absurd values.
  Ok((x.clamp(-100.0, 100.0), y.clamp(-100.0, 100.0)))
}

// ---------------------------------------------------------------------------
// Transform
// ---------------------------------------------------------------------------

#[inline(never)]
fn parse_transform(c: &mut Cursor<'_>, limits: &Limits) -> Result<Transform> {
  let mut tf = Transform::identity();
  parse_object_once!(c, |c, key| {
    b"a" => { tf.anchor = parse_prop_vec2(c, limits)?; },
    b"p" => { tf.position = parse_position(c, limits)?; },
    b"s" => { tf.scale = parse_prop_vec2(c, limits)?; },
    b"r" => { tf.rotation = parse_prop_scalar(c, limits)?; },
    // A 3D layer (`ddd`) has `rx`, `ry`, `rz` and `or` instead of `r`.
    // Like rlottie, `rz` is its Z rotation and `or` is not applied.
    b"rx" => { tf.rotation_3d_mut().x = parse_prop_scalar(c, limits)?; },
    b"ry" => { tf.rotation_3d_mut().y = parse_prop_scalar(c, limits)?; },
    b"rz" => { tf.rotation = parse_prop_scalar(c, limits)?; },
    b"o" => { tf.opacity = parse_prop_scalar(c, limits)?; },
    b"sk" => { tf.skew = parse_prop_scalar(c, limits)?; },
    b"sa" => { tf.skew_axis = parse_prop_scalar(c, limits)?; },
    _ => { c.skip_value()?; },
  })?;
  tf.refresh_flags();
  Ok(tf)
}

/// Position property: either a normal `{a,k}` Vec2 property or the split
/// form `{s: true, x: {a,k}, y: {a,k}}`.
#[inline(never)]
fn parse_position(c: &mut Cursor<'_>, limits: &Limits) -> Result<Position> {
  let mut split = false;
  let mut k: Option<Property<Vec2>> = None;
  let mut x: Option<Property<f32>> = None;
  let mut y: Option<Property<f32>> = None;
  let mut x_pos: Option<usize> = None;
  let mut y_pos: Option<usize> = None;
  parse_object_once!(c, |c, key| {
    b"s" => { split = parse_bool(c)?; },
    b"k" => { k = Some(parse_prop_k(c, limits, parse_vec2_val, parse_vec2_val)?); },
    b"x" => {
      if split {
        x = Some(parse_prop_scalar(c, limits)?);
      } else {
        x_pos = Some(c.pos());
        c.skip_value()?;
      }
    },
    b"y" => {
      if split {
        y = Some(parse_prop_scalar(c, limits)?);
      } else {
        y_pos = Some(c.pos());
        c.skip_value()?;
      }
    },
    _ => { c.skip_value()?; },
  })?;
  if split {
    let x = match (x, x_pos) {
      (Some(x), _) => x,
      (None, Some(pos)) => parse_prop_scalar(&mut c.fork_at(pos), limits)?,
      (None, None) => return Err(invalid(c, "split position missing x")),
    };
    let y = match (y, y_pos) {
      (Some(y), _) => y,
      (None, Some(pos)) => parse_prop_scalar(&mut c.fork_at(pos), limits)?,
      (None, None) => return Err(invalid(c, "split position missing y")),
    };
    Ok(Position::Split { x, y })
  } else {
    let p = k.ok_or_else(|| invalid(c, "position missing k"))?;
    Ok(Position::Combined(p))
  }
}

// ---------------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------------

enum ParsedItem {
  Shape(Shape),
  GroupTransform(Transform),
  Group { pos: usize, inline: bool },
  Ignored,
}

#[derive(Default)]
struct ShapeCounts {
  items: usize,
  paints: usize,
  paint_source_items: usize,
  focal_radial_gradients: usize,
  round_corners: usize,
  trims: usize,
  repeater_copies: usize,
}

/// Per-group state lives on a heap stack, so accepted group depth does not
/// multiply the large stack frames used to decode individual shape properties.
struct ShapeList {
  shapes: Vec<Shape>,
  transform: Option<Transform>,
  dashed_strokes: usize,
  gradient_strokes: usize,
  max_dashed_source_segment: f32,
  dashed_source_len: f32,
  computed_path_spans: usize,
  dashed_piece_estimate: usize,
  repeater_product: usize,
  child_repeater_product: usize,
  max_repeater_product: usize,
  source_items: usize,
  first: bool,
}

impl Default for ShapeList {
  fn default() -> Self {
    Self {
      shapes: Vec::new(),
      transform: None,
      dashed_strokes: 0,
      gradient_strokes: 0,
      max_dashed_source_segment: 0.0,
      dashed_source_len: 0.0,
      computed_path_spans: 0,
      dashed_piece_estimate: 0,
      repeater_product: 1,
      child_repeater_product: 1,
      max_repeater_product: 1,
      source_items: 0,
      first: true,
    }
  }
}

impl ShapeList {
  #[cold]
  #[inline(never)]
  fn ensure_path_spans(&mut self) {
    if let Some(pending) = self.shapes.get(self.computed_path_spans..) {
      for shape in pending {
        let (segment_span, path_span) = path_span_metrics(shape);
        self.max_dashed_source_segment = self.max_dashed_source_segment.max(segment_span);
        self.dashed_source_len += path_span;
      }
      self.computed_path_spans = self.shapes.len();
    }
  }

  #[inline(never)]
  fn push(&mut self, s: Shape, c: &Cursor<'_>, limits: &Limits, count: &mut ShapeCounts) -> Result<()> {
    if is_paint(&s) {
      count.paints += 1;
      if limits_check() && count.paints > limits.max_paints_per_layer {
        return Err(Error::LimitExceeded(Limit::PaintsPerLayer));
      }
      count.paint_source_items = count.paint_source_items.saturating_add(self.source_items);
      if limits_check() && count.paint_source_items > limits.max_paint_source_items_per_layer {
        return Err(Error::LimitExceeded(Limit::PaintSourceItemsPerLayer));
      }
    }
    if is_focal_radial_gradient(&s) {
      count.focal_radial_gradients += 1;
      if limits_check() && count.focal_radial_gradients > limits.max_focal_radial_gradients_per_layer {
        return Err(Error::LimitExceeded(Limit::FocalRadialGradientsPerLayer));
      }
    }
    if matches!(s, Shape::RoundCorners(_)) {
      count.round_corners += 1;
      if limits_check() && count.round_corners > limits.max_round_corners_per_layer {
        return Err(Error::LimitExceeded(Limit::RoundCornersPerLayer));
      }
    }
    if matches!(s, Shape::Trim(_)) {
      count.trims += 1;
      if limits_check() && count.trims > limits.max_trims_per_layer {
        return Err(Error::LimitExceeded(Limit::TrimsPerLayer));
      }
    }
    if let Some(copies) = repeater_copies(&s) {
      let prev = self.child_repeater_product.saturating_mul(self.repeater_product);
      self.repeater_product = self.repeater_product.saturating_mul(copies.max(1));
      let effective = self.child_repeater_product.saturating_mul(self.repeater_product);
      self.max_repeater_product = self.max_repeater_product.max(effective);
      let added = if prev <= 1 { effective } else { effective.saturating_sub(prev) };
      count.repeater_copies = count.repeater_copies.saturating_add(added);
      if limits_check() && (self.max_repeater_product > limits.max_repeater_product_per_group || count.repeater_copies > limits.max_repeater_product_per_group) {
        return Err(Error::LimitExceeded(Limit::RepeaterProductPerGroup));
      }
    }
    if is_dashed_stroke(&s) {
      self.ensure_path_spans();
      self.dashed_strokes += 1;
      if limits_check() && self.dashed_strokes > limits.max_dashed_strokes_per_group {
        return Err(Error::LimitExceeded(Limit::DashedStrokesPerGroup));
      }
      if limits_check() && is_round_join_dashed_stroke(&s) && self.max_dashed_source_segment > limits.max_dashed_path_segment_span {
        return Err(Error::LimitExceeded(Limit::DashedPathSegment));
      }
      if let Some(pieces) = dash_piece_estimate(&s, self.dashed_source_len) {
        self.dashed_piece_estimate = self.dashed_piece_estimate.saturating_add(pieces);
        if limits_check() && self.dashed_piece_estimate > limits.max_dashed_piece_estimate_per_group {
          return Err(Error::LimitExceeded(Limit::DashedPiecesPerGroup));
        }
      }
    }
    if matches!(s, Shape::GradientStroke(_)) {
      self.gradient_strokes += 1;
      if limits_check() && self.gradient_strokes > limits.max_gradient_strokes_per_group {
        return Err(Error::LimitExceeded(Limit::GradientStrokesPerGroup));
      }
    }
    if is_geometry_source(&s) {
      self.source_items += 1;
    }
    if self.shapes.last().is_some_and(|previous| redundant_opaque_gradient_fill(previous, &s)) {
      return Ok(());
    }
    c.reserve(&mut self.shapes, 1)?;
    self.shapes.push(s);
    Ok(())
  }
}

fn parse_shape_list(c: &mut Cursor<'_>, limits: &Limits, depth: usize, count: &mut ShapeCounts) -> Result<(Vec<Shape>, Option<Transform>)> {
  if depth > MAX_GROUP_DEPTH {
    return Err(Error::LimitExceeded(Limit::NestingDepth));
  }
  let mut parents = Vec::new();
  let mut list = ShapeList::default();
  c.skip_ws();
  c.expect(b'[')?;
  loop {
    c.skip_ws();
    let done = if list.first {
      if c.peek() == Some(b']') {
        c.bump();
        true
      } else {
        false
      }
    } else {
      match c.bump() {
        Some(b',') => false,
        Some(b']') => true,
        Some(b) => return Err(json_err(c, JsonErrorKind::UnexpectedByte(b))),
        None => return Err(json_err(c, JsonErrorKind::UnexpectedEof)),
      }
    };
    if done {
      let Some((cursor, parent)) = parents.pop() else {
        return Ok((list.shapes, list.transform));
      };
      let child_repeater_product = list.max_repeater_product;
      let has_anchor_consumer = list
        .shapes
        .iter()
        .any(|s| matches!(s, Shape::Stroke(_) | Shape::GradientStroke(_) | Shape::RoundCorners(_)));
      let group = Shape::Group(c.alloc_box(Group {
        transform: list.transform.unwrap_or_else(Transform::identity),
        shapes: list.shapes,
        has_anchor_consumer,
      })?);
      if let Some(cursor) = cursor {
        *c = cursor;
      } else {
        // `ty:gr` was already known when `it` began. Its children were read
        // directly; finish the enclosing object without rescanning the array.
        // Group metadata (including `hd`) does not affect its rendering.
        while c.next_remaining_key()?.is_some() {
          c.skip_value()?;
        }
      }
      list = parent;
      if child_repeater_product > 1 {
        list.child_repeater_product = if list.child_repeater_product <= 1 {
          child_repeater_product
        } else {
          list.child_repeater_product.saturating_add(child_repeater_product)
        };
      }
      list.max_repeater_product = list.max_repeater_product.max(child_repeater_product);
      list.push(group, c, limits, count)?;
      continue;
    }
    list.first = false;
    c.skip_ws();
    count.items += 1;
    if limits_check() && count.items > limits.max_shapes_per_layer {
      return Err(Error::LimitExceeded(Limit::ShapesPerLayer));
    }
    match parse_shape_item(c, limits)? {
      ParsedItem::Group { pos, inline } => {
        if depth + parents.len() + 1 > MAX_GROUP_DEPTH {
          return Err(Error::LimitExceeded(Limit::NestingDepth));
        }
        let parent = if inline {
          None
        } else {
          let child = c.fork_at(pos);
          Some(core::mem::replace(c, child))
        };
        c.reserve(&mut parents, 1)?;
        parents.push((parent, list));
        list = ShapeList::default();
        c.skip_ws();
        c.expect(b'[')?;
      }
      ParsedItem::Shape(s) => list.push(s, c, limits, count)?,
      ParsedItem::GroupTransform(t) => list.transform = Some(t),
      ParsedItem::Ignored => {}
    }
  }
}

fn is_paint(shape: &Shape) -> bool {
  matches!(shape, Shape::Fill(_) | Shape::Stroke(_) | Shape::GradientFill(_) | Shape::GradientStroke(_))
}

fn is_geometry_source(shape: &Shape) -> bool {
  matches!(shape, Shape::Path(_) | Shape::Rect(_) | Shape::Ellipse(_) | Shape::Polystar(_) | Shape::Group(_))
}

#[inline(never)]
fn is_focal_radial_gradient(shape: &Shape) -> bool {
  match shape {
    Shape::GradientFill(fill) => fill.kind == GradientKind::Radial && property_max_abs_f32(&fill.highlight_len).is_some_and(|value| value > 0.001),
    Shape::GradientStroke(stroke) => stroke.kind == GradientKind::Radial && property_max_abs_f32(&stroke.highlight_len).is_some_and(|value| value > 0.001),
    _ => false,
  }
}

#[inline(never)]
fn redundant_opaque_gradient_fill(previous: &Shape, next: &Shape) -> bool {
  let (Shape::GradientFill(previous), Shape::GradientFill(next)) = (previous, next) else {
    return false;
  };
  previous.kind == next.kind
    && previous.rule == next.rule
    && previous.color_count == next.color_count
    && same_static_property(&previous.start, &next.start)
    && same_static_property(&previous.end, &next.end)
    && same_static_property(&previous.highlight_len, &next.highlight_len)
    && same_static_property(&previous.highlight_angle, &next.highlight_angle)
    && same_static_property(&previous.stops, &next.stops)
    && same_opaque_static_opacity(&previous.opacity, &next.opacity)
    && opaque_gradient_stops(&previous.stops, previous.color_count)
}

fn same_static_property<T: PartialEq>(a: &Property<T>, b: &Property<T>) -> bool {
  match (a, b) {
    (Property::Static(a), Property::Static(b)) => a == b,
    _ => false,
  }
}

fn same_opaque_static_opacity(a: &Property<f32>, b: &Property<f32>) -> bool {
  match (a, b) {
    (Property::Static(a), Property::Static(b)) => a == b && *a >= 100.0,
    _ => false,
  }
}

fn opaque_gradient_stops(stops: &Property<FloatList>, color_count: usize) -> bool {
  let Property::Static(stops) = stops else {
    return false;
  };
  stops.0.len() == color_count.saturating_mul(4)
}

fn is_dashed_stroke(shape: &Shape) -> bool {
  match shape {
    Shape::Stroke(stroke) => !stroke.dashes.is_empty(),
    Shape::GradientStroke(stroke) => !stroke.dashes.is_empty(),
    _ => false,
  }
}

fn is_round_join_dashed_stroke(shape: &Shape) -> bool {
  match shape {
    Shape::Stroke(stroke) => !stroke.dashes.is_empty() && stroke.join == Join::Round,
    Shape::GradientStroke(stroke) => !stroke.dashes.is_empty() && stroke.join == Join::Round,
    _ => false,
  }
}

fn repeater_copies(shape: &Shape) -> Option<usize> {
  let Shape::Repeater(repeater) = shape else {
    return None;
  };
  let copies = property_max_abs_f32(&repeater.copies)?.ceil();
  if copies.is_finite() {
    Some(copies as usize)
  } else {
    Some(usize::MAX)
  }
}

#[cold]
#[inline(never)]
fn dash_piece_estimate(shape: &Shape, source_len: f32) -> Option<usize> {
  let dashes = match shape {
    Shape::Stroke(stroke) => &stroke.dashes,
    Shape::GradientStroke(stroke) => &stroke.dashes,
    _ => return None,
  };
  let period = dash_period(dashes)?;
  Some((source_len / period).ceil().max(0.0) as usize)
}

fn dash_period(dashes: &[DashElement]) -> Option<f32> {
  if dashes.len() < 2 {
    return None;
  }
  let mut values: Vec<f32> = dashes.iter().filter_map(|dash| property_min_abs_f32(&dash.value)).collect();
  if values.len() < 2 {
    return None;
  }
  // Match renderer dash_pattern(): role tags are ignored, an even-length list
  // gets a synthesized gap, then the final value is consumed as offset.
  if values.len() % 2 == 0 {
    let last = values.last().copied().unwrap_or(0.0);
    let prev = values.get(values.len() - 2).copied().unwrap_or(0.0);
    if let Some(slot) = values.last_mut() {
      *slot = prev;
    }
    values.push(last);
  }
  values.pop();
  let period: f32 = values.iter().map(|v| v.max(0.0)).sum();
  (period > 0.001).then_some(period)
}

fn property_min_abs_f32(property: &Property<f32>) -> Option<f32> {
  let finite_abs = |value: f32| value.is_finite().then_some(value.abs());
  match property {
    Property::Static(value) => finite_abs(*value),
    Property::Animated(timeline) => {
      let mut min = finite_abs(timeline.first.value);
      if let Some(value) = timeline.first.end.and_then(finite_abs) {
        min = Some(min.map_or(value, |current| current.min(value)));
      }
      for keyframe in &timeline.rest {
        if let Some(value) = finite_abs(keyframe.value) {
          min = Some(min.map_or(value, |current| current.min(value)));
        }
        if let Some(value) = keyframe.end.and_then(finite_abs) {
          min = Some(min.map_or(value, |current| current.min(value)));
        }
      }
      min
    }
  }
}

fn property_max_abs_f32(property: &Property<f32>) -> Option<f32> {
  let finite_abs = |value: f32| value.is_finite().then_some(value.abs());
  match property {
    Property::Static(value) => finite_abs(*value),
    Property::Animated(timeline) => {
      let mut max = finite_abs(timeline.first.value);
      if let Some(value) = timeline.first.end.and_then(finite_abs) {
        max = Some(max.map_or(value, |current| current.max(value)));
      }
      for keyframe in &timeline.rest {
        if let Some(value) = finite_abs(keyframe.value) {
          max = Some(max.map_or(value, |current| current.max(value)));
        }
        if let Some(value) = keyframe.end.and_then(finite_abs) {
          max = Some(max.map_or(value, |current| current.max(value)));
        }
      }
      max
    }
  }
}

/// Upper bound on one cubic's arclength, in the Chebyshev metric the dash
/// limits use: the control polygon. chord <= L <= polygon holds for any
/// bezier (Gravesen, "Adaptive subdivision and the length and energy of
/// Bezier curves", Comput. Geom. 8 (1997)); with zero tangents polygon ==
/// chord, so straight paths score exactly what they scored before.
///
/// A bound, not an estimate, on purpose: the chord measures zero for a
/// segment with both endpoints on one coordinate while its tangents still
/// pull the real curve ~294k px out and back (bbox.tgs), which a 0.005
/// dash period then slices into ~1.3e9 pieces. That curve also has a cusp
/// at t=0.5, exactly where the cheaper arclength estimates lose their
/// guarantees, so the guard rests on the inequality instead.
fn cubic_span(a: Vec2, out_a: Vec2, in_b: Vec2, b: Vec2) -> f32 {
  let hop = |px: f32, py: f32, qx: f32, qy: f32| (qx - px).abs().max((qy - py).abs());
  let (c0x, c0y) = (a.x + out_a.x, a.y + out_a.y);
  let (c1x, c1y) = (b.x + in_b.x, b.y + in_b.y);
  let span = hop(a.x, a.y, c0x, c0y) + hop(c0x, c0y, c1x, c1y) + hop(c1x, c1y, b.x, b.y);
  //NOTE: a NaN would slip through the max()/sum() comparisons downstream
  if span.is_finite() {
    span
  } else {
    f32::MAX
  }
}

/// `(longest segment, total length)` of one path keyframe.
fn path_data_span(data: &PathData) -> (f32, f32) {
  let count = data.vertices.len();
  // A closed single-vertex path still has a cubic back to itself.
  if count == 0 {
    return (0.0, 0.0);
  }
  let at = |list: &[Vec2], i: usize| list.get(i).copied().unwrap_or(Vec2::new(0.0, 0.0));
  let last = if data.closed { count } else { count - 1 };
  let mut max = 0.0f32;
  let mut sum = 0.0f32;
  for i in 0..last {
    let j = if i + 1 == count { 0 } else { i + 1 };
    let span = cubic_span(at(&data.vertices, i), at(&data.out_tangents, i), at(&data.in_tangents, j), at(&data.vertices, j));
    max = max.max(span);
    sum += span;
  }
  (max, sum)
}

/// `(longest segment, total length)` over the path timeline. Totals are
/// maxed across keyframes, not summed: the dasher only sees one frame.
fn path_span_metrics(shape: &Shape) -> (f32, f32) {
  let Shape::Path(path) = shape else {
    return (0.0, 0.0);
  };
  let mut max = 0.0f32;
  let mut total = 0.0f32;
  let mut visit = |data: &PathData| {
    let (segment_max, segment_sum) = path_data_span(data);
    max = max.max(segment_max);
    total = total.max(segment_sum);
  };
  match &path.path {
    Property::Static(data) => visit(data),
    Property::Animated(timeline) => {
      visit(&timeline.first.value);
      if let Some(end) = &timeline.first.end {
        visit(end);
      }
      for keyframe in &timeline.rest {
        visit(&keyframe.value);
        if let Some(end) = &keyframe.end {
          visit(end);
        }
      }
    }
  }
  (max, total)
}

/// Iterates the remaining fields of a JSON object whose first field was just consumed.
#[inline]
fn for_each_remaining_field<'a>(c: &mut Cursor<'a>, mut f: impl FnMut(&mut Cursor<'a>, &'a [u8]) -> Result<()>) -> Result<()> {
  while let Some(key) = c.next_remaining_key()? {
    f(c, key)?;
  }
  Ok(())
}

#[inline(never)]
fn parse_miter_limit(c: &mut Cursor<'_>, limits: &Limits) -> Result<f32> {
  c.skip_ws();
  if c.peek() == Some(b'{') {
    Ok(parse_prop_scalar(c, limits)?.eval(0.0))
  } else {
    parse_f32(c)
  }
}

#[inline(never)]
fn finish_shape_tr(c: &mut Cursor<'_>, limits: &Limits) -> Result<ParsedItem> {
  let mut tf = Transform::identity();
  let mut hidden = false;
  let mut seen = SeenFields::default();
  for_each_remaining_field(c, |c, key| {
    if hidden {
      return c.skip_value();
    }
    match_once!(seen, key, {
      b"hd" => { hidden = parse_bool(c)?; },
      b"a" => { tf.anchor = parse_prop_vec2(c, limits)?; },
      b"p" => { tf.position = parse_position(c, limits)?; },
      b"s" => { tf.scale = parse_prop_vec2(c, limits)?; },
      b"r" => { tf.rotation = parse_prop_scalar(c, limits)?; },
      b"o" => { tf.opacity = parse_prop_scalar(c, limits)?; },
      _ => { c.skip_value()?; },
    });
    Ok(())
  })?;
  if hidden {
    return Ok(ParsedItem::Ignored);
  }
  tf.refresh_flags();
  Ok(ParsedItem::GroupTransform(tf))
}

#[inline(never)]
fn finish_shape_fl(c: &mut Cursor<'_>, limits: &Limits, obj_start: usize) -> Result<ParsedItem> {
  let mut fill = Fill {
    color: Property::Static(Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
    opacity: Property::Static(100.0),
    rule: FillRule::NonZero,
  };
  let mut hidden = false;
  let mut seen = SeenFields::default();
  for_each_remaining_field(c, |c, key| {
    if hidden {
      return c.skip_value();
    }
    match_once!(seen, key, {
      b"hd" => { hidden = parse_bool(c)?; },
      b"c" => { fill.color = parse_prop_color(c, limits)?; },
      b"o" => { fill.opacity = parse_prop_scalar(c, limits)?; },
      b"r" => { fill.rule = if parse_f32(c)? as i64 == 2 { FillRule::EvenOdd } else { FillRule::NonZero }; },
      _ => { c.skip_value()?; },
    });
    Ok(())
  })?;
  if hidden {
    return Ok(ParsedItem::Ignored);
  }
  if seen.0 & (1 << 1) == 0 {
    return Err(Error::InvalidLottie {
      offset: obj_start,
      what: "fill missing color",
    });
  }
  Ok(ParsedItem::Shape(Shape::Fill(fill)))
}

#[inline(never)]
fn finish_shape_st(c: &mut Cursor<'_>, limits: &Limits, obj_start: usize) -> Result<ParsedItem> {
  let mut st = Stroke {
    color: Property::Static(Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
    opacity: Property::Static(100.0),
    width: Property::Static(0.0),
    cap: Cap::Butt,
    join: Join::Miter,
    miter_limit: 1.0,
    dashes: Vec::new(),
  };
  let mut line_cap = 1.0f32;
  let mut line_join = 1.0f32;
  let mut miter_limit = 0.0f32;
  let mut hidden = false;
  let mut seen = SeenFields::default();
  for_each_remaining_field(c, |c, key| {
    if hidden {
      return c.skip_value();
    }
    match_once!(seen, key, {
      b"hd" => { hidden = parse_bool(c)?; },
      b"c" => { st.color = parse_prop_color(c, limits)?; },
      b"w" => { st.width = parse_prop_scalar(c, limits)?; },
      b"o" => { st.opacity = parse_prop_scalar(c, limits)?; },
      b"d" => { st.dashes = parse_dashes(c, limits)?; },
      b"lc" => { line_cap = parse_f32(c)?; },
      b"lj" => { line_join = parse_f32(c)?; },
      b"ml" => { miter_limit = parse_miter_limit(c, limits)?; },
      _ => { c.skip_value()?; },
    });
    Ok(())
  })?;
  if hidden {
    return Ok(ParsedItem::Ignored);
  }
  if seen.0 & (1 << 1) == 0 {
    return Err(Error::InvalidLottie {
      offset: obj_start,
      what: "stroke missing color",
    });
  }
  if seen.0 & (1 << 2) == 0 {
    return Err(Error::InvalidLottie {
      offset: obj_start,
      what: "stroke missing width",
    });
  }
  st.cap = match line_cap as i64 {
    2 => Cap::Round,
    3 => Cap::Square,
    _ => Cap::Butt,
  };
  st.join = match line_join as i64 {
    2 => Join::Round,
    3 => Join::Bevel,
    _ => Join::Miter,
  };
  st.miter_limit = miter_limit.max(1.0);
  Ok(ParsedItem::Shape(Shape::Stroke(c.alloc_box(st)?)))
}

#[inline(never)]
fn finish_shape_gf(c: &mut Cursor<'_>, limits: &Limits, obj_start: usize) -> Result<ParsedItem> {
  let mut gf = GradientFill {
    kind: GradientKind::Linear,
    start: Property::Static(Vec2::ZERO),
    end: Property::Static(Vec2::ZERO),
    highlight_len: Property::Static(0.0),
    highlight_angle: Property::Static(0.0),
    stops: Property::Static(FloatList(Vec::new())),
    color_count: 0,
    opacity: Property::Static(100.0),
    rule: FillRule::NonZero,
  };
  let mut grad_type = 1.0f32;
  let mut hidden = false;
  let mut seen = SeenFields::default();
  for_each_remaining_field(c, |c, key| {
    if hidden {
      return c.skip_value();
    }
    match_once!(seen, key, {
      b"hd" => { hidden = parse_bool(c)?; },
      b"t" => { grad_type = parse_f32(c)?; },
      b"s" => { gf.start = parse_prop_vec2(c, limits)?; },
      b"e" => { gf.end = parse_prop_vec2(c, limits)?; },
      b"g" => {
        let (stops, count) = parse_gradient_stops(c, limits)?;
        gf.stops = stops;
        gf.color_count = count;
      },
      b"o" => { gf.opacity = parse_prop_scalar(c, limits)?; },
      b"h" => { gf.highlight_len = parse_prop_scalar(c, limits)?; },
      b"a" => { gf.highlight_angle = parse_prop_scalar(c, limits)?; },
      b"r" => { gf.rule = if parse_f32(c)? as i64 == 2 { FillRule::EvenOdd } else { FillRule::NonZero }; },
      _ => { c.skip_value()?; },
    });
    Ok(())
  })?;
  if hidden {
    return Ok(ParsedItem::Ignored);
  }
  if seen.0 & (1 << 2) == 0 {
    return Err(Error::InvalidLottie {
      offset: obj_start,
      what: "gradient missing start",
    });
  }
  if seen.0 & (1 << 3) == 0 {
    return Err(Error::InvalidLottie {
      offset: obj_start,
      what: "gradient missing end",
    });
  }
  if seen.0 & (1 << 4) == 0 {
    return Err(Error::InvalidLottie {
      offset: obj_start,
      what: "gradient missing stops",
    });
  }
  gf.kind = if grad_type as i64 == 2 { GradientKind::Radial } else { GradientKind::Linear };
  Ok(ParsedItem::Shape(Shape::GradientFill(c.alloc_box(gf)?)))
}

#[inline(never)]
fn finish_shape_tm(c: &mut Cursor<'_>, limits: &Limits) -> Result<ParsedItem> {
  let mut tm = Trim {
    start: Property::Static(0.0),
    end: Property::Static(100.0),
    offset: Property::Static(0.0),
    mode: TrimMode::Simultaneous,
  };
  let mut trim_mode = 1.0f32;
  let mut hidden = false;
  let mut seen = SeenFields::default();
  for_each_remaining_field(c, |c, key| {
    if hidden {
      return c.skip_value();
    }
    match_once!(seen, key, {
      b"hd" => { hidden = parse_bool(c)?; },
      b"s" => { tm.start = parse_prop_scalar(c, limits)?; },
      b"e" => { tm.end = parse_prop_scalar(c, limits)?; },
      b"o" => { tm.offset = parse_prop_scalar(c, limits)?; },
      b"m" => { trim_mode = parse_f32(c)?; },
      _ => { c.skip_value()?; },
    });
    Ok(())
  })?;
  if hidden {
    return Ok(ParsedItem::Ignored);
  }
  tm.mode = if trim_mode as i64 == 2 { TrimMode::Individual } else { TrimMode::Simultaneous };
  Ok(ParsedItem::Shape(Shape::Trim(c.alloc_box(tm)?)))
}

struct ShapeItemDeferred {
  p_pos: Option<usize>,
  s_pos: Option<usize>,
  r_pos: Option<usize>,
  c_pos: Option<usize>,
  o_pos: Option<usize>,
  a_pos: Option<usize>,
  w_pos: Option<usize>,
  e_pos: Option<usize>,
  g_pos: Option<usize>,
  d_pos: Option<usize>,
  pt_pos: Option<usize>,
  ir_pos: Option<usize>,
  or_pos: Option<usize>,
  is_pos: Option<usize>,
  os_pos: Option<usize>,
  h_pos: Option<usize>,
  tr_pos: Option<usize>,
  direction_after_type: bool,
  star_type: f32,
  grad_type: f32,
  trim_mode: f32,
  line_cap: f32,
  line_join: f32,
  miter_limit: f32,
}

#[inline(never)]
fn prop_vec2_req(fc: &mut Cursor<'_>, limits: &Limits, obj_start: usize, pos: Option<usize>, what: &'static str) -> Result<Property<Vec2>> {
  let pos = pos.ok_or(Error::InvalidLottie { offset: obj_start, what })?;
  fc.rewind(pos);
  parse_prop_vec2(fc, limits)
}

#[inline(never)]
fn prop_scalar_req(fc: &mut Cursor<'_>, limits: &Limits, obj_start: usize, pos: Option<usize>, what: &'static str) -> Result<Property<f32>> {
  let pos = pos.ok_or(Error::InvalidLottie { offset: obj_start, what })?;
  fc.rewind(pos);
  parse_prop_scalar(fc, limits)
}

#[inline(never)]
fn prop_color_req(fc: &mut Cursor<'_>, limits: &Limits, obj_start: usize, pos: Option<usize>, what: &'static str) -> Result<Property<Color>> {
  let pos = pos.ok_or(Error::InvalidLottie { offset: obj_start, what })?;
  fc.rewind(pos);
  parse_prop_color(fc, limits)
}

#[inline(never)]
fn set_scalar_opt(slot: &mut Property<f32>, fc: &mut Cursor<'_>, limits: &Limits, pos: Option<usize>) -> Result<()> {
  if let Some(pos) = pos {
    fc.rewind(pos);
    *slot = parse_prop_scalar(fc, limits)?;
  }
  Ok(())
}

#[cold]
#[inline(never)]
fn build_shape_item_deferred(c: &Cursor<'_>, limits: &Limits, obj_start: usize, ty: &[u8; 2], f: &ShapeItemDeferred) -> Result<ParsedItem> {
  // Share a single forked cursor and write properties directly into heap-allocated
  // Box fields to eliminate 900-byte stack temporaries and per-field drop glue.
  let mut fc = c.fork_at(0);
  let direction_reversed = |fc: &mut Cursor<'_>| -> bool {
    f.direction_after_type
      && f.d_pos.is_some_and(|p| {
        fc.rewind(p);
        parse_f32(fc).unwrap_or(1.0) == 3.0
      })
  };
  let fill_rule_from_r = |fc: &mut Cursor<'_>| -> Result<FillRule> {
    match f.r_pos {
      Some(pos) => {
        fc.rewind(pos);
        Ok(if parse_f32(fc)? as i64 == 2 { FillRule::EvenOdd } else { FillRule::NonZero })
      }
      None => Ok(FillRule::NonZero),
    }
  };
  let stroke_cap = match f.line_cap as i64 {
    2 => Cap::Round,
    3 => Cap::Square,
    _ => Cap::Butt,
  };
  let stroke_join = match f.line_join as i64 {
    2 => Join::Round,
    3 => Join::Bevel,
    _ => Join::Miter,
  };

  match ty {
    b"rc" => {
      let mut rc = RectShape {
        position: prop_vec2_req(&mut fc, limits, obj_start, f.p_pos, "rect missing p")?,
        size: prop_vec2_req(&mut fc, limits, obj_start, f.s_pos, "rect missing s")?,
        radius: Property::Static(0.0),
        reversed: direction_reversed(&mut fc),
      };
      set_scalar_opt(&mut rc.radius, &mut fc, limits, f.r_pos)?;
      Ok(ParsedItem::Shape(Shape::Rect(rc)))
    }
    b"el" => Ok(ParsedItem::Shape(Shape::Ellipse(EllipseShape {
      position: prop_vec2_req(&mut fc, limits, obj_start, f.p_pos, "ellipse missing p")?,
      size: prop_vec2_req(&mut fc, limits, obj_start, f.s_pos, "ellipse missing s")?,
      reversed: direction_reversed(&mut fc),
    }))),
    b"fl" => {
      let mut fl = Fill {
        color: prop_color_req(&mut fc, limits, obj_start, f.c_pos, "fill missing color")?,
        opacity: Property::Static(100.0),
        rule: FillRule::NonZero,
      };
      set_scalar_opt(&mut fl.opacity, &mut fc, limits, f.o_pos)?;
      fl.rule = fill_rule_from_r(&mut fc)?;
      Ok(ParsedItem::Shape(Shape::Fill(fl)))
    }
    b"tr" => {
      let mut tf = Transform::identity();
      if let Some(pos) = f.a_pos {
        fc.rewind(pos);
        tf.anchor = parse_prop_vec2(&mut fc, limits)?;
      }
      if let Some(pos) = f.p_pos {
        fc.rewind(pos);
        tf.position = parse_position(&mut fc, limits)?;
      }
      if let Some(pos) = f.s_pos {
        fc.rewind(pos);
        tf.scale = parse_prop_vec2(&mut fc, limits)?;
      }
      set_scalar_opt(&mut tf.rotation, &mut fc, limits, f.r_pos)?;
      set_scalar_opt(&mut tf.opacity, &mut fc, limits, f.o_pos)?;
      tf.refresh_flags();
      Ok(ParsedItem::GroupTransform(tf))
    }
    b"st" => {
      if f.c_pos.is_none() {
        return Err(Error::InvalidLottie { offset: obj_start, what: "stroke missing color" });
      }
      if f.w_pos.is_none() {
        return Err(Error::InvalidLottie { offset: obj_start, what: "stroke missing width" });
      }
      let mut st = c.alloc_box(Stroke {
        color: Property::Static(Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
        opacity: Property::Static(100.0),
        width: Property::Static(0.0),
        cap: stroke_cap,
        join: stroke_join,
        miter_limit: f.miter_limit.max(1.0),
        dashes: Vec::new(),
      })?;
      st.color = prop_color_req(&mut fc, limits, obj_start, f.c_pos, "stroke missing color")?;
      st.width = prop_scalar_req(&mut fc, limits, obj_start, f.w_pos, "stroke missing width")?;
      set_scalar_opt(&mut st.opacity, &mut fc, limits, f.o_pos)?;
      if let Some(pos) = f.d_pos {
        fc.rewind(pos);
        st.dashes = parse_dashes(&mut fc, limits)?;
      }
      Ok(ParsedItem::Shape(Shape::Stroke(st)))
    }
    b"gf" => {
      let g_pos_ = f.g_pos.ok_or(Error::InvalidLottie { offset: obj_start, what: "gradient missing stops" })?;
      if f.s_pos.is_none() {
        return Err(Error::InvalidLottie { offset: obj_start, what: "gradient missing start" });
      }
      if f.e_pos.is_none() {
        return Err(Error::InvalidLottie { offset: obj_start, what: "gradient missing end" });
      }
      let mut gf = c.alloc_box(GradientFill {
        kind: if f.grad_type as i64 == 2 { GradientKind::Radial } else { GradientKind::Linear },
        start: Property::Static(Vec2::ZERO),
        end: Property::Static(Vec2::ZERO),
        highlight_len: Property::Static(0.0),
        highlight_angle: Property::Static(0.0),
        stops: Property::Static(FloatList(Vec::new())),
        color_count: 0,
        opacity: Property::Static(100.0),
        rule: FillRule::NonZero,
      })?;
      gf.start = prop_vec2_req(&mut fc, limits, obj_start, f.s_pos, "gradient missing start")?;
      gf.end = prop_vec2_req(&mut fc, limits, obj_start, f.e_pos, "gradient missing end")?;
      fc.rewind(g_pos_);
      let (stops, count) = parse_gradient_stops(&mut fc, limits)?;
      gf.stops = stops;
      gf.color_count = count;
      set_scalar_opt(&mut gf.opacity, &mut fc, limits, f.o_pos)?;
      gf.rule = fill_rule_from_r(&mut fc)?;
      set_scalar_opt(&mut gf.highlight_len, &mut fc, limits, f.h_pos)?;
      set_scalar_opt(&mut gf.highlight_angle, &mut fc, limits, f.a_pos)?;
      Ok(ParsedItem::Shape(Shape::GradientFill(gf)))
    }
    b"tm" => {
      let mut tm = c.alloc_box(Trim {
        start: Property::Static(0.0),
        end: Property::Static(100.0),
        offset: Property::Static(0.0),
        mode: if f.trim_mode as i64 == 2 { TrimMode::Individual } else { TrimMode::Simultaneous },
      })?;
      set_scalar_opt(&mut tm.start, &mut fc, limits, f.s_pos)?;
      set_scalar_opt(&mut tm.end, &mut fc, limits, f.e_pos)?;
      set_scalar_opt(&mut tm.offset, &mut fc, limits, f.o_pos)?;
      Ok(ParsedItem::Shape(Shape::Trim(tm)))
    }
    b"gs" => {
      let g_pos_ = f.g_pos.ok_or(Error::InvalidLottie { offset: obj_start, what: "gradient stroke missing stops" })?;
      if f.w_pos.is_none() {
        return Err(Error::InvalidLottie { offset: obj_start, what: "gradient stroke missing width" });
      }
      if f.s_pos.is_none() {
        return Err(Error::InvalidLottie { offset: obj_start, what: "gradient stroke missing start" });
      }
      if f.e_pos.is_none() {
        return Err(Error::InvalidLottie { offset: obj_start, what: "gradient stroke missing end" });
      }
      let mut gs = c.alloc_box(GradientStroke {
        kind: if f.grad_type as i64 == 2 { GradientKind::Radial } else { GradientKind::Linear },
        start: Property::Static(Vec2::ZERO),
        end: Property::Static(Vec2::ZERO),
        highlight_len: Property::Static(0.0),
        highlight_angle: Property::Static(0.0),
        stops: Property::Static(FloatList(Vec::new())),
        color_count: 0,
        opacity: Property::Static(100.0),
        width: Property::Static(0.0),
        cap: stroke_cap,
        join: stroke_join,
        miter_limit: f.miter_limit.max(1.0),
        dashes: Vec::new(),
      })?;
      gs.start = prop_vec2_req(&mut fc, limits, obj_start, f.s_pos, "gradient stroke missing start")?;
      gs.end = prop_vec2_req(&mut fc, limits, obj_start, f.e_pos, "gradient stroke missing end")?;
      fc.rewind(g_pos_);
      let (stops, count) = parse_gradient_stops(&mut fc, limits)?;
      gs.stops = stops;
      gs.color_count = count;
      gs.width = prop_scalar_req(&mut fc, limits, obj_start, f.w_pos, "gradient stroke missing width")?;
      set_scalar_opt(&mut gs.opacity, &mut fc, limits, f.o_pos)?;
      if let Some(pos) = f.d_pos {
        fc.rewind(pos);
        gs.dashes = parse_dashes(&mut fc, limits)?;
      }
      set_scalar_opt(&mut gs.highlight_len, &mut fc, limits, f.h_pos)?;
      set_scalar_opt(&mut gs.highlight_angle, &mut fc, limits, f.a_pos)?;
      Ok(ParsedItem::Shape(Shape::GradientStroke(gs)))
    }
    b"sr" => {
      if f.p_pos.is_none() {
        return Err(Error::InvalidLottie { offset: obj_start, what: "polystar missing p" });
      }
      let mut sr = c.alloc_box(PolystarShape {
        star: f.star_type as i64 != 2,
        reversed: direction_reversed(&mut fc),
        points: Property::Static(5.0),
        position: Property::Static(Vec2::ZERO),
        rotation: Property::Static(0.0),
        inner_radius: Property::Static(0.0),
        outer_radius: Property::Static(0.0),
        inner_roundness: Property::Static(0.0),
        outer_roundness: Property::Static(0.0),
      })?;
      set_scalar_opt(&mut sr.points, &mut fc, limits, f.pt_pos)?;
      if limits_check() && property_max_abs_f32(&sr.points).is_some_and(|value| value > limits.max_polystar_points) {
        return Err(Error::LimitExceeded(Limit::PolystarPoints));
      }
      sr.position = prop_vec2_req(&mut fc, limits, obj_start, f.p_pos, "polystar missing p")?;
      set_scalar_opt(&mut sr.rotation, &mut fc, limits, f.r_pos)?;
      set_scalar_opt(&mut sr.inner_radius, &mut fc, limits, f.ir_pos)?;
      set_scalar_opt(&mut sr.outer_radius, &mut fc, limits, f.or_pos)?;
      set_scalar_opt(&mut sr.inner_roundness, &mut fc, limits, f.is_pos)?;
      set_scalar_opt(&mut sr.outer_roundness, &mut fc, limits, f.os_pos)?;
      Ok(ParsedItem::Shape(Shape::Polystar(sr)))
    }
    b"rd" => {
      let mut rd = c.alloc_box(RoundCorners { radius: Property::Static(0.0) })?;
      set_scalar_opt(&mut rd.radius, &mut fc, limits, f.r_pos)?;
      Ok(ParsedItem::Shape(Shape::RoundCorners(rd)))
    }
    b"rp" => {
      let mut rp = c.alloc_box(Repeater {
        copies: Property::Static(1.0),
        offset: Property::Static(0.0),
        transform: Transform::identity(),
        start_opacity: Property::Static(100.0),
        end_opacity: Property::Static(100.0),
      })?;
      set_scalar_opt(&mut rp.copies, &mut fc, limits, f.c_pos)?;
      if limits_check() && property_max_abs_f32(&rp.copies).is_some_and(|copies| copies > limits.max_repeater_copies) {
        return Err(Error::LimitExceeded(Limit::RepeaterCopies));
      }
      set_scalar_opt(&mut rp.offset, &mut fc, limits, f.o_pos)?;
      if let Some(pos) = f.tr_pos {
        fc.rewind(pos);
        let (transform, start_opacity, end_opacity) = parse_repeater_transform(&mut fc, limits)?;
        rp.transform = transform;
        rp.start_opacity = start_opacity;
        rp.end_opacity = end_opacity;
      }
      Ok(ParsedItem::Shape(Shape::Repeater(rp)))
    }
    _ => Ok(ParsedItem::Ignored),
  }
}

#[inline(never)]
fn parse_shape_item(c: &mut Cursor<'_>, limits: &Limits) -> Result<ParsedItem> {
  c.skip_ws();
  let obj_start = c.pos();
  // Fast single-pass dispatch when `"ty"` is the first key (true for 100% of
  // `tr`, `fl`, `st`, `gf`, `tm` items in standard Bodymovin/AE exports),
  // avoiding `skip_value()` + `fork_at()` reparsing on every property.
  if c.peek() == Some(b'{') {
    let save = c.pos();
    c.bump();
    c.skip_ws();
    if c.peek() == Some(b'"') {
      let first_key = c.read_string_bytes()?;
      if first_key == b"ty" {
        c.skip_ws();
        c.expect(b':')?;
        c.skip_ws();
        let s = c.read_string_bytes()?;
        let mut tag = [0u8; 2];
        if let (Some(&b0), b1) = (s.first(), s.get(1)) {
          tag[0] = b0;
          tag[1] = b1.copied().unwrap_or(0);
        }
        match &tag {
          b"tr" => return finish_shape_tr(c, limits),
          b"fl" => return finish_shape_fl(c, limits, obj_start),
          b"st" => return finish_shape_st(c, limits, obj_start),
          b"gf" => return finish_shape_gf(c, limits, obj_start),
          b"tm" => return finish_shape_tm(c, limits),
          _ => c.rewind(save),
        }
      } else {
        c.rewind(save);
      }
    } else {
      c.rewind(save);
    }
  }

  let mut ty: Option<[u8; 2]> = None;
  let mut hidden = false;
  let mut it_pos: Option<usize> = None;
  let mut ks_pos: Option<usize> = None;
  let mut parsed_path: Option<Property<PathData>> = None;
  let mut p_pos: Option<usize> = None;
  let mut s_pos: Option<usize> = None;
  let mut r_pos: Option<usize> = None;
  let mut c_pos: Option<usize> = None;
  let mut o_pos: Option<usize> = None;
  let mut a_pos: Option<usize> = None;
  let mut w_pos: Option<usize> = None;
  let mut e_pos: Option<usize> = None;
  let mut g_pos: Option<usize> = None;
  let mut d_pos: Option<usize> = None;
  let mut direction_after_type = false;
  let mut pt_pos: Option<usize> = None;
  let mut ir_pos: Option<usize> = None;
  let mut or_pos: Option<usize> = None;
  let mut is_pos: Option<usize> = None;
  let mut os_pos: Option<usize> = None;
  let mut h_pos: Option<usize> = None;
  let mut tr_pos: Option<usize> = None;
  let mut star_type = 1.0f32;
  let mut grad_type = 1.0f32;
  let mut trim_mode = 1.0f32;
  let mut line_cap = 1.0f32;
  let mut line_join = 1.0f32;
  // rlottie's model default is 0; the FT stroker clamps the miter
  // limit up to a MINIMUM of 1.0 — absent or tiny ml means 1.0 (bevel
  // sharp corners), NOT the AE default of 4.
  let mut miter_limit = 0.0f32;

  let mut seen = SeenFields::default();
  let inline_group = for_each_field_until(c, |c, key| {
    match_once!(seen, key, {
    b"t" => {
      grad_type = parse_f32(c)?;
    }
    b"e" => {
      e_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"g" => {
      g_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"ty" => {
      let s = c.read_string_bytes()?;
      let mut tag = [0u8; 2];
      if let (Some(&b0), b1) = (s.first(), s.get(1)) {
        tag[0] = b0;
        tag[1] = b1.copied().unwrap_or(0);
      }
      ty = Some(tag);
    }
    b"hd" => {
      hidden = parse_bool(c)?;
    }
    b"it" => {
      it_pos = Some(c.pos());
      if ty == Some(*b"gr") { return Ok(true); }
      c.skip_value()?;
    }
    b"ks" => {
      if ty == Some(*b"sh") {
        parsed_path = Some(parse_prop_path(c, limits)?);
        ks_pos = None;
      } else {
        ks_pos = Some(c.pos());
        c.skip_value()?;
      }
    }
    b"p" => {
      p_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"s" => {
      s_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"r" => {
      r_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"c" => {
      c_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"o" => {
      o_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"a" => {
      a_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"w" => {
      w_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"m" => {
      trim_mode = parse_f32(c)?;
    }
    b"sy" => {
      star_type = parse_f32(c)?;
    }
    b"h" => {
      h_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"tr" => {
      tr_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"d" => {
      direction_after_type = ty.is_some();
      d_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"pt" => {
      pt_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"ir" => {
      ir_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"or" => {
      or_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"is" => {
      is_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"os" => {
      os_pos = Some(c.pos());
      c.skip_value()?;
    }
    b"lc" => {
      line_cap = parse_f32(c)?;
    }
    b"lj" => {
      line_join = parse_f32(c)?;
    }
    b"ml" => {
      // Usually a plain number, but some exporters write it as an
      // animated-property object {"a":0,"k":4}; take the value at
      // frame 0 (animated miter limit is not a real-world case).
      miter_limit = parse_miter_limit(c, limits)?;
    }
    _ => { c.skip_value()? },
    });
    Ok(false)
  })?;

  let Some(ty) = ty else {
    return Err(Error::InvalidLottie {
      offset: obj_start,
      what: "shape item missing ty",
    });
  };
  // rlottie's group sub-parser never reads `hd`, so hidden GROUPS still
  // render in the reference; only leaf shapes honor it (contract review).
  if hidden && &ty != b"gr" {
    return Ok(ParsedItem::Ignored);
  }

  match &ty {
    b"gr" => Ok(it_pos.map_or(ParsedItem::Ignored, |pos| ParsedItem::Group { pos, inline: inline_group })),
    b"sh" => {
      let path = match parsed_path {
        Some(path) => path,
        None => {
          let ks_pos = ks_pos.ok_or(Error::InvalidLottie {
            offset: obj_start,
            what: "path shape missing ks",
          })?;
          parse_prop_path(&mut c.fork_at(ks_pos), limits)?
        }
      };
      Ok(ParsedItem::Shape(Shape::Path(PathShape { path })))
    }
    _ => {
      let f = ShapeItemDeferred {
        p_pos,
        s_pos,
        r_pos,
        c_pos,
        o_pos,
        a_pos,
        w_pos,
        e_pos,
        g_pos,
        d_pos,
        pt_pos,
        ir_pos,
        or_pos,
        is_pos,
        os_pos,
        h_pos,
        tr_pos,
        direction_after_type,
        star_type,
        grad_type,
        trim_mode,
        line_cap,
        line_join,
        miter_limit,
      };
      build_shape_item_deferred(c, limits, obj_start, &ty, &f)
    }
  }
}

/// Dash array on strokes: `[{n: "d"|"g"|"o", v: {a,k}}, ...]`.
#[inline(never)]
fn parse_dashes(c: &mut Cursor<'_>, limits: &Limits) -> Result<Vec<DashElement>> {
  let mut out = Vec::new();
  for_each_element(c, |c| {
    let mut kind = 0u8;
    let mut v_pos: Option<usize> = None;
    for_each_field(c, |c, key| {
      match key {
        b"n" => {
          let raw = c.read_string_bytes()?;
          kind = raw.first().copied().unwrap_or(0);
        }
        b"v" => {
          v_pos = Some(c.pos());
          c.skip_value()?;
        }
        _ => c.skip_value()?,
      }
      Ok(())
    })?;
    if let (b'd' | b'g' | b'o', Some(pos)) = (kind, v_pos) {
      if limits_check() && out.len() >= limits.max_dash_elements {
        return Err(Error::LimitExceeded(Limit::DashElements));
      }
      let value = parse_prop_scalar(&mut c.fork_at(pos), limits)?;
      c.reserve(&mut out, 1)?;
      out.push(DashElement { value });
    }
    Ok(())
  })?;
  Ok(out)
}

/// `g` object of a gradient: `{p: colorStopCount, k: {a, k: [floats]}}`.
#[inline(never)]
fn parse_gradient_stops(c: &mut Cursor<'_>, limits: &Limits) -> Result<(Property<FloatList>, usize)> {
  let mut count = 0usize;
  let mut stops: Option<Property<FloatList>> = None;
  parse_object_once!(c, |c, key| {
    b"p" => { count = parse_f32(c)? as usize; },
    b"k" => { stops = Some(parse_prop_grad_stops(c, limits)?); },
    _ => { c.skip_value()?; },
  })?;
  let stops = stops.ok_or_else(|| invalid(c, "gradient stops missing k"))?;
  if count == 0 {
    // Infer: all floats are color stops.
    if let Property::Static(FloatList(v)) = &stops {
      count = v.len() / 4;
    }
  }
  Ok((stops, count.min(64)))
}

// ---------------------------------------------------------------------------
// Layers
// ---------------------------------------------------------------------------

#[inline(never)]
fn parse_layer(
  c: &mut Cursor<'_>,
  limits: &Limits,
  replacements: &[LayerColorReplacement],
  total_masks: &mut usize,
  total_painted_shape_layers: &mut usize,
  total_solid_layers: &mut usize,
  total_repeater_copies: &mut usize,
) -> Result<Layer> {
  let mut ty = 255u8;
  let mut index = 0i32;
  let mut parent: Option<i32> = None;
  let mut in_point = 0.0f32;
  let mut out_point = f32::MAX;
  let mut start_time = 0.0f32;
  let mut time_stretch = 1.0f32;
  let mut hidden = false;
  let mut transform = Transform::identity();
  let mut shapes_pos: Option<usize> = None;
  let mut parsed_shapes: Option<Vec<Shape>> = None;
  let mut ref_id: Option<String> = None;
  let mut layer_w: Option<f32> = None;
  let mut layer_h: Option<f32> = None;
  let mut masks_pos: Option<usize> = None;
  let mut has_mask = false;
  let mut paint_count = 0usize;
  let mut matte: Option<u8> = None;
  let mut matte_src = false;
  let mut solid_w = 0.0f32;
  let mut solid_h = 0.0f32;
  let mut solid_color: Option<Color> = None;
  let mut time_remap_pos: Option<usize> = None;
  let mut auto_orient = false;
  // A layer with no `nm` behaves like the empty name, so an (empty) prefix
  // matching "" already decides the override before the object is walked.
  let mut color_override = match_layer_color(b"", replacements);

  parse_object_once!(c, |c, key| {
      b"ty" => {
        ty = parse_f32(c)? as u8;
      }
      b"nm" => {
        let raw = c.read_string_bytes()?;
        color_override = match_layer_color(raw, replacements);
      }
      b"ind" => {
        index = parse_f32(c)? as i32;
      }
      b"parent" => {
        parent = Some(parse_f32(c)? as i32);
      }
      b"ip" => {
        in_point = parse_f32(c)?.round();
      }
      b"op" => {
        let authored = parse_f32(c)?;
        let rounded = authored.round();
        // rlottie rounds layer boundaries to integers and considers the
        // rounded out frame visible. Preserve half-open behavior for exact
        // integer `op` values (the Lottie contract), but include that final
        // rounded frame for fractional 29.97-fps exports such as 34.034.
        out_point = rounded + if authored != rounded { 1.0 } else { 0.0 };
      }
      // rlottie stores start_time as an int (mStartFrame); fractional
      // st truncates, shifting precomp child frames by one otherwise.
      b"st" => {
        start_time = parse_f32(c)?.trunc();
      }
      b"sr" => {
        time_stretch = parse_f32(c)?;
      }
      b"hd" => {
        hidden = parse_bool(c)?;
      }
      b"w" => {
        layer_w = Some(parse_f32(c)?);
      }
      b"h" => {
        layer_h = Some(parse_f32(c)?);
      }
      b"refId" => {
        let raw = c.read_string_bytes()?;
        ref_id = Some(c.owned_string(raw)?);
      }
      b"masksProperties" => {
        masks_pos = Some(c.pos());
        c.skip_value()?;
      }
      b"hasMask" => {
        has_mask = parse_bool(c)?;
      }
      b"tm" => {
        let pos = c.pos();
        c.skip_value()?;
        time_remap_pos = Some(pos);
      }
      b"tt" => {
        let v = parse_f32(c)? as u8;
        if (1..=4).contains(&v) {
          matte = Some(v);
        }
      }
      b"td" => {
        matte_src = parse_f32(c)? != 0.0;
      }
      b"ao" => {
        auto_orient = parse_bool(c)?;
      }
      b"sw" => {
        solid_w = parse_f32(c)?;
      }
      b"sh" => {
        solid_h = parse_f32(c)?;
      }
      b"sc" => {
        let raw = c.read_string_bytes()?;
        solid_color = parse_hex_color(raw);
      }
      b"ks" => {
        transform = parse_transform(c, limits)?;
      }
      b"shapes" => {
        if ty == 4 {
          let mut count = ShapeCounts::default();
          let (list, _) = parse_shape_list(c, limits, 0, &mut count)?;
          paint_count = count.paints;
          *total_repeater_copies = total_repeater_copies.saturating_add(count.repeater_copies);
          if limits_check() && *total_repeater_copies > limits.max_repeater_product_per_group {
            return Err(Error::LimitExceeded(Limit::RepeaterProductPerGroup));
          }
          parsed_shapes = Some(list);
          shapes_pos = None;
        } else {
          shapes_pos = Some(c.pos());
          c.skip_value()?;
        }
      }
      _ => { c.skip_value()? },
  })?;

  let kind = match ty {
    4 => LayerKind::Shape,
    3 => LayerKind::Null,
    0 => LayerKind::Precomp,
    1 => LayerKind::Solid,
    other => LayerKind::Other(other),
  };
  let mut shapes = parsed_shapes.unwrap_or_default();
  if kind == LayerKind::Shape && shapes_pos.is_some() {
    if let Some(pos) = shapes_pos {
      let mut count = ShapeCounts::default();
      let (list, _) = parse_shape_list(&mut c.fork_at(pos), limits, 0, &mut count)?;
      paint_count = count.paints;
      *total_repeater_copies = total_repeater_copies.saturating_add(count.repeater_copies);
      if limits_check() && *total_repeater_copies > limits.max_repeater_product_per_group {
        return Err(Error::LimitExceeded(Limit::RepeaterProductPerGroup));
      }
      shapes = list;
    }
  }
  if kind == LayerKind::Shape && paint_count > 0 {
    *total_painted_shape_layers += 1;
    if limits_check() && *total_painted_shape_layers > limits.max_painted_shape_layers {
      return Err(Error::LimitExceeded(Limit::PaintedShapeLayers));
    }
  }
  let precomp_size = match (kind, layer_w, layer_h) {
    (LayerKind::Precomp, Some(w), Some(h)) if w > 0.0 && h > 0.0 => Some((w, h)),
    _ => None,
  };
  // rlottie only builds LOTLayerMaskItem when the layer's `hasMask` flag
  // is true (LOTLayerItem ctor) — masksProperties without the flag are
  // parsed but never applied.
  let masks = match masks_pos {
    Some(pos) if has_mask => parse_masks(&mut c.fork_at(pos), limits)?,
    _ => Vec::new(),
  };
  *total_masks = total_masks.saturating_add(masks.len());
  if limits_check() && *total_masks > limits.max_masks {
    return Err(Error::LimitExceeded(Limit::Masks));
  }
  let solid = match (kind, solid_color) {
    (LayerKind::Solid, Some(color)) if solid_w > 0.0 && solid_h > 0.0 => Some((solid_w, solid_h, color)),
    _ => None,
  };
  if solid.is_some() {
    *total_solid_layers += 1;
    if limits_check() && *total_solid_layers > limits.max_solid_layers {
      return Err(Error::LimitExceeded(Limit::SolidLayers));
    }
  }
  let time_remap = match (kind, time_remap_pos) {
    (LayerKind::Precomp, Some(pos)) => Some(parse_prop_scalar(&mut c.fork_at(pos), limits)?),
    _ => None,
  };
  let has_anchor_consumer = shapes
    .iter()
    .any(|s| matches!(s, Shape::Stroke(_) | Shape::GradientStroke(_) | Shape::RoundCorners(_)));
  let layer = Layer {
    color_override,
    kind,
    index,
    parent,
    in_point,
    out_point,
    start_time,
    time_stretch: if time_stretch > 0.0 { time_stretch } else { 1.0 },
    hidden,
    transform,
    shapes,
    ref_id,
    asset_index: None,
    precomp_size,
    masks,
    matte,
    matte_src,
    solid,
    time_remap,
    auto_orient,
    has_anchor_consumer,
  };
  Ok(layer)
}

/// Matches a raw (unescaped) `nm` byte string against the configured prefixes.
/// Byte-wise `starts_with` is equivalent to the previous `String::from_utf8_lossy`
/// comparison for every prefix that is itself valid UTF-8 and contains no
/// U+FFFD, and avoids allocating a `String` per layer.
fn match_layer_color(raw: &[u8], replacements: &[LayerColorReplacement]) -> Option<Color> {
  for replacement in replacements {
    if raw.starts_with(replacement.layer_name_prefix.as_bytes()) {
      return Some(argb_color(replacement.color));
    }
  }
  None
}

fn argb_color(argb: u32) -> Color {
  Color {
    r: ((argb >> 16) & 0xff) as f32 / 255.0,
    g: ((argb >> 8) & 0xff) as f32 / 255.0,
    b: (argb & 0xff) as f32 / 255.0,
    a: ((argb >> 24) & 0xff) as f32 / 255.0,
  }
}

#[derive(Clone, Copy)]
struct FitzEntry {
  original: u32,
  replacements: [u32; 5],
}

fn parse_fitz_entries(c: &mut Cursor<'_>, entries: &mut Vec<FitzEntry>, limits: &Limits) -> Result<()> {
  for_each_element(c, |c| {
    if limits_check() && entries.len() >= limits.max_fitz_entries {
      return Err(Error::LimitExceeded(Limit::FitzEntries));
    }
    let mut entry = FitzEntry { original: 0, replacements: [0; 5] };
    for_each_field(c, |c, key| {
      let target = match key {
        b"o" => Some(&mut entry.original),
        b"f12" => entry.replacements.get_mut(0),
        b"f3" => entry.replacements.get_mut(1),
        b"f4" => entry.replacements.get_mut(2),
        b"f5" => entry.replacements.get_mut(3),
        b"f6" => entry.replacements.get_mut(4),
        _ => None,
      };
      if let Some(target) = target {
        *target = c.parse_f64()? as u32;
      } else {
        c.skip_value()?;
      }
      Ok(())
    })?;
    c.reserve(entries, 1)?;
    entries.push(entry);
    Ok(())
  })
}

fn fitz_key(color: Color) -> u32 {
  let r = (color.r * 255.0).round() as u32 & 0xff;
  let g = (color.g * 255.0).round() as u32 & 0xff;
  let b = (color.b * 255.0).round() as u32 & 0xff;
  (r << 16) | (g << 8) | b
}

fn fitz_color(encoded: u32) -> Color {
  Color {
    r: ((encoded >> 16) & 0xff) as f32 / 255.0,
    g: ((encoded >> 8) & 0xff) as f32 / 255.0,
    b: (encoded & 0xff) as f32 / 255.0,
    a: 1.0,
  }
}

#[cold]
#[inline(never)]
fn replace_source_color(color: &mut Color, replacements: &alloc::collections::BTreeMap<u32, u32>) {
  let key = fitz_key(*color);
  if let Some(replacement) = replacements.get(&key) {
    let alpha = color.a;
    *color = fitz_color(*replacement & 0x00ff_ffff);
    color.a = alpha;
  }
}

#[cold]
#[inline(never)]
fn replace_gradient_colors(stops: &mut FloatList, color_count: usize, replacements: &alloc::collections::BTreeMap<u32, u32>) {
  for stop in stops.0.chunks_exact_mut(4).take(color_count) {
    let mut color = Color {
      r: stop[1],
      g: stop[2],
      b: stop[3],
      a: 1.0,
    };
    replace_source_color(&mut color, replacements);
    stop[1] = color.r;
    stop[2] = color.g;
    stop[3] = color.b;
  }
}

fn apply_source_colors_shapes(shapes: &mut [Shape], replacements: &alloc::collections::BTreeMap<u32, u32>) {
  for shape in shapes {
    match shape {
      Shape::Group(group) => apply_source_colors_shapes(&mut group.shapes, replacements),
      Shape::Fill(fill) => fill.color.map_values(|color| replace_source_color(color, replacements)),
      Shape::Stroke(stroke) => stroke.color.map_values(|color| replace_source_color(color, replacements)),
      Shape::GradientFill(fill) => fill.stops.map_values(|stops| replace_gradient_colors(stops, fill.color_count, replacements)),
      Shape::GradientStroke(stroke) => stroke.stops.map_values(|stops| replace_gradient_colors(stops, stroke.color_count, replacements)),
      _ => {}
    }
  }
}

fn apply_source_colors_layers(layers: &mut [Layer], replacements: &alloc::collections::BTreeMap<u32, u32>) {
  for layer in layers {
    apply_source_colors_shapes(&mut layer.shapes, replacements);
    if let Some((_, _, color)) = &mut layer.solid {
      replace_source_color(color, replacements);
    }
  }
}

fn insert_color(c: &Cursor<'_>, lookup: &mut alloc::collections::BTreeMap<u32, u32>, source: u32, target: u32) -> Result<()> {
  if !lookup.contains_key(&source) {
    c.allocate(2 * (core::mem::size_of::<(u32, u32)>() + 1))?;
    lookup.insert(source, target);
  }
  Ok(())
}

#[cold]
#[inline(never)]
fn apply_source_colors(c: &Cursor<'_>, layers: &mut [Layer], assets: &mut [Asset], replacements: &[SourceColorReplacement]) -> Result<()> {
  if replacements.is_empty() {
    return Ok(());
  }
  let mut lookup = alloc::collections::BTreeMap::new();
  for replacement in replacements {
    insert_color(c, &mut lookup, replacement.source_color & 0x00ff_ffff, replacement.target_color)?;
  }
  apply_source_colors_layers(layers, &lookup);
  for asset in assets {
    apply_source_colors_layers(&mut asset.layers, &lookup);
  }
  Ok(())
}

#[cold]
#[inline(never)]
fn replace_fitz_color(color: &mut Color, entries: &alloc::collections::BTreeMap<u32, u32>) {
  let key = fitz_key(*color);
  if let Some(replacement) = entries.get(&key).copied().filter(|value| *value != 0) {
    let alpha = color.a;
    *color = fitz_color(replacement);
    color.a = alpha;
  }
}

fn apply_fitz_shapes(shapes: &mut [Shape], entries: &alloc::collections::BTreeMap<u32, u32>) {
  for shape in shapes {
    match shape {
      Shape::Group(group) => apply_fitz_shapes(&mut group.shapes, entries),
      Shape::Fill(fill) => fill.color.map_values(|color| replace_fitz_color(color, entries)),
      Shape::Stroke(stroke) => stroke.color.map_values(|color| replace_fitz_color(color, entries)),
      _ => {}
    }
  }
}

fn apply_fitz_layers(layers: &mut [Layer], entries: &alloc::collections::BTreeMap<u32, u32>) {
  for layer in layers {
    apply_fitz_shapes(&mut layer.shapes, entries);
    if let Some((_, _, color)) = &mut layer.solid {
      replace_fitz_color(color, entries);
    }
  }
}

#[cold]
#[inline(never)]
fn apply_fitz(c: &Cursor<'_>, layers: &mut [Layer], assets: &mut [Asset], entries: &[FitzEntry], index: usize) -> Result<()> {
  let mut lookup = alloc::collections::BTreeMap::new();
  for entry in entries {
    insert_color(c, &mut lookup, entry.original, entry.replacements.get(index).copied().unwrap_or(0))?;
  }
  apply_fitz_layers(layers, &lookup);
  for asset in assets {
    apply_fitz_layers(&mut asset.layers, &lookup);
  }
  Ok(())
}

#[derive(Clone, Copy, Default)]
struct ExpansionCost {
  layers: usize,
  focal_radial_gradients: usize,
  gradient_strokes: usize,
}

impl ExpansionCost {
  fn add_layer(&mut self, layer: &Layer) {
    self.layers = self.layers.saturating_add(1);
    self.gradient_strokes = self.gradient_strokes.saturating_add(gradient_strokes_in_shapes(&layer.shapes));
    if layer.kind == LayerKind::Shape {
      self.focal_radial_gradients = self.focal_radial_gradients.saturating_add(focal_radial_gradients_in_shapes(&layer.shapes));
    }
  }

  fn add(&mut self, other: Self) {
    self.layers = self.layers.saturating_add(other.layers);
    self.gradient_strokes = self.gradient_strokes.saturating_add(other.gradient_strokes);
    self.focal_radial_gradients = self.focal_radial_gradients.saturating_add(other.focal_radial_gradients);
  }

  fn validate(&self, limits: &Limits) -> Result<()> {
    if limits_check() && self.layers > limits.max_precomp_expansion {
      return Err(Error::LimitExceeded(Limit::PrecompExpansion));
    }
    if limits_check() && self.focal_radial_gradients > limits.max_focal_radial_gradient_expansion {
      return Err(Error::LimitExceeded(Limit::FocalRadialGradientExpansion));
    }
    Ok(())
  }
}

fn focal_radial_gradients_in_shapes(shapes: &[Shape]) -> usize {
  shapes.iter().map(focal_radial_gradients_in_shape).sum()
}

fn focal_radial_gradients_in_shape(shape: &Shape) -> usize {
  match shape {
    Shape::Group(group) => focal_radial_gradients_in_shapes(&group.shapes),
    shape if is_focal_radial_gradient(shape) => 1,
    _ => 0,
  }
}

fn gradient_strokes_in_shapes(shapes: &[Shape]) -> usize {
  shapes.iter().fold(0usize, |count, shape| {
    count.saturating_add(match shape {
      Shape::Group(group) => gradient_strokes_in_shapes(&group.shapes),
      Shape::GradientStroke(_) => 1,
      _ => 0,
    })
  })
}

#[cfg(any(feature = "cpu", test))]
pub(crate) fn expanded_gradient_paints(comp: &Composition) -> Result<(usize, usize)> {
  let limits = Limits {
    max_precomp_expansion: usize::MAX,
    max_focal_radial_gradient_expansion: usize::MAX,
    ..Limits::default()
  };
  let mut asset_by_id = alloc::collections::BTreeMap::new();
  for (index, asset) in comp.assets.iter().enumerate() {
    asset_by_id.entry(asset.id.as_str()).or_insert(index);
  }
  let mut memo = vec![None; comp.assets.len()];
  let mut visiting = vec![false; comp.assets.len()];
  let cost = layer_list_expansion(&comp.layers, &comp.assets, &asset_by_id, &mut memo, &mut visiting, &limits)?;
  Ok((cost.focal_radial_gradients, cost.gradient_strokes))
}

// Keep authored IDs for validation, but never scan or hash them during a
// frame. Resolve missing IDs too, and preserve the old first-match behavior
// for duplicate asset IDs. Indices remain valid when Composition is cloned.
fn resolve_asset_references(layers: &mut [Layer], assets: &mut [Asset]) {
  let mut by_id = alloc::collections::BTreeMap::new();
  for (index, asset) in assets.iter().enumerate() {
    by_id.entry(asset.id.as_str()).or_insert(index);
  }
  let indices: Vec<Option<usize>> = layers
    .iter()
    .chain(assets.iter().flat_map(|asset| &asset.layers))
    .map(|layer| layer.ref_id.as_deref().and_then(|id| by_id.get(id).copied()))
    .collect();
  drop(by_id);
  for (layer, index) in layers.iter_mut().chain(assets.iter_mut().flat_map(|asset| &mut asset.layers)).zip(indices) {
    layer.asset_index = index;
  }
}

fn validate_precomp_expansion(layers: &[Layer], assets: &[Asset], limits: &Limits) -> Result<()> {
  let mut asset_by_id = alloc::collections::BTreeMap::new();
  for (index, asset) in assets.iter().enumerate() {
    asset_by_id.entry(asset.id.as_str()).or_insert(index);
  }
  let mut memo: Vec<Option<ExpansionCost>> = vec![None; assets.len()];
  let mut visiting = vec![false; assets.len()];
  let total = layer_list_expansion(layers, assets, &asset_by_id, &mut memo, &mut visiting, limits)?;
  total.validate(limits)
}

fn layer_list_expansion<'a>(
  layers: &[Layer],
  assets: &'a [Asset],
  asset_by_id: &alloc::collections::BTreeMap<&'a str, usize>,
  memo: &mut [Option<ExpansionCost>],
  visiting: &mut [bool],
  limits: &Limits,
) -> Result<ExpansionCost> {
  let mut total = ExpansionCost::default();
  for layer in layers {
    total.add_layer(layer);
    if let (LayerKind::Precomp, Some(ref_id)) = (layer.kind, layer.ref_id.as_deref()) {
      if let Some(&asset_index) = asset_by_id.get(ref_id) {
        total.add(asset_expansion(asset_index, assets, asset_by_id, memo, visiting, limits)?);
      }
    }
    total.validate(limits)?;
  }
  Ok(total)
}

fn asset_expansion<'a>(
  asset_index: usize,
  assets: &'a [Asset],
  asset_by_id: &alloc::collections::BTreeMap<&'a str, usize>,
  memo: &mut [Option<ExpansionCost>],
  visiting: &mut [bool],
  limits: &Limits,
) -> Result<ExpansionCost> {
  if let Some(total) = memo.get(asset_index).copied().flatten() {
    return Ok(total);
  }
  let Some(slot) = visiting.get_mut(asset_index) else {
    return Ok(ExpansionCost::default());
  };
  if *slot {
    return Err(Error::LimitExceeded(Limit::PrecompExpansion));
  }
  *slot = true;
  let total = layer_list_expansion(&assets[asset_index].layers, assets, asset_by_id, memo, visiting, limits)?;
  visiting[asset_index] = false;
  if let Some(slot) = memo.get_mut(asset_index) {
    *slot = Some(total);
  }
  Ok(total)
}

fn validate_layer_parent_chains(layers: &[Layer], limits: &Limits) -> Result<()> {
  if !layers.iter().any(|layer| layer.parent.is_some()) {
    return Ok(());
  }

  let lookup = ParentLookup::new(layers);
  let mut depths: Vec<Option<usize>> = vec![None; layers.len()];
  let mut visiting = vec![false; layers.len()];

  let mut total_depth = 0usize;
  for slot in 0..layers.len() {
    total_depth = total_depth.saturating_add(parent_chain_depth(slot, layers, &lookup, &mut depths, &mut visiting, limits, 0)?);
    if limits_check() && total_depth > limits.max_parent_chain_total_depth {
      return Err(Error::LimitExceeded(Limit::ParentChainTotalDepth));
    }
  }
  Ok(())
}

enum ParentLookup<'a> {
  Linear(&'a [Layer]),
  Sorted(Vec<(i32, usize)>),
}

impl<'a> ParentLookup<'a> {
  fn new(layers: &'a [Layer]) -> Self {
    if layers.len() <= 256 {
      return Self::Linear(layers);
    }

    let mut by_index: Vec<(i32, usize)> = layers.iter().enumerate().map(|(slot, layer)| (layer.index, slot)).collect();
    by_index.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    Self::Sorted(by_index)
  }

  #[inline]
  fn first_layer_with_index(&self, parent: i32) -> Option<usize> {
    match self {
      Self::Linear(layers) => layers.iter().position(|layer| layer.index == parent),
      Self::Sorted(by_index) => {
        let pos = by_index.partition_point(|&(index, _)| index < parent);
        by_index.get(pos).and_then(|&(index, slot)| (index == parent).then_some(slot))
      }
    }
  }
}

fn parent_chain_depth(
  slot: usize,
  layers: &[Layer],
  lookup: &ParentLookup<'_>,
  depths: &mut [Option<usize>],
  visiting: &mut [bool],
  limits: &Limits,
  current_depth: usize,
) -> Result<usize> {
  if let Some(depth) = depths[slot] {
    if current_depth.saturating_add(depth) > limits.max_parent_chain_depth {
      return Err(Error::LimitExceeded(Limit::ParentChainDepth));
    }
    return Ok(depth);
  }
  if visiting[slot] || current_depth > limits.max_parent_chain_depth {
    return Err(Error::LimitExceeded(Limit::ParentChainDepth));
  }

  visiting[slot] = true;
  let depth = match layers[slot].parent.and_then(|parent| lookup.first_layer_with_index(parent)) {
    Some(parent) => parent_chain_depth(parent, layers, lookup, depths, visiting, limits, current_depth.saturating_add(1))?.saturating_add(1),
    None => 0,
  };
  visiting[slot] = false;

  if depth > limits.max_parent_chain_depth {
    return Err(Error::LimitExceeded(Limit::ParentChainDepth));
  }
  depths[slot] = Some(depth);
  Ok(depth)
}

fn parse_layer_list(
  c: &mut Cursor<'_>,
  limits: &Limits,
  replacements: &[LayerColorReplacement],
  total_layers: &mut usize,
  total_masks: &mut usize,
  total_painted_shape_layers: &mut usize,
  total_solid_layers: &mut usize,
  total_repeater_copies: &mut usize,
) -> Result<Vec<Layer>> {
  let mut layers = Vec::new();
  for_each_element(c, |c| {
    *total_layers += 1;
    // Bound model allocation even when renderer tests bypass shape checks.
    if *total_layers > limits.max_layers {
      return Err(Error::LimitExceeded(Limit::Layers));
    }
    c.reserve(&mut layers, 1)?;
    layers.push(parse_layer(c, limits, replacements, total_masks, total_painted_shape_layers, total_solid_layers, total_repeater_copies)?);
    Ok(())
  })?;
  validate_layer_parent_chains(&layers, limits)?;
  Ok(layers)
}

/// `#rrggbb` or `#rrggbbaa` solid-layer color.
fn parse_hex_color(raw: &[u8]) -> Option<Color> {
  let hex = raw.strip_prefix(b"#").unwrap_or(raw);
  let nib = |b: u8| -> Option<u32> {
    match b {
      b'0'..=b'9' => Some(u32::from(b - b'0')),
      b'a'..=b'f' => Some(u32::from(b - b'a' + 10)),
      b'A'..=b'F' => Some(u32::from(b - b'A' + 10)),
      _ => None,
    }
  };
  let byte = |i: usize| -> Option<f32> {
    let hi = nib(*hex.get(i)?)?;
    let lo = nib(*hex.get(i + 1)?)?;
    Some((hi * 16 + lo) as f32 / 255.0)
  };
  Some(Color {
    r: byte(0)?,
    g: byte(2)?,
    b: byte(4)?,
    a: byte(6).unwrap_or(1.0),
  })
}

/// Repeater `tr`: a normal transform plus `so`/`eo` copy-opacity ramps.
#[allow(clippy::type_complexity)]
#[inline(never)]
fn parse_repeater_transform(c: &mut Cursor<'_>, limits: &Limits) -> Result<(Transform, Property<f32>, Property<f32>)> {
  let mut tf = Transform::identity();
  let mut so = Property::Static(100.0);
  let mut eo = Property::Static(100.0);
  parse_object_once!(c, |c, key| {
    b"a" => { tf.anchor = parse_prop_vec2(c, limits)?; },
    b"p" => { tf.position = parse_position(c, limits)?; },
    b"s" => { tf.scale = parse_prop_vec2(c, limits)?; },
    b"r" => { tf.rotation = parse_prop_scalar(c, limits)?; },
    b"o" => { tf.opacity = parse_prop_scalar(c, limits)?; },
    b"so" => { so = parse_prop_scalar(c, limits)?; },
    b"eo" => { eo = parse_prop_scalar(c, limits)?; },
    _ => { c.skip_value()?; },
  })?;
  tf.refresh_flags();
  Ok((tf, so, eo))
}

/// `masksProperties` array.
#[inline(never)]
fn parse_masks(c: &mut Cursor<'_>, limits: &Limits) -> Result<Vec<Mask>> {
  let mut out = Vec::new();
  for_each_element(c, |c| {
    if limits_check() && out.len() >= limits.max_masks_per_layer {
      return Err(Error::LimitExceeded(Limit::MasksPerLayer));
    }
    let mut mode = b'a';
    let mut invert = false;
    let mut pt_pos: Option<usize> = None;
    let mut o_pos: Option<usize> = None;
    for_each_field(c, |c, key| {
      match key {
        b"mode" => {
          let raw = c.read_string_bytes()?;
          mode = raw.first().copied().unwrap_or(b'a');
        }
        b"inv" => invert = parse_bool(c)?,
        b"pt" => {
          pt_pos = Some(c.pos());
          c.skip_value()?;
        }
        b"o" => {
          o_pos = Some(c.pos());
          c.skip_value()?;
        }
        _ => c.skip_value()?,
      }
      Ok(())
    })?;
    let Some(pt_pos) = pt_pos else { return Ok(()) };
    if mode == b'n' {
      return Ok(());
    }
    let path = parse_prop_path(&mut c.fork_at(pt_pos), limits)?;
    if limits_check() && path_property_exceeds_points(&path, limits.max_mask_path_points) {
      return Err(Error::LimitExceeded(Limit::MaskPathPoints));
    }
    let opacity = match o_pos {
      Some(pos) => parse_prop_scalar(&mut c.fork_at(pos), limits)?,
      None => Property::Static(100.0),
    };
    c.reserve(&mut out, 1)?;
    out.push(Mask { mode, invert, path, opacity });
    Ok(())
  })?;
  Ok(out)
}

fn path_property_exceeds_points(path: &Property<PathData>, max_points: usize) -> bool {
  match path {
    Property::Static(data) => data.vertices.len() > max_points,
    Property::Animated(timeline) => {
      timeline.first.value.vertices.len() > max_points
        || timeline.first.end.as_ref().is_some_and(|data| data.vertices.len() > max_points)
        || timeline
          .rest
          .iter()
          .any(|kf| kf.value.vertices.len() > max_points || kf.end.as_ref().is_some_and(|data| data.vertices.len() > max_points))
    }
  }
}

/// One entry of the top-level `assets` array. Only precomp assets (those
/// with a `layers` list) are kept; image assets are ignored.
#[inline(never)]
fn parse_asset(
  c: &mut Cursor<'_>,
  limits: &Limits,
  replacements: &[LayerColorReplacement],
  total_layers: &mut usize,
  total_masks: &mut usize,
  total_painted_shape_layers: &mut usize,
  total_solid_layers: &mut usize,
  total_repeater_copies: &mut usize,
) -> Result<Option<Asset>> {
  let mut id = String::new();
  let mut layers = Vec::new();
  let mut has_layers = false;
  parse_object_once!(c, |c, key| {
      b"id" => {
        let raw = c.read_string_bytes()?;
        id = c.owned_string(raw)?;
      }
      b"layers" => {
        has_layers = true;
        layers = parse_layer_list(c, limits, replacements, total_layers, total_masks, total_painted_shape_layers, total_solid_layers, total_repeater_copies)?;
      }
      _ => { c.skip_value()? },
  })?;
  if !has_layers {
    return Ok(None);
  }
  Ok(Some(Asset { id, layers }))
}

// ---------------------------------------------------------------------------
// Top level
// ---------------------------------------------------------------------------

pub(crate) fn parse_composition(bytes: &[u8], limits: &Limits, options: &ParseOptions) -> Result<Composition> {
  if limits_check() && bytes.len() > limits.max_input_bytes {
    return Err(Error::LimitExceeded(Limit::InputBytes));
  }

  let mut c = Cursor::new(bytes, limits.max_nesting_depth);
  c.resource_limits(limits);
  let mut width: Option<f64> = None;
  let mut height: Option<f64> = None;
  let mut frame_rate: Option<f64> = None;
  let mut in_point: Option<f64> = None;
  let mut out_point: Option<f64> = None;
  let mut layers: Vec<Layer> = Vec::new();
  let mut assets: Vec<Asset> = Vec::new();
  let mut total_layers = 0usize;
  let mut total_masks = 0usize;
  let mut total_painted_shape_layers = 0usize;
  let mut total_solid_layers = 0usize;
  let mut total_repeater_copies = 0usize;
  let mut fitz_entries = Vec::new();

  parse_object_once!(&mut c, |c, key| {
      b"w" => { width = Some(c.parse_f64()?); },
      b"h" => { height = Some(c.parse_f64()?); },
      b"fr" => { frame_rate = Some(c.parse_f64()?); },
      b"ip" => { in_point = Some(c.parse_f64()?); },
      b"op" => { out_point = Some(c.parse_f64()?); },
      b"layers" => {
        layers = parse_layer_list(c, limits, &options.layer_color_replacements, &mut total_layers, &mut total_masks, &mut total_painted_shape_layers, &mut total_solid_layers, &mut total_repeater_copies)?;
      }
      b"assets" => {
        for_each_element(c, |c| {
          if limits_check() && assets.len() >= limits.max_assets {
            return Err(Error::LimitExceeded(Limit::Assets));
          }
          if let Some(asset) = parse_asset(c, limits, &options.layer_color_replacements, &mut total_layers, &mut total_masks, &mut total_painted_shape_layers, &mut total_solid_layers, &mut total_repeater_copies)? {
            c.reserve(&mut assets, 1)?;
            assets.push(asset);
          }
          Ok(())
        })?;
      }
      b"fitz" => {
        if options.fitz_modifier.replacement_index().is_some() {
          parse_fitz_entries(c, &mut fitz_entries, limits)?;
        } else {
          c.skip_value()?;
        }
      }
      _ => { c.skip_value()? },
  })?;
  c.skip_ws();
  if c.peek().is_some() {
    return Err(json_err(&c, JsonErrorKind::TrailingData));
  }

  c.status()?;
  let offset = c.pos();
  let missing = |what: &'static str| Error::InvalidLottie { offset, what };

  let width = width.ok_or_else(|| missing("missing width (w)"))?;
  let height = height.ok_or_else(|| missing("missing height (h)"))?;
  let frame_rate = frame_rate.ok_or_else(|| missing("missing frame rate (fr)"))?;
  let in_point = in_point.ok_or_else(|| missing("missing in point (ip)"))?;
  let out_point = out_point.ok_or_else(|| missing("missing out point (op)"))?;

  let max_dim = if limits_check() { limits.max_dimension } else { u32::MAX };
  let max_dim = f64::from(max_dim);
  if !(1.0..=max_dim).contains(&width) || !(1.0..=max_dim).contains(&height) {
    return Err(Error::LimitExceeded(Limit::CompositionSize));
  }
  if !(f64::EPSILON..=1000.0).contains(&frame_rate) {
    return Err(missing("frame rate out of range"));
  }
  if !out_point.is_finite() || !in_point.is_finite() || !(out_point as f32).is_finite() || !(in_point as f32).is_finite() || out_point <= in_point {
    return Err(missing("out point must be greater than in point"));
  }
  resolve_asset_references(&mut layers, &mut assets);
  validate_precomp_expansion(&layers, &assets, limits)?;

  // Static detection piggybacks on parsing: every deferred cursor shares the
  // animated-property bit. Keep the final lifetime check flat and
  // conservative; precomps are rejected rather than recursively analyzed.
  let static_content = !layers.is_empty()
    && assets.is_empty()
    && c.properties_are_static()
    && layers
      .iter()
      .all(|layer| layer.hidden || layer.out_point <= in_point as f32 || layer.in_point >= out_point as f32 || (layer.in_point <= in_point as f32 && layer.out_point >= out_point as f32));

  if let Some(index) = options.fitz_modifier.replacement_index() {
    apply_fitz(&c, &mut layers, &mut assets, &fitz_entries, index)?;
  }
  apply_source_colors(&c, &mut layers, &mut assets, &options.source_color_replacements)?;

  let mut composition = Composition {
    width: width as u32,
    height: height as u32,
    frame_rate: frame_rate as f32,
    in_point: in_point as f32,
    out_point: out_point as f32,
    static_content,
    layers,
    assets,
    channel_order: options.channel_order,
  };
  // Last step, deliberately: color replacements above match and supply
  // `0xAARRGGBB`, so the swap has to happen after they have been resolved.
  if options.channel_order == crate::composition::options::ChannelOrder::Bgra {
    crate::composition::swizzle::swap_red_blue(&mut composition);
  }
  Ok(composition)
}

#[cfg(test)]
#[path = "tests/parse.rs"]
mod tests;
