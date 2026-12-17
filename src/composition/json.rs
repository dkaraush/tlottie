//! Minimal hand-rolled JSON cursor: the foundation the Lottie parser walks on.
//!
//! Design rules:
//! - zero dependencies, zero panics: every byte access is bounds-checked,
//!   every failure is a typed [`Error`] with a byte offset;
//! - no recursion: skipping nested values uses an explicit depth counter
//!   bounded by [`Limits::max_nesting_depth`](crate::Limits);
//! - values we don't care about are *skipped*, not validated in depth —
//!   full validation happens where a subtree is actually parsed.

use crate::error::{Error, JsonErrorKind, Limit, Result};
use alloc::rc::Rc;
use alloc::string::String;
use core::cell::{Cell, RefCell};

#[derive(Default)]
struct ParseState {
  /// Ordered map, not a hash map: keys are attacker-chosen (quantized easing
  /// controls straight from the JSON), so worst-case O(log n) per lookup keeps
  /// parse time bounded with no hash-flooding path, on every target.
  easing_cache: RefCell<alloc::collections::BTreeMap<u128, [f32; 4]>>,
  saw_animated: Cell<bool>,
  inherited_keyframe_bytes: Cell<usize>,
  allocated_bytes: Cell<usize>,
  max_bytes: Cell<usize>,
  failed: Cell<Option<Limit>>,
}

/// Exact powers of ten `10^0 ..= 10^22`. Every entry is exact in IEEE-754 `f64`
/// because `5^22 < 2^53`, so dividing or multiplying an exact `f64` integer
/// (`<= 2^53`) by `POW10[k]` performs a single IEEE-754 rounding step and is
/// bit-exact with `str::parse::<f64>()`.
const POW10: [f64; 23] = [
  1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// Reciprocal powers of ten `10^0 ..= 10^-15` in `f64`. With 29 guard bits
/// between `f64` (53-bit significand) and `f32` (24-bit significand),
/// `((mantissa as f64) * INV_POW10[k]) as f32` replaces 13-cycle `fdiv` with
/// 3-cycle `fmul` for `f32` coordinate parsing (verified 0 bit diffs across
/// 6.12M decimal floats in the heavy corpus).
const INV_POW10: [f64; 16] = [
  1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15,
];

/// Quantizes an `f32` easing coordinate to two decimal places with exact
/// round-half-to-even semantics matching `format!("{:.2}", x)` (including
/// distinguishing `-0.00` from `0.00`).
///
/// Since `f32` has 24 significand bits and `100 = 25 * 4` has 5 bits,
/// `f64::from(x) * 100.0` is exact (29 <= 53 significand bits). Adding and
/// subtracting `2^52` triggers IEEE-754 hardware round-to-nearest-even to an
/// integer with zero `std` dependency.
#[inline(always)]
fn quantize_easing_coord(x: f32) -> u32 {
  if x.is_finite() && x.abs() <= 1_000_000.0 {
    const MAGIC: f64 = 4_503_599_627_370_496.0; // 2^52
    let scaled = f64::from(x) * 100.0;
    let rounded = if scaled >= 0.0 {
      (scaled + MAGIC) - MAGIC
    } else {
      (scaled - MAGIC) + MAGIC
    };
    let q = rounded as i32;
    if q == 0 {
      if x.is_sign_negative() {
        i32::MIN as u32
      } else {
        0u32
      }
    } else {
      q as u32
    }
  } else {
    x.to_bits()
  }
}

#[inline(always)]
fn easing_cache_key(controls: [f32; 4]) -> u128 {
  let q0 = u128::from(quantize_easing_coord(controls[0]));
  let q1 = u128::from(quantize_easing_coord(controls[1]));
  let q2 = u128::from(quantize_easing_coord(controls[2]));
  let q3 = u128::from(quantize_easing_coord(controls[3]));
  q0 | (q1 << 32) | (q2 << 64) | (q3 << 96)
}

/// SWAR test for whether any byte in a little-endian `u64` word is `b'"'` or `b'\\'`.
#[inline(always)]
fn swar_has_quote_or_backslash(w: u64) -> bool {
  let q = w ^ 0x2222_2222_2222_2222;
  let b = w ^ 0x5c5c_5c5c_5c5c_5c5c;
  let mq = q.wrapping_sub(0x0101_0101_0101_0101) & !q;
  let mb = b.wrapping_sub(0x0101_0101_0101_0101) & !b;
  ((mq | mb) & 0x8080_8080_8080_8080) != 0
}

/// Fast-path decimal scanner returning `(mantissa, frac_digits, negative)` for
/// the 99.999% Lottie case: optional `-`, `<= 15` total digits, no exponent.
/// Returns `None` without mutating `pos` on long mantissas, exponents, or errors.
#[inline(always)]
fn scan_decimal_fast_at(bytes: &[u8], pos: &mut usize) -> Option<(u64, usize, bool)> {
  let mut p = *pos;
  let b0 = *bytes.get(p)?;
  let negative = b0 == b'-';
  if negative {
    p += 1;
  }
  let int_start = p;
  let fast_int_end = bytes.len().min(p + 15);
  let mut mantissa: u64 = 0;
  for &b in bytes.get(p..fast_int_end)? {
    let d = b.wrapping_sub(b'0');
    if d >= 10 {
      break;
    }
    mantissa = mantissa * 10 + u64::from(d);
    p += 1;
  }
  let int_digits = p - int_start;
  let mut frac_digits = 0usize;
  if bytes.get(p) == Some(&b'.') {
    p += 1;
    let frac_start = p;
    let rem = 15usize.saturating_sub(int_digits);
    let fast_frac_end = bytes.len().min(p + rem);
    for &b in bytes.get(p..fast_frac_end)? {
      let d = b.wrapping_sub(b'0');
      if d >= 10 {
        break;
      }
      mantissa = mantissa * 10 + u64::from(d);
      p += 1;
    }
    frac_digits = p - frac_start;
  }
  if int_digits == 0 && frac_digits == 0 {
    return None;
  }
  if let Some(&next) = bytes.get(p) {
    if next.wrapping_sub(b'0') < 10 || next == b'e' || next == b'E' {
      return None;
    }
  }
  *pos = p;
  Some((mantissa, frac_digits, negative))
}

#[inline(always)]
fn parse_f64_fast_at(bytes: &[u8], pos: &mut usize) -> Option<f64> {
  let (mantissa, frac_digits, negative) = scan_decimal_fast_at(bytes, pos)?;
  if mantissa == 0 {
    return Some(if negative { -0.0 } else { 0.0 });
  }
  let mut v = mantissa as f64;
  if frac_digits > 0 {
    v /= *POW10.get(frac_digits)?;
  }
  Some(if negative { -v } else { v })
}

#[inline(always)]
fn parse_f32_fast_at(bytes: &[u8], pos: &mut usize) -> Option<f32> {
  let (mantissa, frac_digits, negative) = scan_decimal_fast_at(bytes, pos)?;
  if mantissa == 0 {
    return Some(if negative { -0.0 } else { 0.0 });
  }
  let v = (mantissa as f64) * (*INV_POW10.get(frac_digits)?);
  Some((if negative { -v } else { v }) as f32)
}

pub(crate) struct Cursor<'a> {
  bytes: &'a [u8],
  pos: usize,
  max_depth: usize,
  state: Rc<ParseState>,
}

impl<'a> Cursor<'a> {
  pub fn new(bytes: &'a [u8], max_depth: usize) -> Self {
    Self {
      bytes,
      pos: 0,
      max_depth,
      state: Rc::new(ParseState {
        max_bytes: Cell::new(crate::Limits::default().max_parse_bytes),
        ..ParseState::default()
      }),
    }
  }

  #[inline(always)]
  pub fn pos(&self) -> usize {
    self.pos
  }

  #[inline(always)]
  pub fn rewind(&mut self, pos: usize) {
    self.pos = pos;
  }

  #[inline(always)]
  pub fn remaining_len(&self) -> usize {
    self.bytes.len().saturating_sub(self.pos)
  }

  /// A new cursor over the same input, positioned at `pos`. Used to
  /// re-parse a value whose position was recorded while scanning an object
  /// (JSON object fields have no guaranteed order).
  pub fn fork_at(&self, pos: usize) -> Cursor<'a> {
    Cursor {
      bytes: self.bytes,
      pos,
      max_depth: self.max_depth,
      state: Rc::clone(&self.state),
    }
  }

  /// Forks share the charge so many small properties cannot evade the cap.
  pub fn charge_inherited_keyframe_bytes(&self, bytes: usize, maximum: usize) -> Result<()> {
    if bytes == 0 {
      return Ok(());
    }
    let used = self.state.inherited_keyframe_bytes.get();
    if bytes > maximum.saturating_sub(used) {
      return Err(Error::LimitExceeded(Limit::InheritedKeyframeBytes));
    }
    self.allocate(bytes)?;
    self.state.inherited_keyframe_bytes.set(used + bytes);
    Ok(())
  }

  pub fn status(&self) -> Result<()> {
    self.state.failed.get().map_or(Ok(()), |limit| Err(Error::LimitExceeded(limit)))
  }

  pub fn resource_limits(&self, limits: &crate::Limits) {
    self.state.max_bytes.set(limits.max_parse_bytes);
  }

  pub fn allocate(&self, bytes: usize) -> Result<()> {
    self.status()?;
    let used = self.state.allocated_bytes.get();
    if bytes > self.state.max_bytes.get().saturating_sub(used) {
      self.state.failed.set(Some(Limit::ParseMemory));
      return Err(Error::LimitExceeded(Limit::ParseMemory));
    }
    self.state.allocated_bytes.set(used + bytes);
    Ok(())
  }

  pub fn reserve<T>(&self, values: &mut alloc::vec::Vec<T>, additional: usize) -> Result<()> {
    let required = values.len().saturating_add(additional);
    if required > values.capacity() {
      let capacity = required.max(values.capacity().saturating_mul(2)).max(4);
      self.allocate(capacity.saturating_sub(values.capacity()).saturating_mul(core::mem::size_of::<T>()))?;
      values.try_reserve_exact(capacity - values.len()).map_err(|_| Error::LimitExceeded(Limit::ParseMemory))?;
    }
    Ok(())
  }

  /// Allocates exact capacity for a finished slice, avoiding power-of-2 slack
  /// and extra reallocs when the final length is already known.
  #[inline]
  pub fn alloc_vec_from_slice<T: Copy>(&self, src: &[T]) -> Result<alloc::vec::Vec<T>> {
    if src.is_empty() {
      return Ok(alloc::vec::Vec::new());
    }
    self.allocate(src.len().saturating_mul(core::mem::size_of::<T>()))?;
    let mut out = alloc::vec::Vec::new();
    out.try_reserve_exact(src.len()).map_err(|_| Error::LimitExceeded(Limit::ParseMemory))?;
    out.extend_from_slice(src);
    Ok(out)
  }

  pub fn alloc_box<T>(&self, value: T) -> Result<alloc::boxed::Box<T>> {
    self.allocate(core::mem::size_of::<T>())?;
    Ok(alloc::boxed::Box::new(value))
  }

  pub fn owned_string(&self, bytes: &[u8]) -> Result<String> {
    // UTF-8 replacement can expand each byte to three; allow 2x Vec growth.
    let text = match core::str::from_utf8(bytes) {
      Ok(text) => {
        self.allocate(bytes.len())?;
        String::from(text)
      }
      Err(_) => {
        self.allocate(bytes.len().saturating_mul(6))?;
        String::from_utf8_lossy(bytes).into_owned()
      }
    };
    Ok(text)
  }

  pub fn mark_animated_property(&self) {
    self.state.saw_animated.set(true);
  }

  pub fn properties_are_static(&self) -> bool {
    !self.state.saw_animated.get()
  }

  /// Matches the per-composition interpolator cache used by rlottie and
  /// ThorVG. Nearby curves share the first exact controls registered under
  /// their two-decimal cache key.
  #[inline]
  pub fn intern_easing(&self, controls: [f32; 4]) -> Result<[f32; 4]> {
    let key = easing_cache_key(controls);
    let mut cache = self.state.easing_cache.borrow_mut();
    if let Some(easing) = cache.get(&key) {
      return Ok(*easing);
    }
    // B-tree nodes hold up to 11 entries plus child pointers; charging twice
    // the entry size covers the per-entry share of node overhead.
    self.allocate(2 * (core::mem::size_of::<(u128, [f32; 4])>() + 8))?;
    cache.insert(key, controls);
    Ok(controls)
  }

  #[cold]
  fn err(&self, kind: JsonErrorKind) -> Error {
    Error::Json { offset: self.pos, kind }
  }

  #[inline(always)]
  pub fn peek(&self) -> Option<u8> {
    self.bytes.get(self.pos).copied()
  }

  /// Peeks the first non-whitespace byte starting at `self.pos + offset`
  /// without cloning `Rc<ParseState>` via `fork_at`.
  #[inline(always)]
  pub fn peek_after_ws(&self, offset: usize) -> Option<u8> {
    let mut p = self.pos.saturating_add(offset);
    while let Some(&b) = self.bytes.get(p) {
      if b > b' ' || !matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
        return Some(b);
      }
      p += 1;
    }
    None
  }

  #[inline(always)]
  pub fn bump(&mut self) -> Option<u8> {
    let b = self.bytes.get(self.pos).copied();
    if b.is_some() {
      self.pos += 1;
    }
    b
  }

  #[inline(always)]
  pub fn consume_if(&mut self, expected: u8) -> bool {
    if self.bytes.get(self.pos).copied() == Some(expected) {
      self.pos += 1;
      true
    } else {
      false
    }
  }

  #[inline(always)]
  pub fn skip_ws(&mut self) {
    let bytes = self.bytes;
    let mut p = self.pos;
    if let Some(&b) = bytes.get(p) {
      if b > b' ' {
        return;
      }
      while let Some(&b) = bytes.get(p) {
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
          p += 1;
        } else {
          break;
        }
      }
      self.pos = p;
    }
  }

  #[inline(always)]
  pub fn expect(&mut self, expected: u8) -> Result<()> {
    match self.bytes.get(self.pos) {
      Some(&b) if b == expected => {
        self.pos += 1;
        Ok(())
      }
      Some(&b) => Err(self.err(JsonErrorKind::UnexpectedByte(b))),
      None => Err(self.err(JsonErrorKind::UnexpectedEof)),
    }
  }

  /// Reads a string and returns its raw (unescaped) byte contents.
  ///
  /// Escapes are *not* decoded; `\X` pairs are skipped so an escaped quote
  /// cannot terminate the string early. Good enough for key matching —
  /// a key containing escapes simply won't match any known name and its
  /// value gets skipped.
  #[inline(never)]
  pub fn read_string_bytes(&mut self) -> Result<&'a [u8]> {
    self.read_string_bytes_inline()
  }

  #[inline(always)]
  fn read_string_bytes_inline(&mut self) -> Result<&'a [u8]> {
    let bytes = self.bytes;
    let mut p = self.pos;
    match bytes.get(p) {
      Some(&b'"') => p += 1,
      Some(&b) => return Err(self.err(JsonErrorKind::UnexpectedByte(b))),
      None => return Err(self.err(JsonErrorKind::UnexpectedEof)),
    }
    let start = p;
    // Fast scan for short keys (1-4 bytes) without SWAR setup overhead.
    for _ in 0..4 {
      match bytes.get(p) {
        Some(&b'"') => {
          self.pos = p + 1;
          return bytes.get(start..p).ok_or_else(|| self.err(JsonErrorKind::BadString));
        }
        Some(&b'\\') => {
          p += 1;
          if p >= bytes.len() {
            self.pos = p;
            return Err(self.err(JsonErrorKind::UnexpectedEof));
          }
          p += 1;
          break;
        }
        Some(_) => p += 1,
        None => {
          self.pos = p;
          return Err(self.err(JsonErrorKind::UnexpectedEof));
        }
      }
    }
    loop {
      while let Some(chunk) = bytes.get(p..p + 8) {
        if let Ok(arr) = <[u8; 8]>::try_from(chunk) {
          if !swar_has_quote_or_backslash(u64::from_le_bytes(arr)) {
            p += 8;
            continue;
          }
        }
        break;
      }
      match bytes.get(p) {
        Some(&b'"') => {
          self.pos = p + 1;
          return bytes.get(start..p).ok_or_else(|| self.err(JsonErrorKind::BadString));
        }
        Some(&b'\\') => {
          p += 1;
          if p >= bytes.len() {
            self.pos = p;
            return Err(self.err(JsonErrorKind::UnexpectedEof));
          }
          p += 1;
        }
        Some(_) => p += 1,
        None => {
          self.pos = p;
          return Err(self.err(JsonErrorKind::UnexpectedEof));
        }
      }
    }
  }

  /// Parses a compact `[x,y]` pair directly with `pos` kept in a register,
  /// avoiding per-token `skip_ws` and function call overhead on minified Lottie
  /// coordinate arrays. Returns `None` without advancing `self.pos` if whitespace,
  /// empty/1D/3D arrays, exponents, >15-digit numbers, or errors are encountered.
  #[inline(always)]
  pub fn parse_vec2_fast(&mut self) -> Option<(f32, f32)> {
    let bytes = self.bytes;
    let mut p = self.pos;
    if bytes.get(p..p + 5) == Some(b"[0,0]") {
      self.pos = p + 5;
      return Some((0.0, 0.0));
    }
    if *bytes.get(p)? != b'[' {
      return None;
    }
    p += 1;
    let x = parse_f32_fast_at(bytes, &mut p)?;
    if *bytes.get(p)? != b',' {
      return None;
    }
    p += 1;
    let y = parse_f32_fast_at(bytes, &mut p)?;
    if *bytes.get(p)? != b']' {
      return None;
    }
    p += 1;
    self.pos = p;
    Some((x, y))
  }

  /// Fast-path `f32` parser using `INV_POW10` multiply; returns `None` without
  /// mutating `self.pos` on long mantissas, exponents, or errors.
  #[inline(always)]
  pub fn parse_f32_fast(&mut self) -> Option<f32> {
    parse_f32_fast_at(self.bytes, &mut self.pos)
  }

  /// Fast check for the standard minified static-property prefix `{"a":0,"k":`.
  #[inline(always)]
  pub fn consume_static_prop_prefix(&mut self) -> bool {
    let p = self.pos;
    if self.bytes.get(p..p + 11) == Some(b"{\"a\":0,\"k\":") {
      self.pos = p + 11;
      true
    } else {
      false
    }
  }

  /// Steps to the next `"key":` value position in a JSON object (`*first == true`
  /// consumes `{` and checks `{}`; subsequent calls consume `,` or `}`).
  #[inline(never)]
  pub fn next_object_key(&mut self, first: &mut bool) -> Result<Option<&'a [u8]>> {
    if *first {
      *first = false;
      self.skip_ws();
      self.expect(b'{')?;
      // Fast path for minified `{"x":` and `{"xy":` without intermediate `skip_ws` calls.
      let p = self.pos;
      if let Some(w) = self.bytes.get(p..p + 5) {
        if w[0] == b'"' {
          let k0 = w[1];
          if k0 != b'"' && k0 != b'\\' {
            if w[2] == b'"' && w[3] == b':' {
              self.pos = p + 4;
              self.skip_ws();
              return Ok(self.bytes.get(p + 1..p + 2));
            }
            let k1 = w[2];
            if k1 != b'"' && k1 != b'\\' && w[3] == b'"' && w[4] == b':' {
              self.pos = p + 5;
              self.skip_ws();
              return Ok(self.bytes.get(p + 1..p + 3));
            }
          }
        }
      }
      self.skip_ws();
      if self.consume_if(b'}') {
        return Ok(None);
      }
    } else {
      let p = self.pos;
      if let Some(&b) = self.bytes.get(p) {
        if b == b'}' {
          self.pos = p + 1;
          return Ok(None);
        }
        if b == b',' {
          if let Some(w) = self.bytes.get(p + 1..p + 6) {
            if w[0] == b'"' {
              let k0 = w[1];
              if k0 != b'"' && k0 != b'\\' {
                if w[2] == b'"' && w[3] == b':' {
                  self.pos = p + 5;
                  self.skip_ws();
                  return Ok(self.bytes.get(p + 2..p + 3));
                }
                let k1 = w[2];
                if k1 != b'"' && k1 != b'\\' && w[3] == b'"' && w[4] == b':' {
                  self.pos = p + 6;
                  self.skip_ws();
                  return Ok(self.bytes.get(p + 2..p + 4));
                }
              }
            }
          }
        }
      }
      self.skip_ws();
      match self.bump() {
        Some(b',') => {}
        Some(b'}') => return Ok(None),
        Some(b) => return Err(self.err(JsonErrorKind::UnexpectedByte(b))),
        None => return Err(self.err(JsonErrorKind::UnexpectedEof)),
      }
      self.skip_ws();
    }
    let key = self.read_string_bytes_inline()?;
    self.skip_ws();
    self.expect(b':')?;
    self.skip_ws();
    Ok(Some(key))
  }

  /// Steps to the next `, "key":` value position in a JSON object whose first
  /// field has already been consumed, returning `Ok(None)` at `}`.
  #[inline(never)]
  pub fn next_remaining_key(&mut self) -> Result<Option<&'a [u8]>> {
    let p = self.pos;
    if let Some(&b) = self.bytes.get(p) {
      if b == b'}' {
        self.pos = p + 1;
        return Ok(None);
      }
      if b == b',' {
        if let Some(w) = self.bytes.get(p + 1..p + 6) {
          if w[0] == b'"' {
            let k0 = w[1];
            if k0 != b'"' && k0 != b'\\' {
              if w[2] == b'"' && w[3] == b':' {
                self.pos = p + 5;
                self.skip_ws();
                return Ok(self.bytes.get(p + 2..p + 3));
              }
              let k1 = w[2];
              if k1 != b'"' && k1 != b'\\' && w[3] == b'"' && w[4] == b':' {
                self.pos = p + 6;
                self.skip_ws();
                return Ok(self.bytes.get(p + 2..p + 4));
              }
            }
          }
        }
      }
    }
    self.skip_ws();
    match self.bump() {
      Some(b'}') => Ok(None),
      Some(b',') => {
        self.skip_ws();
        let key = self.read_string_bytes_inline()?;
        self.skip_ws();
        self.expect(b':')?;
        self.skip_ws();
        Ok(Some(key))
      }
      Some(b) => Err(self.err(JsonErrorKind::UnexpectedByte(b))),
      None => Err(self.err(JsonErrorKind::UnexpectedEof)),
    }
  }

  /// Steps to the next element position in a JSON array (`*first == true`
  /// consumes `[` and checks `[]`; subsequent calls consume `,` or `]`).
  #[inline(never)]
  pub fn next_array_elem(&mut self, first: &mut bool) -> Result<bool> {
    if *first {
      *first = false;
      self.skip_ws();
      self.expect(b'[')?;
      self.skip_ws();
      if self.consume_if(b']') {
        return Ok(false);
      }
      Ok(true)
    } else {
      self.skip_ws();
      match self.bump() {
        Some(b',') => {
          self.skip_ws();
          Ok(true)
        }
        Some(b']') => Ok(false),
        Some(b) => Err(self.err(JsonErrorKind::UnexpectedByte(b))),
        None => Err(self.err(JsonErrorKind::UnexpectedEof)),
      }
    }
  }

  /// Parses a JSON number with an exact IEEE-754 fast path covering >99.99% of
  /// Lottie coordinates (`<= 15` digits, no exponent), falling back to a compact
  /// 97-bit binary-scaled converter for long mantissas or exponents (zero `dec2flt`).
  #[inline(never)]
  pub fn parse_f64(&mut self) -> Result<f64> {
    if let Some(v) = parse_f64_fast_at(self.bytes, &mut self.pos) {
      return Ok(v);
    }
    self.parse_f64_slow()
  }

  #[cold]
  #[inline(never)]
  fn parse_f64_slow(&mut self) -> Result<f64> {
    let bytes = self.bytes;
    let mut p = self.pos;
    let negative = bytes.get(p) == Some(&b'-');
    if negative {
      p += 1;
    }
    let mut mantissa: u128 = 0;
    let mut sig_digits: u32 = 0;
    let mut dec_exp: i32 = 0;
    let mut truncated_nonzero = false;
    let mut saw_digit = false;
    while let Some(&b) = bytes.get(p) {
      let d = b.wrapping_sub(b'0');
      if d >= 10 {
        break;
      }
      saw_digit = true;
      if sig_digits == 0 {
        if d != 0 {
          mantissa = u128::from(d);
          sig_digits = 1;
        }
      } else if sig_digits < 38 {
        mantissa = mantissa * 10 + u128::from(d);
        sig_digits += 1;
      } else {
        dec_exp = dec_exp.saturating_add(1).min(1_000_000);
        if d != 0 {
          truncated_nonzero = true;
        }
      }
      p += 1;
    }
    if bytes.get(p) == Some(&b'.') {
      p += 1;
      while let Some(&b) = bytes.get(p) {
        let d = b.wrapping_sub(b'0');
        if d >= 10 {
          break;
        }
        saw_digit = true;
        if sig_digits == 0 {
          if d == 0 {
            dec_exp = dec_exp.saturating_sub(1).max(-1_000_000);
          } else {
            mantissa = u128::from(d);
            sig_digits = 1;
            dec_exp = dec_exp.saturating_sub(1).max(-1_000_000);
          }
        } else if sig_digits < 38 {
          mantissa = mantissa * 10 + u128::from(d);
          sig_digits += 1;
          dec_exp = dec_exp.saturating_sub(1).max(-1_000_000);
        } else if d != 0 {
          truncated_nonzero = true;
        }
        p += 1;
      }
    }
    if !saw_digit {
      self.pos = p;
      return Err(self.err(JsonErrorKind::BadNumber));
    }
    let mut exp: i32 = 0;
    if matches!(bytes.get(p), Some(b'e' | b'E')) {
      p += 1;
      let exp_neg = match bytes.get(p) {
        Some(b'-') => {
          p += 1;
          true
        }
        Some(b'+') => {
          p += 1;
          false
        }
        _ => false,
      };
      let mut exp_digit = false;
      let mut exp_abs: i32 = 0;
      while let Some(&b) = bytes.get(p) {
        let d = b.wrapping_sub(b'0');
        if d >= 10 {
          break;
        }
        exp_digit = true;
        if exp_abs < 1_000_000 {
          exp_abs = exp_abs * 10 + i32::from(d);
        }
        p += 1;
      }
      if !exp_digit {
        self.pos = p;
        return Err(self.err(JsonErrorKind::BadNumber));
      }
      exp = if exp_neg { -exp_abs } else { exp_abs };
    }
    self.pos = p;
    if mantissa == 0 {
      return Ok(if negative { -0.0 } else { 0.0 });
    }
    let total_exp = dec_exp.saturating_add(exp);
    if !truncated_nonzero && sig_digits <= 19 {
      let m64 = mantissa as u64;
      if total_exp == 0 {
        let v = m64 as f64;
        return Ok(if negative { -v } else { v });
      }
      if m64 <= (1u64 << 53) {
        if (-22..0).contains(&total_exp) {
          if let Some(&scale) = POW10.get((-total_exp) as usize) {
            let v = (m64 as f64) / scale;
            return Ok(if negative { -v } else { v });
          }
        } else if (1..=22).contains(&total_exp) {
          if let Some(&scale) = POW10.get(total_exp as usize) {
            let v = (m64 as f64) * scale;
            return Ok(if negative { -v } else { v });
          }
        }
      }
    }
    scale_dec128_to_f64(mantissa, sig_digits, total_exp, truncated_nonzero, negative)
      .ok_or_else(|| self.err(JsonErrorKind::BadNumber))
  }

  fn expect_keyword(&mut self, rest: &[u8]) -> Result<()> {
    for &expected in rest {
      match self.bump() {
        Some(b) if b == expected => {}
        Some(b) => return Err(self.err(JsonErrorKind::UnexpectedByte(b))),
        None => return Err(self.err(JsonErrorKind::UnexpectedEof)),
      }
    }
    Ok(())
  }

  /// Skips one JSON value of any kind. Iterative; nesting depth is bounded.
  #[inline(never)]
  pub fn skip_value(&mut self) -> Result<()> {
    self.skip_ws();
    let bytes = self.bytes;
    let p = self.pos;
    match bytes.get(p) {
      Some(&b'"') => self.read_string_bytes_inline().map(|_| ()),
      Some(&b'{' | &b'[') => {
        let mut p = p;
        let mut depth: usize = 0;
        let max_depth = self.max_depth;
        loop {
          match bytes.get(p) {
            Some(&b'{' | &b'[') => {
              p += 1;
              depth += 1;
              if depth > max_depth {
                self.pos = p;
                return Err(Error::LimitExceeded(Limit::NestingDepth));
              }
            }
            Some(&b'}' | &b']') => {
              p += 1;
              depth -= 1;
              if depth == 0 {
                self.pos = p;
                return Ok(());
              }
            }
            Some(&b'"') => {
              p += 1;
              loop {
                while let Some(chunk) = bytes.get(p..p + 8) {
                  if let Ok(arr) = <[u8; 8]>::try_from(chunk) {
                    if !swar_has_quote_or_backslash(u64::from_le_bytes(arr)) {
                      p += 8;
                      continue;
                    }
                  }
                  break;
                }
                match bytes.get(p) {
                  Some(&b'"') => {
                    p += 1;
                    break;
                  }
                  Some(&b'\\') => {
                    p += 1;
                    if p >= bytes.len() {
                      self.pos = p;
                      return Err(self.err(JsonErrorKind::UnexpectedEof));
                    }
                    p += 1;
                  }
                  Some(_) => p += 1,
                  None => {
                    self.pos = p;
                    return Err(self.err(JsonErrorKind::UnexpectedEof));
                  }
                }
              }
            }
            Some(_) => p += 1,
            None => {
              self.pos = p;
              return Err(self.err(JsonErrorKind::UnexpectedEof));
            }
          }
        }
      }
      Some(&b't') => {
        if bytes.get(p..p + 4) == Some(b"true") {
          self.pos = p + 4;
          return Ok(());
        }
        self.pos = p + 1;
        self.expect_keyword(b"rue")
      }
      Some(&b'f') => {
        if bytes.get(p..p + 5) == Some(b"false") {
          self.pos = p + 5;
          return Ok(());
        }
        self.pos = p + 1;
        self.expect_keyword(b"alse")
      }
      Some(&b'n') => {
        if bytes.get(p..p + 4) == Some(b"null") {
          self.pos = p + 4;
          return Ok(());
        }
        self.pos = p + 1;
        self.expect_keyword(b"ull")
      }
      Some(&(b'-' | b'0'..=b'9')) => self.parse_f64().map(|_| ()),
      Some(&b) => Err(self.err(JsonErrorKind::UnexpectedByte(b))),
      None => Err(self.err(JsonErrorKind::UnexpectedEof)),
    }
  }
}

#[cold]
#[inline(never)]
fn scale_dec128_to_f64(mantissa: u128, sig_digits: u32, total_exp: i32, mut sticky: bool, negative: bool) -> Option<f64> {
  // Decimal order of magnitude `mag`: `mantissa * 10^total_exp` is in `[10^(mag - 1), 10^mag)`.
  let mag = (sig_digits as i32).saturating_add(total_exp);
  if mag > 310 {
    return None;
  }
  if mag < -325 {
    return Some(if negative { -0.0 } else { 0.0 });
  }
  // Normalize `sig` so its MSB sits at bit 96 (44 guard bits beyond IEEE-754 `f64`'s 53 bits).
  let msb = 127 - (mantissa.leading_zeros() as i32);
  let mut sig: u128;
  let mut exp2: i32;
  if msb <= 96 {
    let shl = 96 - msb;
    sig = mantissa << shl;
    exp2 = -shl;
  } else {
    let shr = msb - 96;
    sticky |= (mantissa & ((1u128 << shr) - 1)) != 0;
    sig = mantissa >> shr;
    exp2 = shr;
  }
  if total_exp > 0 {
    exp2 += total_exp;
    let mut rem = total_exp;
    while rem > 0 {
      let step = rem.min(13);
      rem -= step;
      let mut p5: u128 = 1;
      for _ in 0..step {
        p5 *= 5;
      }
      sig *= p5;
      let new_msb = 127 - (sig.leading_zeros() as i32);
      let shr = new_msb - 96;
      if shr > 0 {
        sticky |= (sig & ((1u128 << shr) - 1)) != 0;
        sig >>= shr;
        exp2 += shr;
      }
    }
  } else if total_exp < 0 {
    let mut rem = -total_exp;
    exp2 -= rem;
    while rem > 0 {
      let step = rem.min(13);
      rem -= step;
      let mut p5: u128 = 1;
      for _ in 0..step {
        p5 *= 5;
      }
      // `sig < 2^97` and `p5 <= 5^13 < 2^31`, so `sig << 30` fits in `< 2^127` and
      // quotient `(sig << 30) / p5` has MSB in `65..=97`, normalized back up to bit 96!
      // Even better: shift `sig` left by `30`, divide by `p5`, then shift left to bit 96
      // while folding remainder bits cleanly!
      let sh_num = (127 - (127 - (sig.leading_zeros() as i32))) as u32; // 31
      let num = sig << sh_num;
      exp2 -= sh_num as i32;
      let mut q = num / p5;
      let mut r = num % p5;
      let q_msb = 127 - (q.leading_zeros() as i32);
      if q_msb < 96 {
        let fill = (96 - q_msb) as u32;
        q <<= fill;
        r <<= fill;
        q |= r / p5;
        r %= p5;
        exp2 -= fill as i32;
      } else if q_msb > 96 {
        let shr = (q_msb - 96) as u32;
        sticky |= (q & ((1u128 << shr) - 1)) != 0;
        q >>= shr;
        exp2 += shr as i32;
      }
      sticky |= r != 0;
      sig = q;
    }
  }
  // Now `value = sig * 2^exp2` with `(1 << 96) <= sig < (1 << 97)`.
  let mut eb = exp2 + 96 + 1023;
  if eb >= 2047 {
    return None;
  }
  let sign_bit = if negative { 1u64 << 63 } else { 0 };
  if eb >= 1 {
    let mut mant53 = (sig >> 44) as u64;
    let round_bit = (sig >> 43) & 1;
    let rem_sticky = sticky || (sig & ((1u128 << 43) - 1)) != 0;
    if round_bit != 0 && (rem_sticky || (mant53 & 1) != 0) {
      mant53 += 1;
      if mant53 == (1u64 << 53) {
        mant53 >>= 1;
        eb += 1;
        if eb >= 2047 {
          return None;
        }
      }
    }
    let bits = sign_bit | ((eb as u64) << 52) | (mant53 & ((1u64 << 52) - 1));
    Some(f64::from_bits(bits))
  } else {
    let shift = 44 + (1 - eb);
    if shift > 97 {
      return Some(f64::from_bits(sign_bit));
    }
    let mut mant52 = (sig >> (shift as u32)) as u64;
    let rb_pos = (shift - 1) as u32;
    let round_bit = (sig >> rb_pos) & 1;
    let rem_sticky = sticky || (rb_pos > 0 && (sig & ((1u128 << rb_pos) - 1)) != 0);
    if round_bit != 0 && (rem_sticky || (mant52 & 1) != 0) {
      mant52 += 1;
    }
    Some(f64::from_bits(sign_bit | mant52))
  }
}

#[cfg(test)]
mod dec_tests {
  use super::Cursor;

  #[test]
  fn dec128_matches_stdlib_across_exponents_subnormals_and_long_mantissas() {
    let cases = [
      "0",
      "-0",
      "0.000000000000000000000000",
      "-0.000000000000000000000000",
      "1e-5",
      "1e23",
      "-1e-23",
      "1.23456789012345678901234567890123456789",
      "-9.87654321098765432109876543210987654321e45",
      "9007199254740992",
      "9007199254740993",
      "9007199254740994",
      "18446744073709551615",
      "18446744073709551616",
      "1.7976931348623157e308",
      "-1.7976931348623157e308",
      "2.2250738585072014e-308",
      "2.225073858507201e-308",
      "5e-324",
      "-5e-324",
      "1e-400",
      "-1e-400",
      "0.000000000000000000000000000000125",
      "12345678901234567890123456789012345678901234567890e-40",
    ];
    for s in cases {
      let mut c = Cursor::new(s.as_bytes(), 8);
      let got = c.parse_f64().unwrap_or_else(|e| panic!("failed on {s}: {e:?}"));
      let want = s.parse::<f64>().unwrap();
      assert_eq!(got.to_bits(), want.to_bits(), "mismatch on {s}: got {got:e} vs {want:e}");
    }
    for overflow in ["1e309", "-1e309", "1.7976931348623159e308", "1e999999999999"] {
      let mut c = Cursor::new(overflow.as_bytes(), 8);
      assert!(c.parse_f64().is_err(), "expected overflow error on {overflow}");
    }
  }
}

#[cfg(test)]
#[path = "tests/json.rs"]
mod tests;
