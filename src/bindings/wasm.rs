#![allow(unsafe_code)]

use alloc::alloc::{alloc, dealloc};
use alloc::borrow::ToOwned;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::alloc::Layout;

use crate::{CPURenderer, Composition, FitzModifier, LayerColorReplacement, Limits, ParseOptions, RenderOptions};

/// Wasm-memory representation of one layer-prefix color override.
#[repr(C)]
pub struct LayerColorReplacementAbi {
  /// Pointer to UTF-8 prefix bytes.
  pub layer_name_prefix: *const u8,
  /// Prefix byte length.
  pub layer_name_prefix_len: usize,
  /// Straight-alpha color in `0xAARRGGBB` form.
  pub color: u32,
}

/// A playing instance plus its conversion buffers.
pub struct Instance {
  anim: CPURenderer,
  /// Premultiplied RGBA8 render target (what the renderer writes).
  premultiplied_rgba: Vec<u32>,
  /// Un-premultiplied RGBA8 copy handed to the canvas `ImageData`.
  rgba: Vec<u8>,
  /// Direct one-byte-per-pixel alpha render target.
  alpha8: Vec<u8>,
}

/// Allocates `len` bytes for JS to copy input into. Returns null on failure
/// (zero `len`, or OOM).
#[no_mangle]
pub extern "C" fn tlottie_alloc(len: usize) -> *mut u8 {
  match Layout::from_size_align(len, 1) {
    Ok(layout) if len > 0 => {
      // SAFETY: layout is valid and non-zero-sized.
      unsafe { alloc(layout) }
    }
    _ => core::ptr::null_mut(),
  }
}

/// Frees a buffer from `tlottie_alloc`. `len` must match the allocation.
///
/// # Safety
/// `ptr` must come from `tlottie_alloc(len)` and not have been freed.
#[no_mangle]
pub unsafe extern "C" fn tlottie_free(ptr: *mut u8, len: usize) {
  if ptr.is_null() {
    return;
  }
  if let Ok(layout) = Layout::from_size_align(len, 1) {
    if len > 0 {
      // SAFETY: caller contract — ptr/layout match the allocation.
      unsafe { dealloc(ptr, layout) }
    }
  }
}

/// Parses `json` (plain Lottie JSON bytes) and returns an instance, or null
/// if parsing rejects the input.
///
/// # Safety
/// `json_ptr..json_ptr+json_len` must be readable (a `tlottie_alloc` buffer JS
/// filled).
#[no_mangle]
pub unsafe extern "C" fn tlottie_new(json_ptr: *const u8, json_len: usize) -> *mut Instance {
  // SAFETY: same JSON contract as ours; the replacement array is null with length 0, which
  // `tlottie_new_with_options` never dereferences.
  unsafe { tlottie_new_with_options(json_ptr, json_len, 0, core::ptr::null(), 0) }
}

/// Parses JSON with constructor-time Fitz and layer-prefix color options.
///
/// # Safety
/// All supplied wasm-memory byte ranges must be readable and not mutated for
/// the duration of this call: `json_ptr..+json_len`; if `replacements_len != 0`,
/// `replacements_len` initialized `LayerColorReplacementAbi` entries at
/// `replacements_ptr`; and each non-empty `layer_name_prefix..+len` range.
/// Null pointers, misalignment and sizes above `isize::MAX` are rejected.
#[no_mangle]
pub unsafe extern "C" fn tlottie_new_with_options(
  json_ptr: *const u8,
  json_len: usize,
  fitz_modifier: u32,
  replacements_ptr: *const LayerColorReplacementAbi,
  replacements_len: usize,
) -> *mut Instance {
  if json_ptr.is_null() {
    return core::ptr::null_mut();
  }
  let Some(fitz_modifier) = FitzModifier::from_u32(fitz_modifier) else {
    return core::ptr::null_mut();
  };
  if json_len > isize::MAX as usize {
    return core::ptr::null_mut();
  }
  if replacements_len != 0
    && (replacements_ptr.is_null()
      || !replacements_ptr.is_aligned()
      || replacements_len.checked_mul(core::mem::size_of::<LayerColorReplacementAbi>()).is_none_or(|b| b > isize::MAX as usize))
  {
    return core::ptr::null_mut();
  }
  // SAFETY: non-null (checked), `u8` needs no alignment, `json_len <= isize::MAX` (checked);
  // readability for the call is the caller contract.
  let json = unsafe { core::slice::from_raw_parts(json_ptr, json_len) };
  let raw_replacements = if replacements_len == 0 {
    &[]
  } else {
    // SAFETY: non-null, aligned and `len * size_of <= isize::MAX` were checked above;
    // readability of `replacements_len` initialized entries is the caller contract.
    unsafe { core::slice::from_raw_parts(replacements_ptr, replacements_len) }
  };
  let mut layer_color_replacements = Vec::new();
  if layer_color_replacements.try_reserve_exact(raw_replacements.len()).is_err() {
    return core::ptr::null_mut();
  }
  for replacement in raw_replacements {
    if replacement.layer_name_prefix_len != 0 && (replacement.layer_name_prefix.is_null() || replacement.layer_name_prefix_len > isize::MAX as usize) {
      return core::ptr::null_mut();
    }
    let bytes = if replacement.layer_name_prefix_len == 0 {
      &[]
    } else {
      // SAFETY: non-null and `len <= isize::MAX` were checked just above; `u8` needs no
      // alignment; readability is the caller contract.
      unsafe { core::slice::from_raw_parts(replacement.layer_name_prefix, replacement.layer_name_prefix_len) }
    };
    let Ok(prefix) = core::str::from_utf8(bytes) else {
      return core::ptr::null_mut();
    };
    layer_color_replacements.push(LayerColorReplacement {
      layer_name_prefix: prefix.to_owned(),
      color: replacement.color,
    });
  }
  let options = ParseOptions {
    fitz_modifier,
    layer_color_replacements,
    ..ParseOptions::default()
  };
  match Composition::parse_with_options(json, &Limits::default(), &options) {
    Ok(comp) => Box::into_raw(Box::new(Instance {
      anim: CPURenderer::new(comp),
      premultiplied_rgba: Vec::new(),
      rgba: Vec::new(),
      alpha8: Vec::new(),
    })),
    Err(_) => core::ptr::null_mut(),
  }
}

/// Releases an instance.
///
/// # Safety
/// `inst` must come from `tlottie_new` and not have been dropped.
#[no_mangle]
pub unsafe extern "C" fn tlottie_drop(inst: *mut Instance) {
  if !inst.is_null() {
    // SAFETY: caller contract — inst is a live Box from tlottie_new.
    drop(unsafe { Box::from_raw(inst) });
  }
}

/// # Safety
/// `inst` must be a live instance from `tlottie_new`.
#[no_mangle]
pub unsafe extern "C" fn tlottie_width(inst: *const Instance) -> u32 {
  // SAFETY: null maps to `None`; otherwise caller contract: a live, aligned instance that is
  // not being mutated concurrently.
  unsafe { inst.as_ref() }.map_or(0, |i| i.anim.composition().width)
}

/// # Safety
/// `inst` must be a live instance from `tlottie_new`.
#[no_mangle]
pub unsafe extern "C" fn tlottie_height(inst: *const Instance) -> u32 {
  // SAFETY: null maps to `None`; otherwise caller contract: a live, aligned instance that is
  // not being mutated concurrently.
  unsafe { inst.as_ref() }.map_or(0, |i| i.anim.composition().height)
}

/// # Safety
/// `inst` must be a live instance from `tlottie_new`.
#[no_mangle]
pub unsafe extern "C" fn tlottie_frame_rate(inst: *const Instance) -> f32 {
  // SAFETY: null maps to `None`; otherwise caller contract: a live, aligned instance that is
  // not being mutated concurrently.
  unsafe { inst.as_ref() }.map_or(0.0, |i| i.anim.composition().frame_rate)
}

/// # Safety
/// `inst` must be a live instance from `tlottie_new`.
#[no_mangle]
pub unsafe extern "C" fn tlottie_frame_count(inst: *const Instance) -> u32 {
  // SAFETY: null maps to `None`; otherwise caller contract: a live, aligned instance that is
  // not being mutated concurrently.
  unsafe { inst.as_ref() }.map_or(0, |i| i.anim.composition().frame_count())
}

/// Renders `frame` at `width`x`height` and returns a pointer to a
/// `width * height * 4` un-premultiplied RGBA8 buffer (row-major), or null
/// on error. The buffer is owned by the instance and overwritten by the
/// next call. `antialias != 0` enables analytic edge antialiasing.
///
/// # Safety
/// `inst` must be a live instance from `tlottie_new`.
#[no_mangle]
pub unsafe extern "C" fn tlottie_render(inst: *mut Instance, frame: f32, width: u32, height: u32, antialias: u32) -> *const u8 {
  // SAFETY: this function has the same instance contract as the extended API.
  unsafe { tlottie_render_with_options(inst, frame, width, height, antialias, RenderOptions::default().curve_tolerance) }
}

/// Like [`tlottie_render`], with an explicit positive maximum curve-flattening
/// error in device pixels. Returns null for an invalid tolerance.
///
/// # Safety
/// `inst` must be a live instance from `tlottie_new`.
#[no_mangle]
pub unsafe extern "C" fn tlottie_render_with_options(inst: *mut Instance, frame: f32, width: u32, height: u32, antialias: u32, curve_tolerance: f32) -> *const u8 {
  // SAFETY: null maps to `None`; otherwise caller contract: a live, aligned instance with no
  // other user, so a unique `&mut` is valid for this call.
  let Some(inst) = (unsafe { inst.as_mut() }) else {
    return core::ptr::null_mut();
  };
  if !curve_tolerance.is_finite() || curve_tolerance <= 0.0 {
    return core::ptr::null_mut();
  }
  let Ok(px) = crate::renderer::frame::budget::canvas_size(width, height) else {
    return core::ptr::null_mut();
  };
  if px.checked_mul(4).is_none() {
    return core::ptr::null_mut();
  }
  // Resize-only: render() fully overwrites all px pixels, so re-zeroing
  // an already-sized buffer is pure memset waste (profiled ~1MB/frame).
  if inst.premultiplied_rgba.len() != px {
    inst.premultiplied_rgba.clear();
    if inst.premultiplied_rgba.try_reserve_exact(px).is_err() {
      return core::ptr::null_mut();
    }
    inst.premultiplied_rgba.resize(px, 0);
  }
  if inst
    .anim
    .render(
      frame,
      &mut inst.premultiplied_rgba,
      width,
      height,
      RenderOptions {
        antialias: antialias != 0,
        curve_tolerance,
        ..RenderOptions::default()
      },
    )
    .is_err()
  {
    return core::ptr::null_mut();
  }
  // On little-endian targets (including all wasm32), `u32` words packed as
  // `0xAABBGGRR` are already `[R, G, B, A]` in memory. Un-premultiplying in
  // place avoids allocating/zeroing a second `width*height*4` buffer and skips
  // all-zero/all-opaque cache lines with zero memory writes.
  #[cfg(target_endian = "little")]
  {
    crate::pixel::premultiplied_rgba_to_straight_in_place(&mut inst.premultiplied_rgba);
    inst.premultiplied_rgba.as_ptr().cast::<u8>()
  }
  #[cfg(not(target_endian = "little"))]
  {
    let Some(bytes) = px.checked_mul(4) else {
      return core::ptr::null_mut();
    };
    if inst.rgba.len() != bytes {
      inst.rgba.clear();
      if inst.rgba.try_reserve_exact(bytes).is_err() {
        return core::ptr::null_mut();
      }
      inst.rgba.resize(bytes, 0);
    }
    crate::pixel::premultiplied_rgba_to_straight_slice(&inst.premultiplied_rgba, &mut inst.rgba);
    inst.rgba.as_ptr()
  }
}

/// Renders directly into a `width * height` Alpha8 buffer owned by the
/// instance. The returned pointer remains valid until the next render call.
///
/// # Safety
/// `inst` must be null or a live instance from `tlottie_new` that is not being
/// used by another call.
#[no_mangle]
pub unsafe extern "C" fn tlottie_render_alpha8(inst: *mut Instance, frame: f32, width: u32, height: u32, antialias: u32) -> *const u8 {
  // SAFETY: this function has the same instance contract as the extended API.
  unsafe { tlottie_render_alpha8_with_options(inst, frame, width, height, antialias, RenderOptions::default().curve_tolerance) }
}

/// Like [`tlottie_render_alpha8`], with an explicit curve tolerance.
///
/// # Safety
/// `inst` must be null or a live instance from `tlottie_new` that is not being
/// used by another call.
#[no_mangle]
pub unsafe extern "C" fn tlottie_render_alpha8_with_options(inst: *mut Instance, frame: f32, width: u32, height: u32, antialias: u32, curve_tolerance: f32) -> *const u8 {
  // SAFETY: null maps to `None`; otherwise caller contract: a live, aligned instance with no
  // other user, so a unique `&mut` is valid for this call.
  let Some(inst) = (unsafe { inst.as_mut() }) else {
    return core::ptr::null();
  };
  if render_alpha8(inst, frame, width, height, antialias, curve_tolerance).is_none() {
    return core::ptr::null();
  }
  inst.alpha8.as_ptr()
}

/// Renders Alpha8 and expands it into straight-alpha RGBA8 using the constant
/// RGB color encoded as `0x00RRGGBB`. The returned instance-owned buffer has
/// `width * height * 4` bytes and is overwritten by the next render call.
///
/// # Safety
/// `inst` must be null or a live instance from `tlottie_new` that is not being
/// used by another call.
#[no_mangle]
pub unsafe extern "C" fn tlottie_render_alpha8_color(inst: *mut Instance, frame: f32, width: u32, height: u32, antialias: u32, color: u32) -> *const u8 {
  // SAFETY: this function has the same instance contract as the extended API.
  unsafe { tlottie_render_alpha8_color_with_options(inst, frame, width, height, antialias, color, RenderOptions::default().curve_tolerance) }
}

/// Like [`tlottie_render_alpha8_color`], with an explicit curve tolerance.
///
/// # Safety
/// `inst` must be null or a live instance from `tlottie_new` that is not being
/// used by another call.
#[no_mangle]
pub unsafe extern "C" fn tlottie_render_alpha8_color_with_options(inst: *mut Instance, frame: f32, width: u32, height: u32, antialias: u32, color: u32, curve_tolerance: f32) -> *const u8 {
  // SAFETY: null maps to `None`; otherwise caller contract: a live, aligned instance with no
  // other user, so a unique `&mut` is valid for this call.
  let Some(inst) = (unsafe { inst.as_mut() }) else {
    return core::ptr::null();
  };
  let Some(px) = render_alpha8(inst, frame, width, height, antialias, curve_tolerance) else {
    return core::ptr::null();
  };
  let Some(bytes) = px.checked_mul(4) else {
    return core::ptr::null();
  };
  if inst.rgba.len() != bytes {
    inst.rgba.clear();
    if inst.rgba.try_reserve_exact(bytes).is_err() {
      return core::ptr::null();
    }
    inst.rgba.resize(bytes, 0);
  }
  crate::pixel::alpha8_to_rgba_slice(&inst.alpha8, &mut inst.rgba, color);
  inst.rgba.as_ptr()
}

fn render_alpha8(inst: &mut Instance, frame: f32, width: u32, height: u32, antialias: u32, curve_tolerance: f32) -> Option<usize> {
  if !curve_tolerance.is_finite() || curve_tolerance <= 0.0 {
    return None;
  }
  let px = crate::renderer::frame::budget::canvas_size(width, height).ok()?;
  if inst.alpha8.len() != px {
    inst.alpha8.clear();
    inst.alpha8.try_reserve_exact(px).ok()?;
    inst.alpha8.resize(px, 0);
  }
  if inst
    .anim
    .render_alpha8(
      frame,
      &mut inst.alpha8,
      width,
      height,
      RenderOptions {
        clear: true,
        antialias: antialias != 0,
        curve_tolerance,
        alpha_only: true,
      },
    )
    .is_err()
  {
    return None;
  }
  Some(px)
}
