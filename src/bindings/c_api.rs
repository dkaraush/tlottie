//! Native C ABI for rendering into caller-owned premultiplied RGBA8 buffers.

#![allow(unsafe_code)]

use crate::{CPURenderer, ChannelOrder, Composition, FitzModifier, LayerColorReplacement, Limits, ParseOptions, RenderOptions, SourceColorReplacement};
use alloc::borrow::ToOwned;
use alloc::boxed::Box;
use alloc::vec::Vec;

/// One constructor-time layer-prefix color override.
#[repr(C)]
pub struct TLottieLayerColorReplacement {
  /// UTF-8 bytes for the layer-name prefix (without a trailing `**`).
  pub layer_name_prefix: *const u8,
  /// Number of bytes in `layer_name_prefix`.
  pub layer_name_prefix_len: usize,
  /// Straight-alpha color in `0xAARRGGBB` form.
  pub color: u32,
}

/// One constructor-time exact source-color replacement.
#[repr(C)]
pub struct TLottieColorReplacement {
  /// Source color in Android `0xAARRGGBB` form. The alpha byte is ignored.
  pub source_color: u32,
  /// Target color in Android `0xAARRGGBB` form. The animation's original alpha is preserved.
  pub target_color: u32,
}

/// Opaque renderer handle owned by C callers.
pub struct TLottieInstance {
  renderer: CPURenderer,
}

/// Parses Lottie JSON bytes and returns an animation handle, or null on error.
///
/// # Safety
/// `json_ptr..json_ptr+json_len` must be readable (one allocation) and not
/// mutated for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn tlottie_new(json_ptr: *const u8, json_len: usize) -> *mut TLottieInstance {
  // SAFETY: same JSON contract as ours; both replacement arrays are null with length 0,
  // which `tlottie_new_with_options` never dereferences.
  unsafe { tlottie_new_with_options(json_ptr, json_len, 0, core::ptr::null(), 0, core::ptr::null(), 0, 0) }
}

/// Parses Lottie JSON with a Fitz modifier and layer-prefix color overrides.
///
/// `fitz_modifier` is one of `TLOTTIE_FITZ_*`. Prefix strings are matched
/// directly against layer `nm` values and need no trailing `**`.
///
/// `channel_order` is one of `TLOTTIE_CHANNEL_*` and selects the byte order
/// of every pixel this instance renders. It is applied once here, so it costs
/// nothing per frame; color replacements are still given as `0xAARRGGBB`
/// regardless of the order chosen.
///
/// # Safety
/// For the duration of the call, none of these ranges may be mutated:
/// - `json_ptr..+json_len` must be readable (one allocation);
/// - if `replacements_len != 0`, `replacements_ptr` must point to `replacements_len`
///   initialized, readable `TLottieLayerColorReplacement`s, and each entry's
///   `layer_name_prefix..+layer_name_prefix_len` must be readable (when the length is non-zero);
/// - if `color_replacements_len != 0`, `color_replacements_ptr` must point to that many
///   readable `TLottieColorReplacement`s.
///
/// Null pointers, misalignment and byte sizes above `isize::MAX` are rejected (null return).
#[no_mangle]
pub unsafe extern "C" fn tlottie_new_with_options(
  json_ptr: *const u8,
  json_len: usize,
  fitz_modifier: u32,
  replacements_ptr: *const TLottieLayerColorReplacement,
  replacements_len: usize,
  color_replacements_ptr: *const TLottieColorReplacement,
  color_replacements_len: usize,
  channel_order: u32,
) -> *mut TLottieInstance {
  if json_ptr.is_null() {
    return core::ptr::null_mut();
  }
  let Some(fitz_modifier) = FitzModifier::from_u32(fitz_modifier) else {
    return core::ptr::null_mut();
  };
  let Some(channel_order) = ChannelOrder::from_u32(channel_order) else {
    return core::ptr::null_mut();
  };
  if json_len > isize::MAX as usize {
    return core::ptr::null_mut();
  }
  if replacements_len != 0
    && (replacements_ptr.is_null()
      || !replacements_ptr.is_aligned()
      || replacements_len.checked_mul(core::mem::size_of::<TLottieLayerColorReplacement>()).is_none_or(|b| b > isize::MAX as usize))
  {
    return core::ptr::null_mut();
  }
  if color_replacements_len != 0
    && (color_replacements_ptr.is_null()
      || !color_replacements_ptr.is_aligned()
      || color_replacements_len.checked_mul(core::mem::size_of::<TLottieColorReplacement>()).is_none_or(|b| b > isize::MAX as usize))
  {
    return core::ptr::null_mut();
  }
  // SAFETY: non-null (checked), `u8` needs no alignment, `json_len <= isize::MAX` (checked);
  // readability/immutability for the call is the caller contract.
  let json = unsafe { core::slice::from_raw_parts(json_ptr, json_len) };
  let raw_replacements = if replacements_len == 0 {
    &[]
  } else {
    // SAFETY: non-null, aligned, and `len * size_of <= isize::MAX` were checked above;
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
  let raw_color_replacements = if color_replacements_len == 0 {
    &[]
  } else {
    // SAFETY: non-null, aligned, and `len * size_of <= isize::MAX` were checked above;
    // readability of `color_replacements_len` entries is the caller contract.
    unsafe { core::slice::from_raw_parts(color_replacements_ptr, color_replacements_len) }
  };
  let mut source_color_replacements = Vec::new();
  if source_color_replacements.try_reserve_exact(raw_color_replacements.len()).is_err() {
    return core::ptr::null_mut();
  }
  for replacement in raw_color_replacements {
    source_color_replacements.push(SourceColorReplacement {
      source_color: replacement.source_color,
      target_color: replacement.target_color,
    });
  }
  let options = ParseOptions {
    fitz_modifier,
    layer_color_replacements,
    source_color_replacements,
    channel_order,
  };
  match Composition::parse_with_options(json, &Limits::default(), &options) {
    Ok(comp) => Box::into_raw(Box::new(TLottieInstance { renderer: CPURenderer::new(comp) })),
    Err(_) => core::ptr::null_mut(),
  }
}

/// Releases an animation handle.
///
/// # Safety
/// `anim` must be null or a handle returned by [`tlottie_new`] /
/// [`tlottie_new_with_options`] that has not already been dropped, and no other
/// call may be using it concurrently.
#[no_mangle]
pub unsafe extern "C" fn tlottie_drop(anim: *mut TLottieInstance) {
  if !anim.is_null() {
    // SAFETY: caller contract: `anim` came from `Box::into_raw` in `tlottie_new_with_options`
    // and is dropped at most once.
    drop(unsafe { Box::from_raw(anim) });
  }
}

/// Frees scratch memory cached across animation handles (see
/// `tlottie::release_cached_memory`). Thread-safe; may be called at any time.
#[no_mangle]
pub extern "C" fn tlottie_release_cached_memory() {
  crate::release_cached_memory();
}

/// Returns the source composition width, or zero for null handles.
///
/// # Safety
/// `anim` must be null or a live handle returned by [`tlottie_new`] that is not
/// being mutated (rendered/dropped) concurrently.
#[no_mangle]
pub unsafe extern "C" fn tlottie_width(anim: *const TLottieInstance) -> u32 {
  // SAFETY: null maps to `None`; otherwise caller contract: a live, aligned handle with no
  // concurrent `&mut` user.
  unsafe { anim.as_ref() }.map_or(0, |a| a.renderer.composition().width)
}

/// Returns the source composition height, or zero for null handles.
///
/// # Safety
/// `anim` must be null or a live handle returned by [`tlottie_new`] that is not
/// being mutated (rendered/dropped) concurrently.
#[no_mangle]
pub unsafe extern "C" fn tlottie_height(anim: *const TLottieInstance) -> u32 {
  // SAFETY: null maps to `None`; otherwise caller contract: a live, aligned handle with no
  // concurrent `&mut` user.
  unsafe { anim.as_ref() }.map_or(0, |a| a.renderer.composition().height)
}

/// Returns the source frame rate, or zero for null handles.
///
/// # Safety
/// `anim` must be null or a live handle returned by [`tlottie_new`] that is not
/// being mutated (rendered/dropped) concurrently.
#[no_mangle]
pub unsafe extern "C" fn tlottie_frame_rate(anim: *const TLottieInstance) -> f32 {
  // SAFETY: null maps to `None`; otherwise caller contract: a live, aligned handle with no
  // concurrent `&mut` user.
  unsafe { anim.as_ref() }.map_or(0.0, |a| a.renderer.composition().frame_rate)
}

/// Returns the source frame count, or zero for null handles.
///
/// # Safety
/// `anim` must be null or a live handle returned by [`tlottie_new`] that is not
/// being mutated (rendered/dropped) concurrently.
#[no_mangle]
pub unsafe extern "C" fn tlottie_frame_count(anim: *const TLottieInstance) -> u32 {
  // SAFETY: null maps to `None`; otherwise caller contract: a live, aligned handle with no
  // concurrent `&mut` user.
  unsafe { anim.as_ref() }.map_or(0, |a| a.renderer.composition().frame_count())
}

/// Renders one frame into caller-owned premultiplied RGBA8 pixels. Each word
/// is `0xAABBGGRR`, giving `[R, G, B, A]` bytes on little-endian targets.
///
/// Returns 0 on success and a negative value on error:
/// - -1: null handle or buffer
/// - -2: `out_len` is too small or dimensions overflow
/// - -3: render failed
///
/// # Safety
/// `anim` must be null or a live handle returned by [`tlottie_new`] with no
/// concurrent call on the same handle. `out` must be null or point to at least
/// `out_len` writable `u32`s that do not overlap the handle and are not accessed by
/// anyone else during the call.
#[no_mangle]
pub unsafe extern "C" fn tlottie_render(anim: *mut TLottieInstance, frame: f32, width: u32, height: u32, out: *mut u32, out_len: usize, antialias: u32) -> i32 {
  // SAFETY: this function has the same pointer contract as the extended API.
  unsafe { tlottie_render_with_options(anim, frame, width, height, out, out_len, antialias, RenderOptions::default().curve_tolerance, 1) }
}

/// Renders one frame with an explicit device-space curve tolerance.
///
/// `curve_tolerance` is the maximum curve-flattening error in pixels. Smaller
/// positive values improve geometric accuracy at a performance cost. When
/// `clear` is zero, the animation is composited over the existing
/// premultiplied pixels; nonzero preserves the default clear-first behavior.
/// Returns -1 when the tolerance is non-finite or not positive; other status
/// codes and safety requirements are identical to [`tlottie_render`].
///
/// # Safety
/// Same as [`tlottie_render`]: `anim` null or live and not used concurrently;
/// `out` null or valid for `out_len` exclusive `u32` writes, disjoint from the handle.
#[no_mangle]
pub unsafe extern "C" fn tlottie_render_with_options(
  anim: *mut TLottieInstance,
  frame: f32,
  width: u32,
  height: u32,
  out: *mut u32,
  out_len: usize,
  antialias: u32,
  curve_tolerance: f32,
  clear: u32,
) -> i32 {
  // SAFETY: null maps to `None`; otherwise caller contract: a live, aligned handle that no
  // other call uses concurrently, so a unique `&mut` is valid for this call.
  let Some(anim) = (unsafe { anim.as_mut() }) else {
    return -1;
  };
  if out.is_null() || !out.is_aligned() || !curve_tolerance.is_finite() || curve_tolerance <= 0.0 {
    return -1;
  }
  let Some(px) = (width as usize).checked_mul(height as usize) else {
    return -2;
  };
  if out_len < px || px.checked_mul(core::mem::size_of::<u32>()).is_none_or(|b| b > isize::MAX as usize) {
    return -2;
  }
  // SAFETY: non-null and aligned (checked), `px <= out_len` (caller: `out_len` writable `u32`s)
  // and `px * 4 <= isize::MAX` (checked); exclusivity/disjointness is the caller contract.
  let pixels = unsafe { core::slice::from_raw_parts_mut(out, px) };
  match anim.renderer.render(
    frame,
    pixels,
    width,
    height,
    RenderOptions {
      clear: clear != 0,
      antialias: antialias != 0,
      curve_tolerance,
      ..RenderOptions::default()
    },
  ) {
    Ok(()) => 0,
    Err(_) => -3,
  }
}

/// Renders one frame directly into `width * height` Alpha8 pixels.
///
/// # Safety
/// `anim` must be null or a live handle returned by [`tlottie_new`] with no
/// concurrent call on the same handle. `out` must be null or point to at least
/// `out_len` writable bytes that do not overlap the handle and are not accessed
/// by anyone else during the call.
#[no_mangle]
pub unsafe extern "C" fn tlottie_render_alpha8(anim: *mut TLottieInstance, frame: f32, width: u32, height: u32, out: *mut u8, out_len: usize, antialias: u32) -> i32 {
  // SAFETY: this function has the same pointer contract as the extended API.
  unsafe { tlottie_render_alpha8_with_options(anim, frame, width, height, out, out_len, antialias, RenderOptions::default().curve_tolerance, 1) }
}

/// Renders directly into Alpha8 with an explicit curve tolerance. A zero
/// `clear` composites alpha over the existing values.
///
/// # Safety
/// The pointer requirements are identical to [`tlottie_render_alpha8`].
#[no_mangle]
pub unsafe extern "C" fn tlottie_render_alpha8_with_options(
  anim: *mut TLottieInstance,
  frame: f32,
  width: u32,
  height: u32,
  out: *mut u8,
  out_len: usize,
  antialias: u32,
  curve_tolerance: f32,
  clear: u32,
) -> i32 {
  // SAFETY: null maps to `None`; otherwise caller contract: a live, aligned handle that no
  // other call uses concurrently, so a unique `&mut` is valid for this call.
  let Some(anim) = (unsafe { anim.as_mut() }) else {
    return -1;
  };
  if out.is_null() || !out.is_aligned() || !curve_tolerance.is_finite() || curve_tolerance <= 0.0 {
    return -1;
  }
  let Some(px) = (width as usize).checked_mul(height as usize) else {
    return -2;
  };
  if out_len < px || px.checked_mul(core::mem::size_of::<u32>()).is_none_or(|b| b > isize::MAX as usize) {
    return -2;
  }
  // SAFETY: non-null (checked), `u8` needs no alignment, `px <= out_len` (caller: `out_len`
  // writable bytes), `px <= px * 4 <= isize::MAX` (checked); exclusivity is the caller contract.
  let alpha = unsafe { core::slice::from_raw_parts_mut(out, px) };
  match anim.renderer.render_alpha8(
    frame,
    alpha,
    width,
    height,
    RenderOptions {
      clear: clear != 0,
      antialias: antialias != 0,
      curve_tolerance,
      alpha_only: true,
    },
  ) {
    Ok(()) => 0,
    Err(_) => -3,
  }
}
