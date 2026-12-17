//! tlottie — a Lottie evaluator with a CPU rendering backend.
//!
//! Core contracts:
//! - malformed input yields [`Error`] rather than intentionally panicking;
//! - **no I/O**: input is JSON bytes handed in by the host; external references
//!   in the JSON (fonts, image files) are never resolved;
//! - **single-threaded**: no internal threads, no global locks; instances are
//!   independent and the host owns all concurrency;
//! - the default CPU build has no mandatory third-party dependencies.

// Unsafe is denied by default. The isolated SIMD and opt-in FFI modules
// locally allow only the operations
// required at those boundaries. `deny` (not `forbid`) lets those modules opt
// in explicitly while keeping the rest of the crate safe by default.
// Unit tests always use the standard test harness even when exercising the
// opt-in no_std feature set. Production no_std artifacts stay genuinely so.
#![cfg_attr(all(not(feature = "std"), not(test)), no_std)]
#![deny(unsafe_code)]
#![deny(missing_docs)]

// Available in std builds too, so the rest of the crate can name `alloc`
// paths unconditionally and read identically in both configurations.
extern crate alloc;

#[cfg(all(not(feature = "std"), not(feature = "no-std")))]
compile_error!("building without `std` needs a hash map: enable the `no-std` feature (see the `compat` module)");

// A standalone C ABI artifact needs these; a Rust binary linking the crate
// brings its own.
#[cfg(all(not(feature = "std"), feature = "c-api", not(target_arch = "wasm32"), not(test)))]
mod no_std_runtime;

// wasm32-unknown-unknown has no host C allocator. Use the same dlmalloc
// implementation as Rust's standard library, backed directly by memory.grow.
#[cfg(all(not(feature = "std"), feature = "wasm", target_arch = "wasm32", not(test)))]
mod wasm_runtime;

#[cfg(any(not(feature = "std"), all(target_arch = "wasm32", target_os = "unknown"), test))]
mod cache_map;
mod compat;
#[cfg(all(test, feature = "cpu"))]
#[path = "tests/flood.rs"]
mod flood;
mod composition;
mod error;
mod math;
mod pixel;
mod renderer;

#[cfg(any(all(feature = "c-api", not(target_arch = "wasm32")), all(feature = "wasm", target_arch = "wasm32")))]
mod bindings;

// Transitional crate-local names keep the implementation readable while the
// physical layout reflects ownership. These are not part of the public API.
pub(crate) use composition::{json, limits, model, parse, property};
#[cfg(feature = "cpu")]
pub(crate) use renderer::cpu::{cells, raster, simd};
pub(crate) use renderer::frame::{geometry, stroke};

#[doc(hidden)]
#[cfg(feature = "cpu")]
pub mod internal {
  //! Unstable renderer-neutral frame commands.
  //!
  //! This module is not part of tlottie's stable API.

  pub use crate::renderer::frame::*;
}

pub use composition::options::{ChannelOrder, FitzModifier, LayerColorReplacement, ParseOptions, SourceColorReplacement};
pub use error::{Error, JsonErrorKind, Limit, Result};
pub use limits::Limits;
pub use model::Composition;
pub use renderer::options::RenderOptions;

impl Composition {
  /// Parses a Lottie composition from raw JSON bytes.
  ///
  /// Never panics; any malformed, truncated, or hostile input returns an
  /// [`Error`]. Resource consumption is bounded by `limits`.
  pub fn parse(json: &[u8], limits: &Limits) -> Result<Composition> {
    parse::parse_composition(json, limits, &ParseOptions::default())
  }

  /// Parses a Lottie composition and applies constructor-time customizations.
  ///
  /// Fitz and layer-name color replacements are folded into the immutable
  /// model once; rendering does not parse or match keypaths again.
  pub fn parse_with_options(json: &[u8], limits: &Limits, options: &ParseOptions) -> Result<Composition> {
    parse::parse_composition(json, limits, options)
  }
}

#[cfg(feature = "cpu")]
pub use renderer::cpu::CPURenderer;

/// Frees scratch memory cached across renderer instances (at most two
/// rasterizer accumulators of up to ~1 MiB each, kept so new renderers do not
/// page-fault fresh buffers on their first frame). Safe to call at any time
/// from any thread; later renderers simply allocate again.
#[cfg(feature = "cpu")]
pub fn release_cached_memory() {
  raster::release_cached_memory();
}

#[cfg(test)]
#[path = "tests/dos.rs"]
mod dos;

#[cfg(test)]
mod miri_corpus {
  //! Miri-only driver: renders one real Lottie file (path in TLOTTIE_MIRI_FILE) at small odd/even sizes.
  use crate::{CPURenderer, Composition, Limits, RenderOptions};
  #[test]
  #[ignore]
  fn render_one_file() {
    let Ok(path) = std::env::var("TLOTTIE_MIRI_FILE") else { return };
    let json = std::fs::read(&path).unwrap();
    let Ok(comp) = Composition::parse(&json, &Limits::default()) else { return };
    let n = comp.frame_count().max(1) as f32;
    let mut r = CPURenderer::new(comp);
    for &(w, h) in &[(24u32, 24u32), (37, 29)] {
      let mut px = vec![0u32; (w * h) as usize];
      for &f in &[0.0f32, n * 0.5] {
        let _ = r.render(f, &mut px, w, h, RenderOptions::default());
        let _ = r.render(f, &mut px, w, h, RenderOptions { antialias: false, clear: false, ..RenderOptions::default() });
      }
      let mut a = vec![0u8; (w * h) as usize];
      let _ = r.render_alpha8(n * 0.25, &mut a, w, h, RenderOptions::default());
    }
  }
}
