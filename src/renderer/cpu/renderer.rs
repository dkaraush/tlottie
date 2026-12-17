//! Public CPU renderer entry points.

use crate::{Composition, Result};
use alloc::vec::Vec;

use super::executor::RenderScratch;

/// Largest static frame kept as a full copy (128x128 pixels).
///
/// The copy is written during frame 0, and in a fresh process every 4 KB page
/// of it is a page fault (~4 us on phone cores), while capture is a memcpy of
/// the whole frame: at 320-720 px that made frame 0 slower than rlottie. Above
/// this size frame 0 renders like an animated frame (walker replay/job caches
/// on), and later frames take the cached render path, which on phones is as
/// fast as or faster than a full-frame memcpy at those sizes. Small canvases
/// keep the copy: there a memcpy replay is ~2x faster than the cached path and
/// the copy costs only a few pages.
const STATIC_BITMAP_CACHE_BYTES: usize = 128 * 128 * 4;

/// Larger static frames (up to this size) are copied on the second render,
/// from the cached path's output, so frame 0 pays neither the copy nor its
/// page faults while frames 2+ still replay with one memcpy.
const STATIC_BITMAP_DEFERRED_BYTES: usize = 4 * 1024 * 1024;

/// Stateful CPU renderer for a parsed [`Composition`].
///
/// The composition is immutable and shareable while this renderer owns the
/// reusable raster buffers, mask planes, and gradient tables needed between
/// frames. Rendering is synchronous and single-threaded by design.
pub struct CPURenderer {
  pub(super) comp: alloc::sync::Arc<Composition>,
  pub(super) walker: crate::renderer::frame::FrameWalker,
  pub(super) state: RenderScratch,
  pub(super) bitmap: Option<core::ptr::NonNull<[u32]>>,
  pub(super) width: usize,
  pub(super) height: usize,
  pub(super) antialias: bool,
  pub(super) alpha_only: bool,
  pub(super) bitmap_dirty: bool,
  pub(super) solid_repeat: super::backend::SolidRepeat,
  pub(super) surfaces: Vec<super::mapped_surface::Surface>,
  pub(super) surface_dirty: Vec<super::executor::DirtyBox>,
  pub(super) surface_rows: Vec<Vec<super::executor::RowBounds>>,
  pub(super) row_bounds_pool: Vec<Vec<super::executor::RowBounds>>,
  pub(super) mask_accumulator: Option<Vec<u8>>,
  pub(super) alpha_fallback: Vec<u32>,
  /// Final bitmap for a composition proven static by the parser. Repeated
  /// renders are common for players and benchmarks even when frame_count is
  /// one; replaying the complete shape tree in that case only burns CPU.
  static_bitmap: Option<StaticBitmap>,
  /// Size and options of the last static frame rendered without a copy; the
  /// next identical request captures one.
  static_pending: Option<(u32, u32, crate::RenderOptions)>,
  model_validated: bool,
}

/// Full copy of a static frame. Replay is a single `memcpy`: on the phone
/// class a plain copy beats any span/zero-fill scheme (per-row fills and
/// copies were measured up to 2x slower at 720px), and capturing it is one
/// `memcpy` of the frame just rendered.
struct StaticBitmap {
  width: u32,
  height: u32,
  options: crate::RenderOptions,
  pixels: Vec<u32>,
}

impl StaticBitmap {
  /// Copies `frame` (`width * height` pixels) when it fits in
  /// `STATIC_BITMAP_DEFERRED_BYTES`.
  fn capture(frame: &[u32], width: u32, height: u32, options: crate::RenderOptions) -> Option<Self> {
    if frame.len() != (width as usize).checked_mul(height as usize)? || frame.len() > STATIC_BITMAP_DEFERRED_BYTES / 4 {
      return None;
    }
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(frame.len()).ok()?;
    pixels.extend_from_slice(frame);
    Some(Self { width, height, options, pixels })
  }

  /// Writes every pixel of the cached frame into `target` (exactly
  /// `width * height` pixels); false means the caller must render instead.
  fn replay(&self, target: &mut [u32]) -> bool {
    if self.pixels.len() != target.len() {
      return false;
    }
    target.copy_from_slice(&self.pixels);
    true
  }
}

impl CPURenderer {
  /// Test hook: whether the coverage cache holds `key`.
  #[cfg(test)]
  pub(crate) fn test_cov_contains(&self, key: u128) -> bool {
    self.state.cov_cache.contains(key)
  }

  /// Creates a CPU renderer owning its composition.
  pub fn new(comp: Composition) -> Self {
    Self {
      comp: alloc::sync::Arc::new(comp),
      walker: Default::default(),
      state: RenderScratch::default(),
      bitmap: None,
      width: 0,
      height: 0,
      antialias: true,
      alpha_only: false,
      bitmap_dirty: false,
      solid_repeat: Default::default(),
      surfaces: Vec::new(),
      surface_dirty: Vec::new(),
      surface_rows: Vec::new(),
      row_bounds_pool: Vec::new(),
      mask_accumulator: None,
      alpha_fallback: Vec::new(),
      static_bitmap: None,
      static_pending: None,
      model_validated: false,
    }
  }

  /// Creates a CPU renderer over a shared composition.
  pub fn from_shared(comp: alloc::sync::Arc<Composition>) -> Self {
    Self {
      comp,
      walker: Default::default(),
      state: RenderScratch::default(),
      bitmap: None,
      width: 0,
      height: 0,
      antialias: true,
      alpha_only: false,
      bitmap_dirty: false,
      solid_repeat: Default::default(),
      surfaces: Vec::new(),
      surface_dirty: Vec::new(),
      surface_rows: Vec::new(),
      row_bounds_pool: Vec::new(),
      mask_accumulator: None,
      alpha_fallback: Vec::new(),
      static_bitmap: None,
      static_pending: None,
      model_validated: false,
    }
  }

  /// Returns the underlying composition.
  pub fn composition(&self) -> &Composition {
    &self.comp
  }

  /// Renders a frame with explicit [`crate::RenderOptions`].
  ///
  /// Resource limits can interrupt a frame with [`crate::Error::LimitExceeded`].
  /// Discard the partially rendered output on error; the renderer remains usable.
  pub fn render(&mut self, frame: f32, pixels: &mut [u32], width: u32, height: u32, options: crate::RenderOptions) -> Result<()> {
    crate::renderer::frame::budget::canvas_size(width, height)?;
    if !self.model_validated {
      crate::renderer::frame::budget::validate_model(&self.comp)?;
      self.model_validated = true;
    }
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let cacheable = options.clear && self.comp.is_static();
    if cacheable {
      if let Some(cached) = &self.static_bitmap {
        if cached.width == width && cached.height == height && cached.options == options {
          let Some(target) = pixels.get_mut(..pixel_count) else {
            return Err(crate::Error::InvalidLottie {
              offset: 0,
              what: "pixel buffer too small",
            });
          };
          if cached.replay(target) {
            return Ok(());
          }
        }
      }
    }
    // When the full copy fits, this frame is retained and the walker's
    // cross-frame caches would never be read again. The coverage cache stays
    // on: its capture and in-frame hits select raster paths, so skipping it
    // would change pixels. Larger static frames keep the caches and are
    // re-rendered from them instead.
    let store = cacheable && pixel_count.saturating_mul(core::mem::size_of::<u32>()) <= STATIC_BITMAP_CACHE_BYTES;
    let bypass = store;
    let composition = alloc::sync::Arc::clone(&self.comp);
    let mut walker = core::mem::take(&mut self.walker);
    walker.bypass = bypass;
    let result = self.with_bitmap(pixels, width, height, options, |renderer| {
      walker.render_validated(&composition, frame, width, height, options, renderer)
    });
    self.walker = walker;
    if result.is_err() {
      self.walker = Default::default();
      self.state = Default::default();
      self.static_bitmap = None;
      self.row_bounds_pool.clear();
    }
    self.walker.bypass = false;
    if result.is_ok() && cacheable {
      // Caching is optional; the frame has already rendered.
      // Stored straight from this frame's output, so every replay repeats
      // exactly this frame and no second render is needed.
      self.static_bitmap = None;
      let key = (width, height, options);
      let deferred = pixel_count.saturating_mul(core::mem::size_of::<u32>()) <= STATIC_BITMAP_DEFERRED_BYTES;
      if store || (deferred && self.static_pending == Some(key)) {
        self.static_pending = None;
        self.static_bitmap = pixels.get(..pixel_count).and_then(|frame| StaticBitmap::capture(frame, width, height, options));
      } else {
        self.static_pending = deferred.then_some(key);
      }
    } else {
      self.static_pending = None;
    }
    result
  }

  /// Renders a frame directly into a one-byte-per-pixel alpha mask.
  /// Discard the output on error, as with [`Self::render`].
  pub fn render_alpha8(&mut self, frame: f32, alpha: &mut [u8], width: u32, height: u32, mut options: crate::RenderOptions) -> Result<()> {
    crate::renderer::frame::budget::canvas_size(width, height)?;
    if !self.model_validated {
      crate::renderer::frame::budget::validate_model(&self.comp)?;
      self.model_validated = true;
    }
    let limits = crate::Limits::default();
    if width == 0 || height == 0 || width > limits.max_dimension || height > limits.max_dimension {
      return Err(crate::Error::InvalidLottie {
        offset: 0,
        what: "render size out of range",
      });
    }
    let Some(pixel_count) = (width as usize).checked_mul(height as usize) else {
      return Err(crate::Error::InvalidLottie {
        offset: 0,
        what: "render size overflow",
      });
    };
    let Some(target) = alpha.get_mut(..pixel_count) else {
      return Err(crate::Error::InvalidLottie {
        offset: 0,
        what: "alpha buffer too small",
      });
    };
    // Luma mattes depend on source RGB, so they are the one case that cannot
    // be evaluated by an alpha-only backend. Keep a reusable RGBA fallback
    // for those uncommon compositions; ordinary Alpha8 rendering never
    // allocates or converts a color bitmap.
    if composition_uses_luma_matte(&self.comp) {
      let mut color = core::mem::take(&mut self.alpha_fallback);
      if color.try_reserve(pixel_count.saturating_sub(color.len())).is_err() {
        return Err(crate::Error::LimitExceeded(crate::Limit::RenderMemory));
      }
      color.resize(pixel_count, 0);
      options.alpha_only = false;
      let result = self.render(frame, &mut color, width, height, options);
      if result.is_ok() {
        for (out, &pixel) in target.iter_mut().zip(&color) {
          *out = (pixel >> 24) as u8;
        }
      }
      self.alpha_fallback = color;
      return result;
    }
    options.alpha_only = true;
    self.state.cov_cache.set_budget_for_canvas(width as usize, height as usize);
    self.state.cov_cache.frame_tick();
    let composition = alloc::sync::Arc::clone(&self.comp);
    let mut walker = core::mem::take(&mut self.walker);
    let mut backend = super::alpha_backend::Alpha8Renderer::new(target, width as usize, height as usize, options.antialias, options.clear, &mut self.state);
    let result = walker.render_validated(&composition, frame, width, height, options, &mut backend);
    backend.finish();
    self.walker = walker;
    if result.is_err() {
      self.walker = Default::default();
      self.state = Default::default();
      self.static_bitmap = None;
      self.row_bounds_pool.clear();
    }
    result
  }
}

fn composition_uses_luma_matte(composition: &Composition) -> bool {
  composition
    .layers
    .iter()
    .chain(composition.assets.iter().flat_map(|asset| asset.layers.iter()))
    .any(|layer| matches!(layer.matte, Some(3 | 4)))
}

#[cfg(test)]
mod static_bitmap_tests {
  use super::StaticBitmap;

  #[test]
  fn static_bitmap_round_trips() {
    let (w, h) = (7u32, 5u32);
    let n = (w * h) as usize;
    let sparse: Vec<u32> = (0..n as u32).map(|i| if (8..12).contains(&i) || i == 22 || i == 24 { i + 1 } else { 0 }).collect();
    let full: Vec<u32> = (0..n as u32).map(|i| i + 1).collect();
    for frame in [vec![0; n], sparse, full] {
      let cached = StaticBitmap::capture(&frame, w, h, Default::default()).unwrap();
      assert_eq!(cached.pixels.len(), n);
      let mut target = vec![0xdead_beef; n];
      assert!(cached.replay(&mut target));
      assert_eq!(target, frame);
    }
    let cached = StaticBitmap::capture(&vec![1; n], w, h, Default::default()).unwrap();
    assert!(!cached.replay(&mut [0; 3]));
    assert!(StaticBitmap::capture(&vec![1; n - 1], w, h, Default::default()).is_none());
    assert!(StaticBitmap::capture(&vec![0; 1025 * 1024], 1025, 1024, Default::default()).is_none());
  }

  #[test]
  fn static_frames_replay_the_first_frame() {
    let json = br#"{"v":"5.7.4","fr":30,"ip":0,"op":30,"w":64,"h":64,"layers":[{"ty":4,"ip":0,"op":30,"st":0,"ks":{"o":{"a":0,"k":100},"r":{"a":0,"k":0},"p":{"a":0,"k":[32,32,0]},"a":{"a":0,"k":[0,0,0]},"s":{"a":0,"k":[100,100,100]}},"shapes":[{"ty":"gr","it":[{"ty":"el","p":{"a":0,"k":[0,0]},"s":{"a":0,"k":[37,23]}},{"ty":"fl","c":{"a":0,"k":[0.2,0.5,0.9,1]},"o":{"a":0,"k":80}},{"ty":"tr","p":{"a":0,"k":[0,0]},"a":{"a":0,"k":[0,0]},"s":{"a":0,"k":[100,100]},"r":{"a":0,"k":15},"o":{"a":0,"k":100}}]}]}]}"#;
    for size in [64u32, 128, 129, 300, 1100] {
      let comp = crate::Composition::parse(json, &Default::default()).unwrap();
      assert!(comp.is_static());
      let n = (size * size) as usize;
      let mut renderer = crate::CPURenderer::new(comp);
      let mut first = vec![0; n];
      renderer.render(0.0, &mut first, size, size, Default::default()).unwrap();
      assert!(first.iter().any(|&p| p != 0));
      assert_eq!(renderer.static_bitmap.is_some(), n * 4 <= super::STATIC_BITMAP_CACHE_BYTES);
      assert_eq!(renderer.static_pending.is_some(), n * 4 > super::STATIC_BITMAP_CACHE_BYTES && n * 4 <= super::STATIC_BITMAP_DEFERRED_BYTES);
      for frame in 1..4 {
        let mut again = vec![0x1234_5678; n];
        renderer.render(frame as f32, &mut again, size, size, Default::default()).unwrap();
        assert_eq!(again, first);
        assert_eq!(renderer.static_bitmap.is_some(), n * 4 <= super::STATIC_BITMAP_DEFERRED_BYTES);
      }
    }
  }
}
