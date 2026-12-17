#![allow(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

const MAP_THRESHOLD: usize = 1 << 20;

pub(super) struct Accumulator {
  storage: Storage,
}

enum Storage {
  Heap(Vec<f32>),
  #[cfg(all(target_pointer_width = "64", any(target_os = "macos", target_os = "ios", target_os = "linux", target_os = "android", target_os = "freebsd")))]
  Mapped {
    ptr: core::ptr::NonNull<f32>,
    len: usize,
  },
}

impl Accumulator {
  pub(super) fn new_zeroed(len: usize) -> Self {
    if let Some(value) = pool::take(len) {
      return value;
    }
    let mut value = Self::empty();
    value.resize_zeroed(len);
    value
  }

  /// Zero-length accumulator (no allocation).
  pub(super) const fn empty() -> Self {
    Self { storage: Storage::Heap(Vec::new()) }
  }

  /// Offers this all-zero buffer to the process-wide pool so the next renderer
  /// instance reuses its already-faulted pages; frees it if the pool is full or
  /// the buffer exceeds [`pool::MAX_BYTES`]. Caller must guarantee every element
  /// is zero (the rasterizer's reset state).
  pub(super) fn recycle(self) {
    pool::offer(self);
  }

  #[allow(dead_code)]
  pub(super) fn is_all_zero(&mut self) -> bool {
    let len = self.len();
    self.get_mut(0..len).is_some_and(|v| v.iter().all(|x| x.to_bits() == 0))
  }

  pub(super) fn len(&self) -> usize {
    match &self.storage {
      Storage::Heap(values) => values.len(),
      #[cfg(all(target_pointer_width = "64", any(target_os = "macos", target_os = "ios", target_os = "linux", target_os = "android", target_os = "freebsd")))]
      Storage::Mapped { len, .. } => *len,
    }
  }

  pub(super) fn resize_zeroed(&mut self, len: usize) {
    if self.len() >= len {
      return;
    }
    #[cfg(all(target_pointer_width = "64", any(target_os = "macos", target_os = "ios", target_os = "linux", target_os = "android", target_os = "freebsd")))]
    if len.saturating_mul(core::mem::size_of::<f32>()) >= MAP_THRESHOLD {
      if let Some(storage) = map_zeroed(len) {
        self.storage = storage;
        return;
      }
    }
    self.storage = Storage::Heap(vec![0.0; len]);
  }

  pub(super) fn get_mut(&mut self, range: Range<usize>) -> Option<&mut [f32]> {
    match &mut self.storage {
      Storage::Heap(values) => values.get_mut(range),
      #[cfg(all(target_pointer_width = "64", any(target_os = "macos", target_os = "ios", target_os = "linux", target_os = "android", target_os = "freebsd")))]
      Storage::Mapped { ptr, len } => {
        // SAFETY: mapped storage owns a writable region of `len` f32s until
        // Drop; the returned slice is tied to this exclusive borrow.
        unsafe { core::slice::from_raw_parts_mut(ptr.as_ptr(), *len) }.get_mut(range)
      }
    }
  }

  /// Views the first `len_i16` elements of the backing buffer as `&mut [i16]`.
  /// Uses only half the virtual/physical pages of the `f32` view with zero extra
  /// allocation. Caller must ensure touched slots are zeroed before switching
  /// between `f32` and `i16` views.
  pub(super) fn get_mut_i16(&mut self, len_i16: usize) -> Option<&mut [i16]> {
    let need_f32 = len_i16.div_ceil(2);
    let f32s = self.get_mut(0..need_f32)?;
    // SAFETY: `f32` is 4-byte aligned (`>= align_of::<i16>()`), `f32s.len() * 2 >= len_i16`,
    // every bit pattern is a valid `i16`, and the slice is tied to `&mut self`.
    Some(unsafe { core::slice::from_raw_parts_mut(f32s.as_mut_ptr().cast::<i16>(), len_i16) })
  }
}

#[cfg(all(target_pointer_width = "64", any(target_os = "macos", target_os = "ios", target_os = "linux", target_os = "android", target_os = "freebsd")))]
fn map_zeroed(len: usize) -> Option<Storage> {
  use core::ffi::c_void;

  unsafe extern "C" {
    fn mmap(address: *mut c_void, length: usize, protection: i32, flags: i32, fd: i32, offset: isize) -> *mut c_void;
  }

  const PROT_READ: i32 = 1;
  const PROT_WRITE: i32 = 2;
  const MAP_PRIVATE: i32 = 2;
  #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
  const MAP_ANONYMOUS: i32 = 0x1000;
  #[cfg(any(target_os = "linux", target_os = "android"))]
  const MAP_ANONYMOUS: i32 = 0x20;

  let bytes = len.checked_mul(core::mem::size_of::<f32>())?;
  if bytes > isize::MAX as usize {
    return None;
  }
  // SAFETY: anonymous private mapping, no file descriptor, writable bytes.
  let raw = unsafe { mmap(core::ptr::null_mut(), bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) };
  if raw as isize == -1 {
    return None;
  }
  core::ptr::NonNull::new(raw.cast::<f32>()).map(|ptr| Storage::Mapped { ptr, len })
}

impl Drop for Storage {
  fn drop(&mut self) {
    #[cfg(all(target_pointer_width = "64", any(target_os = "macos", target_os = "ios", target_os = "linux", target_os = "android", target_os = "freebsd")))]
    if let Storage::Mapped { ptr, len } = self {
      use core::ffi::c_void;
      unsafe extern "C" {
        fn munmap(address: *mut c_void, length: usize) -> i32;
      }
      let bytes = len.saturating_mul(core::mem::size_of::<f32>());
      // SAFETY: this exact region was returned by mmap and remains owned.
      let _ = unsafe { munmap(ptr.as_ptr().cast::<c_void>(), bytes) };
    }
  }
}

/// Process-wide, lock-free pool of zeroed accumulator buffers shared by all
/// renderer instances.
///
/// A fresh renderer would otherwise allocate its accumulator anew; the
/// allocator (jemalloc/scudo on Android) returns freed pages to the OS, so every
/// new instance page-faults the whole touched extent again on frame 0. Reusing
/// the previous instance's buffer keeps those pages resident.
///
/// Ownership is transferred exclusively through atomic `swap`/`compare_exchange`
/// of a `Box<Accumulator>` pointer, so at any time each pooled buffer is owned by
/// exactly one party (a slot or one thread) and never aliased.
mod pool {
  use super::Accumulator;
  use alloc::boxed::Box;

  /// Largest buffer kept: one 512x512 canvas accumulator (`(513 * 512 + 1)` f32s).
  /// At most `SLOTS * MAX_BYTES` (~2.1 MB virtual; only previously touched pages
  /// are resident) stays alive after every renderer is dropped.
  pub(super) const MAX_BYTES: usize = (513 * 512 + 1) * core::mem::size_of::<f32>();

  #[cfg(target_has_atomic = "ptr")]
  const SLOTS: usize = 2;

  #[cfg(target_has_atomic = "ptr")]
  static POOL: [core::sync::atomic::AtomicPtr<Accumulator>; SLOTS] =
    [const { core::sync::atomic::AtomicPtr::new(core::ptr::null_mut()) }; SLOTS];

  /// Takes a pooled buffer with at least `len` elements, if any.
  #[cfg(target_has_atomic = "ptr")]
  pub(super) fn take(len: usize) -> Option<Accumulator> {
    use core::sync::atomic::Ordering;
    if len.saturating_mul(core::mem::size_of::<f32>()) > MAX_BYTES {
      return None;
    }
    for slot in &POOL {
      // Cheap pre-check avoids a read-modify-write on empty slots.
      if slot.load(Ordering::Relaxed).is_null() {
        continue;
      }
      // `Acquire` pairs with the `Release` in `offer`: the zeroed contents
      // written by the offering thread are visible here.
      let raw = slot.swap(core::ptr::null_mut(), Ordering::Acquire);
      if raw.is_null() {
        continue;
      }
      // SAFETY: non-null slot values are only ever produced by `Box::into_raw`
      // in `offer`; the `swap` moved the sole copy of the pointer out of the
      // slot, so this thread is now its unique owner and reconstructs the Box
      // exactly once.
      let acc = *unsafe { Box::from_raw(raw) };
      if acc.len() >= len {
        return Some(acc);
      }
      // Too small for this canvas: keep it for a smaller one (or free it).
      offer(acc);
    }
    None
  }

  /// Puts `acc` (all zero) into an empty slot or frees it.
  #[cfg(target_has_atomic = "ptr")]
  #[allow(unused_mut)]
  pub(super) fn offer(mut acc: Accumulator) {
    use core::sync::atomic::Ordering;
    let bytes = acc.len().saturating_mul(core::mem::size_of::<f32>());
    if bytes == 0 || bytes > MAX_BYTES {
      return;
    }
    debug_assert!(acc.is_all_zero(), "pooled accumulator must be all zero");
    let raw = Box::into_raw(Box::new(acc));
    for slot in &POOL {
      if slot.compare_exchange(core::ptr::null_mut(), raw, Ordering::Release, Ordering::Relaxed).is_ok() {
        return;
      }
    }
    // SAFETY: every CAS failed, so `raw` was never published; it is still the
    // unique pointer from `Box::into_raw` above and is reclaimed exactly once.
    drop(unsafe { Box::from_raw(raw) });
  }

  /// Frees every pooled buffer.
  #[cfg(target_has_atomic = "ptr")]
  pub(crate) fn release() {
    use core::sync::atomic::Ordering;
    for slot in &POOL {
      let raw = slot.swap(core::ptr::null_mut(), Ordering::Acquire);
      if !raw.is_null() {
        // SAFETY: as in `take`, the swap made this thread the unique owner of
        // a pointer produced by `Box::into_raw` in `offer`.
        drop(unsafe { Box::from_raw(raw) });
      }
    }
  }

  #[cfg(not(target_has_atomic = "ptr"))]
  pub(super) fn take(_len: usize) -> Option<Accumulator> {
    None
  }

  #[cfg(not(target_has_atomic = "ptr"))]
  pub(super) fn offer(_acc: Accumulator) {}

  #[cfg(not(target_has_atomic = "ptr"))]
  pub(crate) fn release() {}
}

/// Frees the accumulator buffers cached across renderer instances.
pub(crate) fn release_cached_memory() {
  pool::release();
}

// SAFETY: the only non-`Send` field is `Storage::Mapped`'s `NonNull<f32>`, which is the
// sole owner of a private anonymous mapping (never shared or aliased; every access goes
// through `&mut self`, and `munmap` runs exactly once in `Drop`). mmap/munmap have no
// thread affinity, so transferring ownership to another thread is sound. `Sync` is not
// implemented.
unsafe impl Send for Accumulator {}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn large_mapping_is_zeroed_and_writable() {
    let mut accumulator = Accumulator::new_zeroed(300_000);
    assert_eq!(accumulator.len(), 300_000);
    let values = accumulator.get_mut(0..300_000).expect("full mapped range");
    assert_eq!(values[0], 0.0);
    assert_eq!(values[299_999], 0.0);
    values[0] = 1.25;
    values[299_999] = -2.5;
    assert_eq!(values[0], 1.25);
    assert_eq!(values[299_999], -2.5);
  }
}
