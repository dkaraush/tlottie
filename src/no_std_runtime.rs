//! The lang items a `no_std` staticlib has to carry.
//!
//! A library would normally leave both to the final binary, but a C or C++
//! host cannot define Rust lang items, so the `c-api` staticlib provides them
//! itself. `std` builds are unaffected — this module does not exist there.
//!
//! Both are deliberately minimal: the allocator forwards to the C runtime the
//! host already links, and panics abort. The crate is written not to panic
//! (malformed input returns [`crate::Error`], and `panic`/`unwrap`/`expect`
//! /`indexing_slicing` are denied by lint), so the handler is a backstop, not
//! a control-flow path.

#![allow(unsafe_code)]

use core::alloc::{GlobalAlloc, Layout};

extern "C" {
  fn malloc(size: usize) -> *mut u8;
  fn free(ptr: *mut u8);
  fn abort() -> !;
}

/// Forwards to the host C runtime's allocator.
///
/// `malloc` promises enough alignment for fundamental C types, but that value
/// differs between 32- and 64-bit targets. We conservatively rely only on
/// pointer alignment. Anything stricter is over-allocated and hand-aligned,
/// with the original pointer stashed in the word below the aligned address.
/// This keeps future over-aligned Rust types safe on 32-bit Android as well as
/// the current 64-bit targets.
struct HostAlloc;

/// Alignment every supported C allocator must provide.
const MALLOC_ALIGN: usize = core::mem::align_of::<usize>();

unsafe impl GlobalAlloc for HostAlloc {
  unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
    if layout.align() <= MALLOC_ALIGN {
      return unsafe { malloc(layout.size()) };
    }
    // Room for the payload, the worst-case adjustment, and the saved pointer.
    let Some(padded) = layout.size().checked_add(layout.align()).and_then(|n| n.checked_add(core::mem::size_of::<usize>())) else {
      return core::ptr::null_mut();
    };
    let raw = unsafe { malloc(padded) };
    if raw.is_null() {
      return raw;
    }
    // Keep the allocation's pointer provenance while finding the aligned
    // address; integer round-tripping is unnecessary here.
    let reserved = unsafe { raw.add(core::mem::size_of::<*mut u8>()) };
    let adjustment = reserved.align_offset(layout.align());
    if adjustment == usize::MAX {
      unsafe { free(raw) };
      return core::ptr::null_mut();
    }
    let aligned = unsafe { reserved.add(adjustment) };
    // SAFETY: `aligned` is at least one usize above `raw` and inside the
    // padded allocation, so the slot below it is ours to write.
    unsafe { (aligned as *mut *mut u8).sub(1).write(raw) };
    aligned
  }

  unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
    if layout.align() <= MALLOC_ALIGN {
      unsafe { free(ptr) };
      return;
    }
    // SAFETY: alloc wrote the original pointer immediately below the address
    // it returned, and layout.align() matches the allocating call.
    let base = unsafe { (ptr as *mut *mut u8).sub(1).read() };
    unsafe { free(base) };
  }
}

#[global_allocator]
static ALLOCATOR: HostAlloc = HostAlloc;

// 32-bit ARM: LLVM lowers `memcpy`/`memmove` (struct and `Vec` moves, `copy_from_slice`,
// `extend_from_slice`, ...) to the AEABI helpers `__aeabi_memcpy*`/`__aeabi_memmove*`. Without
// this block they bind to compiler-builtins' word-at-a-time Rust fallbacks (weak, hidden) inside
// this library, whereas the host C runtime's `memcpy`/`memmove` (bionic, already linked by every
// Android process) are the tuned NEON implementations; measured on a Cortex-A75 this cuts JSON
// load time by 10-17% with frame time unchanged. These strong hidden definitions override the
// weak fallbacks and tail-call the C functions; they touch no memory, stack or registers.
//
// Contract mapping (ARM RTABI §4.3.4): `__aeabi_memcpy{,4,8}(dest, src, n)` and
// `__aeabi_memmove{,4,8}(dest, src, n)` take the same arguments in the same registers (`r0`-`r2`)
// as C `memcpy`/`memmove`, so a plain tail branch is exact; the callee returns to our caller via
// the untouched `lr` (the C return value in `r0` is ignored by AEABI callers). The `4`/`8`
// variants only add alignment promises the C functions do not need. AEABI callers assume no more
// than the AAPCS callee-saved registers survive, which the C functions preserve. `memset`-family
// helpers are deliberately left on compiler-builtins (forwarding them showed no frame-time win).
// `memcpy`/`memmove` resolve to the C runtime: this crate defines neither symbol.
#[cfg(target_arch = "arm")]
core::arch::global_asm!(
  ".syntax unified",
  ".text",
  ".p2align 2",
  ".thumb",
  ".globl __aeabi_memcpy", ".hidden __aeabi_memcpy", ".type __aeabi_memcpy, %function", ".thumb_func",
  "__aeabi_memcpy:",
  ".globl __aeabi_memcpy4", ".hidden __aeabi_memcpy4", ".type __aeabi_memcpy4, %function", ".thumb_func",
  "__aeabi_memcpy4:",
  ".globl __aeabi_memcpy8", ".hidden __aeabi_memcpy8", ".type __aeabi_memcpy8, %function", ".thumb_func",
  "__aeabi_memcpy8:",
  "b.w memcpy",
  ".p2align 2",
  ".globl __aeabi_memmove", ".hidden __aeabi_memmove", ".type __aeabi_memmove, %function", ".thumb_func",
  "__aeabi_memmove:",
  ".globl __aeabi_memmove4", ".hidden __aeabi_memmove4", ".type __aeabi_memmove4, %function", ".thumb_func",
  "__aeabi_memmove4:",
  ".globl __aeabi_memmove8", ".hidden __aeabi_memmove8", ".type __aeabi_memmove8, %function", ".thumb_func",
  "__aeabi_memmove8:",
  "b.w memmove",
);

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
  // No message: formatting one would pull in core::fmt's machinery, which is
  // most of what a no_std build is trying to leave behind.
  unsafe { abort() }
}

/// Abort builds never unwind, but Android's precompiled `core` and `alloc`
/// still carry weak DWARF references to this symbol. It is therefore only a
/// link-time anchor and cannot be reached through Rust panic control flow.
#[no_mangle]
pub extern "C" fn rust_eh_personality() {}
