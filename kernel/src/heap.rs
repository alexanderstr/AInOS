//! The kernel's memory allocator (makes `Vec`, `String`, `Box` work).
//!
//! Version 1 is a "bump allocator": it takes the largest free memory region
//! from the loader's memory map and hands out memory front to back, like
//! tearing pages off a notepad. Freeing only works for the most recent
//! allocation; everything else stays used. Simple and fast — good enough
//! until SeedOS needs long-running programs. Only this file will change then.

use bootinfo::{BootInfo, memory_kind};
use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicUsize, Ordering};

static START: AtomicUsize = AtomicUsize::new(0);
static END: AtomicUsize = AtomicUsize::new(0);
/// The next free address.
static NEXT: AtomicUsize = AtomicUsize::new(0);

/// Use the largest usable memory region as the heap. Returns its size.
pub fn init(info: &BootInfo) -> usize {
    let best = info
        .memory()
        .iter()
        .filter(|r| r.kind == memory_kind::USABLE)
        .max_by_key(|r| r.pages);
    let Some(region) = best else { return 0 };
    let start = region.start as usize;
    let end = start + region.pages as usize * 4096;
    START.store(start, Ordering::Relaxed);
    NEXT.store(start, Ordering::Relaxed);
    END.store(end, Ordering::Relaxed);
    end - start
}

/// (heap start, bytes used, bytes total)
pub fn stats() -> (usize, usize, usize) {
    let start = START.load(Ordering::Relaxed);
    (start, NEXT.load(Ordering::Relaxed) - start, END.load(Ordering::Relaxed) - start)
}

struct BumpAllocator;

unsafe impl GlobalAlloc for BumpAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let next = NEXT.load(Ordering::Relaxed);
        let start = next.next_multiple_of(layout.align());
        let end = start + layout.size();
        if end > END.load(Ordering::Relaxed) {
            return core::ptr::null_mut(); // out of memory
        }
        NEXT.store(end, Ordering::Relaxed);
        start as *mut u8
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // Only the most recent allocation can be given back.
        if ptr as usize + layout.size() == NEXT.load(Ordering::Relaxed) {
            NEXT.store(ptr as usize, Ordering::Relaxed);
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // Growing the most recent allocation (e.g. a Vec being filled): just extend it.
        let next = NEXT.load(Ordering::Relaxed);
        if ptr as usize + layout.size() == next && ptr as usize + new_size <= END.load(Ordering::Relaxed) {
            NEXT.store(ptr as usize + new_size, Ordering::Relaxed);
            return ptr;
        }
        let new = unsafe { self.alloc(Layout::from_size_align_unchecked(new_size, layout.align())) };
        if !new.is_null() {
            unsafe { core::ptr::copy_nonoverlapping(ptr, new, layout.size().min(new_size)) };
        }
        new
    }
}

#[global_allocator]
static ALLOCATOR: BumpAllocator = BumpAllocator;
