//! Memory allocation for SeedOS.
//!
//! Rust's `Vec`, `String` and `Box` need a "global allocator": something
//! that hands out memory on request. For now we simply ask the UEFI firmware
//! (`allocate_pool` / `free_pool`). Later, when SeedOS takes over the machine,
//! it will manage memory itself — and only this file needs to change.

use crate::uefi::{BootServices, LOADER_DATA, SUCCESS};
use core::alloc::{GlobalAlloc, Layout};
use core::ptr::null_mut;
use core::sync::atomic::{AtomicPtr, Ordering};

/// The firmware's boot services, saved at startup so the allocator can reach them.
static BOOT_SERVICES: AtomicPtr<BootServices> = AtomicPtr::new(null_mut());

/// Call once at startup, before anything allocates.
pub fn init(boot_services: *mut BootServices) {
    BOOT_SERVICES.store(boot_services, Ordering::Release);
}

/// Call right after ExitBootServices: from then on, allocating fails cleanly
/// instead of calling into firmware that no longer exists.
pub fn boot_services_gone() {
    BOOT_SERVICES.store(null_mut(), Ordering::Release);
}

struct UefiAllocator;

/// The firmware always returns 8-byte-aligned memory.
const POOL_ALIGN: usize = 8;

unsafe impl GlobalAlloc for UefiAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let boot = BOOT_SERVICES.load(Ordering::Acquire);
        if boot.is_null() {
            return null_mut();
        }

        if layout.align() <= POOL_ALIGN {
            return pool_alloc(boot, layout.size());
        }

        // Stricter alignment requested: allocate extra, move forward to the
        // next aligned address, and remember the original pointer just before
        // it (so `dealloc` can find it).
        let raw = pool_alloc(boot, layout.size() + layout.align());
        if raw.is_null() {
            return null_mut();
        }
        let aligned = (raw as usize + layout.align()) & !(layout.align() - 1);
        unsafe { (aligned as *mut *mut u8).sub(1).write(raw) };
        aligned as *mut u8
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let boot = BOOT_SERVICES.load(Ordering::Acquire);
        if boot.is_null() {
            return; // after ExitBootServices: memory now belongs to the kernel
        }
        let raw = if layout.align() <= POOL_ALIGN {
            ptr
        } else {
            unsafe { (ptr as *mut *mut u8).sub(1).read() }
        };
        unsafe { ((*boot).free_pool)(raw) };
    }
}

fn pool_alloc(boot: *mut BootServices, size: usize) -> *mut u8 {
    let mut ptr = null_mut();
    let status = unsafe { ((*boot).allocate_pool)(LOADER_DATA, size, &mut ptr) };
    if status == SUCCESS { ptr } else { null_mut() }
}

/// Tell Rust to use our allocator for every Vec/String/Box.
#[global_allocator]
static ALLOCATOR: UefiAllocator = UefiAllocator;
