//! The hand-over from the loader to the kernel.
//!
//! Just before UEFI is shut down, the loader collects everything the kernel
//! needs — screen, memory map, preloaded files — into a `BootInfo` and passes
//! its address to the kernel's entry point (in register x0).
//!
//! Plain `#[repr(C)]` structs and raw pointers only: the loader and kernel are
//! separately compiled programs, so the layout must be fixed and simple.

#![no_std]

/// "SEEDBOOT": lets the kernel check it really got a BootInfo.
pub const MAGIC: u64 = 0x544F_4F42_4445_4553;

#[repr(C)]
pub struct BootInfo {
    pub magic: u64,
    pub framebuffer: Framebuffer,
    pub memory: *const MemoryRegion,
    pub memory_len: usize,
    pub files: *const BootFile,
    pub files_len: usize,
    /// Address of the serial port chip (PL011 UART).
    pub uart_base: u64,
}

impl BootInfo {
    pub fn memory(&self) -> &[MemoryRegion] {
        unsafe { core::slice::from_raw_parts(self.memory, self.memory_len) }
    }

    pub fn files(&self) -> &[BootFile] {
        unsafe { core::slice::from_raw_parts(self.files, self.files_len) }
    }

    /// Find a preloaded file by name (case-insensitive, like FAT).
    pub fn file(&self, name: &str) -> Option<&BootFile> {
        self.files().iter().find(|f| f.name().eq_ignore_ascii_case(name))
    }
}

/// The screen: a grid of 32-bit pixels in memory.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Framebuffer {
    /// 0 = no screen.
    pub base: u64,
    pub width: u32,
    pub height: u32,
    /// Pixels per row in memory (can be more than `width`).
    pub stride: u32,
    /// Byte order of each pixel; see `PIXEL_*`.
    pub format: u32,
}

pub const PIXEL_NONE: u32 = 0;
/// Bytes in memory: red, green, blue, unused.
pub const PIXEL_RGBX: u32 = 1;
/// Bytes in memory: blue, green, red, unused.
pub const PIXEL_BGRX: u32 = 2;

/// One stretch of physical memory.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryRegion {
    pub start: u64,
    /// Number of 4 KB pages.
    pub pages: u64,
    pub kind: u32,
    pub _reserved: u32,
}

pub mod memory_kind {
    /// Free for the kernel to use.
    pub const USABLE: u32 = 0;
    /// Holds the kernel, the BootInfo and the preloaded files.
    pub const SEEDOS: u32 = 1;
    /// Was used by UEFI before it exited; reusable later (once SeedOS owns its page tables).
    pub const RECLAIMABLE: u32 = 2;
    /// Kept by the firmware forever (runtime services).
    pub const FIRMWARE: u32 = 3;
    /// Reserved, devices, or unknown.
    pub const RESERVED: u32 = 4;

    pub fn name(kind: u32) -> &'static str {
        match kind {
            USABLE => "usable",
            SEEDOS => "seedos (kernel + files)",
            RECLAIMABLE => "reclaimable (old UEFI)",
            FIRMWARE => "firmware",
            _ => "reserved",
        }
    }
}

/// A file the loader read into memory before UEFI exited.
#[repr(C)]
pub struct BootFile {
    pub name_buf: [u8; 64],
    pub name_len: u32,
    pub data: *const u8,
    pub size: u64,
}

impl BootFile {
    pub fn name(&self) -> &str {
        core::str::from_utf8(&self.name_buf[..self.name_len as usize]).unwrap_or("?")
    }

    pub fn data(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.data, self.size as usize) }
    }
}
