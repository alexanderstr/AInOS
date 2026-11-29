//! The SeedOS loader.
//!
//! A small UEFI program (UEFI only runs programs in its own PE format). Its
//! only job is to start the real SeedOS kernel:
//!
//!   1. show the splash screen
//!   2. read kernel.aex (our own AEX format) and place it at its address
//!   3. read every other file on the disk into memory (the model!), while
//!      UEFI's disk driver still exists
//!   4. collect screen + memory map + files into a BootInfo
//!   5. call ExitBootServices — UEFI is gone after this
//!   6. jump into the kernel

#![no_std]
#![no_main]

extern crate alloc;

mod console;
mod fs;
mod memory;
mod splash;
mod uefi;

use aex::Aex;
use alloc::boxed::Box;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use bootinfo::{BootFile, BootInfo, Framebuffer, MemoryRegion, memory_kind};
use console::Console;
use core::panic::PanicInfo;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicPtr, Ordering};
use fs::FileSystem;
use gfx::Screen;
use splash::Splash;
use uefi::*;

const KERNEL_FILE: &str = "kernel.aex";
/// The serial port of QEMU's `virt` machine (later: read from the device tree).
const UART_BASE: u64 = 0x0900_0000;

static SYSTEM_TABLE: AtomicPtr<SystemTable> = AtomicPtr::new(null_mut());

#[unsafe(no_mangle)]
extern "efiapi" fn efi_main(image: Handle, system_table: *mut SystemTable) -> usize {
    SYSTEM_TABLE.store(system_table, Ordering::Release);
    let boot = unsafe { (*system_table).boot_services };
    memory::init(boot);
    unsafe { ((*boot).set_watchdog_timer)(0, 0, 0, core::ptr::null()) };

    let console = unsafe { Console::new(system_table) };
    let framebuffer = find_framebuffer(boot);
    let screen = framebuffer.map(|fb| unsafe {
        Screen::new(fb.base as *mut u32, fb.width as usize, fb.height as usize, fb.stride as usize, fb.format == bootinfo::PIXEL_BGRX)
    });
    let splash = Splash::new(screen, &console);

    // Only returns if something went wrong.
    let error = boot_kernel(image, boot, &splash, framebuffer);
    splash.error(error);
    halt()
}

fn boot_kernel(image: Handle, boot: *mut BootServices, splash: &Splash, framebuffer: Option<Framebuffer>) -> &'static str {
    splash.status("Opening disk");
    let disk = match unsafe { FileSystem::from_boot_disk(image, boot) } {
        Ok(d) => d,
        Err(e) => return e,
    };
    let entries = match disk.list() {
        Ok(e) => e,
        Err(e) => return e,
    };
    let files: Vec<_> = entries.into_iter().filter(|e| !e.is_dir).collect();
    if !files.iter().any(|f| f.name.eq_ignore_ascii_case(KERNEL_FILE)) {
        return "kernel.aex not found on the disk";
    }

    // Progress bar: total bytes of all files.
    let total: u64 = files.iter().map(|f| f.size).sum::<u64>().max(1);
    let mut done = 0u64;

    // Kernel first, then everything else.
    let mut ordered: Vec<_> = files.iter().filter(|f| f.name.eq_ignore_ascii_case(KERNEL_FILE)).collect();
    ordered.extend(files.iter().filter(|f| !f.name.eq_ignore_ascii_case(KERNEL_FILE)));

    let mut loaded: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut entry = 0u64;
    for f in ordered {
        splash.status(&format!("Loading {}", f.name));
        let data = match disk.read(&f.name, &mut |chunk| {
            done += chunk as u64;
            splash.progress(done as f32 / total as f32);
        }) {
            Ok(d) => d,
            Err(e) => return e,
        };
        if f.name.eq_ignore_ascii_case(KERNEL_FILE) {
            match place_kernel(boot, &data) {
                Ok(e) => entry = e,
                Err(e) => return e,
            }
        }
        loaded.push((&f.name, data));
    }

    // Build the BootInfo. Everything is allocated now, before UEFI exits,
    // and deliberately never freed: the kernel uses it.
    let boot_files: Vec<BootFile> = loaded
        .into_iter()
        .map(|(name, data)| {
            let data: &'static [u8] = Box::leak(data.into_boxed_slice());
            let mut name_buf = [0u8; 64];
            let n = name.len().min(64);
            name_buf[..n].copy_from_slice(&name.as_bytes()[..n]);
            BootFile { name_buf, name_len: n as u32, data: data.as_ptr(), size: data.len() as u64 }
        })
        .collect();
    let boot_files: &'static [BootFile] = Box::leak(boot_files.into_boxed_slice());

    // The memory map is filled in after UEFI exits (it changes until then).
    let info: &'static mut BootInfo = Box::leak(Box::new(BootInfo {
        magic: bootinfo::MAGIC,
        framebuffer: framebuffer.unwrap_or(Framebuffer { base: 0, width: 0, height: 0, stride: 0, format: bootinfo::PIXEL_NONE }),
        memory: core::ptr::null(),
        memory_len: 0,
        files: boot_files.as_ptr(),
        files_len: boot_files.len(),
        uart_base: UART_BASE,
    }));

    splash.progress(1.0);
    splash.status("Starting kernel");

    // ---- Point of no return: shut UEFI down. No more allocation after this. ----
    let memory = match exit_boot_services(image, boot) {
        Ok(m) => m,
        Err(e) => return e,
    };
    info.memory = memory.as_ptr();
    info.memory_len = memory.len();

    // Jump into the kernel. It never returns.
    let kernel: extern "C" fn(*const BootInfo) -> ! = unsafe { core::mem::transmute(entry as usize) };
    kernel(info)
}

/// Check the AEX file and copy its code to the address it asks for.
/// Returns the entry point.
fn place_kernel(boot: *mut BootServices, file: &[u8]) -> Result<u64, &'static str> {
    let aex = Aex::parse(file)?;
    let h = aex.header;
    if h.kind != aex::kind::KERNEL {
        return Err("kernel.aex is not a kernel");
    }
    let code = aex.code_for(aex::arch::AARCH64).ok_or("kernel.aex has no aarch64 code")?;
    if code.len() as u64 > h.memory_size {
        return Err("kernel.aex: code is larger than its memory size");
    }

    // Reserve exactly the memory at the kernel's address.
    let pages = (h.memory_size as usize).div_ceil(4096);
    let mut address = h.load_address;
    let status = unsafe { ((*boot).allocate_pages)(ALLOCATE_ADDRESS, LOADER_DATA, pages, &mut address) };
    if status != SUCCESS {
        return Err("can't reserve memory at the kernel's address");
    }

    // Copy the code, zero the rest (variables + stack).
    unsafe {
        let dest = h.load_address as *mut u8;
        core::ptr::copy_nonoverlapping(code.as_ptr(), dest, code.len());
        core::ptr::write_bytes(dest.add(code.len()), 0, h.memory_size as usize - code.len());
    }
    sync_instruction_cache(h.load_address as usize, h.memory_size as usize);
    Ok(h.entry)
}

/// We wrote code into memory as *data*; make sure the CPU's instruction
/// cache sees it before we jump there (ARM keeps the two caches separate).
fn sync_instruction_cache(start: usize, len: usize) {
    unsafe {
        let ctr: u64;
        core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr);
        let dline = 4 << ((ctr >> 16) & 0xF);
        let iline = 4 << (ctr & 0xF);
        let end = start + len;
        let mut a = start & !(dline - 1);
        while a < end {
            core::arch::asm!("dc cvau, {}", in(reg) a);
            a += dline;
        }
        core::arch::asm!("dsb ish");
        let mut a = start & !(iline - 1);
        while a < end {
            core::arch::asm!("ic ivau, {}", in(reg) a);
            a += iline;
        }
        core::arch::asm!("dsb ish", "isb");
    }
}

/// Find the screen via UEFI's Graphics Output service.
fn find_framebuffer(boot: *mut BootServices) -> Option<Framebuffer> {
    unsafe {
        let mut gop: *mut core::ffi::c_void = null_mut();
        if ((*boot).locate_protocol)(&GRAPHICS_OUTPUT_GUID, null_mut(), &mut gop) != SUCCESS {
            return None;
        }
        let gop = gop as *mut GraphicsOutput;
        pick_screen_mode(gop);
        let mode = &*(*gop).mode;
        let info = &*mode.info;
        let format = match info.pixel_format {
            0 => bootinfo::PIXEL_RGBX,
            1 => bootinfo::PIXEL_BGRX,
            _ => return None, // other formats: not supported
        };
        Some(Framebuffer {
            base: mode.frame_buffer_base,
            width: info.width,
            height: info.height,
            stride: info.pixels_per_scan_line,
            format,
        })
    }
}

/// The biggest screen mode up to this size (fits a laptop's QEMU window).
const MAX_SCREEN: (u32, u32) = (1280, 800);

/// The firmware usually starts at 800×600. Switch to the biggest mode it
/// offers that fits in MAX_SCREEN, so the graphic shell has room.
unsafe fn pick_screen_mode(gop: *mut GraphicsOutput) {
    unsafe {
        let mut best: Option<(u32, u32)> = None; // (mode, pixels)
        for m in 0..(*(*gop).mode).max_mode {
            let mut size = 0usize;
            let mut info: *mut GraphicsModeInfo = null_mut();
            if ((*gop).query_mode)(gop, m, &mut size, &mut info) != SUCCESS || info.is_null() {
                continue;
            }
            let i = &*info;
            let usable = i.pixel_format <= 1 && i.width <= MAX_SCREEN.0 && i.height <= MAX_SCREEN.1;
            if usable && best.is_none_or(|(_, px)| i.width * i.height > px) {
                best = Some((m, i.width * i.height));
            }
        }
        if let Some((m, _)) = best {
            if m != (*(*gop).mode).mode {
                ((*gop).set_mode)(gop, m);
            }
        }
    }
}

/// Get the final memory map and shut down UEFI's boot services.
///
/// Tricky part: ExitBootServices only works with the key of the *latest*
/// memory map, and allocating memory changes the map. So we allocate all
/// buffers first, then get the map and exit with no allocation in between.
fn exit_boot_services(image: Handle, boot: *mut BootServices) -> Result<&'static [MemoryRegion], &'static str> {
    let (mut size, mut key, mut desc_size, mut desc_version) = (0usize, 0usize, 0usize, 0u32);
    unsafe { ((*boot).get_memory_map)(&mut size, null_mut(), &mut key, &mut desc_size, &mut desc_version) };
    if desc_size == 0 {
        return Err("can't read the memory map");
    }

    // Room for growth: these allocations themselves add map entries.
    let mut map_buf = vec![0u8; size + 16 * desc_size];
    let regions: &'static mut [MemoryRegion] =
        Box::leak(vec![MemoryRegion { start: 0, pages: 0, kind: 0, _reserved: 0 }; map_buf.len() / desc_size].into_boxed_slice());

    let mut exited = false;
    for _ in 0..3 {
        size = map_buf.len();
        let status = unsafe {
            ((*boot).get_memory_map)(&mut size, map_buf.as_mut_ptr(), &mut key, &mut desc_size, &mut desc_version)
        };
        if status != SUCCESS {
            return Err("can't read the memory map");
        }
        if unsafe { ((*boot).exit_boot_services)(image, key) } == SUCCESS {
            exited = true;
            break;
        }
        // The map changed in between; try again.
    }
    if !exited {
        return Err("ExitBootServices failed");
    }
    memory::boot_services_gone();

    // UEFI is gone. Translate its memory map into ours (no allocation).
    let count = (size / desc_size).min(regions.len());
    for (i, region) in regions.iter_mut().enumerate().take(count) {
        let d = unsafe { &*(map_buf.as_ptr().add(i * desc_size) as *const MemoryDescriptor) };
        *region = MemoryRegion {
            start: d.physical_start,
            pages: d.number_of_pages,
            kind: match d.memory_type {
                memory_type::CONVENTIONAL => memory_kind::USABLE,
                memory_type::LOADER_CODE | memory_type::LOADER_DATA => memory_kind::SEEDOS,
                memory_type::BOOT_SERVICES_CODE | memory_type::BOOT_SERVICES_DATA => memory_kind::RECLAIMABLE,
                memory_type::RUNTIME_SERVICES_CODE | memory_type::RUNTIME_SERVICES_DATA => memory_kind::FIRMWARE,
                _ => memory_kind::RESERVED,
            },
            _reserved: 0,
        };
    }
    core::mem::forget(map_buf);
    Ok(&regions[..count])
}

fn halt() -> ! {
    loop {
        unsafe { core::arch::asm!("wfi") };
    }
}

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    let st = SYSTEM_TABLE.load(Ordering::Acquire);
    if !st.is_null() {
        let console = unsafe { Console::new(st) };
        console.print_fmt(format_args!("\n*** SeedOS loader crashed: {info}\n"));
    }
    halt()
}
