//! Ainos — step 2: hello world.
//!
//! The UEFI firmware loads this program and calls `efi_main`, handing us a
//! "system table": a struct of pointers to services the firmware provides
//! (text console, keyboard, memory, files...). For now we only use the text
//! console to print a message.

#![no_std] // no standard library: there is no OS underneath us
#![no_main] // no normal `main`; the firmware calls `efi_main` instead

use core::ffi::c_void;
use core::panic::PanicInfo;

// ---------------------------------------------------------------------------
// The few UEFI structures we need (layouts from the UEFI specification).
// ---------------------------------------------------------------------------

#[repr(C)]
struct TableHeader {
    signature: u64,
    revision: u32,
    header_size: u32,
    crc32: u32,
    reserved: u32,
}

/// The firmware's text console ("Simple Text Output Protocol").
/// We only declare the first two functions; the rest are never touched.
#[repr(C)]
struct TextOutput {
    reset: extern "efiapi" fn(this: *mut TextOutput, extended: bool) -> usize,
    output_string: extern "efiapi" fn(this: *mut TextOutput, text: *const u16) -> usize,
}

/// The start of the UEFI System Table, up to the console output pointer.
#[repr(C)]
struct SystemTable {
    header: TableHeader,
    firmware_vendor: *const u16,
    firmware_revision: u32,
    console_in_handle: *mut c_void,
    console_in: *mut c_void,
    console_out_handle: *mut c_void,
    console_out: *mut TextOutput,
}

// ---------------------------------------------------------------------------
// Printing
// ---------------------------------------------------------------------------

/// Print an ASCII string. UEFI wants UTF-16 text ending in a 0, and "\r\n"
/// for new lines, so we convert in small chunks.
fn print(out: *mut TextOutput, text: &str) {
    let mut buf = [0u16; 128];
    let mut len = 0;

    for byte in text.bytes() {
        // Leave room for "\r\n" plus the terminating 0.
        if len >= buf.len() - 3 {
            flush(out, &mut buf, &mut len);
        }
        if byte == b'\n' {
            buf[len] = b'\r' as u16;
            len += 1;
        }
        buf[len] = byte as u16;
        len += 1;
    }
    flush(out, &mut buf, &mut len);
}

fn flush(out: *mut TextOutput, buf: &mut [u16; 128], len: &mut usize) {
    buf[*len] = 0;
    unsafe { ((*out).output_string)(out, buf.as_ptr()) };
    *len = 0;
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
extern "efiapi" fn efi_main(_image: *mut c_void, system_table: *mut SystemTable) -> usize {
    let out = unsafe { (*system_table).console_out };

    unsafe { ((*out).reset)(out, false) }; // clear the screen
    print(out, "Hello from Ainos!\n");
    print(out, "Running on ARM64, booted by UEFI.\n");

    halt()
}

/// Sleep forever. `wfi` = "wait for interrupt": the CPU idles instead of spinning.
fn halt() -> ! {
    loop {
        unsafe { core::arch::asm!("wfi") };
    }
}

/// Called if the program crashes (panics). For now, just stop.
#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    halt()
}
