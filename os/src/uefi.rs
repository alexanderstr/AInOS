//! Hand-written definitions of the UEFI firmware structures Ainos uses.
//!
//! The firmware gives us a "system table": a struct of pointers to services.
//! Each service is itself a struct of function pointers. Field ORDER matters:
//! it must match the UEFI specification exactly, because the firmware and
//! Ainos must agree where each pointer lives in memory. `#[repr(C)]` tells
//! Rust to lay the fields out in the order written, like C would.

use core::ffi::c_void;

/// Every UEFI function returns a status code; 0 means success.
pub type Status = usize;
pub const SUCCESS: Status = 0;

/// An "event" is a handle the firmware can signal (e.g. "a key was pressed").
pub type Event = *mut c_void;

#[repr(C)]
pub struct TableHeader {
    pub signature: u64,
    pub revision: u32,
    pub header_size: u32,
    pub crc32: u32,
    pub reserved: u32,
}

/// Text console output ("Simple Text Output Protocol").
/// Only the first two functions are declared; we never touch the rest.
#[repr(C)]
pub struct TextOutput {
    pub reset: extern "efiapi" fn(this: *mut TextOutput, extended: bool) -> Status,
    pub output_string: extern "efiapi" fn(this: *mut TextOutput, text: *const u16) -> Status,
}

/// One keypress. Normal keys arrive in `unicode_char`; special keys (arrows,
/// F1...) have `unicode_char == 0` and a `scan_code` instead.
/// Scan code of the Delete key (from the UEFI specification).
pub const SCAN_DELETE: u16 = 0x08;

#[repr(C)]
pub struct InputKey {
    pub scan_code: u16,
    pub unicode_char: u16,
}

/// Keyboard input ("Simple Text Input Protocol").
#[repr(C)]
pub struct TextInput {
    pub reset: extern "efiapi" fn(this: *mut TextInput, extended: bool) -> Status,
    pub read_key_stroke: extern "efiapi" fn(this: *mut TextInput, key: *mut InputKey) -> Status,
    /// Signalled by the firmware whenever a key is waiting to be read.
    pub wait_for_key: Event,
}

/// "Boot services": general firmware services available until an OS takes
/// over the machine. The table has ~44 functions; we declare the two we use
/// and fill the gaps with placeholders so the offsets line up.
#[repr(C)]
pub struct BootServices {
    pub header: TableHeader,
    _unused_0_to_8: [usize; 9], // RaiseTPL ... SetTimer
    /// #9: sleep until one of the given events is signalled.
    pub wait_for_event:
        extern "efiapi" fn(count: usize, events: *const Event, index: *mut usize) -> Status,
    _unused_10_to_28: [usize; 19], // SignalEvent ... Stall
    /// #29: the watchdog reboots the machine if an app runs "too long".
    pub set_watchdog_timer:
        extern "efiapi" fn(seconds: usize, code: u64, data_size: usize, data: *const u16) -> Status,
}

/// The UEFI System Table, up to the boot services pointer.
#[repr(C)]
pub struct SystemTable {
    pub header: TableHeader,
    pub firmware_vendor: *const u16,
    pub firmware_revision: u32,
    pub console_in_handle: *mut c_void,
    pub console_in: *mut TextInput,
    pub console_out_handle: *mut c_void,
    pub console_out: *mut TextOutput,
    pub standard_error_handle: *mut c_void,
    pub standard_error: *mut TextOutput,
    pub runtime_services: *mut c_void,
    pub boot_services: *mut BootServices,
}
