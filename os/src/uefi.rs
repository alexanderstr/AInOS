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
/// Error codes have the top bit set; the rest is the error number.
pub const ERROR_BIT: Status = 1 << 63;

/// An "event" is a handle the firmware can signal (e.g. "a key was pressed").
pub type Event = *mut c_void;

/// A "handle" identifies a thing the firmware knows about: a disk, a
/// loaded program, a device. Services are attached to handles.
pub type Handle = *mut c_void;

/// Memory type for allocations: "data belonging to the loaded program".
pub const LOADER_DATA: u32 = 2;

/// A GUID: the 128-bit ID number the UEFI spec assigns to each service.
#[repr(C)]
pub struct Guid {
    pub a: u32,
    pub b: u16,
    pub c: u16,
    pub d: [u8; 8],
}

#[repr(C)]
pub struct TableHeader {
    pub signature: u64,
    pub revision: u32,
    pub header_size: u32,
    pub crc32: u32,
    pub reserved: u32,
}

// ---------------------------------------------------------------------------
// Text console
// ---------------------------------------------------------------------------

/// Text console output ("Simple Text Output Protocol").
/// Only the first two functions are declared; we never touch the rest.
#[repr(C)]
pub struct TextOutput {
    pub reset: extern "efiapi" fn(this: *mut TextOutput, extended: bool) -> Status,
    pub output_string: extern "efiapi" fn(this: *mut TextOutput, text: *const u16) -> Status,
}

/// Scan code of the Delete key (from the UEFI specification).
pub const SCAN_DELETE: u16 = 0x08;

/// One keypress. Normal keys arrive in `unicode_char`; special keys (arrows,
/// F1...) have `unicode_char == 0` and a `scan_code` instead.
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

// ---------------------------------------------------------------------------
// Boot services
// ---------------------------------------------------------------------------

/// "Boot services": general firmware services available until an OS takes
/// over the machine. The table has ~44 functions; we declare the ones we use
/// and fill the gaps with placeholders so every pointer stays at its position.
#[repr(C)]
pub struct BootServices {
    pub header: TableHeader,
    _unused_0_to_4: [usize; 5], // RaiseTPL ... GetMemoryMap
    /// #5: get `size` bytes of memory.
    pub allocate_pool: extern "efiapi" fn(memory_type: u32, size: usize, buffer: *mut *mut u8) -> Status,
    /// #6: give memory back.
    pub free_pool: extern "efiapi" fn(buffer: *mut u8) -> Status,
    _unused_7_to_8: [usize; 2], // CreateEvent, SetTimer
    /// #9: sleep until one of the given events is signalled.
    pub wait_for_event:
        extern "efiapi" fn(count: usize, events: *const Event, index: *mut usize) -> Status,
    _unused_10_to_15: [usize; 6], // SignalEvent ... UninstallProtocolInterface
    /// #16: "give me service <guid> attached to <handle>".
    pub handle_protocol:
        extern "efiapi" fn(handle: Handle, guid: *const Guid, interface: *mut *mut c_void) -> Status,
    _unused_17_to_28: [usize; 12], // Reserved ... Stall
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
    pub console_in_handle: Handle,
    pub console_in: *mut TextInput,
    pub console_out_handle: Handle,
    pub console_out: *mut TextOutput,
    pub standard_error_handle: Handle,
    pub standard_error: *mut TextOutput,
    pub runtime_services: *mut c_void,
    pub boot_services: *mut BootServices,
}

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

/// "Loaded Image Protocol": information about a loaded program — including
/// which disk it came from.
pub const LOADED_IMAGE_GUID: Guid =
    Guid { a: 0x5B1B31A1, b: 0x9562, c: 0x11D2, d: [0x8E, 0x3F, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B] };

#[repr(C)]
pub struct LoadedImage {
    pub revision: u32,
    pub parent_handle: Handle,
    pub system_table: *mut SystemTable,
    /// The disk this program was loaded from.
    pub device_handle: Handle,
}

/// "Simple File System Protocol": the firmware's FAT driver for one disk.
pub const SIMPLE_FILE_SYSTEM_GUID: Guid =
    Guid { a: 0x964E5B22, b: 0x6459, c: 0x11D2, d: [0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B] };

#[repr(C)]
pub struct SimpleFileSystem {
    pub revision: u64,
    /// Open the disk's top-level folder.
    pub open_volume: extern "efiapi" fn(this: *mut SimpleFileSystem, root: *mut *mut File) -> Status,
}

/// "File Protocol": an open file or folder.
#[repr(C)]
pub struct File {
    pub revision: u64,
    pub open: extern "efiapi" fn(
        this: *mut File,
        new_file: *mut *mut File,
        name: *const u16,
        mode: u64,
        attributes: u64,
    ) -> Status,
    pub close: extern "efiapi" fn(this: *mut File) -> Status,
    _delete: usize,
    /// For files: read bytes. For folders: read the next entry (a FileInfo).
    pub read: extern "efiapi" fn(this: *mut File, size: *mut usize, buffer: *mut c_void) -> Status,
    _write: usize,
    _get_position: usize,
    pub set_position: extern "efiapi" fn(this: *mut File, position: u64) -> Status,
    pub get_info: extern "efiapi" fn(
        this: *mut File,
        info_type: *const Guid,
        size: *mut usize,
        buffer: *mut c_void,
    ) -> Status,
}

pub const FILE_MODE_READ: u64 = 1;
pub const FILE_DIRECTORY: u64 = 0x10;

/// Identifies the FileInfo structure when calling `get_info`.
pub const FILE_INFO_GUID: Guid =
    Guid { a: 0x09576E92, b: 0x6D3F, c: 0x11D2, d: [0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B] };

/// Information about a file. The file name (UTF-16, ending in 0) follows
/// directly after these fields.
#[repr(C)]
pub struct FileInfo {
    pub size: u64,
    pub file_size: u64,
    pub physical_size: u64,
    pub create_time: [u8; 16],
    pub last_access_time: [u8; 16],
    pub modification_time: [u8; 16],
    pub attribute: u64,
    // file_name: [u16] follows here
}
