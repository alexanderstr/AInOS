//! Hand-written definitions of the UEFI firmware structures SeedOS uses.
//!
//! The firmware gives us a "system table": a struct of pointers to services.
//! Each service is itself a struct of function pointers. Field ORDER matters:
//! it must match the UEFI specification exactly, because the firmware and
//! SeedOS must agree where each pointer lives in memory. `#[repr(C)]` tells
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
    _unused_0_to_1: [usize; 2], // RaiseTPL, RestoreTPL
    /// #2: get whole 4 KB pages, optionally at a specific address.
    pub allocate_pages:
        extern "efiapi" fn(alloc_type: u32, memory_type: u32, pages: usize, address: *mut u64) -> Status,
    _unused_3: usize, // FreePages
    /// #4: the memory map — which memory is free, used, reserved.
    pub get_memory_map: extern "efiapi" fn(
        size: *mut usize,
        map: *mut u8,
        key: *mut usize,
        descriptor_size: *mut usize,
        descriptor_version: *mut u32,
    ) -> Status,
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
    _unused_17_to_25: [usize; 9], // Reserved ... UnloadImage
    /// #26: shut down boot services and hand the machine to the OS.
    pub exit_boot_services: extern "efiapi" fn(image: Handle, map_key: usize) -> Status,
    _unused_27: usize, // GetNextMonotonicCount
    /// #28: wait this many microseconds.
    pub stall: extern "efiapi" fn(microseconds: usize) -> Status,
    /// #29: the watchdog reboots the machine if an app runs "too long".
    pub set_watchdog_timer:
        extern "efiapi" fn(seconds: usize, code: u64, data_size: usize, data: *const u16) -> Status,
    _unused_30_to_36: [usize; 7], // ConnectController ... LocateHandleBuffer
    /// #37: "give me the first service <guid>, wherever it is".
    pub locate_protocol:
        extern "efiapi" fn(guid: *const Guid, registration: *mut c_void, interface: *mut *mut c_void) -> Status,
}

/// `allocate_pages` type: "exactly at this address".
pub const ALLOCATE_ADDRESS: u32 = 2;

/// One entry of the memory map. The firmware may use bigger entries than
/// this struct — always step by the `descriptor_size` it reports.
#[repr(C)]
pub struct MemoryDescriptor {
    pub memory_type: u32,
    pub physical_start: u64,
    pub virtual_start: u64,
    pub number_of_pages: u64,
    pub attribute: u64,
}

/// UEFI memory types we care about.
pub mod memory_type {
    pub const LOADER_CODE: u32 = 1;
    pub const LOADER_DATA: u32 = 2;
    pub const BOOT_SERVICES_CODE: u32 = 3;
    pub const BOOT_SERVICES_DATA: u32 = 4;
    pub const RUNTIME_SERVICES_CODE: u32 = 5;
    pub const RUNTIME_SERVICES_DATA: u32 = 6;
    pub const CONVENTIONAL: u32 = 7;
}

// ---------------------------------------------------------------------------
// Graphics
// ---------------------------------------------------------------------------

/// "Graphics Output Protocol": the screen as a grid of pixels in memory.
pub const GRAPHICS_OUTPUT_GUID: Guid =
    Guid { a: 0x9042A9DE, b: 0x23DC, c: 0x4A38, d: [0x96, 0xFB, 0x7A, 0xDE, 0xD0, 0x80, 0x51, 0x6A] };

#[repr(C)]
pub struct GraphicsOutput {
    /// Describe screen mode number `mode` (size, pixel format).
    pub query_mode: extern "efiapi" fn(*mut GraphicsOutput, mode: u32, size: *mut usize, info: *mut *mut GraphicsModeInfo) -> usize,
    /// Switch the screen to mode number `mode`.
    pub set_mode: extern "efiapi" fn(*mut GraphicsOutput, mode: u32) -> usize,
    _blt: usize,
    pub mode: *mut GraphicsMode,
}

#[repr(C)]
pub struct GraphicsMode {
    pub max_mode: u32,
    pub mode: u32,
    pub info: *mut GraphicsModeInfo,
    pub size_of_info: usize,
    pub frame_buffer_base: u64,
    pub frame_buffer_size: usize,
}

#[repr(C)]
pub struct GraphicsModeInfo {
    pub version: u32,
    pub width: u32,
    pub height: u32,
    /// 0 = red-green-blue bytes, 1 = blue-green-red bytes, 2/3 = other (unsupported).
    pub pixel_format: u32,
    pub pixel_mask: [u32; 4],
    pub pixels_per_scan_line: u32,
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
