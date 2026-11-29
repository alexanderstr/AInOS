//! The data disk: SeedOS's own files (/apps, /home, /system), read and
//! written through the FAT32 library on top of the virtio disk driver.

use crate::virtio::VirtioBlk;
use alloc::format;
use alloc::string::String;
use core::cell::UnsafeCell;
use fat32::Fat32;

pub type Disk = Fat32<VirtioBlk>;

/// The one data disk. Only the main core uses it (workers only do LLM math).
struct Global(UnsafeCell<Option<Disk>>);
unsafe impl Sync for Global {}
static DISK: Global = Global(UnsafeCell::new(None));

/// Find and mount the data disk. Returns its size in MB.
pub fn init() -> Result<u64, &'static str> {
    let dev = VirtioBlk::find().ok_or("no data disk found")?;
    let mb = dev.sectors / 2048;
    let fs = Fat32::mount(dev).map_err(|e| e.message())?;
    unsafe { *DISK.0.get() = Some(fs) };
    Ok(mb)
}

/// Use the data disk, if there is one.
pub fn with<T>(f: impl FnOnce(&mut Disk) -> Result<T, fat32::Error>) -> Result<T, String> {
    let disk = unsafe { (*DISK.0.get()).as_mut() }.ok_or_else(|| String::from("no data disk"))?;
    f(disk).map_err(|e| String::from(e.message()))
}

/// Use the data disk, keeping FAT32's own error kinds (for programs' errors).
pub fn raw<T>(f: impl FnOnce(&mut Disk) -> Result<T, fat32::Error>) -> Result<T, fat32::Error> {
    let disk = unsafe { (*DISK.0.get()).as_mut() }.ok_or(fat32::Error::Device)?;
    f(disk)
}

/// Turn a user-typed path into an absolute one ("notes.txt" → "/notes.txt").
pub fn absolute(path: &str) -> String {
    if path.starts_with('/') { path.into() } else { format!("/{path}") }
}
