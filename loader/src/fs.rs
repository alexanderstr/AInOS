//! Reading files from the disk SeedOS booted from.
//!
//! The firmware already understands the FAT file system, so we just ask it:
//!   1. Loaded Image service → which disk (handle) did SeedOS come from?
//!   2. Simple File System service on that disk → open the top folder.
//!   3. File service → list the folder, open files, read them.

use crate::uefi::*;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;
use core::ptr::null_mut;

pub struct FileSystem {
    /// The disk's top-level folder.
    root: *mut File,
}

pub struct DirEntry {
    pub name: String,
    pub size: u64,
    pub is_dir: bool,
}

/// Room for one FileInfo plus a long file name. `u64` elements keep it
/// 8-byte aligned, as the firmware expects.
type InfoBuffer = [u64; 128];

impl FileSystem {
    /// Open the file system of the disk SeedOS was loaded from.
    ///
    /// Safety: `image` and `boot` must be the values UEFI gave to `efi_main`.
    pub unsafe fn from_boot_disk(image: Handle, boot: *mut BootServices) -> Result<FileSystem, &'static str> {
        unsafe {
            // 1. Which disk did we boot from?
            let mut loaded: *mut c_void = null_mut();
            check(((*boot).handle_protocol)(image, &LOADED_IMAGE_GUID, &mut loaded))?;
            let disk = (*(loaded as *mut LoadedImage)).device_handle;

            // 2. The firmware's FAT driver for that disk.
            let mut fs: *mut c_void = null_mut();
            check(((*boot).handle_protocol)(disk, &SIMPLE_FILE_SYSTEM_GUID, &mut fs))?;
            let fs = fs as *mut SimpleFileSystem;

            // 3. Open the top-level folder.
            let mut root = null_mut();
            check(((*fs).open_volume)(fs, &mut root))?;
            Ok(FileSystem { root })
        }
    }

    /// List the files in the top-level folder.
    pub fn list(&self) -> Result<Vec<DirEntry>, &'static str> {
        let mut entries = Vec::new();
        let mut buf: InfoBuffer = [0; 128];
        unsafe {
            // Start from the first entry. Each `read` on a folder returns the
            // next entry; a size of 0 means "no more".
            check(((*self.root).set_position)(self.root, 0))?;
            loop {
                let mut size = size_of::<InfoBuffer>();
                check(((*self.root).read)(self.root, &mut size, buf.as_mut_ptr() as *mut c_void))?;
                if size == 0 {
                    break;
                }
                let info = &*(buf.as_ptr() as *const FileInfo);
                entries.push(DirEntry {
                    name: file_name(&buf),
                    size: info.file_size,
                    is_dir: info.attribute & FILE_DIRECTORY != 0,
                });
            }
        }
        Ok(entries)
    }

    /// Read a whole file into memory, calling `progress(bytes_read)` after each chunk.
    pub fn read(&self, name: &str, progress: &mut dyn FnMut(usize)) -> Result<Vec<u8>, &'static str> {
        // UEFI wants file names as UTF-16 ending in 0.
        let name16: Vec<u16> = name.encode_utf16().chain(core::iter::once(0)).collect();

        let mut file = null_mut();
        unsafe {
            check(((*self.root).open)(self.root, &mut file, name16.as_ptr(), FILE_MODE_READ, 0))?;
        }
        let result = read_open_file(file, progress);
        unsafe { ((*file).close)(file) };
        result
    }
}

fn read_open_file(file: *mut File, progress: &mut dyn FnMut(usize)) -> Result<Vec<u8>, &'static str> {
    // Ask the file's size.
    let mut buf: InfoBuffer = [0; 128];
    let mut size = size_of::<InfoBuffer>();
    let info = unsafe {
        check(((*file).get_info)(file, &FILE_INFO_GUID, &mut size, buf.as_mut_ptr() as *mut c_void))?;
        &*(buf.as_ptr() as *const FileInfo)
    };
    if info.attribute & FILE_DIRECTORY != 0 {
        return Err("that is a folder, not a file");
    }

    // Read it in chunks of up to 4 MB (small enough for a smooth progress bar).
    let total = info.file_size as usize;
    let mut data = vec![0u8; total];
    let mut done = 0;
    while done < total {
        let mut chunk = (total - done).min(4 << 20);
        unsafe {
            check(((*file).read)(file, &mut chunk, data[done..].as_mut_ptr() as *mut c_void))?;
        }
        if chunk == 0 {
            return Err("file ended early");
        }
        done += chunk;
        progress(chunk);
    }
    Ok(data)
}

/// Pull the UTF-16 file name out of a FileInfo buffer.
fn file_name(buf: &InfoBuffer) -> String {
    let name_start = size_of::<FileInfo>() / 2; // in u16 units
    let words = unsafe { core::slice::from_raw_parts(buf.as_ptr() as *const u16, size_of::<InfoBuffer>() / 2) };
    words[name_start..]
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| char::from_u32(c as u32).unwrap_or('?'))
        .collect()
}

/// Turn a firmware status code into a Rust result with a readable message.
fn check(status: Status) -> Result<(), &'static str> {
    if status == SUCCESS {
        return Ok(());
    }
    Err(match status & !ERROR_BIT {
        2 => "invalid parameter",
        3 => "unsupported",
        5 => "buffer too small",
        7 => "device error",
        9 => "out of memory",
        14 => "not found",
        15 => "access denied",
        _ => "firmware error",
    })
}
