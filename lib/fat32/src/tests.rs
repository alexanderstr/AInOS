//! Tests on an in-memory disk.

use crate::*;
use std::vec::Vec;

struct MemDisk(Vec<u8>);

impl BlockDevice for MemDisk {
    fn read(&mut self, sector: u64, buf: &mut [u8]) -> Result<(), Error> {
        let at = sector as usize * SECTOR;
        buf.copy_from_slice(self.0.get(at..at + buf.len()).ok_or(Error::Device)?);
        Ok(())
    }
    fn write(&mut self, sector: u64, buf: &[u8]) -> Result<(), Error> {
        let at = sector as usize * SECTOR;
        self.0.get_mut(at..at + buf.len()).ok_or(Error::Device)?.copy_from_slice(buf);
        Ok(())
    }
}

fn fresh() -> Fat32<MemDisk> {
    let sectors = 300 * 2048; // 300 MB
    let mut disk = MemDisk(vec![0; sectors * SECTOR]);
    format(&mut disk, sectors as u64).unwrap();
    Fat32::mount(disk).unwrap()
}

fn names(fs: &mut Fat32<MemDisk>, path: &str) -> Vec<String> {
    fs.list(path).unwrap().into_iter().map(|e| e.name).collect()
}

#[test]
fn write_read_list() {
    let mut fs = fresh();
    fs.write("/hello.txt", b"Hi from SeedOS").unwrap();
    fs.write("/README.TXT", b"plain 8.3 name").unwrap();
    assert_eq!(fs.read("/hello.txt").unwrap(), b"Hi from SeedOS");
    assert_eq!(fs.read("/HELLO.TXT").unwrap(), b"Hi from SeedOS"); // case-insensitive
    assert_eq!(names(&mut fs, "/"), ["hello.txt", "README.TXT"]);
    assert_eq!(fs.stat("/hello.txt").unwrap().size, 14);
}

#[test]
fn big_files_and_overwrite() {
    let mut fs = fresh();
    let big: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
    fs.write("/big.bin", &big).unwrap();
    assert_eq!(fs.read("/big.bin").unwrap(), big);
    let (free_before, _) = fs.space().unwrap();
    fs.write("/big.bin", b"small now").unwrap();
    assert_eq!(fs.read("/big.bin").unwrap(), b"small now");
    let (free_after, _) = fs.space().unwrap();
    assert!(free_after > free_before, "old clusters must be freed");
    fs.write("/empty.txt", b"").unwrap();
    assert_eq!(fs.read("/empty.txt").unwrap(), b"");
}

#[test]
fn folders() {
    let mut fs = fresh();
    fs.mkdir("/apps").unwrap();
    fs.mkdir("/apps/games").unwrap();
    fs.write("/apps/calculator.aex", b"calc").unwrap();
    fs.write("/apps/games/blocks.aex", b"blocks").unwrap();
    assert_eq!(names(&mut fs, "/apps"), ["games", "calculator.aex"]);
    assert_eq!(fs.read("/apps/games/blocks.aex").unwrap(), b"blocks");
    assert_eq!(fs.mkdir("/apps").unwrap_err(), Error::AlreadyExists);
    assert_eq!(fs.delete("/apps/games").unwrap_err(), Error::FolderNotEmpty);
    assert_eq!(fs.read("/nope/x").unwrap_err(), Error::NotFound);
}

#[test]
fn many_files_grow_a_folder() {
    let mut fs = fresh();
    fs.mkdir("/many").unwrap();
    // Long names take 3 entries each; 200 files need several folder clusters.
    for i in 0..200 {
        fs.write(&format!("/many/a_long_file_name_number_{i}.txt"), format!("{i}").as_bytes()).unwrap();
    }
    assert_eq!(fs.list("/many").unwrap().len(), 200);
    assert_eq!(fs.read("/many/a_long_file_name_number_137.txt").unwrap(), b"137");
}

#[test]
fn delete_and_rename() {
    let mut fs = fresh();
    fs.mkdir("/a").unwrap();
    fs.mkdir("/b").unwrap();
    fs.write("/a/note.txt", b"note").unwrap();
    fs.rename("/a/note.txt", "/a/renamed note.txt").unwrap();
    assert_eq!(names(&mut fs, "/a"), ["renamed note.txt"]);
    fs.rename("/a/renamed note.txt", "/b/moved.txt").unwrap();
    assert!(names(&mut fs, "/a").is_empty());
    assert_eq!(fs.read("/b/moved.txt").unwrap(), b"note");
    // Move a folder: its ".." must point to the new parent.
    fs.mkdir("/a/inner").unwrap();
    fs.rename("/a/inner", "/b/inner").unwrap();
    fs.write("/b/inner/x.txt", b"x").unwrap();
    assert_eq!(fs.read("/b/inner/x.txt").unwrap(), b"x");
    assert_eq!(fs.rename("/b", "/b/inner/b2").unwrap_err(), Error::BadName);
    fs.delete("/b/moved.txt").unwrap();
    fs.delete("/b/inner/x.txt").unwrap();
    fs.delete("/b/inner").unwrap();
    assert!(!fs.exists("/b/inner"));
}
