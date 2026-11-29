//! Write a disk image with lots of activity, for checking with fsck_msdos.
use fat32::*;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};

struct FileDisk(std::fs::File);
impl BlockDevice for FileDisk {
    fn read(&mut self, s: u64, buf: &mut [u8]) -> Result<(), Error> {
        self.0.seek(SeekFrom::Start(s * 512)).map_err(|_| Error::Device)?;
        self.0.read_exact(buf).map_err(|_| Error::Device)
    }
    fn write(&mut self, s: u64, buf: &[u8]) -> Result<(), Error> {
        self.0.seek(SeekFrom::Start(s * 512)).map_err(|_| Error::Device)?;
        self.0.write_all(buf).map_err(|_| Error::Device)
    }
}

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).unwrap();
    file.set_len(300 << 20).unwrap();
    let mut disk = FileDisk(file);
    format(&mut disk, (300 << 20) / 512).unwrap();
    let mut fs = Fat32::mount(disk).unwrap();
    fs.mkdir("/apps").unwrap();
    fs.mkdir("/home").unwrap();
    fs.mkdir("/system").unwrap();
    for i in 0..50 {
        fs.write(&format!("/home/note number {i}.txt"), format!("note {i}\n").repeat(i * 100).as_bytes()).unwrap();
    }
    for i in (0..50).step_by(3) {
        fs.delete(&format!("/home/note number {i}.txt")).unwrap();
    }
    fs.write("/apps/calculator.aex", &vec![7u8; 9000]).unwrap();
    fs.write("/apps/calculator.aex", b"replaced").unwrap();
    fs.mkdir("/home/projects").unwrap();
    fs.rename("/home/note number 1.txt", "/home/projects/first note.txt").unwrap();
    fs.rename("/home/projects", "/apps/projects").unwrap();
    println!("ok: {:?}", fs.list("/home").unwrap().len());
}
