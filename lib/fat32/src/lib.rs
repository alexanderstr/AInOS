//! FAT32: read and write files and folders on a disk.
//!
//! The same format `tools/mkdisk` writes (see its comments for the layout):
//!   boot sector (geometry) · FAT (cluster chains) · data (4 KB clusters)
//!
//! Works over any `BlockDevice` (read/write 512-byte sectors), so it runs on
//! the Mac against an image file (tests) and inside SeedOS on a virtio disk.
//! Paths look like "/apps/calculator.aex"; names are case-insensitive.

#![cfg_attr(not(test), no_std)]

extern crate alloc;

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

pub const SECTOR: usize = 512;
const END_OF_CHAIN: u32 = 0x0FFF_FFF8;
const ATTR_DIR: u8 = 0x10;
const ATTR_ARCHIVE: u8 = 0x20;
const ATTR_VOLUME: u8 = 0x08;
const ATTR_LONG_NAME: u8 = 0x0F;
const ENTRY_FREE: u8 = 0xE5;
/// Date stamped on new entries: 2026-11-28 (no real-time clock yet).
const FAT_DATE: u16 = ((2026 - 1980) << 9) | (11 << 5) | 28;

/// A disk: reads and writes whole 512-byte sectors.
pub trait BlockDevice {
    fn read(&mut self, sector: u64, buf: &mut [u8]) -> Result<(), Error>;
    fn write(&mut self, sector: u64, buf: &[u8]) -> Result<(), Error>;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Error {
    Device,
    NotFat32,
    NotFound,
    NotAFolder,
    IsAFolder,
    AlreadyExists,
    FolderNotEmpty,
    DiskFull,
    BadName,
}

impl Error {
    pub fn message(&self) -> &'static str {
        match self {
            Error::Device => "disk error",
            Error::NotFat32 => "not a FAT32 disk",
            Error::NotFound => "not found",
            Error::NotAFolder => "not a folder",
            Error::IsAFolder => "is a folder",
            Error::AlreadyExists => "already exists",
            Error::FolderNotEmpty => "folder is not empty",
            Error::DiskFull => "disk is full",
            Error::BadName => "invalid name",
        }
    }
}

type R<T> = Result<T, Error>;

/// One entry of a folder listing.
#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    pub is_dir: bool,
    pub size: u32,
    pub first_cluster: u32,
    /// Where the 8.3 entry lives: (folder cluster, byte offset in it).
    location: (u32, usize),
    /// Long-name entries belonging to it (deleted together).
    long_name_locations: Vec<(u32, usize)>,
}

pub struct Fat32<D: BlockDevice> {
    dev: D,
    sectors_per_cluster: u32,
    reserved_sectors: u32,
    fat_count: u32,
    fat_sectors: u32,
    root_cluster: u32,
    data_start: u32,
    cluster_count: u32,
    /// Where to start looking for a free cluster.
    next_free: u32,
    /// One cached FAT sector: (sector number, bytes).
    fat_cache: Option<(u32, Vec<u8>)>,
}

impl<D: BlockDevice> Fat32<D> {
    /// Read the boot sector and check this is FAT32 with 512-byte sectors.
    pub fn mount(mut dev: D) -> R<Fat32<D>> {
        let mut b = vec![0u8; SECTOR];
        dev.read(0, &mut b)?;
        let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]) as u32;
        let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        if b[510] != 0x55 || b[511] != 0xAA || u16_at(11) != SECTOR as u32 || u16_at(22) != 0 {
            return Err(Error::NotFat32);
        }
        let sectors_per_cluster = b[13] as u32;
        let reserved_sectors = u16_at(14);
        let fat_count = b[16] as u32;
        let total_sectors = u32_at(32);
        let fat_sectors = u32_at(36);
        let data_start = reserved_sectors + fat_count * fat_sectors;
        if sectors_per_cluster == 0 || fat_sectors == 0 {
            return Err(Error::NotFat32);
        }
        Ok(Fat32 {
            dev,
            sectors_per_cluster,
            reserved_sectors,
            fat_count,
            fat_sectors,
            root_cluster: u32_at(44),
            data_start,
            cluster_count: (total_sectors - data_start) / sectors_per_cluster,
            next_free: 2,
            fat_cache: None,
        })
    }

    fn cluster_bytes(&self) -> usize {
        self.sectors_per_cluster as usize * SECTOR
    }

    fn cluster_sector(&self, cluster: u32) -> u64 {
        (self.data_start + (cluster - 2) * self.sectors_per_cluster) as u64
    }

    fn read_cluster(&mut self, cluster: u32, buf: &mut [u8]) -> R<()> {
        let s = self.cluster_sector(cluster);
        self.dev.read(s, buf)
    }

    fn write_cluster(&mut self, cluster: u32, buf: &[u8]) -> R<()> {
        let s = self.cluster_sector(cluster);
        self.dev.write(s, buf)
    }

    // ---- the FAT: cluster chains ----

    fn fat_location(&self, cluster: u32) -> (u32, usize) {
        let byte = cluster as usize * 4;
        (self.reserved_sectors + (byte / SECTOR) as u32, byte % SECTOR)
    }

    fn fat_get(&mut self, cluster: u32) -> R<u32> {
        let (sector, offset) = self.fat_location(cluster);
        if self.fat_cache.as_ref().map(|c| c.0) != Some(sector) {
            let mut buf = vec![0u8; SECTOR];
            self.dev.read(sector as u64, &mut buf)?;
            self.fat_cache = Some((sector, buf));
        }
        let b = &self.fat_cache.as_ref().unwrap().1;
        Ok(u32::from_le_bytes([b[offset], b[offset + 1], b[offset + 2], b[offset + 3]]) & 0x0FFF_FFFF)
    }

    /// Set a FAT entry in every copy of the FAT.
    fn fat_set(&mut self, cluster: u32, value: u32) -> R<()> {
        let (sector, offset) = self.fat_location(cluster);
        self.fat_get(cluster)?; // load the sector into the cache
        let buf = &mut self.fat_cache.as_mut().unwrap().1;
        buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        let buf = buf.clone();
        for copy in 0..self.fat_count {
            self.dev.write((sector + copy * self.fat_sectors) as u64, &buf)?;
        }
        Ok(())
    }

    /// All clusters of a file or folder, in order.
    fn chain(&mut self, first: u32) -> R<Vec<u32>> {
        let mut out = Vec::new();
        let mut c = first;
        while (2..END_OF_CHAIN).contains(&c) {
            out.push(c);
            if out.len() > self.cluster_count as usize {
                return Err(Error::Device); // loop in the chain: damaged disk
            }
            c = self.fat_get(c)?;
        }
        Ok(out)
    }

    /// Find a free cluster and mark it as the end of a chain.
    fn allocate_cluster(&mut self) -> R<u32> {
        let total = self.cluster_count + 2;
        for i in 0..self.cluster_count {
            let c = 2 + (self.next_free - 2 + i) % self.cluster_count;
            if c < total && self.fat_get(c)? == 0 {
                self.fat_set(c, 0x0FFF_FFFF)?;
                self.next_free = c + 1;
                if self.next_free >= total {
                    self.next_free = 2;
                }
                return Ok(c);
            }
        }
        Err(Error::DiskFull)
    }

    fn free_chain(&mut self, first: u32) -> R<()> {
        for c in self.chain(first)? {
            self.fat_set(c, 0)?;
        }
        Ok(())
    }

    // ---- folders ----

    /// Read a folder's entries (without "." and "..").
    fn read_folder(&mut self, cluster: u32) -> R<Vec<Entry>> {
        let mut entries = Vec::new();
        let mut long: Vec<(u8, [u16; 13])> = Vec::new();
        let mut long_locations = Vec::new();
        let mut buf = vec![0u8; self.cluster_bytes()];
        for c in self.chain(cluster)? {
            self.read_cluster(c, &mut buf)?;
            for (i, e) in buf.chunks_exact(32).enumerate() {
                let offset = i * 32;
                match e[0] {
                    0x00 => return Ok(entries),
                    ENTRY_FREE => {
                        long.clear();
                        long_locations.clear();
                        continue;
                    }
                    _ => {}
                }
                let attr = e[11];
                if attr == ATTR_LONG_NAME {
                    let mut units = [0u16; 13];
                    for (k, &at) in [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30].iter().enumerate() {
                        units[k] = u16::from_le_bytes([e[at], e[at + 1]]);
                    }
                    long.push((e[0] & 0x1F, units));
                    long_locations.push((c, offset));
                    continue;
                }
                if attr & ATTR_VOLUME != 0 || e[0] == b'.' {
                    long.clear();
                    long_locations.clear();
                    continue;
                }
                let name = if !long.is_empty() {
                    long.sort_by_key(|(seq, _)| *seq);
                    let units: Vec<u16> = long.iter().flat_map(|(_, u)| u.iter().copied()).take_while(|&u| u != 0 && u != 0xFFFF).collect();
                    String::from_utf16_lossy(&units)
                } else {
                    short_to_string(&e[..11], e[12])
                };
                let first_cluster = (u16::from_le_bytes([e[20], e[21]]) as u32) << 16 | u16::from_le_bytes([e[26], e[27]]) as u32;
                entries.push(Entry {
                    name,
                    is_dir: attr & ATTR_DIR != 0,
                    size: u32::from_le_bytes([e[28], e[29], e[30], e[31]]),
                    first_cluster,
                    location: (c, offset),
                    long_name_locations: core::mem::take(&mut long_locations),
                });
                long.clear();
            }
        }
        Ok(entries)
    }

    /// Follow a path to a folder's first cluster.
    fn folder_cluster(&mut self, path: &str) -> R<u32> {
        let mut cluster = self.root_cluster;
        for part in path.split('/').filter(|p| !p.is_empty()) {
            let e = self.find(cluster, part)?.ok_or(Error::NotFound)?;
            if !e.is_dir {
                return Err(Error::NotAFolder);
            }
            cluster = if e.first_cluster == 0 { self.root_cluster } else { e.first_cluster };
        }
        Ok(cluster)
    }

    fn find(&mut self, folder: u32, name: &str) -> R<Option<Entry>> {
        Ok(self.read_folder(folder)?.into_iter().find(|e| e.name.eq_ignore_ascii_case(name)))
    }

    /// (parent folder cluster, last path part)
    fn split_path<'p>(&mut self, path: &'p str) -> R<(u32, &'p str)> {
        let path = path.trim_end_matches('/');
        let (parent, name) = path.rsplit_once('/').unwrap_or(("", path));
        if name.is_empty() || name == "." || name == ".." || name.contains(['\\', ':', '*', '?', '"', '<', '>', '|']) {
            return Err(Error::BadName);
        }
        Ok((self.folder_cluster(parent)?, name))
    }

    /// Write raw 32-byte entries into a folder, finding (or making) room.
    fn add_entries(&mut self, folder: u32, raw: &[[u8; 32]]) -> R<(u32, usize)> {
        let cb = self.cluster_bytes();
        let mut buf = vec![0u8; cb];
        let clusters = self.chain(folder)?;
        // Find `raw.len()` consecutive free slots.
        let mut run: Vec<(u32, usize)> = Vec::new();
        for &c in &clusters {
            self.read_cluster(c, &mut buf)?;
            for i in 0..cb / 32 {
                let first = buf[i * 32];
                if first == 0x00 || first == ENTRY_FREE {
                    run.push((c, i * 32));
                    if run.len() == raw.len() {
                        return self.write_entries(&run, raw);
                    }
                } else {
                    run.clear();
                }
            }
        }
        // No room: add a cluster to the folder.
        let new = self.allocate_cluster()?;
        self.write_cluster(new, &vec![0u8; cb])?;
        self.fat_set(*clusters.last().unwrap(), new)?;
        let need = raw.len() - run.len();
        for i in 0..need {
            run.push((new, i * 32));
        }
        self.write_entries(&run, raw)
    }

    fn write_entries(&mut self, slots: &[(u32, usize)], raw: &[[u8; 32]]) -> R<(u32, usize)> {
        let mut buf = vec![0u8; self.cluster_bytes()];
        let mut loaded = 0;
        for (&(c, off), entry) in slots.iter().zip(raw) {
            if loaded != c {
                if loaded != 0 {
                    self.write_cluster(loaded, &buf)?;
                }
                self.read_cluster(c, &mut buf)?;
                loaded = c;
            }
            buf[off..off + 32].copy_from_slice(entry);
        }
        self.write_cluster(loaded, &buf)?;
        Ok(*slots.last().unwrap())
    }

    /// Change bytes of one existing entry.
    fn patch_entry(&mut self, (c, off): (u32, usize), f: impl FnOnce(&mut [u8])) -> R<()> {
        let mut buf = vec![0u8; self.cluster_bytes()];
        self.read_cluster(c, &mut buf)?;
        f(&mut buf[off..off + 32]);
        self.write_cluster(c, &buf)
    }

    fn remove_entries(&mut self, e: &Entry) -> R<()> {
        for &loc in e.long_name_locations.iter().chain(core::iter::once(&e.location)) {
            self.patch_entry(loc, |b| b[0] = ENTRY_FREE)?;
        }
        Ok(())
    }

    /// Build the long-name + 8.3 entries for a new name.
    fn new_entries(&mut self, folder: u32, name: &str, attr: u8, cluster: u32, size: u32) -> R<Vec<[u8; 32]>> {
        let existing: Vec<[u8; 11]> = {
            let mut shorts = Vec::new();
            let mut buf = vec![0u8; self.cluster_bytes()];
            for c in self.chain(folder)? {
                self.read_cluster(c, &mut buf)?;
                for e in buf.chunks_exact(32) {
                    if e[0] != 0 && e[0] != ENTRY_FREE && e[11] != ATTR_LONG_NAME {
                        shorts.push(e[..11].try_into().unwrap());
                    }
                }
            }
            shorts
        };
        let short = short_name(name, &existing);
        let mut out = long_name_entries(name, &short);
        out.push(short_entry(&short, attr, cluster, size));
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Public API
    // -----------------------------------------------------------------------

    /// List a folder, e.g. "/" or "/apps".
    pub fn list(&mut self, path: &str) -> R<Vec<Entry>> {
        let c = self.folder_cluster(path)?;
        self.read_folder(c)
    }

    /// Information about one file or folder.
    pub fn stat(&mut self, path: &str) -> R<Entry> {
        if path.trim_matches('/').is_empty() {
            return Ok(Entry { name: "/".into(), is_dir: true, size: 0, first_cluster: self.root_cluster, location: (0, 0), long_name_locations: Vec::new() });
        }
        let (parent, name) = self.split_path(path)?;
        self.find(parent, name)?.ok_or(Error::NotFound)
    }

    pub fn exists(&mut self, path: &str) -> bool {
        self.stat(path).is_ok()
    }

    /// Read a whole file.
    pub fn read(&mut self, path: &str) -> R<Vec<u8>> {
        let e = self.stat(path)?;
        if e.is_dir {
            return Err(Error::IsAFolder);
        }
        let mut data = Vec::with_capacity(e.size as usize);
        let mut buf = vec![0u8; self.cluster_bytes()];
        for c in self.chain(e.first_cluster)? {
            self.read_cluster(c, &mut buf)?;
            let take = (e.size as usize - data.len()).min(buf.len());
            data.extend_from_slice(&buf[..take]);
            if data.len() >= e.size as usize {
                break;
            }
        }
        Ok(data)
    }

    /// Create or replace a file.
    pub fn write(&mut self, path: &str, data: &[u8]) -> R<()> {
        let (folder, name) = self.split_path(path)?;
        let existing = self.find(folder, name)?;
        if existing.as_ref().is_some_and(|e| e.is_dir) {
            return Err(Error::IsAFolder);
        }

        // Write the data into fresh clusters first (the old file stays intact until the end).
        let cb = self.cluster_bytes();
        let mut first = 0;
        let mut prev = 0;
        for chunk in data.chunks(cb) {
            let c = self.allocate_cluster()?;
            let mut buf = vec![0u8; cb];
            buf[..chunk.len()].copy_from_slice(chunk);
            self.write_cluster(c, &buf)?;
            if prev != 0 {
                self.fat_set(prev, c)?;
            } else {
                first = c;
            }
            prev = c;
        }

        match existing {
            Some(e) => {
                let size = data.len() as u32;
                self.patch_entry(e.location, |b| {
                    b[20..22].copy_from_slice(&((first >> 16) as u16).to_le_bytes());
                    b[26..28].copy_from_slice(&(first as u16).to_le_bytes());
                    b[28..32].copy_from_slice(&size.to_le_bytes());
                    b[22..24].fill(0);
                    b[24..26].copy_from_slice(&FAT_DATE.to_le_bytes());
                })?;
                if e.first_cluster != 0 {
                    self.free_chain(e.first_cluster)?;
                }
            }
            None => {
                let raw = self.new_entries(folder, name, ATTR_ARCHIVE, first, data.len() as u32)?;
                self.add_entries(folder, &raw)?;
            }
        }
        Ok(())
    }

    /// Create a folder (its parent must exist).
    pub fn mkdir(&mut self, path: &str) -> R<()> {
        let (parent, name) = self.split_path(path)?;
        if self.find(parent, name)?.is_some() {
            return Err(Error::AlreadyExists);
        }
        let c = self.allocate_cluster()?;
        let mut buf = vec![0u8; self.cluster_bytes()];
        buf[..32].copy_from_slice(&short_entry(b".          ", ATTR_DIR, c, 0));
        let parent_ref = if parent == self.root_cluster { 0 } else { parent };
        buf[32..64].copy_from_slice(&short_entry(b"..         ", ATTR_DIR, parent_ref, 0));
        self.write_cluster(c, &buf)?;
        let raw = self.new_entries(parent, name, ATTR_DIR, c, 0)?;
        self.add_entries(parent, &raw)?;
        Ok(())
    }

    /// Delete a file, or an empty folder.
    pub fn delete(&mut self, path: &str) -> R<()> {
        let (parent, name) = self.split_path(path)?;
        let e = self.find(parent, name)?.ok_or(Error::NotFound)?;
        if e.is_dir && !self.read_folder(e.first_cluster)?.is_empty() {
            return Err(Error::FolderNotEmpty);
        }
        self.remove_entries(&e)?;
        if e.first_cluster != 0 {
            self.free_chain(e.first_cluster)?;
        }
        Ok(())
    }

    /// Rename or move a file or folder.
    pub fn rename(&mut self, from: &str, to: &str) -> R<()> {
        let (old_parent, old_name) = self.split_path(from)?;
        let e = self.find(old_parent, old_name)?.ok_or(Error::NotFound)?;
        let (new_parent, new_name) = self.split_path(to)?;
        if self.find(new_parent, new_name)?.is_some() {
            return Err(Error::AlreadyExists);
        }
        if e.is_dir && self.is_inside(new_parent, e.first_cluster)? {
            return Err(Error::BadName); // can't move a folder into itself
        }
        let attr = if e.is_dir { ATTR_DIR } else { ATTR_ARCHIVE };
        let raw = self.new_entries(new_parent, new_name, attr, e.first_cluster, e.size)?;
        self.add_entries(new_parent, &raw)?;
        // Re-read the old entry (adding entries may not move it, but be safe).
        let old = self.find(old_parent, old_name)?.ok_or(Error::NotFound)?;
        self.remove_entries(&old)?;
        if e.is_dir && old_parent != new_parent {
            // Fix the moved folder's ".." entry.
            let parent_ref = if new_parent == self.root_cluster { 0 } else { new_parent };
            self.patch_entry((e.first_cluster, 32), |b| {
                b[20..22].copy_from_slice(&((parent_ref >> 16) as u16).to_le_bytes());
                b[26..28].copy_from_slice(&(parent_ref as u16).to_le_bytes());
            })?;
        }
        Ok(())
    }

    /// Is folder `cluster` the folder `ancestor` or inside it?
    fn is_inside(&mut self, mut cluster: u32, ancestor: u32) -> R<bool> {
        for _ in 0..64 {
            if cluster == ancestor {
                return Ok(true);
            }
            if cluster == self.root_cluster {
                return Ok(false);
            }
            let mut buf = vec![0u8; self.cluster_bytes()];
            self.read_cluster(cluster, &mut buf)?;
            let parent = (u16::from_le_bytes([buf[52], buf[53]]) as u32) << 16 | u16::from_le_bytes([buf[58], buf[59]]) as u32;
            cluster = if parent == 0 { self.root_cluster } else { parent };
        }
        Ok(false)
    }

    /// (free bytes, total bytes)
    pub fn space(&mut self) -> R<(u64, u64)> {
        let mut free = 0u64;
        for c in 2..self.cluster_count + 2 {
            if self.fat_get(c)? == 0 {
                free += 1;
            }
        }
        let cb = self.cluster_bytes() as u64;
        Ok((free * cb, self.cluster_count as u64 * cb))
    }
}

/// Create an empty FAT32 file system on `dev` (`total_sectors` × 512 bytes,
/// at least ~260 MB so FAT32 has enough clusters). Same layout as tools/mkdisk.
pub fn format<D: BlockDevice>(dev: &mut D, total_sectors: u64) -> R<()> {
    const SPC: u64 = 8;
    const RESERVED: u64 = 32;
    let mut fat_sectors = 1;
    loop {
        let clusters = (total_sectors - RESERVED - 2 * fat_sectors) / SPC;
        let needed = ((clusters + 2) * 4).div_ceil(SECTOR as u64);
        if needed <= fat_sectors {
            break;
        }
        fat_sectors = needed;
    }
    let mut b = [0u8; SECTOR];
    b[0..3].copy_from_slice(&[0xEB, 0x58, 0x90]);
    b[3..11].copy_from_slice(b"SEEDOS  ");
    b[11..13].copy_from_slice(&(SECTOR as u16).to_le_bytes());
    b[13] = SPC as u8;
    b[14..16].copy_from_slice(&(RESERVED as u16).to_le_bytes());
    b[16] = 2;
    b[21] = 0xF8;
    b[32..36].copy_from_slice(&(total_sectors as u32).to_le_bytes());
    b[36..40].copy_from_slice(&(fat_sectors as u32).to_le_bytes());
    b[44..48].copy_from_slice(&2u32.to_le_bytes());
    b[48..50].copy_from_slice(&1u16.to_le_bytes());
    b[50..52].copy_from_slice(&6u16.to_le_bytes());
    b[64] = 0x80;
    b[66] = 0x29;
    b[71..82].copy_from_slice(b"SEEDOS DATA");
    b[82..90].copy_from_slice(b"FAT32   ");
    b[510] = 0x55;
    b[511] = 0xAA;
    let mut info = [0u8; SECTOR];
    info[0..4].copy_from_slice(&0x4161_5252u32.to_le_bytes());
    info[484..488].copy_from_slice(&0x6141_7272u32.to_le_bytes());
    info[488..496].fill(0xFF); // free count / next free: unknown
    info[508..512].copy_from_slice(&0xAA55_0000u32.to_le_bytes());
    for (s, data) in [(0, &b), (1, &info), (6, &b), (7, &info)] {
        dev.write(s, data)?;
    }
    // Empty FATs: entries 0 and 1 reserved, cluster 2 = root folder (end of chain).
    let zero = [0u8; SECTOR];
    for copy in 0..2 {
        let start = RESERVED + copy * fat_sectors;
        for s in 0..fat_sectors {
            if s == 0 {
                let mut first = [0u8; SECTOR];
                first[0..4].copy_from_slice(&0x0FFF_FFF8u32.to_le_bytes());
                first[4..8].copy_from_slice(&0x0FFF_FFFFu32.to_le_bytes());
                first[8..12].copy_from_slice(&0x0FFF_FFFFu32.to_le_bytes());
                dev.write(start, &first)?;
            } else {
                dev.write(start + s, &zero)?;
            }
        }
    }
    // Empty root folder.
    let root = RESERVED + 2 * fat_sectors;
    for s in 0..SPC {
        dev.write(root + s, &zero)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Entry encoding (same rules as tools/mkdisk)
// ---------------------------------------------------------------------------

fn short_entry(name: &[u8; 11], attr: u8, cluster: u32, size: u32) -> [u8; 32] {
    let mut e = [0u8; 32];
    e[..11].copy_from_slice(name);
    e[11] = attr;
    e[16..18].copy_from_slice(&FAT_DATE.to_le_bytes());
    e[18..20].copy_from_slice(&FAT_DATE.to_le_bytes());
    e[20..22].copy_from_slice(&((cluster >> 16) as u16).to_le_bytes());
    e[24..26].copy_from_slice(&FAT_DATE.to_le_bytes());
    e[26..28].copy_from_slice(&(cluster as u16).to_le_bytes());
    e[28..32].copy_from_slice(&size.to_le_bytes());
    e
}

/// "README  TXT" → "README.TXT" (lowercased parts if the entry says so).
fn short_to_string(raw: &[u8], case_flags: u8) -> String {
    let base: String = raw[..8].iter().map(|&b| b as char).collect::<String>().trim_end().into();
    let ext: String = raw[8..11].iter().map(|&b| b as char).collect::<String>().trim_end().into();
    let base = if case_flags & 0x08 != 0 { base.to_ascii_lowercase() } else { base };
    let ext = if case_flags & 0x10 != 0 { ext.to_ascii_lowercase() } else { ext };
    if ext.is_empty() { base } else { alloc::format!("{base}.{ext}") }
}

fn is_plain_83(name: &str) -> bool {
    let (base, ext) = name.split_once('.').unwrap_or((name, ""));
    let ok = |s: &str, max| !s.is_empty() && s.len() <= max && s.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
    ok(base, 8) && (ext.is_empty() || ok(ext, 3)) && name.matches('.').count() <= 1
}

/// A unique 8.3 short name, e.g. "calculator.aex" → "CALCUL~1AEX".
fn short_name(name: &str, existing: &[[u8; 11]]) -> [u8; 11] {
    let mut out = [b' '; 11];
    let clean = |s: &str| -> Vec<u8> { s.bytes().filter(|b| b.is_ascii_alphanumeric() || *b == b'_').map(|b| b.to_ascii_uppercase()).collect() };
    let (base, ext) = name.rsplit_once('.').unwrap_or((name, ""));
    let (base, ext) = (clean(base), clean(ext));
    for (o, b) in out[8..].iter_mut().zip(ext.iter().take(3)) {
        *o = *b;
    }
    if is_plain_83(name) {
        out[..base.len()].copy_from_slice(&base);
        return out;
    }
    let base = if base.is_empty() { b"FILE".to_vec() } else { base };
    for n in 1u32.. {
        let suffix = alloc::format!("~{n}");
        let keep = (8 - suffix.len()).min(base.len());
        out[..8].fill(b' ');
        out[..keep].copy_from_slice(&base[..keep]);
        out[keep..keep + suffix.len()].copy_from_slice(suffix.as_bytes());
        if !existing.contains(&out) {
            break;
        }
    }
    out
}

fn long_name_entries(name: &str, short: &[u8; 11]) -> Vec<[u8; 32]> {
    if is_plain_83(name) {
        return Vec::new();
    }
    let checksum = short.iter().fold(0u8, |sum, &b| (sum >> 1).wrapping_add(sum << 7).wrapping_add(b));
    let mut units: Vec<u16> = name.encode_utf16().collect();
    let parts = units.len().div_ceil(13);
    units.push(0);
    units.resize(parts * 13, 0xFFFF);
    let mut out = Vec::new();
    for part in (0..parts).rev() {
        let mut e = [0u8; 32];
        e[0] = (part as u8 + 1) | if part + 1 == parts { 0x40 } else { 0 };
        e[11] = ATTR_LONG_NAME;
        e[13] = checksum;
        for (k, &at) in [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30].iter().enumerate() {
            e[at..at + 2].copy_from_slice(&units[part * 13 + k].to_le_bytes());
        }
        out.push(e);
    }
    out
}

#[cfg(test)]
mod tests;
