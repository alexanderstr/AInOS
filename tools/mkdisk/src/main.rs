//! mkdisk: build a FAT32 disk image from a folder.
//!
//!   mkdisk <folder> <disk.img>
//!
//! Writes the image byte by byte — no mounting, no external tools. The disk
//! has no partition table ("superfloppy"); UEFI reads that fine.
//!
//! FAT32 in one picture:
//!
//! ```text
//! sector 0      boot sector: geometry (sector size, cluster size, FAT size...)
//! sector 1      FSInfo: free-space hint
//! sector 6, 7   backup copies of sectors 0 and 1
//! sector 32...  FAT #1, then FAT #2 (a copy): one 4-byte entry per cluster,
//!               holding the NEXT cluster of the same file (a linked list)
//! data region   cluster 2, 3, 4, ... (4 KB each). Folders are lists of
//!               32-byte entries; files are their bytes.
//! ```

use std::fs::{self, File};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::exit;

const SECTOR: u64 = 512;
const SECTORS_PER_CLUSTER: u64 = 8;
const CLUSTER: u64 = SECTOR * SECTORS_PER_CLUSTER; // 4 KB
const RESERVED_SECTORS: u64 = 32;
const FAT_COUNT: u64 = 2;
/// FAT32 needs at least 65,525 clusters; with 4 KB clusters that's ~256 MB.
const MIN_DISK_BYTES: u64 = 300 << 20;
const EXTRA_SPACE: u64 = 64 << 20;
const END_OF_CHAIN: u32 = 0x0FFF_FFFF;
/// Date stamped on every entry: 2026-11-28 (FAT format: years since 1980).
const FAT_DATE: u16 = ((2026 - 1980) << 9) | (11 << 5) | 28;

enum Kind {
    Dir(Vec<Node>),
    File(PathBuf, u64),
}

struct Node {
    name: String,
    kind: Kind,
    first_cluster: u32,
    clusters: u32,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [src, out] = args.as_slice() else {
        eprintln!("usage: mkdisk <folder> <disk.img>");
        exit(1)
    };

    let mut root = Node { name: String::new(), kind: Kind::Dir(scan(Path::new(src))), first_cluster: 0, clusters: 0 };

    // Give every folder and file its clusters, one after another from cluster 2.
    let mut next_cluster = 2u32;
    assign_clusters(&mut root, true, &mut next_cluster);
    let used_clusters = (next_cluster - 2) as u64;

    // Disk geometry.
    let disk_bytes = (used_clusters * CLUSTER + EXTRA_SPACE).max(MIN_DISK_BYTES).next_multiple_of(1 << 20);
    let total_sectors = disk_bytes / SECTOR;
    let mut fat_sectors = 1;
    loop {
        let data_sectors = total_sectors - RESERVED_SECTORS - FAT_COUNT * fat_sectors;
        let clusters = data_sectors / SECTORS_PER_CLUSTER;
        let needed = ((clusters + 2) * 4).div_ceil(SECTOR);
        if needed <= fat_sectors {
            break;
        }
        fat_sectors = needed;
    }
    let data_start = (RESERVED_SECTORS + FAT_COUNT * fat_sectors) * SECTOR;
    let cluster_count = (total_sectors - RESERVED_SECTORS - FAT_COUNT * fat_sectors) / SECTORS_PER_CLUSTER;

    // The FAT: link each node's clusters into a chain.
    let mut fat = vec![0u32; (cluster_count + 2) as usize];
    fat[0] = 0x0FFF_FFF8; // media type
    fat[1] = END_OF_CHAIN;
    build_fat(&root, &mut fat);

    // Write the image. Start with an empty (sparse) file of the full size.
    let mut img = File::create(out).unwrap_or_else(|e| fail(&format!("{out}: {e}")));
    img.set_len(disk_bytes).unwrap();

    let boot = boot_sector(total_sectors, fat_sectors);
    let info = fs_info(cluster_count - used_clusters, next_cluster);
    for (sector, data) in [(0, &boot), (1, &info), (6, &boot), (7, &info)] {
        write_at(&mut img, sector * SECTOR, data);
    }
    let fat_bytes: Vec<u8> = fat.iter().flat_map(|e| e.to_le_bytes()).collect();
    for copy in 0..FAT_COUNT {
        write_at(&mut img, (RESERVED_SECTORS + copy * fat_sectors) * SECTOR, &fat_bytes);
    }
    write_node(&mut img, &root, &root, None, data_start);

    println!("mkdisk: {out} — FAT32, {} MB, {} files/folders, {:.0} MB used", disk_bytes >> 20, count(&root) - 1, (used_clusters * CLUSTER) as f64 / 1048576.0);
}

/// Read a folder into a tree (sorted, so the image is the same every time).
fn scan(dir: &Path) -> Vec<Node> {
    let mut entries: Vec<_> = fs::read_dir(dir).unwrap_or_else(|e| fail(&format!("{}: {e}", dir.display()))).flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    entries
        .into_iter()
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let meta = e.metadata().unwrap();
            let kind = if meta.is_dir() { Kind::Dir(scan(&e.path())) } else { Kind::File(e.path(), meta.len()) };
            Node { name, kind, first_cluster: 0, clusters: 0 }
        })
        .collect()
}

fn count(node: &Node) -> usize {
    match &node.kind {
        Kind::Dir(children) => 1 + children.iter().map(count).sum::<usize>(),
        Kind::File(..) => 1,
    }
}

fn assign_clusters(node: &mut Node, is_root: bool, next: &mut u32) {
    let bytes = match &node.kind {
        Kind::File(_, size) => *size,
        Kind::Dir(children) => {
            let dots = if is_root { 0 } else { 2 };
            let entries: u64 = children.iter().map(|c| 1 + long_name_entries(&c.name) as u64).sum();
            (entries + dots) * 32
        }
    };
    let clusters = if matches!(node.kind, Kind::Dir(_)) { bytes.div_ceil(CLUSTER).max(1) } else { bytes.div_ceil(CLUSTER) };
    node.clusters = clusters as u32;
    node.first_cluster = if clusters > 0 { *next } else { 0 };
    *next += clusters as u32;
    if let Kind::Dir(children) = &mut node.kind {
        for child in children {
            assign_clusters(child, false, next);
        }
    }
}

fn build_fat(node: &Node, fat: &mut [u32]) {
    for i in 0..node.clusters {
        let c = (node.first_cluster + i) as usize;
        fat[c] = if i + 1 == node.clusters { END_OF_CHAIN } else { c as u32 + 1 };
    }
    if let Kind::Dir(children) = &node.kind {
        for child in children {
            build_fat(child, fat);
        }
    }
}

/// Write a folder's entries (and recursively its contents) or a file's bytes.
fn write_node(img: &mut File, node: &Node, root: &Node, parent: Option<&Node>, data_start: u64) {
    let offset = |cluster: u32| data_start + (cluster as u64 - 2) * CLUSTER;
    match &node.kind {
        Kind::File(path, _) => {
            if node.clusters > 0 {
                let data = fs::read(path).unwrap_or_else(|e| fail(&format!("{}: {e}", path.display())));
                write_at(img, offset(node.first_cluster), &data);
            }
        }
        Kind::Dir(children) => {
            let mut entries = Vec::new();
            let is_root = std::ptr::eq(node, root);
            if !is_root {
                entries.extend(short_entry(b".          ", 0x10, node.first_cluster, 0));
                let parent_cluster = parent.filter(|p| !std::ptr::eq(*p, root)).map_or(0, |p| p.first_cluster);
                entries.extend(short_entry(b"..         ", 0x10, parent_cluster, 0));
            }
            let mut used_short_names = Vec::new();
            for child in children {
                let short = short_name(&child.name, &mut used_short_names);
                if long_name_entries(&child.name) > 0 {
                    entries.extend(long_name(&child.name, &short));
                }
                let (attr, size) = match &child.kind {
                    Kind::Dir(_) => (0x10, 0),
                    Kind::File(_, size) => (0x20, *size as u32),
                };
                entries.extend(short_entry(&short, attr, child.first_cluster, size));
            }
            write_at(img, offset(node.first_cluster), &entries);
            for child in children {
                write_node(img, child, root, Some(node), data_start);
            }
        }
    }
}

/// A classic 32-byte directory entry.
fn short_entry(name: &[u8; 11], attr: u8, cluster: u32, size: u32) -> [u8; 32] {
    let mut e = [0u8; 32];
    e[..11].copy_from_slice(name);
    e[11] = attr;
    e[16..18].copy_from_slice(&FAT_DATE.to_le_bytes()); // created
    e[18..20].copy_from_slice(&FAT_DATE.to_le_bytes()); // accessed
    e[20..22].copy_from_slice(&((cluster >> 16) as u16).to_le_bytes());
    e[24..26].copy_from_slice(&FAT_DATE.to_le_bytes()); // modified
    e[26..28].copy_from_slice(&(cluster as u16).to_le_bytes());
    e[28..32].copy_from_slice(&size.to_le_bytes());
    e
}

/// Is `name` already a valid uppercase 8.3 name (like BOOTAA64.EFI)?
fn is_plain_83(name: &str) -> bool {
    let (base, ext) = name.split_once('.').unwrap_or((name, ""));
    let ok = |s: &str, max| !s.is_empty() && s.len() <= max && s.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
    ok(base, 8) && (ext.is_empty() || ok(ext, 3)) && name.matches('.').count() <= 1
}

/// How many extra "long name" entries a name needs (13 characters each).
fn long_name_entries(name: &str) -> usize {
    if is_plain_83(name) { 0 } else { name.encode_utf16().count().div_ceil(13) }
}

/// The 8.3 short name: uppercase, e.g. "stories15M.bin" → "STORIE~1BIN".
fn short_name(name: &str, used: &mut Vec<[u8; 11]>) -> [u8; 11] {
    let mut out = [b' '; 11];
    let clean = |s: &str| -> Vec<u8> {
        s.bytes().filter(|b| b.is_ascii_alphanumeric() || *b == b'_').map(|b| b.to_ascii_uppercase()).collect()
    };
    let (base, ext) = name.rsplit_once('.').unwrap_or((name, ""));
    let (base, ext) = (clean(base), clean(ext));
    for (o, b) in out[8..].iter_mut().zip(ext.iter().take(3)) {
        *o = *b;
    }
    if is_plain_83(name) || (base.len() <= 8 && !used.iter().any(|u| u[..base.len()] == base[..])) && name.to_ascii_uppercase().as_bytes() == [&base[..], if ext.is_empty() { b"" } else { b"." }, &ext[..]].concat() {
        out[..base.len()].copy_from_slice(&base);
    } else {
        // Shorten with a ~N suffix until unique.
        for n in 1.. {
            let suffix = format!("~{n}");
            let keep = (8 - suffix.len()).min(base.len());
            out[..8].fill(b' ');
            out[..keep].copy_from_slice(&base[..keep]);
            out[keep..keep + suffix.len()].copy_from_slice(suffix.as_bytes());
            if !used.contains(&out) {
                break;
            }
        }
    }
    used.push(out);
    out
}

/// Long-name entries for `name`, last part first (that's how FAT stores them).
fn long_name(name: &str, short: &[u8; 11]) -> Vec<u8> {
    let checksum = short.iter().fold(0u8, |sum, &b| (sum >> 1).wrapping_add(sum << 7).wrapping_add(b));
    let mut units: Vec<u16> = name.encode_utf16().collect();
    let parts = units.len().div_ceil(13);
    units.push(0);
    units.resize(parts * 13, 0xFFFF);

    let mut out = Vec::new();
    for part in (0..parts).rev() {
        let chunk = &units[part * 13..part * 13 + 13];
        let mut e = [0u8; 32];
        e[0] = (part as u8 + 1) | if part + 1 == parts { 0x40 } else { 0 };
        e[11] = 0x0F; // "long name" marker
        e[13] = checksum;
        let positions = [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
        for (&at, &u) in positions.iter().zip(chunk) {
            e[at..at + 2].copy_from_slice(&u.to_le_bytes());
        }
        out.extend(e);
    }
    out
}

fn boot_sector(total_sectors: u64, fat_sectors: u64) -> [u8; 512] {
    let mut b = [0u8; 512];
    b[0..3].copy_from_slice(&[0xEB, 0x58, 0x90]); // jump (unused on UEFI)
    b[3..11].copy_from_slice(b"SEEDOS  ");
    b[11..13].copy_from_slice(&(SECTOR as u16).to_le_bytes());
    b[13] = SECTORS_PER_CLUSTER as u8;
    b[14..16].copy_from_slice(&(RESERVED_SECTORS as u16).to_le_bytes());
    b[16] = FAT_COUNT as u8;
    b[21] = 0xF8; // fixed disk
    b[24..26].copy_from_slice(&32u16.to_le_bytes()); // sectors per track (legacy)
    b[26..28].copy_from_slice(&64u16.to_le_bytes()); // heads (legacy)
    b[32..36].copy_from_slice(&(total_sectors as u32).to_le_bytes());
    b[36..40].copy_from_slice(&(fat_sectors as u32).to_le_bytes());
    b[44..48].copy_from_slice(&2u32.to_le_bytes()); // root folder = cluster 2
    b[48..50].copy_from_slice(&1u16.to_le_bytes()); // FSInfo sector
    b[50..52].copy_from_slice(&6u16.to_le_bytes()); // backup boot sector
    b[64] = 0x80; // drive number
    b[66] = 0x29; // extended boot signature
    b[67..71].copy_from_slice(&0x41494E4Fu32.to_le_bytes()); // volume id "AINO"
    b[71..82].copy_from_slice(b"SEEDOS     ");
    b[82..90].copy_from_slice(b"FAT32   ");
    b[510] = 0x55;
    b[511] = 0xAA;
    b
}

fn fs_info(free_clusters: u64, next_free: u32) -> [u8; 512] {
    let mut s = [0u8; 512];
    s[0..4].copy_from_slice(&0x4161_5252u32.to_le_bytes());
    s[484..488].copy_from_slice(&0x6141_7272u32.to_le_bytes());
    s[488..492].copy_from_slice(&(free_clusters as u32).to_le_bytes());
    s[492..496].copy_from_slice(&next_free.to_le_bytes());
    s[508..512].copy_from_slice(&0xAA55_0000u32.to_le_bytes());
    s
}

fn write_at(img: &mut File, offset: u64, data: &[u8]) {
    img.seek(SeekFrom::Start(offset)).unwrap();
    img.write_all(data).unwrap_or_else(|e| fail(&format!("write: {e}")));
}

fn fail(msg: &str) -> ! {
    eprintln!("mkdisk: error: {msg}");
    exit(1)
}
