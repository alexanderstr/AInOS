//! AEX — the AI-native EXecutable format (version 0.1).
//!
//! An AEX file is AI-native: besides machine code it carries the program's
//! intent (the prompt it was built from), history, docs and contract, as
//! human-readable text. See docs/aex-format.md for the full specification.
//!
//! Binary layout (all numbers little-endian):
//!
//! ```text
//! offset 0   Header (64 bytes)
//! offset 64  Sections, in order (text sections first, each 16-byte aligned;
//!            CODE is 4096-byte aligned)
//! ...        Section table: one 32-byte entry per section
//! ```
//!
//! This crate is `no_std` so the loader and kernel can use it; building
//! files (`Builder`) needs `alloc`.

#![no_std]

extern crate alloc;

use alloc::vec::Vec;

/// First 10 bytes of every AEX file.
pub const MAGIC: [u8; 10] = *b"SEEDOS-AEX";
/// Magic of files made before the rename (AInOS → SeedOS); still accepted.
pub const LEGACY_MAGIC: [u8; 10] = *b"AINOS-AEX\0";
pub const VERSION_MAJOR: u8 = 0;
pub const VERSION_MINOR: u8 = 1;
pub const HEADER_SIZE: usize = 64;
pub const SECTION_ENTRY_SIZE: usize = 32;

/// What kind of file this is.
pub mod kind {
    pub const PROGRAM: u32 = 0;
    pub const KERNEL: u32 = 1;
    pub const LIBRARY: u32 = 2;
    pub const INTERFACE: u32 = 3;

    pub fn name(kind: u32) -> &'static str {
        match kind {
            PROGRAM => "program",
            KERNEL => "kernel",
            LIBRARY => "library",
            INTERFACE => "interface",
            _ => "unknown",
        }
    }
}

/// Section types. Text sections (MANIFEST..SOURCE) are UTF-8.
pub mod section {
    pub const MANIFEST: u32 = 1; // TOML: identity, contract, origin
    pub const INTENT: u32 = 2; // consolidated prompt: the real "source"
    pub const HISTORY: u32 = 3; // TOML: follow-up prompts of this version
    pub const DOCS: u32 = 4; // Markdown, for humans and the AI
    pub const HOOKS: u32 = 5; // TOML: prompts for the brain (on_start, ...)
    pub const TESTS: u32 = 6; // the contract the code must pass
    pub const SOURCE: u32 = 7; // pinned generated source code
    pub const CODE: u32 = 8; // machine code + data image, one per arch
    pub const DATA: u32 = 9; // extra binary data
    pub const RELOC: u32 = 10; // reserved: relocations
    pub const HASH: u32 = 11; // reserved: SHA-256 of the file

    pub fn name(kind: u32) -> &'static str {
        match kind {
            MANIFEST => "MANIFEST",
            INTENT => "INTENT",
            HISTORY => "HISTORY",
            DOCS => "DOCS",
            HOOKS => "HOOKS",
            TESTS => "TESTS",
            SOURCE => "SOURCE",
            CODE => "CODE",
            DATA => "DATA",
            RELOC => "RELOC",
            HASH => "HASH",
            _ => "UNKNOWN",
        }
    }

    pub fn is_text(kind: u32) -> bool {
        (MANIFEST..=SOURCE).contains(&kind)
    }
}

/// CPU architectures (used by CODE sections).
pub mod arch {
    pub const ANY: u32 = 0;
    pub const AARCH64: u32 = 1;
    pub const X86_64: u32 = 2;
    /// SeedOS bytecode: compiled from SOURCE, runs on any CPU (script crate).
    pub const SEED_BYTECODE: u32 = 16;

    pub fn name(arch: u32) -> &'static str {
        match arch {
            ANY => "any",
            AARCH64 => "aarch64",
            X86_64 => "x86_64",
            SEED_BYTECODE => "seed-bytecode",
            _ => "unknown",
        }
    }
}

/// The fixed 64-byte header.
#[derive(Clone, Copy, Debug)]
pub struct Header {
    pub version_major: u8,
    pub version_minor: u8,
    pub kind: u32,
    pub section_count: u16,
    /// v0.1: the CODE image must be placed at exactly this address.
    pub load_address: u64,
    /// Address to jump to.
    pub entry: u64,
    /// Total memory the image needs (CODE size + zero-filled rest, e.g. stack).
    pub memory_size: u64,
    pub section_table_offset: u64,
}

/// One entry of the section table.
#[derive(Clone, Copy, Debug)]
pub struct Section {
    pub kind: u32,
    pub arch: u32,
    pub offset: u64,
    pub size: u64,
}

/// A parsed AEX file (borrowing the file's bytes).
pub struct Aex<'a> {
    pub header: Header,
    data: &'a [u8],
}

impl<'a> Aex<'a> {
    /// Check and parse a file. Never panics on bad input.
    pub fn parse(data: &'a [u8]) -> Result<Aex<'a>, &'static str> {
        if data.len() < HEADER_SIZE || (data[..10] != MAGIC && data[..10] != LEGACY_MAGIC) {
            return Err("not an AEX file");
        }
        let header = Header {
            version_major: data[10],
            version_minor: data[11],
            section_count: u16_at(data, 12),
            kind: u32_at(data, 16),
            load_address: u64_at(data, 24),
            entry: u64_at(data, 32),
            memory_size: u64_at(data, 40),
            section_table_offset: u64_at(data, 48),
        };
        if header.version_major != VERSION_MAJOR {
            return Err("unsupported AEX version");
        }
        let table_end = (header.section_table_offset as usize)
            .checked_add(header.section_count as usize * SECTION_ENTRY_SIZE)
            .ok_or("bad section table")?;
        if table_end > data.len() {
            return Err("section table is outside the file");
        }
        let aex = Aex { header, data };
        for s in aex.sections() {
            let end = s.offset.checked_add(s.size).ok_or("bad section")?;
            if end > data.len() as u64 {
                return Err("a section is outside the file");
            }
        }
        Ok(aex)
    }

    pub fn sections(&self) -> impl Iterator<Item = Section> + '_ {
        let table = self.header.section_table_offset as usize;
        (0..self.header.section_count as usize).map(move |i| {
            let at = table + i * SECTION_ENTRY_SIZE;
            Section {
                kind: u32_at(self.data, at),
                arch: u32_at(self.data, at + 4),
                offset: u64_at(self.data, at + 8),
                size: u64_at(self.data, at + 16),
            }
        })
    }

    /// The bytes of a section (validated in `parse`).
    pub fn bytes(&self, s: &Section) -> &'a [u8] {
        &self.data[s.offset as usize..(s.offset + s.size) as usize]
    }

    /// First section of this kind.
    pub fn section(&self, kind: u32) -> Option<&'a [u8]> {
        self.sections().find(|s| s.kind == kind).map(|s| self.bytes(&s))
    }

    /// A text section as a string.
    pub fn text(&self, kind: u32) -> Option<&'a str> {
        self.section(kind).and_then(|b| core::str::from_utf8(b).ok())
    }

    /// The CODE image for an architecture.
    pub fn code_for(&self, arch: u32) -> Option<&'a [u8]> {
        self.sections()
            .find(|s| s.kind == section::CODE && s.arch == arch)
            .map(|s| self.bytes(&s))
    }
}

/// Builds an AEX file. Sections are written in the order they are added,
/// so add text sections (MANIFEST first) before CODE.
pub struct Builder {
    pub kind: u32,
    pub load_address: u64,
    pub entry: u64,
    pub memory_size: u64,
    sections: Vec<(u32, u32, Vec<u8>)>,
}

impl Builder {
    pub fn new(kind: u32, load_address: u64, entry: u64, memory_size: u64) -> Builder {
        Builder { kind, load_address, entry, memory_size, sections: Vec::new() }
    }

    pub fn add(&mut self, kind: u32, arch: u32, bytes: Vec<u8>) {
        self.sections.push((kind, arch, bytes));
    }

    pub fn build(self) -> Vec<u8> {
        let mut out = alloc::vec![0u8; HEADER_SIZE];
        let mut table = Vec::new();

        for (kind, arch, bytes) in &self.sections {
            // Machine code is page-aligned (it's mapped as-is); bytecode needn't be.
            let align = if *kind == section::CODE && *arch != arch::SEED_BYTECODE { 4096 } else { 16 };
            out.resize(out.len().next_multiple_of(align), 0);
            let offset = out.len() as u64;
            out.extend_from_slice(bytes);
            table.push(Section { kind: *kind, arch: *arch, offset, size: bytes.len() as u64 });
        }

        out.resize(out.len().next_multiple_of(16), 0);
        let table_offset = out.len() as u64;
        for s in &table {
            out.extend_from_slice(&s.kind.to_le_bytes());
            out.extend_from_slice(&s.arch.to_le_bytes());
            out.extend_from_slice(&s.offset.to_le_bytes());
            out.extend_from_slice(&s.size.to_le_bytes());
            out.extend_from_slice(&[0u8; 8]); // reserved
        }

        // Header
        out[..10].copy_from_slice(&MAGIC);
        out[10] = VERSION_MAJOR;
        out[11] = VERSION_MINOR;
        out[12..14].copy_from_slice(&(table.len() as u16).to_le_bytes());
        out[16..20].copy_from_slice(&self.kind.to_le_bytes());
        out[24..32].copy_from_slice(&self.load_address.to_le_bytes());
        out[32..40].copy_from_slice(&self.entry.to_le_bytes());
        out[40..48].copy_from_slice(&self.memory_size.to_le_bytes());
        out[48..56].copy_from_slice(&table_offset.to_le_bytes());
        out
    }
}

fn u16_at(d: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([d[at], d[at + 1]])
}
fn u32_at(d: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(d[at..at + 4].try_into().unwrap())
}
fn u64_at(d: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(d[at..at + 8].try_into().unwrap())
}
