//! aex-pack: build an AEX file from a compiled program and its text sections.
//!
//!   aex-pack --elf <file> --kind kernel|program|library \
//!            --manifest m.toml [--intent i.md] [--history h.toml]
//!            [--docs d.md] [--hooks k.toml] -o out.aex
//!
//! The Rust compiler outputs ELF files (the standard format on Linux). We
//! take the parts the CPU needs — the "loadable segments" — lay them out as
//! one memory image, and store that as the CODE section next to the
//! human-readable sections.

use aex::{Builder, arch, kind, section};
use std::process::exit;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();

    let elf_path = get("--elf").unwrap_or_else(|| usage());
    let out_path = get("-o").unwrap_or_else(|| usage());
    let manifest = get("--manifest").unwrap_or_else(|| usage());
    let kind = match get("--kind").as_deref() {
        Some("kernel") => kind::KERNEL,
        Some("program") => kind::PROGRAM,
        Some("library") => kind::LIBRARY,
        _ => usage(),
    };

    let elf = std::fs::read(&elf_path).unwrap_or_else(|e| fail(&format!("{elf_path}: {e}")));
    let image = load_image(&elf).unwrap_or_else(|e| fail(&format!("{elf_path}: {e}")));

    let mut b = Builder::new(kind, image.load_address, image.entry, image.memory_size);

    // Text sections first, so they appear at the top of the file.
    b.add(section::MANIFEST, arch::ANY, read_text(&manifest));
    for (flag, sec) in [
        ("--intent", section::INTENT),
        ("--history", section::HISTORY),
        ("--docs", section::DOCS),
        ("--hooks", section::HOOKS),
    ] {
        if let Some(path) = get(flag) {
            b.add(sec, arch::ANY, read_text(&path));
        }
    }
    let code_size = image.bytes.len();
    b.add(section::CODE, arch::AARCH64, image.bytes);

    let out = b.build();
    std::fs::write(&out_path, &out).unwrap_or_else(|e| fail(&format!("{out_path}: {e}")));
    println!(
        "aex-pack: {out_path} — {} {} bytes (code {code_size}, memory {}, load at {:#x}, entry {:#x})",
        kind::name(kind),
        out.len(),
        image.memory_size,
        image.load_address,
        image.entry
    );
}

struct Image {
    load_address: u64,
    entry: u64,
    memory_size: u64,
    bytes: Vec<u8>,
}

/// Read a 64-bit little-endian ARM ELF file and build its memory image.
fn load_image(elf: &[u8]) -> Result<Image, String> {
    let u16_at = |at: usize| u16::from_le_bytes(elf[at..at + 2].try_into().unwrap());
    let u32_at = |at: usize| u32::from_le_bytes(elf[at..at + 4].try_into().unwrap());
    let u64_at = |at: usize| u64::from_le_bytes(elf[at..at + 8].try_into().unwrap());

    if elf.len() < 64 || &elf[..4] != b"\x7fELF" || elf[4] != 2 || elf[5] != 1 {
        return Err("not a 64-bit little-endian ELF file".into());
    }
    if u16_at(18) != 183 {
        return Err("not an ARM64 (AArch64) program".into());
    }
    let entry = u64_at(24);
    let ph_offset = u64_at(32) as usize;
    let ph_size = u16_at(54) as usize;
    let ph_count = u16_at(56) as usize;

    // Collect loadable segments: (address, file bytes, memory size).
    const PT_LOAD: u32 = 1;
    let mut segments = Vec::new();
    for i in 0..ph_count {
        let ph = ph_offset + i * ph_size;
        if u32_at(ph) != PT_LOAD || u64_at(ph + 40) == 0 {
            continue;
        }
        let (offset, vaddr, filesz, memsz) =
            (u64_at(ph + 8) as usize, u64_at(ph + 16), u64_at(ph + 32) as usize, u64_at(ph + 40));
        let bytes = elf.get(offset..offset + filesz).ok_or("segment outside file")?;
        segments.push((vaddr, bytes, memsz));
    }
    if segments.is_empty() {
        return Err("no loadable segments".into());
    }

    // One continuous image from the lowest to the highest address.
    let start = segments.iter().map(|s| s.0).min().unwrap();
    let file_end = segments.iter().map(|s| s.0 + s.1.len() as u64).max().unwrap();
    let mem_end = segments.iter().map(|s| s.0 + s.2).max().unwrap();
    let mut bytes = vec![0u8; (file_end - start) as usize];
    for (vaddr, data, _) in &segments {
        let at = (vaddr - start) as usize;
        bytes[at..at + data.len()].copy_from_slice(data);
    }
    Ok(Image { load_address: start, entry, memory_size: mem_end - start, bytes })
}

fn read_text(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")))
}

fn usage() -> ! {
    eprintln!(
        "usage: aex-pack --elf <file> --kind kernel|program|library --manifest <m.toml>\n\
         \x20               [--intent <i.md>] [--history <h.toml>] [--docs <d.md>] [--hooks <k.toml>] -o <out.aex>"
    );
    exit(1)
}

fn fail(msg: &str) -> ! {
    eprintln!("aex-pack: error: {msg}");
    exit(1)
}
