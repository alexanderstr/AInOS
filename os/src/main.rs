//! Ainos — step 4: a tiny shell that can read files from disk.
//!
//! The UEFI firmware loads this program and calls `efi_main`. Ainos sets up
//! memory and the disk, then runs a command loop: read a line, run it.

#![no_std] // no standard library: there is no OS underneath us
#![no_main] // no normal `main`; the firmware calls `efi_main` instead

extern crate alloc; // Vec, String, ... (memory comes from memory.rs)

mod console;
mod fs;
mod memory;
mod uefi;

use alloc::string::String;
use console::Console;
use core::panic::PanicInfo;
use fs::FileSystem;

/// Print a line of formatted text: `say!(console, "{} bytes", n)`.
macro_rules! say {
    ($console:expr, $($arg:tt)*) => {{
        $console.print_fmt(format_args!($($arg)*));
        $console.print("\n");
    }};
}

#[unsafe(no_mangle)]
extern "efiapi" fn efi_main(image: uefi::Handle, system_table: *mut uefi::SystemTable) -> usize {
    let boot = unsafe { (*system_table).boot_services };
    memory::init(boot);

    let console = unsafe { Console::new(system_table) };
    console.disable_watchdog();
    console.clear();
    say!(console, "Hello from Ainos!");
    say!(console, "Type 'help' for commands.\n");

    let disk = match unsafe { FileSystem::from_boot_disk(image, boot) } {
        Ok(fs) => Some(fs),
        Err(e) => {
            say!(console, "Warning: can't open the boot disk ({e}). File commands won't work.\n");
            None
        }
    };

    let mut line = [0u8; 256];
    loop {
        console.print("> ");
        let input = console.read_line(&mut line);
        let (command, arg) = input.trim().split_once(' ').unwrap_or((input.trim(), ""));
        let arg = arg.trim();

        match (command, &disk) {
            ("", _) => {}
            ("help", _) => help(&console),
            ("echo", _) => say!(console, "{arg}"),
            ("ls", Some(disk)) => list(&console, disk),
            ("cat", Some(disk)) => cat(&console, disk, arg),
            ("load", Some(disk)) => load(&console, disk, arg),
            ("ls" | "cat" | "load", None) => say!(console, "No disk available."),
            _ => say!(console, "Unknown command '{command}'. Type 'help'."),
        }
    }
}

fn help(console: &Console) {
    say!(console, "Commands:");
    say!(console, "  ls           list files on the disk");
    say!(console, "  cat <file>   show a text file");
    say!(console, "  load <file>  read a file into memory and report its size");
    say!(console, "  echo <text>  print text");
    say!(console, "  help         this list");
}

fn list(console: &Console, disk: &FileSystem) {
    match disk.list() {
        Ok(entries) => {
            for e in entries.iter().filter(|e| e.name != "." && e.name != "..") {
                if e.is_dir {
                    say!(console, "  {:<20} <folder>", e.name);
                } else {
                    say!(console, "  {:<20} {:>12} bytes", e.name, e.size);
                }
            }
        }
        Err(e) => say!(console, "ls: {e}"),
    }
}

fn cat(console: &Console, disk: &FileSystem, name: &str) {
    if name.is_empty() {
        return say!(console, "usage: cat <file>");
    }
    match disk.read(name) {
        Ok(data) => {
            const LIMIT: usize = 4096;
            // Show printable text; replace anything else with '.'.
            let text: String = data
                .iter()
                .take(LIMIT)
                .map(|&b| if b == b'\n' || b == b'\t' || (0x20..0x7f).contains(&b) { b as char } else { '.' })
                .collect();
            console.print(&text);
            if !text.ends_with('\n') {
                console.print("\n");
            }
            if data.len() > LIMIT {
                say!(console, "... ({} more bytes not shown)", data.len() - LIMIT);
            }
        }
        Err(e) => say!(console, "cat: {name}: {e}"),
    }
}

fn load(console: &Console, disk: &FileSystem, name: &str) {
    if name.is_empty() {
        return say!(console, "usage: load <file>");
    }
    say!(console, "Loading {name}...");
    match disk.read(name) {
        Ok(data) => {
            // A simple checksum, so we can compare with the same file on the Mac.
            let checksum = data.iter().fold(0u32, |sum, &b| sum.wrapping_add(b as u32));
            say!(console, "Loaded {} bytes ({:.1} MB), checksum {checksum}.", data.len(), data.len() as f64 / 1_048_576.0);
        }
        Err(e) => say!(console, "load: {name}: {e}"),
    }
}

/// Called if the program crashes (panics). For now, just stop.
#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {
        // `wfi` = "wait for interrupt": the CPU idles instead of spinning.
        unsafe { core::arch::asm!("wfi") };
    }
}
