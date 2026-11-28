//! Ainos — step 5: a tiny shell with a built-in LLM.
//!
//! The UEFI firmware loads this program and calls `efi_main`. Ainos sets up
//! memory and the disk, then runs a command loop: read a line, run it.
//! The `ai` command runs the language model from the `llm` library.

#![no_std] // no standard library: there is no OS underneath us
#![no_main] // no normal `main`; the firmware calls `efi_main` instead

extern crate alloc; // Vec, String, ... (memory comes from memory.rs)

mod console;
mod fs;
mod memory;
mod timer;
mod uefi;

use alloc::string::String;
use console::Console;
use core::panic::PanicInfo;
use core::sync::atomic::{AtomicPtr, Ordering};
use fs::FileSystem;
use llm::{Sampler, Tokenizer, Transformer};

/// Model files on Ainos's disk.
const MODEL_FILE: &str = "stories15M.bin";
const TOKENIZER_FILE: &str = "tokenizer.bin";

/// Saved at startup so the crash handler can still print a message.
static SYSTEM_TABLE: AtomicPtr<uefi::SystemTable> = AtomicPtr::new(core::ptr::null_mut());

/// The language model, once loaded into memory.
struct Model {
    transformer: Transformer,
    tokenizer: Tokenizer,
}

/// Print a line of formatted text: `say!(console, "{} bytes", n)`.
macro_rules! say {
    ($console:expr, $($arg:tt)*) => {{
        $console.print_fmt(format_args!($($arg)*));
        $console.print("\n");
    }};
}

#[unsafe(no_mangle)]
extern "efiapi" fn efi_main(image: uefi::Handle, system_table: *mut uefi::SystemTable) -> usize {
    SYSTEM_TABLE.store(system_table, Ordering::Release);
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

    let mut model: Option<Model> = None; // loaded on first use of `ai`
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
            ("ai", Some(disk)) => ai(&console, disk, &mut model, arg),
            ("ls" | "cat" | "load" | "ai", None) => say!(console, "No disk available."),
            _ => say!(console, "Unknown command '{command}'. Type 'help'."),
        }
    }
}

fn help(console: &Console) {
    say!(console, "Commands:");
    say!(console, "  ai <text>    let the language model continue your text");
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

fn ai(console: &Console, disk: &FileSystem, model: &mut Option<Model>, prompt: &str) {
    // Load the model the first time; keep it in memory afterwards.
    if model.is_none() {
        match load_model(console, disk) {
            Ok(m) => *model = Some(m),
            Err(e) => return say!(console, "ai: {e}"),
        }
    }
    let Some(model) = model else { return };

    // Temperature 1.0 and top-p 0.9 (the llama2.c defaults); the CPU tick
    // counter makes a different random seed, so every story is new.
    let mut sampler = Sampler::new(1.0, 0.9, timer::ticks());

    let start = timer::ticks();
    let tokens = llm::generate(&mut model.transformer, &model.tokenizer, &mut sampler, prompt, 256, |piece| {
        // Skip stray non-printable bytes (control characters), like llama2.c.
        if let [b] = piece {
            if !(b.is_ascii_graphic() || b.is_ascii_whitespace()) {
                return;
            }
        }
        console.print_bytes(piece);
    });
    let secs = timer::seconds_since(start);
    say!(console, "\n\n({tokens} tokens in {secs:.1}s = {:.0} tokens/s)", tokens as f64 / secs);
}

fn load_model(console: &Console, disk: &FileSystem) -> Result<Model, &'static str> {
    say!(console, "Loading the language model (first time only)...");
    let start = timer::ticks();

    let bytes = disk.read(MODEL_FILE)?;
    let transformer = Transformer::from_bytes(&bytes)?;
    drop(bytes); // weights were copied out; free the raw file

    let bytes = disk.read(TOKENIZER_FILE)?;
    let tokenizer = Tokenizer::from_bytes(&bytes, transformer.config.vocab_size)?;

    let c = transformer.config;
    say!(
        console,
        "Model ready in {:.1}s: {} layers, width {}, {} known tokens.\n",
        timer::seconds_since(start),
        c.n_layers,
        c.dim,
        c.vocab_size
    );
    Ok(Model { transformer, tokenizer })
}

/// Called if the program crashes (panics): print what went wrong, then stop.
#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    let system_table = SYSTEM_TABLE.load(Ordering::Acquire);
    if !system_table.is_null() {
        let console = unsafe { Console::new(system_table) };
        say!(console, "\n\n*** Ainos crashed: {info}");
        say!(console, "*** Stopped. Restart QEMU to try again.");
    }
    loop {
        // `wfi` = "wait for interrupt": the CPU idles instead of spinning.
        unsafe { core::arch::asm!("wfi") };
    }
}
