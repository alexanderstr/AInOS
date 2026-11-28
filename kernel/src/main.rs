//! The Ainos kernel.
//!
//! The loader puts this program in memory, shuts UEFI down and jumps to
//! `_start` with a `BootInfo` (screen, memory map, preloaded files). From
//! then on the kernel owns the machine: no firmware services, everything
//! — screen, serial port, memory, crash handling — is done here.

#![no_std]
#![no_main]

extern crate alloc;

/// Print a line of formatted text: `say!("{} bytes", n)`.
macro_rules! say {
    ($($arg:tt)*) => {{
        $crate::console::print_fmt(format_args!($($arg)*));
        $crate::console::print("\n");
    }};
}

mod console;
mod exceptions;
mod heap;
mod timer;
mod uart;

use aex::Aex;
use alloc::string::String;
use bootinfo::{BootInfo, memory_kind};
use core::arch::global_asm;
use core::panic::PanicInfo;
use llm::{Sampler, Tokenizer, Transformer};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const MODEL_FILE: &str = "stories15M.bin";
const TOKENIZER_FILE: &str = "tokenizer.bin";

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

const STACK_SIZE: usize = 1 << 20; // 1 MB

#[repr(align(16))]
struct Stack(#[allow(dead_code)] [u8; STACK_SIZE]); // only used from assembly
static mut STACK: Stack = Stack([0; STACK_SIZE]);

// The very first instructions: interrupts off, set up our own stack, call
// Rust. (x0 still holds the BootInfo address from the loader.)
global_asm!(
    r#"
.section .text.boot, "ax"
.global _start
_start:
    msr daifset, #0xf
    adrp x1, {stack}
    add x1, x1, :lo12:{stack}
    add x1, x1, #{stack_size_pages}, lsl #12
    mov sp, x1
    bl kernel_main
1:  wfi
    b 1b
"#,
    stack = sym STACK,
    stack_size_pages = const STACK_SIZE >> 12,
);

#[unsafe(no_mangle)]
extern "C" fn kernel_main(info: *const BootInfo) -> ! {
    let info: &'static BootInfo = unsafe { &*info };
    exceptions::install();
    if info.magic != bootinfo::MAGIC {
        halt(); // not started by our loader; no way to print safely
    }
    let heap_size = heap::init(info);
    timer::enable_event_stream();
    console::init(info);

    say!("Ainos kernel {VERSION} - running on its own (UEFI has exited).");
    match console::screen_size() {
        Some((w, h, cols, rows)) => say!("Screen: {w}x{h} pixels, {cols}x{rows} characters."),
        None => say!("Screen: none (serial only)."),
    }
    say!("Memory: {} MB heap. Files: {} preloaded.", heap_size >> 20, info.files().len());
    say!("Type 'help' for commands. Type on the serial console (the terminal).\n");

    shell(info)
}

// ---------------------------------------------------------------------------
// Shell
// ---------------------------------------------------------------------------

struct Model {
    transformer: Transformer,
    tokenizer: Tokenizer,
}

fn shell(info: &BootInfo) -> ! {
    let mut model: Option<Model> = None;
    let mut line = [0u8; 256];
    loop {
        console::print("ainos> ");
        let input = console::read_line(&mut line);
        let (command, arg) = input.trim().split_once(' ').unwrap_or((input.trim(), ""));
        let arg = arg.trim();
        match command {
            "" => {}
            "help" => help(),
            "echo" => say!("{arg}"),
            "clear" => console::clear(),
            "ls" => ls(info),
            "cat" => cat(info, arg),
            "inspect" => inspect(info, arg),
            "mem" => mem(info),
            "ai" => ai(info, &mut model, arg),
            "crash" => crash(),
            _ => say!("Unknown command '{command}'. Type 'help'."),
        }
    }
}

fn help() {
    say!("Commands:");
    say!("  ai <text>       let the language model continue your text");
    say!("  ls              list preloaded files");
    say!("  cat <file>      show a text file");
    say!("  inspect <file>  show an AEX program's header, sections, manifest and intent");
    say!("  mem             show the memory map and heap usage");
    say!("  clear           clear the screen");
    say!("  crash           deliberately crash (tests the exception handler)");
    say!("  echo <text>     print text");
}

fn ls(info: &BootInfo) {
    for f in info.files() {
        say!("  {:<20} {:>12} bytes", f.name(), f.size);
    }
}

fn cat(info: &BootInfo, name: &str) {
    let Some(file) = info.file(name) else { return say!("cat: {name}: not found") };
    let data = file.data();
    let text: String = data
        .iter()
        .take(4096)
        .map(|&b| if b == b'\n' || b == b'\t' || (0x20..0x7f).contains(&b) { b as char } else { '.' })
        .collect();
    console::print(&text);
    if !text.ends_with('\n') {
        console::print("\n");
    }
}

fn inspect(info: &BootInfo, name: &str) {
    let Some(file) = info.file(name) else { return say!("inspect: {name}: not found") };
    let aex = match Aex::parse(file.data()) {
        Ok(a) => a,
        Err(e) => return say!("inspect: {name}: {e}"),
    };
    let h = aex.header;
    say!("{name}: AEX v{}.{}, kind {}", h.version_major, h.version_minor, aex::kind::name(h.kind));
    say!("  load at {:#x}, entry {:#x}, needs {} KB of memory", h.load_address, h.entry, h.memory_size / 1024);
    say!("  sections:");
    for s in aex.sections() {
        let arch = if s.kind == aex::section::CODE { aex::arch::name(s.arch) } else { "" };
        say!("    {:<9} {:>9} bytes  {arch}", aex::section::name(s.kind), s.size);
    }
    for kind in [aex::section::MANIFEST, aex::section::INTENT] {
        if let Some(text) = aex.text(kind) {
            say!("\n--- {} ---", aex::section::name(kind));
            console::print(text);
            if !text.ends_with('\n') {
                console::print("\n");
            }
        }
    }
}

fn mem(info: &BootInfo) {
    let mut totals = [0u64; 5];
    for r in info.memory() {
        totals[(r.kind as usize).min(4)] += r.pages * 4096;
    }
    say!("Memory map ({} regions):", info.memory().len());
    for (kind, bytes) in totals.iter().enumerate() {
        if *bytes > 0 {
            say!("  {:<24} {:>8.1} MB", memory_kind::name(kind as u32), *bytes as f64 / 1_048_576.0);
        }
    }
    let (start, used, total) = heap::stats();
    say!("Heap: {:.1} MB used of {:.1} MB (starts at {start:#x})", used as f64 / 1_048_576.0, total as f64 / 1_048_576.0);
}

fn ai(info: &BootInfo, model: &mut Option<Model>, prompt: &str) {
    if model.is_none() {
        match load_model(info) {
            Ok(m) => *model = Some(m),
            Err(e) => return say!("ai: {e}"),
        }
    }
    let Some(model) = model else { return };

    let mut sampler = Sampler::new(1.0, 0.9, timer::ticks());
    let start = timer::ticks();
    let tokens = llm::generate(&mut model.transformer, &model.tokenizer, &mut sampler, prompt, 256, |piece| {
        if let [b] = piece {
            if !(b.is_ascii_graphic() || b.is_ascii_whitespace()) {
                return;
            }
        }
        console::print_bytes(piece);
    });
    let secs = timer::seconds_since(start);
    say!("\n\n({tokens} tokens in {secs:.1}s = {:.0} tokens/s)", tokens as f64 / secs);
}

fn load_model(info: &BootInfo) -> Result<Model, &'static str> {
    say!("Loading the language model (first time only)...");
    let start = timer::ticks();
    let model = info.file(MODEL_FILE).ok_or("model file not preloaded")?;
    let tokenizer = info.file(TOKENIZER_FILE).ok_or("tokenizer file not preloaded")?;
    let transformer = Transformer::from_bytes(model.data())?;
    let tokenizer = Tokenizer::from_bytes(tokenizer.data(), transformer.config.vocab_size)?;
    let c = transformer.config;
    say!("Model ready in {:.1}s: {} layers, width {}, {} known tokens.\n", timer::seconds_since(start), c.n_layers, c.dim, c.vocab_size);
    Ok(Model { transformer, tokenizer })
}

fn crash() {
    say!("Reading from address 0xdead00000000, which doesn't exist...");
    unsafe { core::ptr::read_volatile(0xdead_0000_0000 as *const u64) };
}

fn halt() -> ! {
    loop {
        unsafe { core::arch::asm!("wfi") };
    }
}

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    say!("\n\n*** Ainos kernel panic: {info}");
    say!("*** Stopped. Restart QEMU to try again.");
    halt()
}
