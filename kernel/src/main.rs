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
mod smp;
mod timer;
mod uart;

use aex::Aex;
use alloc::string::String;
use bootinfo::{BootInfo, memory_kind};
use core::arch::global_asm;
use core::panic::PanicInfo;
use llm::{BpeTokenizer, ChatSession, Gguf, Qwen, Sampler, Tokenizer, Transformer};

const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Fallback story model (used when no .gguf chat model is on the disk).
const STORY_MODEL_FILE: &str = "stories15M.bin";
const STORY_TOKENIZER_FILE: &str = "tokenizer.bin";
/// Longest answer, in tokens.
const MAX_ANSWER_TOKENS: usize = 512;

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
    allow_unaligned_access();
    exceptions::install();
    if info.magic != bootinfo::MAGIC {
        halt(); // not started by our loader; no way to print safely
    }
    let heap_size = heap::init(info);
    timer::enable_event_stream();
    console::init(info); // serial only for now; the splash stays on screen

    if !smp::has_dotprod() {
        panic!("this CPU lacks the 8-bit dot product instruction (ARMv8.4 dotprod) the LLM needs");
    }
    // Wake the other CPU cores; they join the LLM worker pool.
    let cores = smp::start_cores() + 1;

    // Finish the boot splash: start the language model while it's visible.
    let model = start_model(info);

    console::attach_screen(info);
    say!("Ainos kernel {VERSION} - running on its own (UEFI has exited).");
    match console::screen_size() {
        Some((w, h, cols, rows)) => say!("Screen: {w}x{h} pixels, {cols}x{rows} characters."),
        None => say!("Screen: none (serial only)."),
    }
    say!("Memory: {} MB heap. Files: {} preloaded. CPU cores: {cores}.", heap_size >> 20, info.files().len());
    match &model {
        Ok(Brain::Coder { file, model, .. }) => {
            let c = model.config;
            say!("Language model: {file}");
            say!("  chat model, {} layers, width {}, {} tokens, context {}.", c.n_layers, c.dim, c.vocab_size, c.seq_len);
        }
        Ok(Brain::Stories { transformer, .. }) => {
            let c = transformer.config;
            say!("Language model: {STORY_MODEL_FILE} (story model, {} layers, width {}).", c.n_layers, c.dim);
        }
        Err(e) => say!("Language model: not available ({e})."),
    }
    say!("Type 'help' for commands. Type on the serial console (the terminal).\n");

    shell(info, model)
}

/// How long the finished splash stays visible, so you can actually see it.
const SPLASH_HOLD_SECONDS: f64 = 0.8;

/// Turn the preloaded model files into a ready-to-run model, while the
/// splash screen shows progress. (The loader filled the bar to 90%.)
/// Prefers a .gguf chat model; falls back to the story model.
fn start_model(info: &'static BootInfo) -> Result<Brain, &'static str> {
    let splash = console::make_screen(info);
    let show = |status: &str, progress: f32| {
        if let Some(s) = &splash {
            gfx::splash::status(s, status);
            gfx::splash::progress(s, progress);
        }
    };

    say!("Starting language model...");
    show("Starting language model", 0.91);
    let start = timer::ticks();

    let gguf_file = info.files().iter().find(|f| f.name().to_ascii_lowercase().ends_with(".gguf"));
    let model = match gguf_file {
        Some(file) => (|| {
            let gguf = Gguf::parse(file.data())?;
            let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
            let mut model = Qwen::from_gguf(&gguf)?;
            model.use_pool(&smp::POOL); // share the work with the other cores
            show("Starting language model", 0.93);
            // The system prompt is the same for every question: read it now.
            say!("Reading the system prompt...");
            let session = ChatSession::new(&mut model, &tokenizer, llm::DEFAULT_SYSTEM_PROMPT, |done, total| {
                show("Reading system prompt", 0.93 + 0.07 * done as f32 / total as f32);
            });
            Ok(Brain::Coder { file: file.name(), model, tokenizer, session })
        })(),
        None => (|| {
            let model = info.file(STORY_MODEL_FILE).ok_or("no model file preloaded")?;
            let tokenizer = info.file(STORY_TOKENIZER_FILE).ok_or("tokenizer file not preloaded")?;
            let transformer = Transformer::from_bytes(model.data())?;
            show("Starting language model", 0.97);
            let tokenizer = Tokenizer::from_bytes(tokenizer.data(), transformer.config.vocab_size)?;
            Ok(Brain::Stories { transformer, tokenizer })
        })(),
    };

    say!("Language model started in {:.1}s.", timer::seconds_since(start));
    show(if model.is_ok() { "Ready" } else { "Language model not available" }, 1.0);
    if splash.is_some() {
        let hold = timer::ticks();
        while timer::seconds_since(hold) < SPLASH_HOLD_SECONDS {
            timer::wait();
        }
    }
    model
}

// ---------------------------------------------------------------------------
// Shell
// ---------------------------------------------------------------------------

/// The built-in language model ("the brain").
enum Brain {
    /// A chat model from a .gguf file (e.g. Qwen2.5-Coder): answers questions.
    Coder { file: &'static str, model: Qwen<'static>, tokenizer: BpeTokenizer<'static>, session: ChatSession },
    /// The tiny story model: continues your text.
    Stories { transformer: Transformer, tokenizer: Tokenizer },
}

fn shell(info: &BootInfo, mut model: Result<Brain, &'static str>) -> ! {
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
            "ai" => ai(&mut model, arg),
            "crash" => crash(),
            _ => say!("Unknown command '{command}'. Type 'help'."),
        }
    }
}

fn help() {
    say!("Commands:");
    say!("  ai <question>   ask the built-in language model (e.g. ai write a sort function in C)");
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

fn ai(brain: &mut Result<Brain, &'static str>, prompt: &str) {
    let brain = match brain {
        Ok(b) => b,
        Err(e) => return say!("ai: language model not available ({e})"),
    };
    if prompt.is_empty() {
        return say!("usage: ai <question>   e.g.  ai write a C function that reverses a string");
    }

    match brain {
        Brain::Coder { model, tokenizer, session, .. } => {
            // Qwen's recommended settings for code: temperature 0.7, top-p 0.8.
            let mut sampler = Sampler::new(0.7, 0.8, timer::ticks());
            let start = timer::ticks();
            let mut first: Option<u64> = None;
            let (asked, answered) = session.ask(model, tokenizer, &mut sampler, prompt, MAX_ANSWER_TOKENS, |piece| {
                first.get_or_insert_with(timer::ticks);
                console::print_bytes(piece);
            });
            let total = timer::seconds_since(start);
            let reading = first.map_or(total, |t| (t - start) as f64 / timer::ticks_per_second() as f64);
            say!(
                "\n\n(read {asked} tokens in {reading:.1}s, wrote {answered} tokens in {:.1}s = {:.1} tokens/s)",
                total - reading,
                answered as f64 / (total - reading)
            );
        }
        Brain::Stories { transformer, tokenizer } => {
            let mut sampler = Sampler::new(1.0, 0.9, timer::ticks());
            let start = timer::ticks();
            let tokens = llm::generate(transformer, tokenizer, &mut sampler, prompt, 256, |piece| {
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
    }
}

fn crash() {
    say!("Reading from address 0xdead00000000, which doesn't exist...");
    unsafe { core::ptr::read_volatile(0xdead_0000_0000 as *const u64) };
}

/// Turn off the CPU's alignment check (bit A of SCTLR_EL1), so data can be
/// read at any address. The kernel is built for this (see .cargo/config.toml);
/// the other cores copy this setting when they start.
fn allow_unaligned_access() {
    unsafe {
        let mut sctlr: u64;
        core::arch::asm!("mrs {}, sctlr_el1", out(reg) sctlr);
        sctlr &= !(1 << 1);
        core::arch::asm!("msr sctlr_el1, {}", "isb", in(reg) sctlr);
    }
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
