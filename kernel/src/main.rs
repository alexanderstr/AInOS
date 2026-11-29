//! The SeedOS kernel.
//!
//! The loader puts this program in memory, shuts UEFI down and jumps to
//! `_start` with a `BootInfo` (screen, memory map, preloaded files). From
//! then on the kernel owns the machine: no firmware services, everything
//! — screen, serial port, disk, memory, CPU cores, crash handling — is done here.
//!
//! Files: main.rs (boot) · shell.rs (commands) · ai.rs (language model,
//! plain-language requests) · apps.rs (running programs) · appscreen.rs
//! (graphics for programs) · storage.rs +
//! virtio.rs (data disk) · console.rs + uart.rs (text in/out) · smp.rs
//! (CPU cores) · heap.rs · timer.rs · exceptions.rs · desktop.rs + canvas.rs
//! (the graphic shell) · tasks.rs (apps running side by side) · input.rs
//! (keyboard and mouse in the QEMU window)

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

mod ai;
mod apps;
mod appscreen;
mod canvas;
mod claude_api;
mod clock;
mod console;
mod desktop;
mod exceptions;
mod heap;
mod input;
mod net;
mod rng;
mod shell;
mod smp;
mod storage;
mod tasks;
mod tcpip;
mod tls;
mod timer;
mod uart;
mod virtio;

use bootinfo::BootInfo;
use core::arch::global_asm;
use core::panic::PanicInfo;

const VERSION: &str = env!("CARGO_PKG_VERSION");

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
    let disk = storage::init();
    let random = rng::init();
    let network = net::init();
    let (keyboard, tablet) = input::init();
    // Ask QEMU's router for an IP address (DHCP) — usually takes a few ms.
    let address = match network {
        Some(_) if tcpip::init() => Some(tcpip::wait_for_address(3.0)),
        _ => None,
    };

    // Finish the boot splash: start the language model while it's visible.
    let brain = ai::start(info);

    console::attach_screen(info);
    say!("SeedOS kernel {VERSION} - running on its own (UEFI has exited).");
    let fb = info.framebuffer;
    match console::screen_size() {
        Some((w, h, cols, rows)) => say!("Screen: {w}x{h} pixels, {cols}x{rows} characters (text console)."),
        None if desktop::active() => say!("Screen: {}x{} pixels, graphic shell.", fb.width, fb.height),
        None => say!("Screen: none (serial only)."),
    }
    say!(
        "Keyboard: {}. Mouse: {}.",
        if keyboard { "virtio-keyboard (type in the QEMU window)" } else { "none (type in the terminal)" },
        if tablet { "virtio-tablet" } else { "none" }
    );
    say!("Memory: {} MB heap. Files: {} preloaded. CPU cores: {cores}.", heap_size >> 20, info.files().len());
    match disk {
        Ok(mb) => say!("Data disk: {mb} MB (/apps, /home, /system). Programs: {}.", apps::list().len()),
        Err(e) => say!("Data disk: not available ({e}). Nothing can be saved."),
    }
    match clock::now() {
        Some(t) => say!("Clock: {}.", clock::format(t)),
        None => say!("Clock: none (no PL031 clock chip)."),
    }
    say!("Random numbers: {}.", if random { "virtio-rng (from the Mac)" } else { "none (no virtio-rng device)" });
    match network {
        Some(mac) => {
            say!("Network card: virtio-net, MAC {}.", net::format_mac(&mac));
            match address {
                Some(Ok(_)) => say!("Network: {} (from DHCP).", tcpip::describe()),
                Some(Err(e)) => say!("Network: no IP address ({e})."),
                None => say!("Network: not started."),
            }
        }
        None => say!("Network card: none (no virtio-net device)."),
    }
    ai::describe(&brain);
    if desktop::active() {
        // Boot messages stay on the Home tab; the conversation starts in the chat.
        console::set_output(desktop::Target::Chat);
        desktop::note(desktop::Target::Chat, "Welcome to SeedOS.");
        say!(" Type what you want below - e.g. make me a calculator - or 'help'.");
        // The Home tab's program (the file manager), if it's installed.
        if storage::with(|d| Ok(d.exists(&apps::path_of(apps::HOME_APP)))).unwrap_or(false) {
            say!("Files is on the Home tab (F1): click it or press Tab to browse. Boot details: bootlog\n");
            apps::start(apps::HOME_APP, None, true);
        } else {
            say!("Boot details are on the Home tab (F1). Programs open in the panel below.\n");
        }
    } else {
        say!("Type what you want, or 'help'. (Type in the terminal: the serial console.)\n");
    }

    shell::run(info, brain)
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
    say!("\n\n*** SeedOS kernel panic: {info}");
    say!("*** Stopped. Restart QEMU to try again.");
    halt()
}
