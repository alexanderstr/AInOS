//! Ainos — step 3: keyboard echo.
//!
//! The UEFI firmware loads this program and calls `efi_main`. Ainos prints a
//! prompt, reads a line from the keyboard, and echoes it back — forever.
//! Later, the echo will be replaced by the LLM's answer.

#![no_std] // no standard library: there is no OS underneath us
#![no_main] // no normal `main`; the firmware calls `efi_main` instead

mod console;
mod uefi;

use console::Console;
use core::ffi::c_void;
use core::panic::PanicInfo;

#[unsafe(no_mangle)]
extern "efiapi" fn efi_main(_image: *mut c_void, system_table: *mut uefi::SystemTable) -> usize {
    let console = unsafe { Console::new(system_table) };
    console.disable_watchdog();
    console.clear();

    console.print("Hello from Ainos!\n");
    console.print("Type something and press Enter.\n\n");

    let mut line = [0u8; 256];
    loop {
        console.print("> ");
        let text = console.read_line(&mut line);
        if !text.is_empty() {
            console.print("You typed: ");
            console.print(text);
            console.print("\n");
        }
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
