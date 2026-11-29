//! CPU exceptions: what happens when something goes wrong.
//!
//! When the CPU hits an error (bad memory access, unknown instruction...),
//! it jumps to an address from the "exception vector table": 16 slots of
//! 128 bytes each. The register VBAR_EL1 says where the table is. UEFI had
//! its own table; now we install ours, so crashes print a useful report.

use core::arch::global_asm;

// Each slot records which slot it is (x0) plus three status registers, then
// jumps to the Rust handler:
//   ESR = what kind of error,  ELR = where it happened,  FAR = which address.
global_asm!(
    r#"
.macro vector index
    .balign 128
    mov x0, #\index
    mrs x1, esr_el1
    mrs x2, elr_el1
    mrs x3, far_el1
    b exception_handler
.endm

.section .text.vectors, "ax"
.balign 2048
.global exception_vectors
exception_vectors:
    vector 0
    vector 1
    vector 2
    vector 3
    vector 4
    vector 5
    vector 6
    vector 7
    vector 8
    vector 9
    vector 10
    vector 11
    vector 12
    vector 13
    vector 14
    vector 15
"#
);

/// Point the CPU at our vector table.
pub fn install() {
    unsafe {
        core::arch::asm!(
            "adrp {t}, exception_vectors",
            "add {t}, {t}, :lo12:exception_vectors",
            "msr vbar_el1, {t}",
            "isb",
            t = out(reg) _,
        );
    }
}

#[unsafe(no_mangle)]
extern "C" fn exception_handler(index: u64, esr: u64, elr: u64, far: u64) -> ! {
    const KINDS: [&str; 4] = ["synchronous", "IRQ", "FIQ", "SError"];
    let class = (esr >> 26) & 0x3F;
    let reason = match class {
        0x00 => "unknown instruction",
        0x07 => "floating point access trapped",
        0x15 => "system call (svc)",
        0x20 | 0x21 => "instruction fetch from a bad address",
        0x22 => "misaligned instruction address",
        0x24 | 0x25 => "data access to a bad address",
        0x26 => "misaligned stack pointer",
        0x3C => "breakpoint (brk)",
        _ => "other",
    };

    say!("\n\n*** CPU exception: {} - {}", KINDS[(index % 4) as usize], reason);
    say!("    at code address  {elr:#x}");
    say!("    memory address   {far:#x}");
    say!("    ESR {esr:#x} (class {class:#x}), vector slot {index}");
    say!("*** SeedOS stopped. Restart QEMU to try again.");
    loop {
        unsafe { core::arch::asm!("wfi") };
    }
}
