//! Multiple CPU cores ("SMP": symmetric multiprocessing).
//!
//! When the machine starts, only core 0 runs; the others are switched off.
//! We switch them on with PSCI (ARM's standard power-control interface):
//! `CPU_ON(core, address)` starts a core at `address`.
//!
//! A fresh core is bare: memory translation (MMU) off, caches off, even
//! floating point / NEON off. So it first copies core 0's settings (saved in
//! `BOOT_REGS`), then gets its own stack and joins the LLM worker pool.

use crate::timer;
use core::arch::{asm, global_asm};
use core::ptr::addr_of;
use llm::WorkerPool;

/// The pool the language model shares its work with. Workers idle with
/// `wfe` ("wait for event") and are woken with `sev` ("send event").
pub static POOL: WorkerPool = WorkerPool::new(timer::wait, send_event);

const MAX_CORES: usize = 8;
const CORE_STACK_SIZE: usize = 64 * 1024;

#[repr(C, align(16))]
struct CoreStacks(#[allow(dead_code)] [[u8; CORE_STACK_SIZE]; MAX_CORES]);
static mut CORE_STACKS: CoreStacks = CoreStacks([[0; CORE_STACK_SIZE]; MAX_CORES]);

/// Core 0's system settings, copied by each new core before it turns its MMU on.
#[repr(C, align(64))]
struct BootRegs {
    mair: u64,  // memory attribute types
    tcr: u64,   // translation control (address sizes, cacheability of tables)
    ttbr0: u64, // where the memory map (page tables) is
    ttbr1: u64,
    sctlr: u64, // MMU + caches on/off
    cpacr: u64, // floating point / NEON access
    vbar: u64,  // exception vector table
}
static mut BOOT_REGS: BootRegs = BootRegs { mair: 0, tcr: 0, ttbr0: 0, ttbr1: 0, sctlr: 0, cpacr: 0, vbar: 0 };

// Where new cores start. x0 = the core's index (passed through PSCI).
// Runs with the MMU and caches OFF, so it only touches BOOT_REGS (flushed to
// RAM by core 0) until the MMU is on.
global_asm!(
    r#"
.section .text.boot, "ax"
.global secondary_entry
secondary_entry:
    msr daifset, #0xf
    adrp x9, {regs}
    add x9, x9, :lo12:{regs}
    ldr x10, [x9, #0]
    msr mair_el1, x10
    ldr x10, [x9, #8]
    msr tcr_el1, x10
    ldr x10, [x9, #16]
    msr ttbr0_el1, x10
    ldr x10, [x9, #24]
    msr ttbr1_el1, x10
    ldr x10, [x9, #40]
    msr cpacr_el1, x10
    ldr x10, [x9, #48]
    msr vbar_el1, x10
    isb
    tlbi vmalle1
    dsb nsh
    isb
    ldr x10, [x9, #32]
    msr sctlr_el1, x10
    isb
    // stack = CORE_STACKS + (index + 1) * CORE_STACK_SIZE
    adrp x1, {stacks}
    add x1, x1, :lo12:{stacks}
    ldr x2, ={stack_size}
    add x3, x0, #1
    madd x1, x2, x3, x1
    mov sp, x1
    bl secondary_main
1:  wfi
    b 1b
"#,
    regs = sym BOOT_REGS,
    stacks = sym CORE_STACKS,
    stack_size = const CORE_STACK_SIZE,
);

/// Rust entry of every extra core.
#[unsafe(no_mangle)]
extern "C" fn secondary_main(_index: usize) -> ! {
    timer::enable_event_stream(); // per-core setting
    POOL.worker_loop()
}

fn send_event() {
    unsafe { asm!("sev", options(nomem, nostack)) };
}

/// PSCI CPU_ON: start core `mpidr` at `entry`, passing `context` in x0.
/// On QEMU's virt machine PSCI is reached with the `hvc` instruction.
fn psci_cpu_on(mpidr: u64, entry: u64, context: u64) -> i64 {
    let result: i64;
    unsafe {
        asm!(
            "hvc #0",
            inout("x0") 0xC400_0003u64 => result, // CPU_ON (64-bit)
            in("x1") mpidr,
            in("x2") entry,
            in("x3") context,
            options(nostack),
        );
    }
    result
}

/// Write cached data back to RAM, so a core with caches off sees it.
fn clean_to_ram(start: usize, end: usize) {
    unsafe {
        let ctr: u64;
        asm!("mrs {}, ctr_el0", out(reg) ctr);
        let line = 4 << ((ctr >> 16) & 0xF);
        let mut a = start & !(line - 1);
        while a < end {
            asm!("dc civac, {}", in(reg) a);
            a += line;
        }
        asm!("dsb sy", "isb");
    }
}

/// Switch on up to `MAX_CORES - 1` extra cores. Returns how many joined.
pub fn start_cores() -> usize {
    unsafe extern "C" {
        static __kernel_start: u8;
        static __kernel_end: u8;
        fn secondary_entry();
    }
    unsafe {
        let r = &mut *core::ptr::addr_of_mut!(BOOT_REGS);
        asm!("mrs {}, mair_el1", out(reg) r.mair);
        asm!("mrs {}, tcr_el1", out(reg) r.tcr);
        asm!("mrs {}, ttbr0_el1", out(reg) r.ttbr0);
        asm!("mrs {}, ttbr1_el1", out(reg) r.ttbr1);
        asm!("mrs {}, sctlr_el1", out(reg) r.sctlr);
        asm!("mrs {}, cpacr_el1", out(reg) r.cpacr);
        asm!("mrs {}, vbar_el1", out(reg) r.vbar);
        // New cores start with caches off and read straight from RAM: flush
        // the whole kernel (code + BOOT_REGS) out of the cache first.
        clean_to_ram(addr_of!(__kernel_start) as usize, addr_of!(__kernel_end) as usize);
    }

    let entry = secondary_entry as *const () as u64;
    let mut started = 0;
    for core in 1..MAX_CORES {
        // On QEMU's virt machine, core N has MPIDR affinity N (for N < 8).
        if psci_cpu_on(core as u64, entry, core as u64) != 0 {
            break; // no such core
        }
        started += 1;
    }

    // Wait (up to 1 s) for them to report in.
    let t = timer::ticks();
    while POOL.workers() < started && timer::seconds_since(t) < 1.0 {
        timer::wait();
    }
    POOL.workers()
}

/// Does this CPU have the 8-bit dot product instruction (SDOT) the LLM uses?
pub fn has_dotprod() -> bool {
    let isar0: u64;
    unsafe { asm!("mrs {}, id_aa64isar0_el1", out(reg) isar0) };
    (isar0 >> 44) & 0xF != 0
}
