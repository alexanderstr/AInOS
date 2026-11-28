//! Time, from the ARM CPU's built-in counter.
//!
//! Every ARM64 CPU has a counter that ticks at a fixed rate from power-on.
//! Two special registers expose it:
//!   CNTVCT_EL0 — the current tick count
//!   CNTFRQ_EL0 — ticks per second
//! No firmware needed: we read them directly with the `mrs` instruction.

/// Ticks since the machine started.
pub fn ticks() -> u64 {
    let t: u64;
    unsafe { core::arch::asm!("mrs {}, cntvct_el0", out(reg) t, options(nomem, nostack)) };
    t
}

/// How many ticks happen per second.
pub fn ticks_per_second() -> u64 {
    let f: u64;
    unsafe { core::arch::asm!("mrs {}, cntfrq_el0", out(reg) f, options(nomem, nostack)) };
    f
}

/// Seconds elapsed since `start` (a value from `ticks()`).
pub fn seconds_since(start: u64) -> f64 {
    (ticks() - start) as f64 / ticks_per_second() as f64
}
