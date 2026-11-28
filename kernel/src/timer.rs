//! Time, from the ARM CPU's built-in counter.
//!
//!   CNTVCT_EL0 — ticks since power-on      CNTFRQ_EL0 — ticks per second

pub fn ticks() -> u64 {
    let t: u64;
    unsafe { core::arch::asm!("mrs {}, cntvct_el0", out(reg) t, options(nomem, nostack)) };
    t
}

pub fn ticks_per_second() -> u64 {
    let f: u64;
    unsafe { core::arch::asm!("mrs {}, cntfrq_el0", out(reg) f, options(nomem, nostack)) };
    f
}

pub fn seconds_since(start: u64) -> f64 {
    (ticks() - start) as f64 / ticks_per_second() as f64
}

/// Make the timer send a regular "wake up" event (about every 0.3 ms), so
/// `wfe` ("wait for event") can idle the CPU between keyboard checks instead
/// of spinning at 100%.
pub fn enable_event_stream() {
    unsafe {
        let mut ctl: u64;
        core::arch::asm!("mrs {}, cntkctl_el1", out(reg) ctl);
        ctl &= !(0xF << 4); // EVNTI: which counter bit triggers the event
        ctl |= (12 << 4) | (1 << 2); // bit 12; EVNTEN = on
        core::arch::asm!("msr cntkctl_el1, {}", "isb", in(reg) ctl);
    }
}

/// Idle until the next event.
pub fn wait() {
    unsafe { core::arch::asm!("wfe", options(nomem, nostack)) };
}
