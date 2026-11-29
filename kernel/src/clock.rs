//! The real date and time, from QEMU's PL031 clock chip.
//!
//! The CPU's counter (timer.rs) only knows "ticks since power-on". The PL031 is
//! a battery-backed-style clock: one register holding seconds since 1970-01-01
//! (UTC). QEMU sets it from the Mac's clock when it starts.

use alloc::format;
use alloc::string::String;
use core::ptr::read_volatile;

/// Where QEMU's `virt` machine puts the PL031.
const PL031: usize = 0x0901_0000;
const DATA: usize = 0x000; // seconds since 1970
const PERIPH_ID0: usize = 0xFE0; // 0x31 for a PL031

/// Seconds since 1970-01-01 00:00 UTC, or None if there's no clock chip.
pub fn now() -> Option<u64> {
    let reg = |off: usize| unsafe { read_volatile((PL031 + off) as *const u32) };
    if reg(PERIPH_ID0) & 0xFF != 0x31 {
        return None;
    }
    Some(reg(DATA) as u64)
}

pub struct DateTime {
    pub year: i64,
    pub month: u32, // 1..=12
    pub day: u32,   // 1..=31
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
    pub weekday: u32, // 0 = Monday
}

/// Split seconds since 1970 into a calendar date (UTC).
pub fn date(seconds: u64) -> DateTime {
    let days = (seconds / 86400) as i64;
    let rest = (seconds % 86400) as u32;
    // Days since 1970 → year/month/day (Howard Hinnant's "civil from days":
    // count in 400-year eras that start on 1 March, so leap days come last).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097); // day of era, 0..146096
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // year of era
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // day of year (from 1 March)
    let mp = (5 * doy + 2) / 153; // month, counting from March
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    DateTime {
        year,
        month,
        day,
        hour: rest / 3600,
        minute: rest / 60 % 60,
        second: rest % 60,
        weekday: (days + 3).rem_euclid(7) as u32, // 1970-01-01 was a Thursday
    }
}

/// "Sun 29 Nov 2026, 14:03:12 UTC"
pub fn format(seconds: u64) -> String {
    const DAYS: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let d = date(seconds);
    format!(
        "{} {} {} {}, {:02}:{:02}:{:02} UTC",
        DAYS[d.weekday as usize],
        d.day,
        MONTHS[d.month as usize - 1],
        d.year,
        d.hour,
        d.minute,
        d.second
    )
}
