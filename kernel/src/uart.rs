//! The serial port (a PL011 "UART" chip).
//!
//! The simplest hardware there is: the chip appears at a fixed memory
//! address. Writing a byte to its data register sends it out (QEMU shows it
//! in your terminal); reading it returns a typed character.

use core::ptr::{read_volatile, write_volatile};

const DATA: usize = 0x00; // write: send a byte, read: receive a byte
const FLAGS: usize = 0x18;
const TX_FULL: u32 = 1 << 5; // can't send yet
const RX_EMPTY: u32 = 1 << 4; // nothing received

pub struct Uart {
    base: usize,
}

impl Uart {
    pub const fn new(base: usize) -> Uart {
        Uart { base }
    }

    fn reg(&self, offset: usize) -> *mut u32 {
        (self.base + offset) as *mut u32
    }

    pub fn write_byte(&self, byte: u8) {
        unsafe {
            while read_volatile(self.reg(FLAGS)) & TX_FULL != 0 {
                core::hint::spin_loop();
            }
            write_volatile(self.reg(DATA), byte as u32);
        }
    }

    /// A received byte, if any (doesn't wait).
    pub fn try_read(&self) -> Option<u8> {
        unsafe {
            if read_volatile(self.reg(FLAGS)) & RX_EMPTY != 0 {
                None
            } else {
                Some(read_volatile(self.reg(DATA)) as u8)
            }
        }
    }
}
