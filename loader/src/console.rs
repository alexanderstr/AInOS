//! Text output through the UEFI firmware console.
//!
//! The loader only uses this when there is no screen (e.g. `run.sh --serial`);
//! with a screen it draws the splash instead.

use crate::uefi::{SystemTable, TextOutput};

pub struct Console {
    out: *mut TextOutput,
}

impl Console {
    /// Safety: `system_table` must be the valid pointer UEFI passed to `efi_main`.
    pub unsafe fn new(system_table: *mut SystemTable) -> Console {
        Console { out: unsafe { (*system_table).console_out } }
    }

    /// Print ASCII text (UEFI wants UTF-16 ending in 0, and "\r\n" for new lines).
    pub fn print(&self, text: &str) {
        let mut buf = [0u16; 128];
        let mut len = 0;
        for byte in text.bytes() {
            if len >= buf.len() - 3 {
                self.flush(&mut buf, &mut len);
            }
            if byte == b'\n' {
                buf[len] = b'\r' as u16;
                len += 1;
            }
            buf[len] = byte as u16;
            len += 1;
        }
        self.flush(&mut buf, &mut len);
    }

    pub fn print_fmt(&self, args: core::fmt::Arguments) {
        struct Writer<'a>(&'a Console);
        impl core::fmt::Write for Writer<'_> {
            fn write_str(&mut self, s: &str) -> core::fmt::Result {
                self.0.print(s);
                Ok(())
            }
        }
        let _ = core::fmt::write(&mut Writer(self), args);
    }

    fn flush(&self, buf: &mut [u16; 128], len: &mut usize) {
        buf[*len] = 0;
        unsafe { ((*self.out).output_string)(self.out, buf.as_ptr()) };
        *len = 0;
    }
}
