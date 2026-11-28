//! The Ainos console: print text, read keys, read whole lines.
//!
//! This wraps the raw UEFI pointers in a small, easy-to-use struct, so the
//! rest of Ainos never touches the firmware directly.

use crate::uefi::{BootServices, InputKey, SCAN_DELETE, SUCCESS, SystemTable, TextInput, TextOutput};

pub struct Console {
    out: *mut TextOutput,
    input: *mut TextInput,
    boot: *mut BootServices,
}

impl Console {
    /// Safety: `system_table` must be the valid pointer UEFI passed to `efi_main`.
    pub unsafe fn new(system_table: *mut SystemTable) -> Console {
        unsafe {
            Console {
                out: (*system_table).console_out,
                input: (*system_table).console_in,
                boot: (*system_table).boot_services,
            }
        }
    }

    /// Clear the screen.
    pub fn clear(&self) {
        unsafe { ((*self.out).reset)(self.out, false) };
    }

    /// Print ASCII text. UEFI wants UTF-16 text ending in a 0, and "\r\n" for
    /// new lines, so we convert in small chunks.
    pub fn print(&self, text: &str) {
        self.print_bytes(text.as_bytes());
    }

    /// Print raw bytes as text (each byte is shown as one character).
    pub fn print_bytes(&self, text: &[u8]) {
        let mut buf = [0u16; 128];
        let mut len = 0;

        for &byte in text {
            // Leave room for "\r\n" plus the terminating 0.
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

    /// Print formatted text, e.g. `console.print_fmt(format_args!("{} bytes", n))`.
    /// Usually called through the `say!` macro in main.rs.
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

    /// Wait for the next keypress and return its character.
    /// Special keys (arrows, F-keys) are skipped for now.
    pub fn read_key(&self) -> char {
        loop {
            // Sleep until the firmware signals "a key is waiting".
            // (Much better than asking "any key yet?" millions of times a second.)
            let mut index = 0;
            unsafe {
                let event = (*self.input).wait_for_key;
                ((*self.boot).wait_for_event)(1, &event, &mut index);
            }

            // Now take the key.
            let mut key = InputKey { scan_code: 0, unicode_char: 0 };
            let status = unsafe { ((*self.input).read_key_stroke)(self.input, &mut key) };

            if status != SUCCESS {
                continue;
            }
            if key.unicode_char != 0 {
                if let Some(c) = char::from_u32(key.unicode_char as u32) {
                    return c;
                }
            } else if key.scan_code == SCAN_DELETE {
                // The Mac Terminal's "delete" key sends 0x7F, which the
                // firmware reports as the special Delete key. Treat it as
                // Backspace so erasing works in `--serial` mode too.
                return '\u{8}';
            }
        }
    }

    /// Read one line of text into `buf`, showing characters as they are typed.
    /// Backspace deletes, Enter finishes. Returns the text typed.
    pub fn read_line<'a>(&self, buf: &'a mut [u8]) -> &'a str {
        let mut len = 0;

        loop {
            match self.read_key() {
                // Enter (terminals may send either '\r' or '\n')
                '\r' | '\n' => {
                    self.print("\n");
                    break;
                }
                // Backspace (keyboards send 0x08, many terminals send 0x7F)
                '\u{8}' | '\u{7f}' => {
                    if len > 0 {
                        len -= 1;
                        // Move left, overwrite with a space, move left again.
                        self.print("\u{8} \u{8}");
                    }
                }
                // Normal printable ASCII characters, while there is room
                c @ ' '..='~' if len < buf.len() => {
                    buf[len] = c as u8;
                    len += 1;
                    self.print(c.encode_utf8(&mut [0; 4]));
                }
                // Anything else is ignored for now.
                _ => {}
            }
        }

        // Only ASCII was stored, so this always succeeds.
        core::str::from_utf8(&buf[..len]).unwrap_or("")
    }

    /// Stop the firmware's 5-minute "app is stuck" timer from rebooting us.
    pub fn disable_watchdog(&self) {
        unsafe { ((*self.boot).set_watchdog_timer)(0, 0, 0, core::ptr::null()) };
    }
}
