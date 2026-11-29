//! The kernel console: text out to the serial port AND the screen; text in
//! from the serial port AND the keyboard in the QEMU window.
//!
//! On screen, normally the graphic shell (desktop.rs) shows the text in its
//! panels. If the screen is too small for it, the simple full-screen text
//! console below is used instead (it's also the fallback "safe mode").
//! Both draw every character themselves with the SeedOS font from `gfx`.

use crate::desktop::{self, Target};
use crate::input::{self, Event};
use crate::timer;
use crate::uart::Uart;
use alloc::collections::VecDeque;
use bootinfo::{BootInfo, PIXEL_BGRX, PIXEL_NONE};
use core::cell::{Cell, RefCell, UnsafeCell};
use gfx::font::{CELL_H, CELL_W};
use gfx::{Rgb, Screen};

const SCALE: usize = 2; // characters are 12×16 pixels on screen
const BACKGROUND: Rgb = Rgb(16, 18, 28);
const FOREGROUND: Rgb = Rgb(220, 224, 235);

/// A text grid on the framebuffer, with a cursor and scrolling.
struct ScreenConsole {
    screen: Screen,
    cols: usize,
    rows: usize,
    col: Cell<usize>,
    row: Cell<usize>,
}

impl ScreenConsole {
    fn cell_xy(&self, col: usize, row: usize) -> (usize, usize) {
        (col * CELL_W * SCALE, row * CELL_H * SCALE)
    }

    fn put(&self, byte: u8) {
        match byte {
            b'\n' => self.newline(),
            b'\r' => {}
            // Non-ASCII text arrives as several UTF-8 bytes; the font only has
            // ASCII, so show one '?' per character (skip continuation bytes).
            0x80..=0xBF => {}
            0xC0..=0xFF => self.put(b'?'),
            0x08 => {
                // backspace: step back and blank the cell
                if self.col.get() > 0 {
                    self.col.set(self.col.get() - 1);
                    let (x, y) = self.cell_xy(self.col.get(), self.row.get());
                    self.screen.fill_rect(x, y, CELL_W * SCALE, CELL_H * SCALE, BACKGROUND);
                }
            }
            _ => {
                let (x, y) = self.cell_xy(self.col.get(), self.row.get());
                self.screen.draw_char(x, y, byte as char, SCALE, FOREGROUND, Some(BACKGROUND));
                self.col.set(self.col.get() + 1);
                if self.col.get() >= self.cols {
                    self.newline();
                }
            }
        }
    }

    fn newline(&self) {
        self.col.set(0);
        if self.row.get() + 1 >= self.rows {
            self.screen.scroll_up(CELL_H * SCALE, BACKGROUND);
        } else {
            self.row.set(self.row.get() + 1);
        }
    }

    /// A small bar under the current cell shows where typing goes.
    fn cursor(&self, visible: bool) {
        let (x, y) = self.cell_xy(self.col.get(), self.row.get());
        let color = if visible { FOREGROUND } else { BACKGROUND };
        self.screen.fill_rect(x, y + (CELL_H - 1) * SCALE, CELL_W * SCALE - SCALE, SCALE, color);
    }

    fn clear(&self) {
        self.screen.clear(BACKGROUND);
        self.col.set(0);
        self.row.set(0);
    }
}

pub struct Console {
    uart: Uart,
    screen: Option<ScreenConsole>,
    /// Keys read while checking for Ctrl-C, kept for the next read.
    pending: RefCell<VecDeque<u8>>,
}

/// The one console. SeedOS runs on one CPU core with interrupts off, so
/// nothing can access it concurrently.
struct Global(UnsafeCell<Option<Console>>);
unsafe impl Sync for Global {}
static CONSOLE: Global = Global(UnsafeCell::new(None));

fn console() -> Option<&'static Console> {
    unsafe { (*CONSOLE.0.get()).as_ref() }
}

/// The screen from the BootInfo, if there is one.
pub fn make_screen(info: &BootInfo) -> Option<Screen> {
    let fb = info.framebuffer;
    (fb.format != PIXEL_NONE && fb.base != 0).then(|| unsafe {
        Screen::new(fb.base as *mut u32, fb.width as usize, fb.height as usize, fb.stride as usize, fb.format == PIXEL_BGRX)
    })
}

/// Start the console on the serial port only. The screen is left alone, so
/// the splash stays visible until `attach_screen`.
pub fn init(info: &BootInfo) {
    unsafe { *CONSOLE.0.get() = Some(Console { uart: Uart::new(info.uart_base as usize), screen: None, pending: RefCell::new(VecDeque::new()) }) };
}

/// From now on, also show the console on the screen (clears the splash):
/// the graphic shell if the screen is big enough, else the plain text console.
pub fn attach_screen(info: &BootInfo) {
    let fb = info.framebuffer;
    if fb.format != PIXEL_NONE && fb.base != 0 {
        let started = unsafe {
            desktop::start(fb.base as *mut u32, fb.width as usize, fb.height as usize, fb.stride as usize, fb.format == PIXEL_BGRX)
        };
        if started {
            return;
        }
    }
    let Some(screen) = make_screen(info) else { return };
    let sc = ScreenConsole {
        cols: screen.width / (CELL_W * SCALE),
        rows: screen.height / (CELL_H * SCALE),
        screen,
        col: Cell::new(0),
        row: Cell::new(0),
    };
    sc.clear();
    if let Some(console) = unsafe { (*CONSOLE.0.get()).as_mut() } {
        console.screen = Some(sc);
    }
}

/// Screen size in characters, if the plain text console is on screen.
pub fn screen_size() -> Option<(usize, usize, usize, usize)> {
    console()?.screen.as_ref().map(|s| (s.screen.width, s.screen.height, s.cols, s.rows))
}

/// Where text goes in the graphic shell: the chat, Home, or the running app.
pub fn set_output(target: Target) {
    desktop::set_output(target);
}

/// The shell's prompt: on the text console it's printed; in the graphic
/// shell the input box is the prompt, so only the terminal gets it.
pub fn prompt(text: &str) {
    if desktop::active() {
        if let Some(c) = console() {
            text.bytes().for_each(|b| c.uart.write_byte(b));
        }
    } else {
        print(text);
    }
}

pub fn print_bytes(text: &[u8]) {
    let Some(c) = console() else { return };
    if desktop::active() {
        for &b in text {
            if b == b'\n' {
                c.uart.write_byte(b'\r');
            }
            c.uart.write_byte(b);
        }
        return desktop::print(text);
    }
    if let Some(s) = &c.screen {
        s.cursor(false);
    }
    for &b in text {
        if b == b'\n' {
            c.uart.write_byte(b'\r');
        }
        c.uart.write_byte(b);
        if let Some(s) = &c.screen {
            s.put(b);
        }
    }
    if let Some(s) = &c.screen {
        s.cursor(true);
    }
}

pub fn print(text: &str) {
    print_bytes(text.as_bytes());
}

pub fn print_fmt(args: core::fmt::Arguments) {
    struct Writer;
    impl core::fmt::Write for Writer {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            print(s);
            Ok(())
        }
    }
    let _ = core::fmt::write(&mut Writer, args);
}

/// Clear both the screen and the terminal (for programs' `os.system("clear")`).
pub fn clear_all() {
    if let Some(c) = console() {
        for &b in b"\x1b[2J\x1b[H" {
            c.uart.write_byte(b);
        }
    }
    clear();
}

pub fn clear() {
    if desktop::active() {
        return desktop::clear();
    }
    if let Some(s) = console().and_then(|c| c.screen.as_ref()) {
        s.clear();
        s.cursor(true);
    }
}

/// A key from the terminal (serial port), if one is waiting.
pub fn serial_byte() -> Option<u8> {
    let c = console()?;
    if let Some(b) = c.pending.borrow_mut().pop_front() {
        return Some(b);
    }
    c.uart.try_read()
}

/// The graphic shell shows typed text itself; the terminal gets a copy.
pub fn serial_echo_line(text: &[u8], finished: bool) {
    let Some(c) = console() else { return };
    text.iter().for_each(|&b| c.uart.write_byte(b));
    let end: &[u8] = if finished { b"\r\n" } else { b"^C\r\n" };
    end.iter().for_each(|&b| c.uart.write_byte(b));
}

/// A key from the window keyboard (mouse events are ignored here).
fn keyboard_byte() -> Option<u8> {
    while let Some(ev) = input::poll() {
        if let Event::Key(b) = ev {
            return Some(match b {
                b'\r' => b'\r',
                0x20..=0x7E | 3 | 8 => b,
                _ => continue, // special keys mean nothing to the text console
            });
        }
    }
    None
}

/// Wait for one key (terminal or window keyboard), idling the CPU in between.
fn read_byte() -> u8 {
    loop {
        if let Some(b) = serial_byte().or_else(keyboard_byte) {
            return b;
        }
        timer::wait();
    }
}

/// Ctrl-C is byte 3 on a terminal.
const CTRL_C: u8 = 3;

/// Has Ctrl-C been pressed? (Used by running programs; other keys are kept.)
pub fn interrupt_requested() -> bool {
    // An app task in the graphic shell: its time slice and stop flag.
    if desktop::active() && crate::tasks::current().is_some() {
        return desktop::interrupt_requested();
    }
    let Some(c) = console() else { return false };
    let serial = match c.uart.try_read() {
        Some(CTRL_C) => true,
        Some(b) => {
            c.pending.borrow_mut().push_back(b);
            false
        }
        None => false,
    };
    // The window keyboard (the desktop also keeps the mouse pointer moving).
    let window = if desktop::active() {
        desktop::interrupt_requested()
    } else {
        match keyboard_byte() {
            Some(CTRL_C) => true,
            Some(b) => {
                c.pending.borrow_mut().push_back(b);
                false
            }
            None => false,
        }
    };
    serial || window
}

/// Read a line with echo and Backspace. Returns the text typed, or None if
/// the user pressed Ctrl-C.
pub fn read_line(buf: &mut [u8]) -> Option<&str> {
    if desktop::active() {
        return desktop::read_line(buf);
    }
    let mut len = 0;
    loop {
        match read_byte() {
            b'\r' | b'\n' => {
                print("\n");
                break;
            }
            CTRL_C => {
                print("^C\n");
                return None;
            }
            0x08 | 0x7F => {
                if len > 0 {
                    len -= 1;
                    print_bytes(b"\x08 \x08");
                }
            }
            b @ 0x20..=0x7E if len < buf.len() => {
                buf[len] = b;
                len += 1;
                print_bytes(&[b]);
            }
            _ => {}
        }
    }
    Some(core::str::from_utf8(&buf[..len]).unwrap_or(""))
}

/// Ask a yes/no question; Enter alone means `default`.
pub fn confirm(question: &str, default: bool) -> bool {
    print_fmt(format_args!("{question} [{}] ", if default { "Y/n" } else { "y/N" }));
    let mut buf = [0u8; 16];
    match read_line(&mut buf) {
        None => false,
        Some(answer) => match answer.trim().chars().next() {
            Some('y' | 'Y') => true,
            Some('n' | 'N') => false,
            _ => default,
        },
    }
}
