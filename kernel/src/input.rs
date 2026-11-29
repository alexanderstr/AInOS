//! Keyboard and mouse in the QEMU window (virtio-input).
//!
//! QEMU's `virtio-keyboard-device` and `virtio-tablet-device` are both
//! "virtio-input" devices: they send small 8-byte events, the same ones Linux
//! uses (evdev):
//!
//!   type  code      value
//!   KEY   KEY_A     1 = pressed, 0 = released, 2 = held (auto-repeat)
//!   ABS   ABS_X     where the mouse is (0..32767 across the window)
//!   KEY   BTN_LEFT  1 = button down, 0 = up
//!   REL   WHEEL     +1 / -1 per wheel step
//!   SYN   REPORT    "that was one complete update"
//!
//! The driver keeps 64 empty event buffers in the device's queue. The device
//! fills them as things happen; `poll` reads the filled ones, turns them into
//! `Event`s and hands the buffers back. A "tablet" reports absolute positions
//! (not movements like a real mouse), so the pointer is always exactly where
//! the Mac's mouse is in the window — no mouse grabbing needed.

use crate::virtio::{self, DESC_WRITE, Desc, Device, Queue};
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use core::cell::UnsafeCell;
use core::ptr::{addr_of, read_volatile};

// Event types and codes (from Linux's input-event-codes.h).
const EV_SYN: u16 = 0;
const EV_KEY: u16 = 1;
const EV_REL: u16 = 2;
const EV_ABS: u16 = 3;
const ABS_X: u16 = 0;
const ABS_Y: u16 = 1;
const REL_WHEEL: u16 = 8;
const BTN_LEFT: u16 = 0x110;
const BTN_RIGHT: u16 = 0x111;

// virtio-input settings area: write `select`/`subsel`, then read `size` and data.
const CFG_SELECT: usize = 0;
const CFG_SUBSEL: usize = 1;
const CFG_SIZE: usize = 2;
const CFG_DATA: usize = 8;
const SELECT_EV_BITS: u8 = 0x11; // which event types / codes the device sends
const SELECT_ABS_INFO: u8 = 0x12; // range of an absolute axis

/// Special keys get codes above the ASCII range.
pub mod key {
    pub const F1: u8 = 0x81; // F1..F12 = 0x81..0x8C
    pub const UP: u8 = 0x90;
    pub const DOWN: u8 = 0x91;
    pub const LEFT: u8 = 0x92;
    pub const RIGHT: u8 = 0x93;
    pub const PAGE_UP: u8 = 0x94;
    pub const PAGE_DOWN: u8 = 0x95;
    pub const HOME: u8 = 0x96;
    pub const END: u8 = 0x97;
    pub const DELETE: u8 = 0x98;
}

/// Something the user did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// A key, as a byte: printable ASCII, '\r' Enter, 8 Backspace, '\t' Tab,
    /// 27 Escape, 1..26 Ctrl+letter (3 = Ctrl-C), or a `key::*` code.
    Key(u8),
    /// The mouse pointer moved to (x, y), in 0..=1 of the window's width/height
    /// (scaled to the screen by whoever draws).
    Pointer(f32, f32),
    /// Left (true) or right mouse button went down (pressed = true) or up.
    Button { left: bool, pressed: bool },
    /// Wheel turned: positive = away from you (scroll up).
    Wheel(i32),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawEvent {
    kind: u16,
    code: u16,
    value: u32,
}

const BUFFERS: usize = 64;

struct InputDevice {
    dev: Device,
    queue: Box<Queue<BUFFERS>>,
    events: Box<[RawEvent; BUFFERS]>,
    /// Absolute axis ranges (min, max) for x and y; None for a keyboard.
    abs: Option<[(i32, i32); 2]>,
}

impl InputDevice {
    fn init(dev: Device) -> Option<InputDevice> {
        dev.begin(0)?;
        let mut queue = Queue::<BUFFERS>::new();
        let events = Box::new([RawEvent { kind: 0, code: 0, value: 0 }; BUFFERS]);
        if !dev.add_queue(0, &queue) {
            return None;
        }
        // Hand every buffer to the device, then say "ready".
        for i in 0..BUFFERS {
            queue.desc[i] = Desc { addr: addr_of!(events[i]) as u64, len: 8, flags: DESC_WRITE, next: 0 };
            queue.submit(i as u16);
        }
        dev.start();
        dev.notify(0);
        // Does it report absolute positions? Then it's the tablet: read the ranges.
        let abs = has_abs(&dev).then(|| [abs_range(&dev, ABS_X), abs_range(&dev, ABS_Y)]);
        Some(InputDevice { dev, queue, events, abs })
    }

    /// The next raw event the device filled in, if any (gives the buffer back).
    fn next(&mut self) -> Option<RawEvent> {
        let (id, _) = self.queue.take_used()?;
        let e = unsafe { read_volatile(addr_of!(self.events[id as usize])) };
        self.queue.submit(id);
        self.dev.notify(0);
        Some(e)
    }
}

fn has_abs(dev: &Device) -> bool {
    dev.set_config_byte(CFG_SELECT, SELECT_EV_BITS);
    dev.set_config_byte(CFG_SUBSEL, EV_ABS as u8);
    dev.config_byte(CFG_SIZE) > 0
}

fn abs_range(dev: &Device, axis: u16) -> (i32, i32) {
    dev.set_config_byte(CFG_SELECT, SELECT_ABS_INFO);
    dev.set_config_byte(CFG_SUBSEL, axis as u8);
    if dev.config_byte(CFG_SIZE) == 0 {
        return (0, 0x7fff); // QEMU's usual range
    }
    let min = dev.config(CFG_DATA) as i32;
    let max = dev.config(CFG_DATA + 4) as i32;
    if max > min { (min, max) } else { (0, 0x7fff) }
}

/// Keyboard state: which modifier keys are held.
#[derive(Default)]
struct Modifiers {
    shift: bool,
    ctrl: bool,
    caps: bool,
}

struct Input {
    keyboard: Option<InputDevice>,
    tablet: Option<InputDevice>,
    mods: Modifiers,
    /// Pointer position collected until the next SYN (raw device units).
    raw_x: i32,
    raw_y: i32,
    moved: bool,
    out: VecDeque<Event>,
}

/// SeedOS reads input only on the main core, with interrupts off, so nothing
/// else can touch this at the same time.
struct Global(UnsafeCell<Option<Input>>);
unsafe impl Sync for Global {}
static INPUT: Global = Global(UnsafeCell::new(None));

fn input() -> Option<&'static mut Input> {
    unsafe { (*INPUT.0.get()).as_mut() }
}

/// Find the keyboard and tablet. Returns (keyboard found, tablet found).
pub fn init() -> (bool, bool) {
    let mut keyboard = None;
    let mut tablet = None;
    for dev in Device::find(virtio::INPUT) {
        let Some(d) = InputDevice::init(dev) else { continue };
        if d.abs.is_some() {
            tablet.get_or_insert(d);
        } else {
            keyboard.get_or_insert(d);
        }
    }
    let found = (keyboard.is_some(), tablet.is_some());
    unsafe {
        *INPUT.0.get() = Some(Input {
            keyboard,
            tablet,
            mods: Modifiers::default(),
            raw_x: 0,
            raw_y: 0,
            moved: false,
            out: VecDeque::new(),
        })
    };
    found
}

/// The next thing the user did, if anything (never waits).
pub fn poll() -> Option<Event> {
    let inp = input()?;
    if let Some(e) = inp.out.pop_front() {
        return Some(e);
    }
    while let Some(raw) = inp.keyboard.as_mut().and_then(|k| k.next()) {
        inp.keyboard_event(raw);
    }
    while let Some(raw) = inp.tablet.as_mut().and_then(|t| t.next()) {
        inp.tablet_event(raw);
    }
    inp.out.pop_front()
}

impl Input {
    fn keyboard_event(&mut self, e: RawEvent) {
        if e.kind != EV_KEY {
            return;
        }
        let pressed = e.value != 0; // 1 = down, 2 = auto-repeat
        match e.code {
            42 | 54 => self.mods.shift = pressed,
            29 | 97 => self.mods.ctrl = pressed,
            58 if e.value == 1 => self.mods.caps = !self.mods.caps,
            code if pressed => {
                if let Some(k) = translate(code, &self.mods) {
                    self.out.push_back(Event::Key(k));
                }
            }
            _ => {}
        }
    }

    fn tablet_event(&mut self, e: RawEvent) {
        match (e.kind, e.code) {
            (EV_ABS, ABS_X) => {
                self.raw_x = e.value as i32;
                self.moved = true;
            }
            (EV_ABS, ABS_Y) => {
                self.raw_y = e.value as i32;
                self.moved = true;
            }
            (EV_KEY, BTN_LEFT | BTN_RIGHT) => {
                self.flush_move();
                self.out.push_back(Event::Button { left: e.code == BTN_LEFT, pressed: e.value != 0 });
            }
            (EV_REL, REL_WHEEL) => self.out.push_back(Event::Wheel(e.value as i32)),
            (EV_SYN, _) => self.flush_move(),
            _ => {}
        }
    }

    /// Turn collected raw x/y into one Pointer event (0..=1 of the window).
    fn flush_move(&mut self) {
        if !self.moved {
            return;
        }
        self.moved = false;
        let Some([(x0, x1), (y0, y1)]) = self.tablet.as_ref().and_then(|t| t.abs) else { return };
        let fx = (self.raw_x - x0) as f32 / (x1 - x0) as f32;
        let fy = (self.raw_y - y0) as f32 / (y1 - y0) as f32;
        let ev = Event::Pointer(fx.clamp(0.0, 1.0), fy.clamp(0.0, 1.0));
        // Many moves in a row: keep only the newest.
        if let Some(Event::Pointer(..)) = self.out.back() {
            self.out.pop_back();
        }
        self.out.push_back(ev);
    }
}

/// A Linux key code → our key byte (US keyboard layout).
fn translate(code: u16, m: &Modifiers) -> Option<u8> {
    const LETTERS: &[(u16, u8)] = &[
        (16, b'q'), (17, b'w'), (18, b'e'), (19, b'r'), (20, b't'), (21, b'y'), (22, b'u'), (23, b'i'), (24, b'o'), (25, b'p'),
        (30, b'a'), (31, b's'), (32, b'd'), (33, b'f'), (34, b'g'), (35, b'h'), (36, b'j'), (37, b'k'), (38, b'l'),
        (44, b'z'), (45, b'x'), (46, b'c'), (47, b'v'), (48, b'b'), (49, b'n'), (50, b'm'),
    ];
    // (code, normal, with shift)
    const SYMBOLS: &[(u16, u8, u8)] = &[
        (2, b'1', b'!'), (3, b'2', b'@'), (4, b'3', b'#'), (5, b'4', b'$'), (6, b'5', b'%'),
        (7, b'6', b'^'), (8, b'7', b'&'), (9, b'8', b'*'), (10, b'9', b'('), (11, b'0', b')'),
        (12, b'-', b'_'), (13, b'=', b'+'), (26, b'[', b'{'), (27, b']', b'}'), (39, b';', b':'),
        (40, b'\'', b'"'), (41, b'`', b'~'), (43, b'\\', b'|'), (51, b',', b'<'), (52, b'.', b'>'),
        (53, b'/', b'?'), (57, b' ', b' '),
    ];
    if let Some(&(_, c)) = LETTERS.iter().find(|(k, _)| *k == code) {
        if m.ctrl {
            return Some(c - b'a' + 1); // Ctrl-A = 1 ... Ctrl-C = 3 ... Ctrl-Z = 26
        }
        return Some(if m.shift != m.caps { c.to_ascii_uppercase() } else { c });
    }
    if let Some(&(_, normal, shifted)) = SYMBOLS.iter().find(|(k, ..)| *k == code) {
        return Some(if m.shift { shifted } else { normal });
    }
    Some(match code {
        1 => 27,          // Escape
        14 => 8,          // Backspace
        15 => b'\t',      // Tab
        28 | 96 => b'\r', // Enter, keypad Enter
        59..=68 => key::F1 + (code - 59) as u8, // F1..F10
        87 => key::F1 + 10,                     // F11
        88 => key::F1 + 11,                     // F12
        102 => key::HOME,
        103 => key::UP,
        104 => key::PAGE_UP,
        105 => key::LEFT,
        106 => key::RIGHT,
        107 => key::END,
        108 => key::DOWN,
        109 => key::PAGE_DOWN,
        111 => key::DELETE,
        _ => return None,
    })
}
