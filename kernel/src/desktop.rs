//! The graphic shell: what you see after boot.
//!
//! ```text
//! ┌──────────────────────────────────────────┐
//! │ chat history (you ↔ SeedOS)              │  ← everything the shell, the AI and
//! │                                          │    the router print
//! ├──────────────────────────────────────────┤
//! │ > type here                              │  ← input box (Enter sends)
//! ├──────────────────────────────────────────┤
//! │ SeedOS  [ Home ] [ calc ]                │  ← tabs: click (or F1 / F2) to switch
//! ├──────────────────────────────────────────┤
//! │ the current app (or Home: boot messages) │  ← app panel
//! └──────────────────────────────────────────┘
//! ```
//!
//! The rest of the kernel doesn't know about any of this: it still calls
//! `console::print` and `console::read_line`. The console hands those to the
//! desktop, which decides where text goes (`Target`): the chat, Home, or the
//! running app's panel. `apps::run` switches the target to the app while a
//! program runs, and back to the chat when it ends.
//!
//! Keys from the QEMU window go to the focused part (chat or app); Tab or a
//! mouse click moves the focus. Keys typed in the Mac terminal (serial
//! console) always go to whoever is waiting for a line — handy for testing.
//!
//! Version 1 runs one app at a time: while an app waits for input, the chat
//! can't take requests yet (see "Phase 4" in next steps.md).

use crate::canvas::{CHAR_H, CHAR_W, Canvas, Rect};
use crate::input::{self, Event, key};
use crate::{console, timer};
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use gfx::Rgb;

// Colors.
const DESK: Rgb = Rgb(13, 15, 23);
const PANEL: Rgb = Rgb(22, 25, 37);
const BORDER: Rgb = Rgb(50, 56, 80);
const FOCUS: Rgb = Rgb(88, 142, 255);
const TEXT: Rgb = Rgb(222, 226, 236);
const USER: Rgb = Rgb(122, 192, 255);
const DIM: Rgb = Rgb(118, 126, 150);
const NOTE: Rgb = Rgb(255, 196, 100);
const TAB_ON: Rgb = Rgb(46, 54, 84);
const TAB_OFF: Rgb = Rgb(27, 31, 46);
const CURSOR: Rgb = Rgb(222, 226, 236);

/// Text colors a panel can use (stored per character as an index).
const PALETTE: [Rgb; 4] = [TEXT, USER, DIM, NOTE];
const C_TEXT: u8 = 0;
const C_USER: u8 = 1;
const C_DIM: u8 = 2;
const C_NOTE: u8 = 3;

const MARGIN: usize = 8;
const PAD: usize = 7; // frame (1 px) + padding inside a panel
const MAX_LINES: usize = 2000; // scroll-back kept per panel

/// Where printed text goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    Chat,
    Home,
    App,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    Home,
    App,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Focus {
    Chat,
    App,
}

// ---------------------------------------------------------------------------
// A scrolling text panel
// ---------------------------------------------------------------------------

/// Text in a rectangle: lines of (character, color), wrapped to the width,
/// with scroll-back. Draws itself incrementally when visible.
struct TextPanel {
    area: Rect,
    cols: usize,
    rows: usize,
    lines: Vec<Vec<(u8, u8)>>,
    color: u8,
    /// How many lines the view is scrolled back from the bottom.
    offset: usize,
    /// A UTF-8 character being collected (the font is ASCII-only).
    utf8: u32,
    utf8_left: u8,
}

impl TextPanel {
    fn new(area: Rect) -> TextPanel {
        TextPanel {
            area,
            cols: (area.w / CHAR_W).max(1),
            rows: (area.h / CHAR_H).max(1),
            lines: alloc::vec![Vec::new()],
            color: C_TEXT,
            offset: 0,
            utf8: 0,
            utf8_left: 0,
        }
    }

    /// Index of the first line on screen.
    fn top(&self) -> usize {
        self.lines.len().saturating_sub(self.rows).saturating_sub(self.offset)
    }

    fn cell(&self, col: usize, row: usize) -> (usize, usize) {
        (self.area.x + col * CHAR_W, self.area.y + row * CHAR_H)
    }

    fn redraw(&self, c: &mut Canvas) {
        c.fill(self.area, PANEL);
        let top = self.top();
        for row in 0..self.rows {
            let Some(line) = self.lines.get(top + row) else { break };
            for (col, &(ch, color)) in line.iter().enumerate() {
                let (x, y) = self.cell(col, row);
                c.char(x, y, ch, PALETTE[color as usize], PANEL, self.area);
            }
        }
    }

    fn clear(&mut self) {
        self.lines = alloc::vec![Vec::new()];
        self.offset = 0;
    }

    /// Scroll the view by `delta` lines (positive = back in history).
    fn scroll(&mut self, delta: isize) -> bool {
        let max = self.lines.len().saturating_sub(self.rows);
        let new = (self.offset as isize + delta).clamp(0, max as isize) as usize;
        let changed = new != self.offset;
        self.offset = new;
        changed
    }

    /// Add one byte of text. `canvas` is Some when the panel is on screen.
    fn put(&mut self, b: u8, mut canvas: Option<&mut Canvas>) {
        // Decode UTF-8 into one character; show a look-alike or '?'.
        let ch = match b {
            0x80..=0xBF if self.utf8_left > 0 => {
                self.utf8 = (self.utf8 << 6) | (b & 0x3F) as u32;
                self.utf8_left -= 1;
                if self.utf8_left > 0 {
                    return;
                }
                look_alike(self.utf8)
            }
            0x80..=0xBF => return,
            0xC0..=0xDF => return self.start_utf8(b & 0x1F, 1),
            0xE0..=0xEF => return self.start_utf8(b & 0x0F, 2),
            0xF0..=0xFF => return self.start_utf8(b & 0x07, 3),
            _ => b,
        };
        match ch {
            b'\n' => self.newline(canvas),
            b'\r' => {}
            b'\t' => {
                let spaces = 4 - self.lines.last().map_or(0, |l| l.len()) % 4;
                for _ in 0..spaces {
                    self.put(b' ', canvas.as_deref_mut());
                }
            }
            0x08 => {
                let row = (self.lines.len() - 1).wrapping_sub(self.top());
                let line = self.lines.last_mut().unwrap();
                if line.pop().is_some() {
                    let col = line.len();
                    if let Some(c) = canvas {
                        if row < self.rows {
                            let (x, y) = self.cell(col, row);
                            c.fill(Rect::new(x, y, CHAR_W, CHAR_H).intersect(&self.area), PANEL);
                        }
                    }
                }
            }
            0x20..=0x7E => {
                if self.lines.last().unwrap().len() >= self.cols {
                    self.newline(canvas.as_deref_mut());
                }
                let color = self.color;
                let line = self.lines.last_mut().unwrap();
                line.push((ch, color));
                let col = line.len() - 1;
                let row = (self.lines.len() - 1).wrapping_sub(self.top());
                if let Some(c) = canvas {
                    if row < self.rows {
                        let (x, y) = self.cell(col, row);
                        c.char(x, y, ch, PALETTE[color as usize], PANEL, self.area);
                    }
                }
            }
            _ => {}
        }
    }

    fn start_utf8(&mut self, bits: u8, more: u8) {
        self.utf8 = bits as u32;
        self.utf8_left = more;
    }

    fn newline(&mut self, canvas: Option<&mut Canvas>) {
        self.lines.push(Vec::new());
        if self.lines.len() > MAX_LINES {
            self.lines.remove(0);
        }
        // The new line is below the bottom row: move everything up one row.
        if let Some(c) = canvas {
            if self.lines.len() > self.rows && self.offset == 0 {
                c.scroll_up(Rect::new(self.area.x, self.area.y, self.area.w, self.rows * CHAR_H), CHAR_H, PANEL);
            }
        }
    }

    /// Show or hide the typing cursor (a bar under the next character cell).
    fn cursor(&self, c: &mut Canvas, on: bool) {
        let col = self.lines.last().map_or(0, |l| l.len());
        let row = (self.lines.len() - 1).wrapping_sub(self.top());
        if col >= self.cols || row >= self.rows {
            return;
        }
        let (x, y) = self.cell(col, row);
        c.fill(Rect::new(x, y + CHAR_H - 3, CHAR_W - 2, 2).intersect(&self.area), if on { CURSOR } else { PANEL });
    }

    fn at_line_start(&self) -> bool {
        self.lines.last().is_none_or(|l| l.is_empty())
    }
}

/// Characters the font doesn't have → a similar ASCII character.
fn look_alike(cp: u32) -> u8 {
    match cp {
        0x2192 | 0x203A | 0x00BB => b'>',
        0x2190 | 0x2039 | 0x00AB => b'<',
        0x2013 | 0x2014 | 0x2500 | 0x2212 => b'-',
        0x2502 => b'|',
        0x2026 | 0x00B7 | 0x2022 => b'.',
        0x2018 | 0x2019 => b'\'',
        0x201C | 0x201D => b'"',
        0x00D7 => b'x',
        0x00A0 => b' ',
        _ => b'?',
    }
}

// ---------------------------------------------------------------------------
// The desktop
// ---------------------------------------------------------------------------

struct AppTab {
    name: String,
    panel: TextPanel,
    running: bool,
}

/// A key and where it came from (the Mac terminal or the QEMU window).
#[derive(Clone, Copy)]
struct Key {
    byte: u8,
    serial: bool,
}

pub struct Desktop {
    canvas: Canvas,
    chat_frame: Rect,
    chat: TextPanel,
    input_rect: Rect,
    input_text: Vec<u8>,
    tabs_rect: Rect,
    tab_hits: Vec<(Rect, View)>,
    app_frame: Rect,
    home: TextPanel,
    app: Option<AppTab>,
    view: View,
    focus: Focus,
    output: Target,
    /// Who is waiting for a line right now (None = SeedOS is busy).
    reading: Option<Target>,
    /// Keys that arrived while checking for Ctrl-C, kept for the next read.
    pending: VecDeque<Key>,
    /// A short message shown in the input box instead of the usual text.
    notice: Option<&'static str>,
}

struct Global(UnsafeCell<Option<Desktop>>);
unsafe impl Sync for Global {}
static DESKTOP: Global = Global(UnsafeCell::new(None));

fn desktop() -> Option<&'static mut Desktop> {
    unsafe { (*DESKTOP.0.get()).as_mut() }
}

pub fn active() -> bool {
    desktop().is_some()
}

/// Take over the screen. Returns false if it's too small for the layout.
///
/// Safety: `front` must be the framebuffer (`stride * height` pixels).
pub unsafe fn start(front: *mut u32, width: usize, height: usize, stride: usize, bgr: bool) -> bool {
    if width < 640 || height < 400 {
        return false;
    }
    let canvas = unsafe { Canvas::new(front, width, height, stride, bgr) };
    let w = width - 2 * MARGIN;
    let input_h = CHAR_H + 2 * PAD + 2;
    let tabs_h = CHAR_H + 12;
    let gaps = 6 + 8;
    let rest = height - 2 * MARGIN - input_h - tabs_h - gaps;
    let chat_h = rest * 45 / 100;
    let chat_frame = Rect::new(MARGIN, MARGIN, w, chat_h);
    let input_rect = Rect::new(MARGIN, chat_frame.bottom() + 6, w, input_h);
    let tabs_rect = Rect::new(MARGIN, input_rect.bottom() + 8, w, tabs_h);
    let app_frame = Rect::new(MARGIN, tabs_rect.bottom(), w, height - MARGIN - tabs_rect.bottom());
    let mut d = Desktop {
        canvas,
        chat_frame,
        chat: TextPanel::new(chat_frame.inset(PAD)),
        input_rect,
        input_text: Vec::new(),
        tabs_rect,
        tab_hits: Vec::new(),
        app_frame,
        home: TextPanel::new(app_frame.inset(PAD)),
        app: None,
        view: View::Home,
        focus: Focus::Chat,
        output: Target::Home,
        reading: None,
        pending: VecDeque::new(),
        notice: Some("Starting..."),
    };
    d.redraw_all();
    unsafe { *DESKTOP.0.get() = Some(d) };
    true
}

/// Print text to the current target.
pub fn print(text: &[u8]) {
    let Some(d) = desktop() else { return };
    let target = d.output;
    d.write(target, text);
    d.canvas.flush();
}

/// Print text in a highlight color (notes from SeedOS itself).
pub fn note(target: Target, text: &str) {
    let Some(d) = desktop() else { return };
    d.panel_mut(target).color = C_NOTE;
    d.write(target, text.as_bytes());
    d.panel_mut(target).color = C_TEXT;
    d.canvas.flush();
}

pub fn set_output(target: Target) {
    if let Some(d) = desktop() {
        d.output = target;
    }
}

/// Clear the current target's panel (the `clear` command, `os.system("clear")`).
pub fn clear() {
    let Some(d) = desktop() else { return };
    let target = d.output;
    d.panel_mut(target).clear();
    d.redraw_target(target);
    d.canvas.flush();
}

/// A program starts: it gets a tab, the panel, the focus and the output.
pub fn app_started(name: &str) {
    let Some(d) = desktop() else { return };
    d.app = Some(AppTab { name: String::from(name), panel: TextPanel::new(d.app_frame.inset(PAD)), running: true });
    d.view = View::App;
    d.focus = Focus::App;
    d.output = Target::App;
    d.redraw_all();
}

/// The program ended: say so in its panel, give focus and output back to the chat.
pub fn app_finished(message: &str) {
    let Some(d) = desktop() else { return };
    if let Some(app) = d.app.as_mut() {
        app.running = false;
        app.panel.color = C_DIM;
    }
    d.write(Target::App, message.as_bytes());
    if let Some(app) = d.app.as_mut() {
        app.panel.color = C_TEXT;
    }
    d.output = Target::Chat;
    d.focus = Focus::Chat;
    d.redraw_all();
}

/// Read a line for whoever is asking: the running app (typed into its panel)
/// or the shell (typed into the input box). None = Ctrl-C.
pub fn read_line(buf: &mut [u8]) -> Option<&str> {
    let d = desktop()?;
    let len = d.read_line(buf)?;
    Some(core::str::from_utf8(&buf[..len]).unwrap_or(""))
}

/// Ctrl-C pressed (in the window)? Other keys are kept; mouse moves and
/// clicks are handled, so the pointer keeps moving while SeedOS works.
pub fn interrupt_requested() -> bool {
    let Some(d) = desktop() else { return false };
    let mut stop = false;
    while let Some(ev) = input::poll() {
        match ev {
            Event::Key(3) => stop = true,
            Event::Key(byte) => d.pending.push_back(Key { byte, serial: false }),
            other => d.mouse(other),
        }
    }
    d.canvas.flush();
    stop
}

impl Desktop {
    fn panel_mut(&mut self, target: Target) -> &mut TextPanel {
        match target {
            Target::Chat => &mut self.chat,
            Target::Home => &mut self.home,
            Target::App => match self.app.as_mut() {
                Some(a) => &mut a.panel,
                None => &mut self.home,
            },
        }
    }

    fn visible(&self, target: Target) -> bool {
        match target {
            Target::Chat => true,
            Target::Home => self.view == View::Home,
            Target::App => self.view == View::App && self.app.is_some(),
        }
    }

    /// Write text to a panel, drawing it if it's on screen.
    fn write(&mut self, target: Target, text: &[u8]) {
        let visible = self.visible(target);
        // New output while scrolled back: jump to the bottom first.
        if self.panel_mut(target).offset != 0 {
            self.panel_mut(target).offset = 0;
            if visible {
                self.redraw_target(target);
            }
        }
        let reading_here = self.reading == Some(target) && target != Target::Chat;
        // Borrow the panel and the canvas separately.
        let (panel, canvas) = match target {
            Target::Chat => (&mut self.chat, &mut self.canvas),
            Target::Home => (&mut self.home, &mut self.canvas),
            Target::App => match self.app.as_mut() {
                Some(a) => (&mut a.panel, &mut self.canvas),
                None => (&mut self.home, &mut self.canvas),
            },
        };
        let mut canvas = visible.then_some(canvas);
        if reading_here {
            if let Some(c) = canvas.as_deref_mut() {
                panel.cursor(c, false);
            }
        }
        for &b in text {
            panel.put(b, canvas.as_deref_mut());
        }
        if reading_here {
            if let Some(c) = canvas {
                panel.cursor(c, true);
            }
        }
    }

    fn redraw_target(&mut self, target: Target) {
        match target {
            Target::Chat => self.chat.redraw(&mut self.canvas),
            _ => self.draw_app_area(),
        }
    }

    // ---- Drawing --------------------------------------------------------

    fn redraw_all(&mut self) {
        self.canvas.fill(self.canvas.bounds(), DESK);
        self.draw_frames();
        self.chat.redraw(&mut self.canvas);
        self.draw_input();
        self.draw_tabs();
        self.draw_app_area();
        self.canvas.flush_all();
    }

    fn draw_frames(&mut self) {
        let chat = if self.focus == Focus::Chat { FOCUS } else { BORDER };
        let app = if self.focus == Focus::App { FOCUS } else { BORDER };
        self.canvas.frame(self.chat_frame, 1, chat);
        self.canvas.fill(self.chat_frame.inset(1), PANEL);
        self.canvas.frame(self.app_frame, 1, app);
        self.canvas.fill(self.app_frame.inset(1), PANEL);
    }

    /// Re-color the frames after a focus change (contents stay).
    fn draw_focus(&mut self) {
        let chat = if self.focus == Focus::Chat { FOCUS } else { BORDER };
        let app = if self.focus == Focus::App { FOCUS } else { BORDER };
        self.canvas.frame(self.chat_frame, 1, chat);
        self.canvas.frame(self.app_frame, 1, app);
        self.draw_input();
    }

    fn draw_app_area(&mut self) {
        let reading_app = self.reading == Some(Target::App);
        match (self.view, self.app.as_ref()) {
            (View::App, Some(app)) => {
                app.panel.redraw(&mut self.canvas);
                if reading_app {
                    app.panel.cursor(&mut self.canvas, true);
                }
            }
            _ => self.home.redraw(&mut self.canvas),
        }
    }

    fn draw_input(&mut self) {
        let r = self.input_rect;
        let focused = self.focus == Focus::Chat;
        self.canvas.fill(r, PANEL);
        self.canvas.frame(r, if focused { 2 } else { 1 }, if focused { FOCUS } else { BORDER });
        let inner = r.inset(PAD);
        let y = inner.y + (inner.h.saturating_sub(CHAR_H)) / 2;
        let cols = inner.w / CHAR_W;
        // What the input box shows depends on who is waiting for a line.
        let message: Option<String> = match self.reading {
            None => Some(String::from(self.notice.unwrap_or("Working...  (Ctrl-C stops)"))),
            Some(Target::App) if self.focus == Focus::Chat => {
                let name = self.app.as_ref().map_or("The app", |a| a.name.as_str());
                Some(alloc::format!("{name} is waiting for you below - press Tab or click it. Ctrl-C stops it."))
            }
            Some(Target::App) => Some(String::from("Typing goes to the app below. Tab: back here.")),
            _ => None,
        };
        if let Some(m) = message {
            self.canvas.text(inner.x, y, m.as_bytes(), DIM, PANEL, inner);
            return;
        }
        self.canvas.text(inner.x, y, b"> ", USER, PANEL, inner);
        let x = inner.x + 2 * CHAR_W;
        if self.input_text.is_empty() {
            self.canvas.text(x + CHAR_W, y, b"Ask SeedOS anything, or type a command (help)", DIM, PANEL, inner);
        } else {
            // Long text: show its end, which is where you're typing.
            let room = cols.saturating_sub(3);
            let start = self.input_text.len().saturating_sub(room);
            let shown = self.input_text[start..].to_vec();
            self.canvas.text(x, y, &shown, TEXT, PANEL, inner);
        }
        if focused {
            let col = self.input_text.len().min(cols.saturating_sub(3));
            let cx = x + col * CHAR_W;
            self.canvas.fill(Rect::new(cx, y + CHAR_H - 3, CHAR_W - 2, 2).intersect(&inner), CURSOR);
        }
    }

    fn draw_tabs(&mut self) {
        let r = self.tabs_rect;
        self.canvas.fill(r, DESK);
        let y = r.y + (r.h - CHAR_H) / 2;
        self.canvas.text(r.x + 4, y, b"SeedOS", FOCUS, DESK, r);
        let mut x = r.x + 4 + 8 * CHAR_W;
        self.tab_hits.clear();
        let mut tabs: Vec<(String, View)> = alloc::vec![(String::from("Home"), View::Home)];
        if let Some(app) = &self.app {
            let label = if app.running { app.name.clone() } else { alloc::format!("{} (ended)", app.name) };
            tabs.push((label, View::App));
        }
        for (i, (label, view)) in tabs.iter().enumerate() {
            let w = (label.len() + 6) * CHAR_W;
            let tab = Rect::new(x, r.y + 2, w, r.h - 2);
            let on = *view == self.view;
            self.canvas.fill(tab, if on { TAB_ON } else { TAB_OFF });
            if on {
                self.canvas.fill(Rect::new(tab.x, tab.bottom() - 2, tab.w, 2), FOCUS);
            }
            let text = alloc::format!("F{} {label}", i + 1);
            self.canvas.text(tab.x + CHAR_W, y, text.as_bytes(), if on { TEXT } else { DIM }, if on { TAB_ON } else { TAB_OFF }, tab);
            self.tab_hits.push((tab, *view));
            x += w + 6;
        }
        let hint: &[u8] = b"Tab: switch typing  PgUp/PgDn: scroll  Ctrl-L: redraw";
        let hx = r.right().saturating_sub(hint.len() * CHAR_W + 4);
        if hx > x + CHAR_W {
            self.canvas.text(hx, y, hint, DIM, DESK, r);
        }
    }

    // ---- Input ----------------------------------------------------------

    /// The next key from anywhere, handling mouse events on the way.
    fn next_key(&mut self) -> Option<Key> {
        if let Some(k) = self.pending.pop_front() {
            return Some(k);
        }
        if let Some(byte) = console::serial_byte() {
            return Some(Key { byte, serial: true });
        }
        while let Some(ev) = input::poll() {
            match ev {
                Event::Key(byte) => return Some(Key { byte, serial: false }),
                other => self.mouse(other),
            }
        }
        None
    }

    fn mouse(&mut self, ev: Event) {
        match ev {
            Event::Pointer(fx, fy) => {
                let x = (fx * (self.canvas.width - 1) as f32) as usize;
                let y = (fy * (self.canvas.height - 1) as f32) as usize;
                self.canvas.set_pointer(Some((x, y)));
            }
            Event::Button { left: true, pressed: true } => {
                let Some((x, y)) = self.canvas.pointer() else { return };
                if let Some(&(_, view)) = self.tab_hits.iter().find(|(r, _)| r.contains(x, y)) {
                    self.show(view);
                } else if self.chat_frame.contains(x, y) || self.input_rect.contains(x, y) {
                    self.set_focus(Focus::Chat);
                } else if self.app_frame.contains(x, y) && self.view == View::App {
                    self.set_focus(Focus::App);
                }
            }
            Event::Wheel(n) => {
                let Some((x, y)) = self.canvas.pointer() else { return };
                if self.chat_frame.contains(x, y) {
                    if self.chat.scroll(n as isize * 3) {
                        self.chat.redraw(&mut self.canvas);
                    }
                } else if self.app_frame.contains(x, y) {
                    let target = if self.view == View::App { Target::App } else { Target::Home };
                    if self.panel_mut(target).scroll(n as isize * 3) {
                        self.draw_app_area();
                    }
                }
            }
            _ => {}
        }
        self.canvas.flush();
    }

    /// Switch the app panel to Home or the app.
    fn show(&mut self, view: View) {
        if view == View::App && self.app.is_none() {
            return;
        }
        self.view = view;
        self.focus = if view == View::App && self.app.as_ref().is_some_and(|a| a.running) { Focus::App } else { Focus::Chat };
        self.draw_tabs();
        self.draw_app_area();
        self.draw_focus();
    }

    fn set_focus(&mut self, focus: Focus) {
        let focus = if focus == Focus::App && !self.app.as_ref().is_some_and(|a| a.running) { Focus::Chat } else { focus };
        if focus != self.focus {
            self.focus = focus;
            self.draw_focus();
        }
    }

    fn read_line(&mut self, buf: &mut [u8]) -> Option<usize> {
        let app_running = self.app.as_ref().is_some_and(|a| a.running);
        let target = if self.output == Target::App && app_running { Target::App } else { Target::Chat };
        self.reading = Some(target);
        self.notice = None;
        if target == Target::App {
            if self.view != View::App {
                self.view = View::App;
                self.draw_tabs();
            }
            self.focus = Focus::App;
            self.draw_app_area(); // also shows the cursor
        } else {
            self.focus = Focus::Chat;
            self.input_text.clear();
        }
        self.draw_focus();
        self.canvas.flush();

        let mut len = 0;
        let result = loop {
            let Some(k) = self.next_key() else {
                timer::wait();
                continue;
            };
            // Keys that work everywhere.
            match k.byte {
                3 => break None, // Ctrl-C
                b'\t' if !k.serial => {
                    self.set_focus(if self.focus == Focus::Chat { Focus::App } else { Focus::Chat });
                    if self.focus == Focus::App && self.view != View::App {
                        self.show(View::App);
                    }
                    self.canvas.flush();
                    continue;
                }
                12 => {
                    // Ctrl-L: redraw the whole screen (if anything ever looks wrong).
                    self.redraw_all();
                    continue;
                }
                key::F1 => {
                    self.show(View::Home);
                    self.canvas.flush();
                    continue;
                }
                b if b == key::F1 + 1 => {
                    self.show(View::App);
                    self.canvas.flush();
                    continue;
                }
                key::PAGE_UP | key::PAGE_DOWN => {
                    let delta = if k.byte == key::PAGE_UP { 1 } else { -1 };
                    let on_chat = self.focus == Focus::Chat;
                    let t = if on_chat { Target::Chat } else if self.view == View::App { Target::App } else { Target::Home };
                    let page = self.panel_mut(t).rows.saturating_sub(2).max(1) as isize;
                    if self.panel_mut(t).scroll(delta * page) {
                        self.redraw_target(t);
                    }
                    self.canvas.flush();
                    continue;
                }
                _ => {}
            }
            // Window keys go only to the focused part; terminal keys always count.
            let focused = match target {
                Target::App => self.focus == Focus::App && self.view == View::App,
                _ => self.focus == Focus::Chat,
            };
            if !k.serial && !focused {
                continue;
            }
            match k.byte {
                b'\r' | b'\n' => break Some(len),
                0x08 | 0x7F if len > 0 => {
                    len -= 1;
                    if target == Target::App {
                        self.write(Target::App, b"\x08");
                    } else {
                        self.input_text.pop();
                        self.draw_input();
                    }
                }
                b @ 0x20..=0x7E if len < buf.len() => {
                    buf[len] = b;
                    len += 1;
                    if target == Target::App {
                        self.write(Target::App, &[b]);
                    } else {
                        self.input_text.push(b);
                        self.draw_input();
                    }
                }
                _ => {}
            }
            self.canvas.flush();
        };

        // Show what was typed in the transcript, and mirror it to the terminal.
        match target {
            Target::App => {
                if let (View::App, Some(app)) = (self.view, self.app.as_ref()) {
                    app.panel.cursor(&mut self.canvas, false);
                }
                self.write(Target::App, if result.is_some() { b"\n" } else { b"^C\n" });
            }
            _ => {
                let text = self.input_text.clone();
                if self.chat.at_line_start() {
                    self.chat.color = C_USER;
                    self.write(Target::Chat, b"> ");
                }
                self.chat.color = C_USER;
                self.write(Target::Chat, &text);
                self.chat.color = C_TEXT;
                self.write(Target::Chat, if result.is_some() { b"\n" } else { b" ^C\n" });
                self.input_text.clear();
            }
        }
        console::serial_echo_line(&buf[..len], result.is_some());
        self.reading = None;
        self.draw_input();
        self.canvas.flush();
        result
    }
}
