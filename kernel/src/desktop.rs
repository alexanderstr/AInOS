//! The graphic shell: what you see after boot.
//!
//! ```text
//! ┌──────────────────────────────────────────┐
//! │ chat history (you ↔ SeedOS)              │  ← everything the shell, the AI and
//! │                                          │    the router print
//! ├──────────────────────────────────────────┤
//! │ > type here                              │  ← input box (Enter sends)
//! ├──────────────────────────────────────────┤
//! │ SeedOS  [ Home ] [ calc x ] [ notes x ]  │  ← tabs: click to switch, x closes
//! ├──────────────────────────────────────────┤
//! │ the current app (or Home: boot messages) │  ← app panel
//! └──────────────────────────────────────────┘
//! ```
//!
//! The rest of the kernel doesn't know about any of this: it still calls
//! `console::print` and `console::read_line`. The console hands those to the
//! desktop, which decides where text goes (`Target`): the chat, Home, or an
//! app's panel.
//!
//! Several apps run at once (tasks.rs). Each has a tab and its own panel.
//! While the shell waits for you to type in the chat, it also runs the apps:
//! an app that's computing gets turns, an app that's sleeping wakes up on
//! time, and an app waiting for input gets the line you type in its panel.
//!
//! Keys (from the QEMU window or the Mac terminal) go to the focused part:
//! the chat or the app on screen. Tab or a mouse click moves the focus.

use crate::canvas::{CHAR_H, CHAR_W, Canvas, Rect};
use crate::input::{self, Event, key};
use crate::tasks::{self, TaskId};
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
    App(TaskId),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    Home,
    App(TaskId),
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
    id: TaskId,
    name: String,
    panel: TextPanel,
    running: bool,
    /// The app is waiting for a line (its input() prompt is showing).
    waiting: bool,
    /// What you've typed in its panel so far (sent on Enter).
    typed: Vec<u8>,
    /// A graphic app's picture (made on its first `screen` call); shown
    /// instead of the text panel.
    image: Option<Image>,
    /// The picture changed since it was last put on screen.
    image_changed: bool,
    /// Keys and clicks for a graphic app, until it asks for them.
    keys: VecDeque<u8>,
    clicks: VecDeque<(usize, usize)>,
    /// The Home tab's program (started at boot): shown as "F1 Home".
    home: bool,
}

/// A graphic app's picture: `w` × `h` pixels, colors as 0xRRGGBB.
pub struct Image {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u32>,
}

/// Keys/clicks waiting for a graphic app: older ones are dropped beyond this.
const MAX_QUEUED: usize = 64;

/// What a click on the tab bar does.
#[derive(Clone, Copy)]
enum TabHit {
    Show(View),
    Close(TaskId),
}

/// What one round of the input loop found.
enum Step {
    /// Nothing happened.
    Idle,
    /// Something was handled; keep going.
    Handled,
    /// The chat line is complete (None = Ctrl-C).
    ChatLine(Option<usize>),
    /// Give this line to an app (None = stop it) and let it run.
    Deliver(TaskId, Option<String>),
    /// Close this app's tab (stopping the app if it runs).
    Close(TaskId),
}

pub struct Desktop {
    canvas: Canvas,
    chat_frame: Rect,
    chat: TextPanel,
    input_rect: Rect,
    input_text: Vec<u8>,
    tabs_rect: Rect,
    tab_hits: Vec<(Rect, TabHit)>,
    app_frame: Rect,
    home: TextPanel,
    apps: Vec<AppTab>,
    /// The program running on the Home tab, if any.
    home_app: Option<TaskId>,
    view: View,
    focus: Focus,
    output: Target,
    /// The shell is waiting for a chat line (false = SeedOS is busy).
    shell_reading: bool,
    /// Keys that arrived while checking for Ctrl-C, kept for the next read.
    pending: VecDeque<u8>,
    /// A short message shown in the input box while SeedOS is busy.
    notice: Option<&'static str>,
}

struct Global(UnsafeCell<Option<Desktop>>);
unsafe impl Sync for Global {}
static DESKTOP: Global = Global(UnsafeCell::new(None));

/// The desktop. Callers never keep this across `tasks::run` (another task
/// may use the desktop meanwhile), so every function fetches it fresh.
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
        apps: Vec::new(),
        home_app: None,
        view: View::Home,
        focus: Focus::Chat,
        output: Target::Home,
        shell_reading: false,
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
    d.set_color(target, C_NOTE);
    d.write(target, text.as_bytes());
    d.set_color(target, C_TEXT);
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
    if let Some(p) = d.panel_mut(target) {
        p.clear();
    }
    d.redraw_target(target);
    d.canvas.flush();
}

/// A program was started as task `id`: it gets a tab (or the Home tab),
/// the panel and the focus.
pub fn app_started(id: TaskId, name: &str, home: bool) {
    let Some(d) = desktop() else { return };
    if home {
        d.home_app = Some(id);
    }
    d.apps.push(AppTab {
        id,
        name: String::from(name),
        panel: TextPanel::new(d.app_frame.inset(PAD)),
        running: true,
        waiting: false,
        typed: Vec::new(),
        image: None,
        image_changed: false,
        keys: VecDeque::new(),
        clicks: VecDeque::new(),
        home,
    });
    d.view = View::App(id);
    // The Home program shows at boot, but typing stays in the chat.
    d.focus = if home { Focus::Chat } else { Focus::App };
    d.redraw_all();
}

/// Called by the app's task as it ends: say so in its panel and the chat.
pub fn app_finished(id: TaskId, message: &str) {
    let Some(d) = desktop() else { return };
    // A graphic app ends: show its text view again (what it printed, errors).
    if let Some(app) = d.app_mut(id) {
        if app.image.take().is_some() && d.view == View::App(id) {
            d.draw_app_area();
        }
    }
    d.set_color(Target::App(id), C_DIM);
    d.write(Target::App(id), message.as_bytes());
    d.set_color(Target::App(id), C_TEXT);
    let Some(app) = d.app_mut(id) else { return };
    app.running = false;
    app.waiting = false;
    let name = app.name.clone();
    if d.view == View::App(id) && d.focus == Focus::App {
        d.focus = Focus::Chat;
    }
    d.set_color(Target::Chat, C_DIM);
    let crashed = message.contains(" crashed: ");
    let line = if crashed { alloc::format!("[{name}] {}\n", message.trim()) } else { alloc::format!("[{name} ended]\n") };
    d.write(Target::Chat, line.as_bytes());
    d.set_color(Target::Chat, C_TEXT);
    if d.home_app == Some(id) {
        // The Home program ended: Home shows the boot messages again.
        d.home_app = None;
        d.apps.retain(|a| a.id != id);
        if d.view == View::App(id) {
            d.view = View::Home;
            d.focus = Focus::Chat;
        }
        d.set_color(Target::Chat, C_DIM);
        d.write(Target::Chat, alloc::format!("(Type {name} to open it again.)\n").as_bytes());
        d.set_color(Target::Chat, C_TEXT);
        d.redraw_all();
        return;
    }
    d.draw_tabs();
    d.draw_focus();
    d.canvas.flush();
}

/// The running app this text names, if any. Loose: "the ping pong app"
/// finds ping_pong (spaces, underscores and case don't matter).
pub fn find_running(text: &str) -> Option<TaskId> {
    let norm = |s: &str| s.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>().to_ascii_lowercase();
    let text = norm(text);
    let apps = &desktop()?.apps;
    let running = || apps.iter().filter(|a| a.running);
    running()
        .find(|a| norm(&a.name) == text)
        .or_else(|| running().filter(|a| !a.name.is_empty() && text.contains(&norm(&a.name))).max_by_key(|a| a.name.len()))
        .map(|a| a.id)
}

/// The boot messages (kept even when a program runs on the Home tab).
pub fn boot_messages() -> String {
    desktop().map_or(String::new(), |d| {
        let mut out = String::new();
        for line in &d.home.lines {
            out.extend(line.iter().map(|(c, _)| *c as char));
            out.push('\n');
        }
        out
    })
}

/// The name of an app's tab.
pub fn app_name(id: TaskId) -> Option<String> {
    desktop()?.apps.iter().find(|a| a.id == id).map(|a| a.name.clone())
}

/// Running apps: (name, waiting for input?).
pub fn running() -> Vec<(String, bool)> {
    desktop().map(|d| d.apps.iter().filter(|a| a.running).map(|a| (a.name.clone(), a.waiting)).collect()).unwrap_or_default()
}

/// Show an app's tab and give it the focus.
pub fn show_app(id: TaskId) {
    let Some(d) = desktop() else { return };
    d.show(View::App(id));
    d.canvas.flush();
}

/// Run an app's task until it hands control back, with its output going to
/// its own panel. Never called with a `&mut Desktop` alive (see `desktop()`).
pub fn run_app(id: TaskId) {
    let Some(d) = desktop() else { return };
    let previous = d.output;
    d.output = Target::App(id);
    tasks::run(id);
    let Some(d) = desktop() else { return };
    d.output = previous;
    d.present(id);
    d.canvas.flush();
}

// ---- For graphic apps (the `screen` module, see appscreen.rs) ----

/// Size of the picture an app can draw in, in pixels.
pub fn app_area() -> (usize, usize) {
    desktop().map_or((0, 0), |d| {
        let r = d.app_frame.inset(1);
        (r.w, r.h)
    })
}

/// Draw in the running app's picture (made, black, on first use). It
/// appears on screen when the app next pauses.
pub fn app_image<R>(f: impl FnOnce(&mut Image) -> R) -> Option<R> {
    let id = tasks::current()?;
    let d = desktop()?;
    let area = d.app_frame.inset(1);
    let app = d.app_mut(id)?;
    let image = app.image.get_or_insert_with(|| Image { w: area.w, h: area.h, px: alloc::vec![0; area.w * area.h] });
    app.image_changed = true;
    Some(f(image))
}

/// The oldest key pressed in a graphic app, if any.
pub fn take_key(id: TaskId) -> Option<u8> {
    desktop()?.app_mut(id)?.keys.pop_front()
}

/// The oldest click in a graphic app (picture coordinates), if any.
pub fn take_click(id: TaskId) -> Option<(usize, usize)> {
    desktop()?.app_mut(id)?.clicks.pop_front()
}

/// Close an app's tab; a running app is stopped first (its input() or
/// sleep() returns "stopped", so the program ends normally).
pub fn close_app(id: TaskId) {
    if tasks::state(id).is_some() {
        tasks::request_stop(id);
        // Give it a few turns to end (it may be in the middle of computing).
        for _ in 0..1000 {
            if tasks::state(id).is_none() {
                break;
            }
            run_app(id);
        }
    }
    let Some(d) = desktop() else { return };
    let Some(pos) = d.apps.iter().position(|a| a.id == id) else { return };
    d.apps.remove(pos);
    if d.home_app == Some(id) {
        d.home_app = None;
    }
    if d.view == View::App(id) {
        // Show the neighbouring tab, or Home.
        let next = d.apps.get(pos).or_else(|| d.apps.last()).map(|a| a.id);
        d.view = next.map_or(View::Home, View::App);
        d.focus = if d.viewed_app_running() { Focus::App } else { Focus::Chat };
    }
    d.redraw_all();
}

/// Read a line. From an app: wait until you type a line in its panel. From
/// the shell: the chat input box — and meanwhile, keep the apps running.
pub fn read_line(buf: &mut [u8]) -> Option<&str> {
    let len = match tasks::current() {
        Some(id) => app_read_line(id, buf)?,
        None => shell_read_line(buf)?,
    };
    Some(core::str::from_utf8(&buf[..len]).unwrap_or(""))
}

/// Called often while an app computes (its time slice) or while SeedOS is
/// busy (the AI writing): true = stop. Mouse moves are handled on the way.
pub fn interrupt_requested() -> bool {
    if tasks::current().is_some() {
        return tasks::checkpoint();
    }
    let Some(d) = desktop() else { return false };
    let mut stop = false;
    while let Some(ev) = input::poll() {
        match ev {
            Event::Key(3) => stop = true,
            Event::Key(byte) => d.pending.push_back(byte),
            Event::Button { left: true, pressed: true } => {
                // Clicking a tab works while SeedOS is busy; closing waits.
                if let Some(TabHit::Show(view)) = d.hit_tab() {
                    d.show(view);
                }
            }
            other => d.mouse(other),
        }
    }
    d.canvas.flush();
    stop
}

fn app_read_line(id: TaskId, buf: &mut [u8]) -> Option<usize> {
    {
        let d = desktop()?;
        let visible = d.view == View::App(id);
        let app = d.app_mut(id)?;
        app.waiting = true;
        app.typed.clear();
        if visible {
            let app = d.apps.iter().find(|a| a.id == id)?;
            app.panel.cursor(&mut d.canvas, true);
        }
        d.draw_input();
        d.canvas.flush();
    }
    let line = tasks::wait_line();
    let d = desktop()?;
    if let Some(app) = d.app_mut(id) {
        app.waiting = false;
    }
    let line = line?;
    let n = line.len().min(buf.len());
    buf[..n].copy_from_slice(&line.as_bytes()[..n]);
    Some(n)
}

fn shell_read_line(buf: &mut [u8]) -> Option<usize> {
    {
        let d = desktop()?;
        d.shell_reading = true;
        d.notice = None;
        d.input_text.clear();
        if d.focus == Focus::App && !d.viewed_app_running() {
            d.focus = Focus::Chat;
        }
        d.draw_focus();
        d.canvas.flush();
    }
    let mut len = 0;
    let result = loop {
        // Apps first: one that's ready (computing, woken up, or given a line).
        let ran = match tasks::next_runnable() {
            Some(id) => {
                run_app(id);
                true
            }
            None => false,
        };
        let step = desktop()?.step(buf, &mut len);
        match step {
            Step::Idle => {
                if !ran {
                    timer::wait();
                }
            }
            Step::Handled => {}
            Step::ChatLine(r) => break r,
            Step::Deliver(id, line) => {
                tasks::deliver_line(id, line);
                run_app(id);
            }
            Step::Close(id) => close_app(id),
        }
    };
    let d = desktop()?;
    // Show what was typed in the transcript, and mirror it to the terminal.
    let text = d.input_text.clone();
    if d.chat.at_line_start() {
        d.chat.color = C_USER;
        d.write(Target::Chat, b"> ");
    }
    d.chat.color = C_USER;
    d.write(Target::Chat, &text);
    d.chat.color = C_TEXT;
    d.write(Target::Chat, if result.is_some() { b"\n" } else { b" ^C\n" });
    d.input_text.clear();
    console::serial_echo_line(&buf[..len], result.is_some());
    d.shell_reading = false;
    d.draw_input();
    d.canvas.flush();
    result
}

impl Desktop {
    fn app_mut(&mut self, id: TaskId) -> Option<&mut AppTab> {
        self.apps.iter_mut().find(|a| a.id == id)
    }

    fn panel_mut(&mut self, target: Target) -> Option<&mut TextPanel> {
        match target {
            Target::Chat => Some(&mut self.chat),
            Target::Home => Some(&mut self.home),
            Target::App(id) => self.app_mut(id).map(|a| &mut a.panel),
        }
    }

    fn set_color(&mut self, target: Target, color: u8) {
        if let Some(p) = self.panel_mut(target) {
            p.color = color;
        }
    }

    fn viewed_app(&self) -> Option<&AppTab> {
        match self.view {
            View::App(id) => self.apps.iter().find(|a| a.id == id),
            View::Home => None,
        }
    }

    fn viewed_app_running(&self) -> bool {
        self.viewed_app().is_some_and(|a| a.running)
    }

    fn visible(&self, target: Target) -> bool {
        match target {
            Target::Chat => true,
            Target::Home => self.view == View::Home,
            // A graphic app's text isn't drawn over its picture.
            Target::App(id) => self.view == View::App(id) && self.apps.iter().any(|a| a.id == id && a.image.is_none()),
        }
    }

    /// Write text to a panel, drawing it if it's on screen.
    fn write(&mut self, target: Target, text: &[u8]) {
        let visible = self.visible(target);
        let scrolled = self.panel_mut(target).is_some_and(|p| p.offset != 0);
        // New output while scrolled back: jump to the bottom first.
        if scrolled {
            if let Some(p) = self.panel_mut(target) {
                p.offset = 0;
            }
            if visible {
                self.redraw_target(target);
            }
        }
        let waiting = match target {
            Target::App(id) => self.apps.iter().any(|a| a.id == id && a.waiting),
            _ => false,
        };
        // Borrow the panel and the canvas separately.
        let canvas = &mut self.canvas;
        let panel = match target {
            Target::Chat => &mut self.chat,
            Target::Home => &mut self.home,
            Target::App(id) => match self.apps.iter_mut().find(|a| a.id == id) {
                Some(a) => &mut a.panel,
                None => return,
            },
        };
        let mut canvas = visible.then_some(canvas);
        if waiting {
            if let Some(c) = canvas.as_deref_mut() {
                panel.cursor(c, false);
            }
        }
        for &b in text {
            panel.put(b, canvas.as_deref_mut());
        }
        if waiting {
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
        match self.view {
            View::App(id) => match self.apps.iter().find(|a| a.id == id) {
                Some(AppTab { image: Some(img), .. }) => self.canvas.blit_rgb(self.app_frame.inset(1), &img.px, img.w),
                Some(app) => {
                    // Clear the whole area first (a picture may have covered more than the text).
                    self.canvas.fill(self.app_frame.inset(1), PANEL);
                    app.panel.redraw(&mut self.canvas);
                    if app.waiting {
                        app.panel.cursor(&mut self.canvas, true);
                    }
                }
                None => self.home.redraw(&mut self.canvas),
            },
            View::Home => self.home.redraw(&mut self.canvas),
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
        // What the input box shows depends on who has the focus.
        let message: Option<String> = if !self.shell_reading {
            Some(String::from(self.notice.unwrap_or("Working...  (Ctrl-C stops)")))
        } else if self.focus == Focus::App {
            let name = self.viewed_app().map_or("the app", |a| a.name.as_str());
            Some(alloc::format!("Typing goes to {name} below. Tab or click here: back to the chat."))
        } else {
            None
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
        let col = self.input_text.len().min(cols.saturating_sub(3));
        let cx = x + col * CHAR_W;
        self.canvas.fill(Rect::new(cx, y + CHAR_H - 3, CHAR_W - 2, 2).intersect(&inner), CURSOR);
    }

    fn draw_tabs(&mut self) {
        let r = self.tabs_rect;
        self.canvas.fill(r, DESK);
        let y = r.y + (r.h - CHAR_H) / 2;
        self.canvas.text(r.x + 4, y, b"SeedOS", FOCUS, DESK, r);
        let mut x = r.x + 4 + 8 * CHAR_W;
        self.tab_hits.clear();
        // (label, view, closable)
        let home_view = self.home_app.map_or(View::Home, View::App);
        let mut tabs: Vec<(String, View, Option<TaskId>)> = alloc::vec![(String::from("F1 Home"), home_view, None)];
        for (i, app) in self.apps.iter().filter(|a| !a.home).enumerate() {
            let key = if i < 8 { alloc::format!("F{} ", i + 2) } else { String::new() };
            let ended = if app.running { "" } else { " (ended)" };
            tabs.push((alloc::format!("{key}{}{ended}", app.name), View::App(app.id), Some(app.id)));
        }
        for (label, view, closable) in &tabs {
            let close_w = if closable.is_some() { 3 * CHAR_W } else { 0 };
            let w = (label.len() + 2) * CHAR_W + close_w;
            if x + w > r.right() {
                // No room: show that there are more tabs.
                self.canvas.text(x, y, b">>", DIM, DESK, r);
                break;
            }
            let tab = Rect::new(x, r.y + 2, w, r.h - 2);
            let on = *view == self.view;
            let bg = if on { TAB_ON } else { TAB_OFF };
            self.canvas.fill(tab, bg);
            if on {
                self.canvas.fill(Rect::new(tab.x, tab.bottom() - 2, tab.w, 2), FOCUS);
            }
            self.canvas.text(tab.x + CHAR_W, y, label.as_bytes(), if on { TEXT } else { DIM }, bg, tab);
            if let Some(id) = closable {
                let cx = tab.right() - close_w;
                let close = Rect::new(cx, tab.y, close_w, tab.h);
                self.canvas.text(cx + CHAR_W / 2, y, b"x", NOTE, bg, close);
                self.tab_hits.push((close, TabHit::Close(*id)));
            }
            self.tab_hits.push((tab, TabHit::Show(*view)));
            x += w + 6;
        }
        let hint: &[u8] = b"Tab: switch typing  Ctrl-L: redraw";
        let hx = r.right().saturating_sub(hint.len() * CHAR_W + 4);
        if hx > x + CHAR_W {
            self.canvas.text(hx, y, hint, DIM, DESK, r);
        }
    }

    // ---- Input ----------------------------------------------------------

    /// The next key (terminal or window), handling mouse events on the way.
    /// A click on a tab's close button comes back as `Err(id)`.
    fn next_key(&mut self) -> Option<Result<u8, TaskId>> {
        if let Some(k) = self.pending.pop_front() {
            return Some(Ok(k));
        }
        if let Some(byte) = console::serial_byte() {
            return Some(Ok(byte));
        }
        while let Some(ev) = input::poll() {
            match ev {
                Event::Key(byte) => return Some(Ok(byte)),
                Event::Button { left: true, pressed: true } => match self.hit_tab() {
                    Some(TabHit::Close(id)) => return Some(Err(id)),
                    Some(TabHit::Show(view)) => self.show(view),
                    None => self.click_panels(),
                },
                other => self.mouse(other),
            }
        }
        None
    }

    fn hit_tab(&self) -> Option<TabHit> {
        let (x, y) = self.canvas.pointer()?;
        // Close buttons are listed before their tab, so they win.
        self.tab_hits.iter().find(|(r, _)| r.contains(x, y)).map(|(_, h)| *h)
    }

    fn click_panels(&mut self) {
        let Some((x, y)) = self.canvas.pointer() else { return };
        if self.chat_frame.contains(x, y) || self.input_rect.contains(x, y) {
            self.set_focus(Focus::Chat);
        } else if self.app_frame.contains(x, y) {
            self.set_focus(Focus::App);
            // A click inside a graphic app goes to the app.
            let area = self.app_frame.inset(1);
            if let View::App(id) = self.view {
                if let Some(app) = self.app_mut(id).filter(|a| a.running && a.image.is_some()) {
                    if area.contains(x, y) && app.clicks.len() < MAX_QUEUED {
                        app.clicks.push_back((x - area.x, y - area.y));
                    }
                }
            }
        }
    }

    /// Pointer moves and the wheel.
    fn mouse(&mut self, ev: Event) {
        match ev {
            Event::Pointer(fx, fy) => {
                let x = (fx * (self.canvas.width - 1) as f32) as usize;
                let y = (fy * (self.canvas.height - 1) as f32) as usize;
                self.canvas.set_pointer(Some((x, y)));
            }
            Event::Wheel(n) => {
                let Some((x, y)) = self.canvas.pointer() else { return };
                if self.chat_frame.contains(x, y) {
                    if self.chat.scroll(n as isize * 3) {
                        self.chat.redraw(&mut self.canvas);
                    }
                } else if self.app_frame.contains(x, y) {
                    let target = self.viewed_target();
                    if self.panel_mut(target).is_some_and(|p| p.scroll(n as isize * 3)) {
                        self.draw_app_area();
                    }
                }
            }
            _ => {}
        }
        self.canvas.flush();
    }

    /// Put a graphic app's new picture on screen (if it's the app shown).
    fn present(&mut self, id: TaskId) {
        let area = self.app_frame.inset(1);
        let visible = self.view == View::App(id);
        let Some(app) = self.apps.iter_mut().find(|a| a.id == id) else { return };
        let Some(img) = &app.image else { return };
        if app.image_changed && visible {
            self.canvas.blit_rgb(area, &img.px, img.w);
        }
        app.image_changed = false;
    }

    fn viewed_target(&self) -> Target {
        match self.view {
            View::App(id) => Target::App(id),
            View::Home => Target::Home,
        }
    }

    /// Switch the app panel to Home or an app; a running app gets the focus.
    fn show(&mut self, view: View) {
        // Home is the Home program, when one runs.
        let view = match (view, self.home_app) {
            (View::Home, Some(id)) => View::App(id),
            _ => view,
        };
        if let View::App(id) = view {
            if !self.apps.iter().any(|a| a.id == id) {
                return;
            }
        }
        self.view = view;
        self.focus = if self.viewed_app_running() { Focus::App } else { Focus::Chat };
        self.draw_tabs();
        self.draw_app_area();
        self.draw_focus();
    }

    fn set_focus(&mut self, focus: Focus) {
        let focus = if focus == Focus::App && !self.viewed_app_running() { Focus::Chat } else { focus };
        if focus != self.focus {
            self.focus = focus;
            self.draw_focus();
        }
    }

    /// One round of the shell's input loop: handle at most one key.
    fn step(&mut self, buf: &mut [u8], len: &mut usize) -> Step {
        let key = match self.next_key() {
            None => {
                self.canvas.flush();
                return Step::Idle;
            }
            Some(Err(id)) => return Step::Close(id),
            Some(Ok(k)) => k,
        };
        let step = self.key(key, buf, len);
        self.canvas.flush();
        step
    }

    fn key(&mut self, k: u8, buf: &mut [u8], len: &mut usize) -> Step {
        // Keys that work everywhere.
        match k {
            b'\t' => {
                if self.focus == Focus::Chat && !self.viewed_app_running() {
                    // Jump to the newest running app.
                    if let Some(id) = self.apps.iter().rev().find(|a| a.running).map(|a| a.id) {
                        self.show(View::App(id));
                    }
                } else {
                    self.set_focus(if self.focus == Focus::Chat { Focus::App } else { Focus::Chat });
                }
                return Step::Handled;
            }
            12 => {
                // Ctrl-L: redraw the whole screen (if anything ever looks wrong).
                self.redraw_all();
                return Step::Handled;
            }
            key::F1 => {
                self.show(View::Home);
                return Step::Handled;
            }
            f if (key::F1 + 1..=key::F1 + 8).contains(&f) => {
                let i = (f - key::F1 - 1) as usize;
                if let Some(id) = self.apps.iter().filter(|a| !a.home).nth(i).map(|a| a.id) {
                    self.show(View::App(id));
                }
                return Step::Handled;
            }
            key::PAGE_UP | key::PAGE_DOWN => {
                let delta = if k == key::PAGE_UP { 1 } else { -1 };
                let t = if self.focus == Focus::Chat { Target::Chat } else { self.viewed_target() };
                let Some(p) = self.panel_mut(t) else { return Step::Handled };
                let page = p.rows.saturating_sub(2).max(1) as isize;
                if p.scroll(delta * page) {
                    self.redraw_target(t);
                }
                return Step::Handled;
            }
            _ => {}
        }
        match self.focus {
            Focus::Chat => self.chat_key(k, buf, len),
            Focus::App => self.app_key(k),
        }
    }

    fn chat_key(&mut self, k: u8, buf: &mut [u8], len: &mut usize) -> Step {
        match k {
            3 => return Step::ChatLine(None), // Ctrl-C
            b'\r' | b'\n' => return Step::ChatLine(Some(*len)),
            0x08 | 0x7F if *len > 0 => {
                *len -= 1;
                self.input_text.pop();
                self.draw_input();
            }
            b @ 0x20..=0x7E if *len < buf.len() => {
                buf[*len] = b;
                *len += 1;
                self.input_text.push(b);
                self.draw_input();
            }
            _ => {}
        }
        Step::Handled
    }

    /// The app got its line: no longer waiting, and its cursor goes away.
    fn stop_waiting(&mut self, id: TaskId) {
        let visible = self.view == View::App(id);
        let Some(app) = self.apps.iter_mut().find(|a| a.id == id) else { return };
        app.waiting = false;
        if visible {
            app.panel.cursor(&mut self.canvas, false);
        }
    }

    /// A key for the app on screen: typed into its panel; Enter sends the line.
    fn app_key(&mut self, k: u8) -> Step {
        let View::App(id) = self.view else { return Step::Handled };
        let Some(app) = self.app_mut(id) else { return Step::Handled };
        if k == 3 {
            // Ctrl-C stops the app (whether it's waiting or computing).
            if app.waiting {
                app.typed.clear();
                self.write(Target::App(id), b"^C\n");
                self.stop_waiting(id);
                return Step::Deliver(id, None);
            }
            tasks::request_stop(id);
            return Step::Handled;
        }
        if !app.waiting {
            // A graphic app reads keys with screen.key(); keep them for it.
            if app.image.is_some() && app.keys.len() < MAX_QUEUED {
                app.keys.push_back(k);
            }
            return Step::Handled;
        }
        match k {
            b'\r' | b'\n' => {
                let line = core::mem::take(&mut app.typed);
                self.write(Target::App(id), b"\n");
                self.stop_waiting(id);
                console::serial_echo_line(&line, true);
                Step::Deliver(id, Some(String::from_utf8_lossy(&line).into_owned()))
            }
            0x08 | 0x7F => {
                if app.typed.pop().is_some() {
                    self.write(Target::App(id), b"\x08");
                }
                Step::Handled
            }
            b @ 0x20..=0x7E if app.typed.len() < 4096 => {
                app.typed.push(b);
                self.write(Target::App(id), &[b]);
                Step::Handled
            }
            _ => Step::Handled,
        }
    }
}
