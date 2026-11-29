//! The `screen` module for programs: graphics and games in the app panel.
//!
//! ```python
//! w, h = screen.width(), screen.height()      # the panel, in pixels
//! screen.clear("black")
//! screen.rect(10, 10, 50, 20, "red")          # x, y, width, height, color
//! screen.line(0, 0, w, h, "white")
//! screen.text(20, 40, "Score: 3", "yellow")    # 12×16 pixels per letter
//! key = screen.key(0.05)   # wait at most 0.05 s: "up", "a", "space", ... or ""
//! pos = screen.click(1)    # [x, y] of a mouse click, or None
//! ```
//!
//! A program needs "screen" in its manifest's `requires` (the builder adds
//! it). The drawing goes into the app's own picture (desktop.rs), which
//! appears whenever the app pauses: waiting for a key or click, sleeping,
//! or after its 20 ms turn. So a game loop needs no "show" call.

use crate::{desktop, tasks, timer};
use alloc::format;
use alloc::string::String;
use gfx::font::{self, GLYPH_H, GLYPH_W};
use script::Value;

/// Letters are drawn 2× enlarged: 12×16 pixels per letter cell.
const SCALE: usize = 2;

/// `screen.<function>(args)` from a program.
pub fn call(function: &str, args: &[Value]) -> Result<Value, String> {
    if !desktop::active() {
        return Err(String::from("OSError: no screen: SeedOS is running without the graphic shell"));
    }
    let num = |i: usize, name: &str| -> Result<i64, String> {
        match args.get(i) {
            Some(Value::Int(n)) => Ok(*n),
            Some(Value::Float(f)) => Ok(*f as i64),
            Some(Value::Bool(b)) => Ok(*b as i64),
            Some(v) => Err(format!("TypeError: screen.{function}(): {name} must be a number, not {}", v.type_name())),
            None => Err(format!("TypeError: screen.{function}() is missing {name}")),
        }
    };
    let color = |i: usize| -> Result<u32, String> { parse_color(args.get(i)) };
    match function {
        "width" => Ok(Value::Int(desktop::app_area().0 as i64)),
        "height" => Ok(Value::Int(desktop::app_area().1 as i64)),
        "clear" => {
            let c = match args.first() {
                None => 0,
                Some(_) => color(0)?,
            };
            draw(|img| img.px.fill(c))
        }
        "rect" => {
            let (x, y, w, h, c) = (num(0, "x")?, num(1, "y")?, num(2, "width")?, num(3, "height")?, color(4)?);
            draw(|img| fill_rect(img, x, y, w, h, c))
        }
        "line" => {
            let (x1, y1, x2, y2, c) = (num(0, "x1")?, num(1, "y1")?, num(2, "x2")?, num(3, "y2")?, color(4)?);
            draw(|img| line(img, x1, y1, x2, y2, c))
        }
        "text" => {
            let (x, y) = (num(0, "x")?, num(1, "y")?);
            let text = match args.get(2) {
                Some(Value::Str(s)) => String::from(&**s),
                Some(v) => v.display(),
                None => return Err(String::from("TypeError: screen.text() is missing the text")),
            };
            let c = match args.get(3) {
                None => 0xFFFFFF,
                Some(_) => color(3)?,
            };
            draw(|img| text_at(img, x, y, &text, c))
        }
        "key" => {
            show();
            let timeout = seconds(args.first())?;
            wait_for(timeout, |id| desktop::take_key(id).map(|k| Value::str(&key_name(k))), Value::str(""))
        }
        "click" => {
            show();
            let timeout = seconds(args.first())?;
            wait_for(timeout, |id| desktop::take_click(id).map(|(x, y)| Value::list(alloc::vec![Value::Int(x as i64), Value::Int(y as i64)])), Value::None)
        }
        _ => Err(format!(
            "AttributeError: screen has no '{function}' (it has width, height, clear, rect, line, text, key, click)"
        )),
    }
}

/// Make sure the app is in graphic mode (so keys are kept for it).
fn show() {
    let _ = desktop::app_image(|_| ());
}

fn draw(f: impl FnOnce(&mut desktop::Image)) -> Result<Value, String> {
    desktop::app_image(f);
    Ok(Value::None)
}

/// A wait in seconds: None/missing = forever.
fn seconds(v: Option<&Value>) -> Result<Option<f64>, String> {
    match v {
        None | Some(Value::None) => Ok(None),
        Some(Value::Int(n)) => Ok(Some(*n as f64)),
        Some(Value::Float(f)) => Ok(Some(*f)),
        Some(v) => Err(format!("TypeError: the wait must be a number of seconds, not {}", v.type_name())),
    }
}

/// Wait (letting everything else run) until `get` finds something or the
/// time is up. Polls every 10 ms.
fn wait_for(timeout: Option<f64>, mut get: impl FnMut(usize) -> Option<Value>, nothing: Value) -> Result<Value, String> {
    let Some(id) = tasks::current() else { return Ok(nothing) };
    let start = timer::ticks();
    loop {
        if let Some(v) = get(id) {
            return Ok(v);
        }
        if timeout.is_some_and(|t| timer::seconds_since(start) >= t) {
            return Ok(nothing);
        }
        let step = timeout.map_or(0.01, |t| (t - timer::seconds_since(start)).clamp(0.0, 0.01));
        if !tasks::sleep(step) {
            return Err(String::from("OSError: the app was stopped"));
        }
    }
}

/// Our key byte → the name programs see.
fn key_name(k: u8) -> String {
    use crate::input::key;
    String::from(match k {
        b'\r' | b'\n' => "enter",
        b' ' => "space",
        8 | 0x7F => "backspace",
        27 => "esc",
        key::UP => "up",
        key::DOWN => "down",
        key::LEFT => "left",
        key::RIGHT => "right",
        key::HOME => "home",
        key::END => "end",
        key::DELETE => "delete",
        key::PAGE_UP => "pageup",
        key::PAGE_DOWN => "pagedown",
        0x21..=0x7E => return String::from(k as char),
        // Ctrl+letter (Ctrl-C stops the app and Tab switches typing, so those never arrive).
        1..=26 => return format!("ctrl+{}", (b'a' + k - 1) as char),
        _ => "",
    })
}

/// A color: a name ("red"), "#rrggbb", or [r, g, b].
fn parse_color(v: Option<&Value>) -> Result<u32, String> {
    const NAMES: [(&str, u32); 16] = [
        ("black", 0x000000), ("white", 0xFFFFFF), ("red", 0xE53935), ("green", 0x43A047),
        ("blue", 0x1E88E5), ("yellow", 0xFDD835), ("orange", 0xFB8C00), ("purple", 0x8E24AA),
        ("cyan", 0x00ACC1), ("magenta", 0xD81B60), ("pink", 0xF48FB1), ("brown", 0x6D4C41),
        ("gray", 0x808080), ("grey", 0x808080), ("darkgray", 0x404040), ("lightgray", 0xC0C0C0),
    ];
    match v {
        None => Ok(0xFFFFFF),
        Some(Value::Str(s)) => {
            let s = s.trim().to_ascii_lowercase();
            if let Some(hex) = s.strip_prefix('#') {
                return u32::from_str_radix(hex, 16).map_err(|_| format!("ValueError: bad color '{s}'"));
            }
            NAMES
                .iter()
                .find(|(n, _)| *n == s.replace([' ', '_'], ""))
                .map(|(_, c)| *c)
                .ok_or_else(|| format!("ValueError: unknown color '{s}' (try red, green, blue, white, black, yellow, gray...)"))
        }
        Some(Value::List(items)) => {
            let items = items.borrow();
            let part = |i: usize| match items.get(i) {
                Some(Value::Int(n)) => Ok((*n).clamp(0, 255) as u32),
                _ => Err(String::from("ValueError: a color list needs 3 numbers: [red, green, blue]")),
            };
            Ok((part(0)? << 16) | (part(1)? << 8) | part(2)?)
        }
        Some(v) => Err(format!("TypeError: a color must be a name like 'red' or [r, g, b], not {}", v.type_name())),
    }
}

fn fill_rect(img: &mut desktop::Image, x: i64, y: i64, w: i64, h: i64, c: u32) {
    let x0 = x.clamp(0, img.w as i64) as usize;
    let y0 = y.clamp(0, img.h as i64) as usize;
    let x1 = (x + w).clamp(0, img.w as i64) as usize;
    let y1 = (y + h).clamp(0, img.h as i64) as usize;
    for row in y0..y1 {
        img.px[row * img.w + x0..row * img.w + x1].fill(c);
    }
}

fn plot(img: &mut desktop::Image, x: i64, y: i64, c: u32) {
    if x >= 0 && y >= 0 && (x as usize) < img.w && (y as usize) < img.h {
        img.px[y as usize * img.w + x as usize] = c;
    }
}

/// Bresenham's line: step along the longer direction, one pixel at a time.
fn line(img: &mut desktop::Image, mut x: i64, mut y: i64, x2: i64, y2: i64, c: u32) {
    let (dx, dy) = ((x2 - x).abs(), -(y2 - y).abs());
    let (sx, sy) = (if x < x2 { 1 } else { -1 }, if y < y2 { 1 } else { -1 });
    let mut err = dx + dy;
    for _ in 0..=(dx.max(-dy) + 1).min(10_000) {
        plot(img, x, y, c);
        if x == x2 && y == y2 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

fn text_at(img: &mut desktop::Image, x: i64, y: i64, text: &str, c: u32) {
    let cell_w = font::CELL_W as i64 * SCALE as i64;
    for (i, ch) in text.chars().enumerate() {
        let glyph = font::glyph(if ch.is_ascii_graphic() || ch == ' ' { ch } else { '?' });
        let cx = x + i as i64 * cell_w;
        for (gy, bits) in glyph.iter().enumerate().take(GLYPH_H) {
            for gx in 0..GLYPH_W {
                if bits & (1 << (4 - gx)) != 0 {
                    fill_rect(img, cx + (gx * SCALE) as i64, y + (gy * SCALE) as i64, SCALE as i64, SCALE as i64, c);
                }
            }
        }
    }
}
