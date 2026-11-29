//! The SeedOS boot splash: "SeedOS" title, progress bar, status line.
//!
//! Shared by the loader (which draws it and loads files) and the kernel
//! (which finishes it while starting the language model), so both draw
//! exactly the same layout. All functions are stateless: they recompute the
//! layout from the screen size every time.

use crate::font::CELL_H;
use crate::{Rgb, Screen, text_width};

pub const BACKGROUND: Rgb = Rgb(12, 14, 24);
const TITLE: Rgb = Rgb(235, 238, 245);
const SUBTLE: Rgb = Rgb(120, 128, 150);
const ACCENT: Rgb = Rgb(90, 170, 255);
const BAR_EMPTY: Rgb = Rgb(36, 40, 58);
const ERROR: Rgb = Rgb(255, 110, 110);
const STATUS_SCALE: usize = 2;

/// (x, y, width, height) of the progress bar.
fn bar_rect(s: &Screen) -> (usize, usize, usize, usize) {
    let w = s.width * 60 / 100;
    ((s.width - w) / 2, s.height * 58 / 100, w, 12)
}

fn status_y(s: &Screen) -> usize {
    let (_, y, _, h) = bar_rect(s);
    y + h + 20
}

/// Draw the whole splash: background, title, empty bar, version label.
pub fn draw(s: &Screen, version_label: &str) {
    s.clear(BACKGROUND);
    let title_scale = (s.width / 60).clamp(4, 12);
    let y = s.height * 30 / 100;
    s.draw_text_centered(y, "SeedOS", title_scale, TITLE, None);
    s.draw_text_centered(y + CELL_H * title_scale + 12, "an AI-native OS that grows itself", 2, SUBTLE, None);
    let (x, y, w, h) = bar_rect(s);
    s.fill_rect(x, y, w, h, BAR_EMPTY);
    s.draw_text(s.width - text_width(version_label, 2) - 16, s.height - 32, version_label, 2, SUBTLE, None);
}

/// Replace the status line, e.g. "Loading kernel.aex".
pub fn status(s: &Screen, text: &str) {
    let y = status_y(s);
    s.fill_rect(0, y, s.width, CELL_H * STATUS_SCALE, BACKGROUND);
    s.draw_text_centered(y, text, STATUS_SCALE, SUBTLE, None);
}

/// Fill the progress bar up to `fraction` (0.0 to 1.0).
pub fn progress(s: &Screen, fraction: f32) {
    let (x, y, w, h) = bar_rect(s);
    let filled = ((w as f32 * fraction.clamp(0.0, 1.0)) as usize).min(w);
    s.fill_rect(x, y, filled, h, ACCENT);
}

/// Show an error below the status line.
pub fn error(s: &Screen, text: &str) {
    let y = status_y(s) + CELL_H * STATUS_SCALE + 12;
    s.draw_text_centered(y, text, STATUS_SCALE, ERROR, None);
}
