//! Pixel drawing for SeedOS: rectangles and text on a framebuffer.
//!
//! A framebuffer is a grid of 32-bit pixels in memory; writing a color into
//! it makes that pixel appear on screen. Shared by the loader (splash
//! screen) and the kernel (console).

#![no_std]

pub mod font;
pub mod splash;

use font::{CELL_H, CELL_W, GLYPH_H, GLYPH_W};

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Rgb(pub u8, pub u8, pub u8);

pub struct Screen {
    base: *mut u32,
    pub width: usize,
    pub height: usize,
    /// Pixels per row in memory (may be more than `width`).
    stride: usize,
    /// Pixel byte order: blue-green-red (true) or red-green-blue (false).
    bgr: bool,
}

impl Screen {
    /// Safety: `base` must point to a framebuffer of `stride * height` pixels.
    pub unsafe fn new(base: *mut u32, width: usize, height: usize, stride: usize, bgr: bool) -> Screen {
        Screen { base, width, height, stride, bgr }
    }

    fn pack(&self, c: Rgb) -> u32 {
        let (r, g, b) = (c.0 as u32, c.1 as u32, c.2 as u32);
        if self.bgr { (r << 16) | (g << 8) | b } else { (b << 16) | (g << 8) | r }
    }

    pub fn fill_rect(&self, x: usize, y: usize, w: usize, h: usize, color: Rgb) {
        let px = self.pack(color);
        let x_end = (x + w).min(self.width);
        let y_end = (y + h).min(self.height);
        for row in y.min(self.height)..y_end {
            let line = unsafe { self.base.add(row * self.stride) };
            for col in x.min(self.width)..x_end {
                unsafe { line.add(col).write_volatile(px) };
            }
        }
    }

    pub fn clear(&self, color: Rgb) {
        self.fill_rect(0, 0, self.width, self.height, color);
    }

    /// Draw one character at pixel position (x, y), `scale` times enlarged.
    /// If `bg` is given, the whole cell is painted first.
    pub fn draw_char(&self, x: usize, y: usize, c: char, scale: usize, fg: Rgb, bg: Option<Rgb>) {
        if let Some(bg) = bg {
            self.fill_rect(x, y, CELL_W * scale, CELL_H * scale, bg);
        }
        let rows = font::glyph(c);
        for (r, bits) in rows.iter().enumerate().take(GLYPH_H) {
            for col in 0..GLYPH_W {
                if bits & (1 << (4 - col)) != 0 {
                    self.fill_rect(x + col * scale, y + r * scale, scale, scale, fg);
                }
            }
        }
    }

    pub fn draw_text(&self, x: usize, y: usize, text: &str, scale: usize, fg: Rgb, bg: Option<Rgb>) {
        for (i, c) in text.chars().enumerate() {
            self.draw_char(x + i * CELL_W * scale, y, c, scale, fg, bg);
        }
    }

    /// Draw text horizontally centered on the screen.
    pub fn draw_text_centered(&self, y: usize, text: &str, scale: usize, fg: Rgb, bg: Option<Rgb>) {
        let w = text_width(text, scale);
        self.draw_text(self.width.saturating_sub(w) / 2, y, text, scale, fg, bg);
    }

    /// Move pixel rows `from..height` up to start at row `to` (for scrolling).
    pub fn scroll_up(&self, rows: usize, fill: Rgb) {
        if rows >= self.height {
            return self.clear(fill);
        }
        unsafe {
            core::ptr::copy(self.base.add(rows * self.stride), self.base, (self.height - rows) * self.stride);
        }
        self.fill_rect(0, self.height - rows, self.width, rows, fill);
    }
}

/// Width in pixels of `text` at `scale`.
pub fn text_width(text: &str, scale: usize) -> usize {
    text.chars().count() * CELL_W * scale
}
