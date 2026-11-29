//! The drawing engine for the graphic shell.
//!
//! - Double buffering: everything is drawn into a copy of the screen in normal
//!   memory (the "back buffer"). `flush` then copies only the part that
//!   changed (the "dirty" rectangle) to the real screen in one go, so you
//!   never see half-drawn panels or flicker.
//! - Clipping: every drawing call takes a `Rect` it must stay inside, so a
//!   panel can never paint over its neighbours.
//! - The mouse pointer is drawn on the real screen only, on top of
//!   everything; moving it restores what was under it from the back buffer.

use alloc::vec;
use alloc::vec::Vec;
use gfx::Rgb;
use gfx::font::{self, CELL_H, CELL_W, GLYPH_H, GLYPH_W};

/// Characters are drawn 2× enlarged: 12×16 pixels per character cell.
pub const SCALE: usize = 2;
pub const CHAR_W: usize = CELL_W * SCALE;
pub const CHAR_H: usize = CELL_H * SCALE;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

impl Rect {
    pub const fn new(x: usize, y: usize, w: usize, h: usize) -> Rect {
        Rect { x, y, w, h }
    }
    pub fn right(&self) -> usize {
        self.x + self.w
    }
    pub fn bottom(&self) -> usize {
        self.y + self.h
    }
    pub fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0
    }
    pub fn contains(&self, x: usize, y: usize) -> bool {
        x >= self.x && x < self.right() && y >= self.y && y < self.bottom()
    }
    /// The overlap of two rectangles (empty if they don't touch).
    pub fn intersect(&self, o: &Rect) -> Rect {
        let x = self.x.max(o.x);
        let y = self.y.max(o.y);
        let r = self.right().min(o.right());
        let b = self.bottom().min(o.bottom());
        if r <= x || b <= y { Rect::default() } else { Rect::new(x, y, r - x, b - y) }
    }
    /// The smallest rectangle containing both.
    pub fn union(&self, o: &Rect) -> Rect {
        if self.is_empty() {
            return *o;
        }
        if o.is_empty() {
            return *self;
        }
        let x = self.x.min(o.x);
        let y = self.y.min(o.y);
        Rect::new(x, y, self.right().max(o.right()) - x, self.bottom().max(o.bottom()) - y)
    }
    /// Shrink by `d` pixels on every side.
    pub fn inset(&self, d: usize) -> Rect {
        Rect::new(self.x + d, self.y + d, self.w.saturating_sub(2 * d), self.h.saturating_sub(2 * d))
    }
}

/// The mouse pointer: an arrow, 11×17. '#' = outline (dark), '.' = fill (white).
const POINTER: [&[u8; 11]; 17] = [
    b"#          ",
    b"##         ",
    b"#.#        ",
    b"#..#       ",
    b"#...#      ",
    b"#....#     ",
    b"#.....#    ",
    b"#......#   ",
    b"#.......#  ",
    b"#........# ",
    b"#.....#####",
    b"#..#..#    ",
    b"#.# #..#   ",
    b"##  #..#   ",
    b"#    #..#  ",
    b"     #..#  ",
    b"      ##   ",
];
const POINTER_W: usize = 11;
const POINTER_H: usize = 17;

pub struct Canvas {
    front: *mut u32,
    stride: usize,
    bgr: bool,
    pub width: usize,
    pub height: usize,
    back: Vec<u32>,
    dirty: Rect,
    pointer: Option<(usize, usize)>,
}

impl Canvas {
    /// Safety: `front` must be the framebuffer, `stride * height` pixels.
    pub unsafe fn new(front: *mut u32, width: usize, height: usize, stride: usize, bgr: bool) -> Canvas {
        Canvas { front, stride, bgr, width, height, back: vec![0; width * height], dirty: Rect::default(), pointer: None }
    }

    pub fn bounds(&self) -> Rect {
        Rect::new(0, 0, self.width, self.height)
    }

    fn pack(&self, c: Rgb) -> u32 {
        let (r, g, b) = (c.0 as u32, c.1 as u32, c.2 as u32);
        if self.bgr { (r << 16) | (g << 8) | b } else { (b << 16) | (g << 8) | r }
    }

    fn mark(&mut self, r: Rect) {
        self.dirty = self.dirty.union(&r);
    }

    /// Paint a rectangle (clipped to the screen).
    pub fn fill(&mut self, r: Rect, color: Rgb) {
        let r = r.intersect(&self.bounds());
        if r.is_empty() {
            return;
        }
        let px = self.pack(color);
        for y in r.y..r.bottom() {
            self.back[y * self.width + r.x..y * self.width + r.right()].fill(px);
        }
        self.mark(r);
    }

    /// A 1-pixel (or `t`-pixel) frame along the inside edge of `r`.
    pub fn frame(&mut self, r: Rect, t: usize, color: Rgb) {
        self.fill(Rect::new(r.x, r.y, r.w, t), color);
        self.fill(Rect::new(r.x, r.bottom().saturating_sub(t), r.w, t), color);
        self.fill(Rect::new(r.x, r.y, t, r.h), color);
        self.fill(Rect::new(r.right().saturating_sub(t), r.y, t, r.h), color);
    }

    /// One character cell at (x, y): background, then the glyph — but only
    /// the pixels inside `clip`.
    pub fn char(&mut self, x: usize, y: usize, c: u8, fg: Rgb, bg: Rgb, clip: Rect) {
        let cell = Rect::new(x, y, CHAR_W, CHAR_H).intersect(&clip).intersect(&self.bounds());
        if cell.is_empty() {
            return;
        }
        let (f, b) = (self.pack(fg), self.pack(bg));
        let glyph = font::glyph(if (0x20..0x7f).contains(&c) { c as char } else { '?' });
        for py in cell.y..cell.bottom() {
            let gy = (py - y) / SCALE;
            let bits = if gy < GLYPH_H { glyph[gy] } else { 0 };
            let row = py * self.width;
            for px in cell.x..cell.right() {
                let gx = (px - x) / SCALE;
                let on = gx < GLYPH_W && bits & (1 << (4 - gx)) != 0;
                self.back[row + px] = if on { f } else { b };
            }
        }
        self.mark(cell);
    }

    /// A line of text starting at (x, y); stops at the edge of `clip`.
    pub fn text(&mut self, x: usize, y: usize, text: &[u8], fg: Rgb, bg: Rgb, clip: Rect) {
        for (i, &c) in text.iter().enumerate() {
            let cx = x + i * CHAR_W;
            if cx >= clip.right() {
                break;
            }
            self.char(cx, y, c, fg, bg, clip);
        }
    }

    /// Move the pixels of `r` up by `dy` and paint the freed strip at the bottom.
    pub fn scroll_up(&mut self, r: Rect, dy: usize, fill: Rgb) {
        let r = r.intersect(&self.bounds());
        if dy >= r.h {
            return self.fill(r, fill);
        }
        for y in r.y..r.bottom() - dy {
            let (dst, src) = (y * self.width + r.x, (y + dy) * self.width + r.x);
            self.back.copy_within(src..src + r.w, dst);
        }
        self.fill(Rect::new(r.x, r.bottom() - dy, r.w, dy), fill);
        self.mark(r);
    }

    /// Paint a picture (`w` pixels wide, colors as 0xRRGGBB) into `r`.
    pub fn blit_rgb(&mut self, r: Rect, px: &[u32], w: usize) {
        let r = r.intersect(&self.bounds());
        for y in 0..r.h {
            let src = &px[y * w..y * w + r.w.min(w)];
            let row = (r.y + y) * self.width + r.x;
            for (x, &c) in src.iter().enumerate() {
                self.back[row + x] = self.pack(Rgb((c >> 16) as u8, (c >> 8) as u8, c as u8));
            }
        }
        self.mark(r);
    }

    /// Copy what changed to the real screen, then put the pointer back on top.
    pub fn flush(&mut self) {
        let d = self.dirty.intersect(&self.bounds());
        self.dirty = Rect::default();
        if d.is_empty() {
            return;
        }
        self.copy_to_front(d);
        if let Some((px, py)) = self.pointer {
            if !Rect::new(px, py, POINTER_W, POINTER_H).intersect(&d).is_empty() {
                self.draw_pointer(px, py);
            }
        }
    }

    /// Redraw the whole screen from the back buffer.
    pub fn flush_all(&mut self) {
        self.dirty = self.bounds();
        self.flush();
    }

    fn copy_to_front(&self, r: Rect) {
        for y in r.y..r.bottom() {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.back.as_ptr().add(y * self.width + r.x),
                    self.front.add(y * self.stride + r.x),
                    r.w,
                );
            }
        }
    }

    /// Show the pointer at (x, y) (its tip), or hide it with None.
    pub fn set_pointer(&mut self, pos: Option<(usize, usize)>) {
        if pos == self.pointer {
            return;
        }
        if let Some((ox, oy)) = self.pointer {
            // Restore what the pointer covered.
            let old = Rect::new(ox, oy, POINTER_W, POINTER_H).intersect(&self.bounds());
            if !old.is_empty() {
                self.copy_to_front(old);
            }
        }
        self.pointer = pos;
        if let Some((x, y)) = pos {
            self.draw_pointer(x, y);
        }
    }

    pub fn pointer(&self) -> Option<(usize, usize)> {
        self.pointer
    }

    fn draw_pointer(&self, x: usize, y: usize) {
        let (outline, inside) = (self.pack(Rgb(10, 10, 14)), self.pack(Rgb(250, 250, 250)));
        for (dy, row) in POINTER.iter().enumerate() {
            for (dx, &p) in row.iter().enumerate() {
                let (px, py) = (x + dx, y + dy);
                if px >= self.width || py >= self.height || p == b' ' {
                    continue;
                }
                let color = if p == b'#' { outline } else { inside };
                unsafe { self.front.add(py * self.stride + px).write_volatile(color) };
            }
        }
    }
}
