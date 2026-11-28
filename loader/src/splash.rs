//! The boot splash: "AInOS" title, progress bar and status line.
//!
//! With a screen, everything is drawn pixel by pixel with the Ainos font.
//! Without one (`run.sh --serial`), status lines are printed as text instead.

use crate::console::Console;
use core::cell::Cell;
use gfx::font::CELL_H;
use gfx::{Rgb, Screen, text_width};

const BACKGROUND: Rgb = Rgb(12, 14, 24);
const TITLE: Rgb = Rgb(235, 238, 245);
const SUBTLE: Rgb = Rgb(120, 128, 150);
const ACCENT: Rgb = Rgb(90, 170, 255);
const BAR_EMPTY: Rgb = Rgb(36, 40, 58);
const ERROR: Rgb = Rgb(255, 110, 110);

const STATUS_SCALE: usize = 2;

pub struct Splash<'a> {
    screen: Option<Screen>,
    console: &'a Console,
    /// Last drawn progress bar width (to only draw what changed).
    bar_filled: Cell<usize>,
}

impl<'a> Splash<'a> {
    pub fn new(screen: Option<Screen>, console: &'a Console) -> Splash<'a> {
        let splash = Splash { screen, console, bar_filled: Cell::new(0) };
        match &splash.screen {
            Some(s) => {
                s.clear(BACKGROUND);
                let title_scale = (s.width / 60).clamp(4, 12);
                let y = s.height * 30 / 100;
                s.draw_text_centered(y, "AInOS", title_scale, TITLE, None);
                s.draw_text_centered(y + CELL_H * title_scale + 12, "an AI-native operating system", 2, SUBTLE, None);
                let (x, y, w, h) = splash.bar_rect();
                s.fill_rect(x, y, w, h, BAR_EMPTY);
                let version = "loader v0.1";
                s.draw_text(s.width - text_width(version, 2) - 16, s.height - 16 * 2, version, 2, SUBTLE, None);
            }
            None => console.print("\nAInOS loader v0.1\n"),
        }
        splash
    }

    /// (x, y, width, height) of the progress bar.
    fn bar_rect(&self) -> (usize, usize, usize, usize) {
        let s = self.screen.as_ref().unwrap();
        let w = s.width * 60 / 100;
        ((s.width - w) / 2, s.height * 58 / 100, w, 12)
    }

    /// Show what is happening, e.g. "Loading kernel.aex".
    pub fn status(&self, text: &str) {
        match &self.screen {
            Some(s) => {
                let (_, bar_y, _, bar_h) = self.bar_rect();
                let y = bar_y + bar_h + 20;
                s.fill_rect(0, y, s.width, CELL_H * STATUS_SCALE, BACKGROUND);
                s.draw_text_centered(y, text, STATUS_SCALE, SUBTLE, None);
            }
            None => {
                self.console.print(text);
                self.console.print("\n");
            }
        }
    }

    /// Fill the progress bar up to `fraction` (0.0 to 1.0).
    pub fn progress(&self, fraction: f32) {
        let Some(s) = &self.screen else { return };
        let (x, y, w, h) = self.bar_rect();
        let filled = ((w as f32 * fraction.clamp(0.0, 1.0)) as usize).min(w);
        let before = self.bar_filled.get();
        if filled > before {
            s.fill_rect(x + before, y, filled - before, h, ACCENT);
            self.bar_filled.set(filled);
        }
    }

    pub fn error(&self, text: &str) {
        match &self.screen {
            Some(s) => {
                let (_, bar_y, _, bar_h) = self.bar_rect();
                let y = bar_y + bar_h + 20 + CELL_H * STATUS_SCALE + 12;
                s.draw_text_centered(y, text, STATUS_SCALE, ERROR, None);
            }
            None => {}
        }
        // Always also print it as text, so it shows up in the terminal.
        self.console.print_fmt(format_args!("Error: {text}\n"));
    }
}
