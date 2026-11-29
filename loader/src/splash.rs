//! The boot splash, as seen from the loader.
//!
//! With a screen, it draws the shared SeedOS splash (`gfx::splash`); the
//! kernel later continues the same splash while it starts the language
//! model. Without a screen (`run.sh --serial`), status lines are printed as
//! text instead.

use crate::console::Console;
use gfx::{Screen, splash};

/// The loader fills the bar up to here; the kernel does the rest.
pub const LOADER_SHARE: f32 = 0.9;

pub struct Splash<'a> {
    screen: Option<Screen>,
    console: &'a Console,
}

impl<'a> Splash<'a> {
    pub fn new(screen: Option<Screen>, console: &'a Console) -> Splash<'a> {
        match &screen {
            Some(s) => splash::draw(s, "loader v0.1"),
            None => console.print("\nSeedOS loader v0.1\n"),
        }
        Splash { screen, console }
    }

    pub fn status(&self, text: &str) {
        match &self.screen {
            Some(s) => splash::status(s, text),
            None => {
                self.console.print(text);
                self.console.print("\n");
            }
        }
    }

    /// `fraction` of the loader's own work (0.0 to 1.0).
    pub fn progress(&self, fraction: f32) {
        if let Some(s) = &self.screen {
            splash::progress(s, fraction * LOADER_SHARE);
        }
    }

    pub fn error(&self, text: &str) {
        if let Some(s) = &self.screen {
            splash::error(s, text);
        }
        // Always also print it as text, so it shows up in the terminal.
        self.console.print_fmt(format_args!("Error: {text}\n"));
    }
}
