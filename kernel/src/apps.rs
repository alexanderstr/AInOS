//! Programs: list the .aex files in /apps and run them with the interpreter.
//!
//! Running a program:
//!   read /apps/<name>.aex → check it's an AEX program → read its manifest
//!   → runtime must be "seed-python" → hand its SOURCE to the interpreter.
//! The program reaches the system only through `KernelHost` (print, input).

use crate::{console, storage};
use aex::Aex;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use brain::ProgramInfo;
use script::{ErrorKind, Host};

pub const APPS_FOLDER: &str = "/apps";

pub struct App {
    pub name: String,
    pub summary: String,
    pub version: String,
}

/// All programs in /apps, with the summary from their manifest.
pub fn list() -> Vec<App> {
    let entries = storage::with(|d| d.list(APPS_FOLDER)).unwrap_or_default();
    let mut apps = Vec::new();
    for e in entries.iter().filter(|e| !e.is_dir && e.name.to_ascii_lowercase().ends_with(".aex")) {
        let name = String::from(&e.name[..e.name.len() - 4]);
        let path = format!("{APPS_FOLDER}/{}", e.name);
        let Ok(bytes) = storage::with(|d| d.read(&path)) else { continue };
        let (summary, version) = match Aex::parse(&bytes) {
            Ok(a) => {
                let info = ProgramInfo::from_manifest(a.text(aex::section::MANIFEST).unwrap_or(""));
                (info.summary, info.version)
            }
            Err(_) => (String::from("(not a valid AEX file)"), String::new()),
        };
        apps.push(App { name, summary, version });
    }
    apps
}

/// Where a program lives: "calculator" → "/apps/calculator.aex".
pub fn path_of(name: &str) -> String {
    if name.contains('/') {
        storage::absolute(name)
    } else if name.to_ascii_lowercase().ends_with(".aex") {
        format!("{APPS_FOLDER}/{name}")
    } else {
        format!("{APPS_FOLDER}/{name}.aex")
    }
}

/// Run a program by name or path.
pub fn run(name: &str) {
    let path = path_of(name);
    let bytes = match storage::with(|d| d.read(&path)) {
        Ok(b) => b,
        Err(e) => return say!("run: {path}: {e}"),
    };
    let aex = match Aex::parse(&bytes) {
        Ok(a) => a,
        Err(e) => return say!("run: {path}: {e}"),
    };
    if aex.header.kind != aex::kind::PROGRAM {
        return say!("run: {path} is a {}, not a program", aex::kind::name(aex.header.kind));
    }
    let info = ProgramInfo::from_manifest(aex.text(aex::section::MANIFEST).unwrap_or(""));
    // "ainos-python": programs made before the rename (AInOS → SeedOS).
    if info.runtime != "seed-python" && info.runtime != "ainos-python" {
        return say!("run: {path}: unknown runtime '{}'", info.runtime);
    }
    let Some(source) = aex.text(aex::section::SOURCE) else {
        return say!("run: {path} has no SOURCE section");
    };

    say!("--- {} {} (type quit or press Ctrl-C to leave) ---", info.name, info.version);
    match script::run(source, &mut KernelHost, &[]) {
        Ok(()) => say!("--- {} finished ---", info.name),
        Err(e) if e.kind == ErrorKind::Stopped => say!("\n--- {} stopped ---", info.name),
        Err(e) => say!("\n--- {} crashed: {e} ---", info.name),
    }
}

/// What programs may use from the kernel. For now: the console.
/// (Files, screen, keys come in milestone 2, checked against `requires`.)
struct KernelHost;

impl Host for KernelHost {
    fn print(&mut self, text: &str) {
        console::print(text);
    }

    /// Typing `quit` or `exit` at any prompt always ends the program — a
    /// SeedOS guarantee, whether or not the AI-written code handles it.
    fn input(&mut self, prompt: &str) -> Option<String> {
        console::print(prompt);
        let mut buf = [0u8; 4096];
        let line = console::read_line(&mut buf)?;
        if matches!(line.trim().to_ascii_lowercase().as_str(), "quit" | "exit") {
            return None; // ends the program, back to seed>
        }
        Some(String::from(line))
    }

    fn interrupted(&mut self) -> bool {
        console::interrupt_requested()
    }

    /// Seconds since SeedOS started (there is no real-time clock yet).
    fn time(&mut self) -> f64 {
        crate::timer::ticks() as f64 / crate::timer::ticks_per_second() as f64
    }

    /// Wait, idling the CPU; Ctrl-C ends the wait (and the program).
    fn sleep(&mut self, seconds: f64) -> bool {
        let start = crate::timer::ticks();
        while crate::timer::seconds_since(start) < seconds {
            if console::interrupt_requested() {
                return false;
            }
            crate::timer::wait();
        }
        true
    }

    /// The CPU's tick counter differs every run: a fine starting value for `random`.
    fn entropy(&mut self) -> u64 {
        crate::timer::ticks().wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }
}
