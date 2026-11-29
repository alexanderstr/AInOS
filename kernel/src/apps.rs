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
use script::{ErrorKind, Host, Value};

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

    // Capabilities come from the manifest (approved when the program was saved).
    let caps: Vec<&str> = info.requires.iter().map(|r| r.as_str()).filter(|r| *r != "console").collect();
    say!("--- {} {} (type quit or press Ctrl-C to leave) ---", info.name, info.version);
    let mut host = KernelHost { cwd: String::from("/home") };
    match script::run(source, &mut host, &caps) {
        Ok(()) => say!("--- {} finished ---", info.name),
        Err(e) if e.kind == ErrorKind::Stopped => say!("\n--- {} stopped ---", info.name),
        Err(e) => say!("\n--- {} crashed: {e} ---", info.name),
    }
}

/// What programs may use from the kernel: the console, the clock, and —
/// if their manifest says "files" (the interpreter checks) — the data disk.
struct KernelHost {
    /// The program's current folder (os.getcwd / os.chdir).
    cwd: String,
}

/// FAT32 errors as Python exceptions ("FileNotFoundError: ...").
fn py_error(e: fat32::Error, path: &str) -> String {
    use fat32::Error::*;
    match e {
        NotFound => format!("FileNotFoundError: [Errno 2] No such file or directory: '{path}'"),
        AlreadyExists => format!("FileExistsError: [Errno 17] File exists: '{path}'"),
        IsAFolder => format!("IsADirectoryError: [Errno 21] Is a directory: '{path}'"),
        NotAFolder => format!("NotADirectoryError: [Errno 20] Not a directory: '{path}'"),
        FolderNotEmpty => format!("OSError: [Errno 66] Directory not empty: '{path}'"),
        DiskFull => format!("OSError: [Errno 28] No space left on device: '{path}'"),
        BadName => format!("OSError: [Errno 22] Invalid file name: '{path}'"),
        Device | NotFat32 => format!("OSError: [Errno 5] Disk error: '{path}'"),
    }
}

impl KernelHost {
    fn path(&self, args: &[Value], i: usize) -> Result<String, String> {
        match args.get(i) {
            Some(Value::Str(s)) => Ok(script::memfs::normalize(&self.cwd, s)),
            None if i == 0 => Ok(self.cwd.clone()),
            _ => Err(String::from("TypeError: expected a path string")),
        }
    }

    /// The data disk, for programs (the interpreter already checked "files").
    fn disk(&mut self, module: &str, function: &str, args: &[Value]) -> Result<Value, String> {
        let p = self.path(args, 0)?;
        let err = |e| py_error(e, &p);
        match (module, function) {
            ("io", "read") => storage::raw(|d| d.read(&p)).map(|b| Value::str(&String::from_utf8_lossy(&b))).map_err(err),
            ("io", "write") => {
                let text = match args.get(1) {
                    Some(Value::Str(t)) => t.clone(),
                    _ => return Err(String::from("TypeError: write needs text")),
                };
                storage::raw(|d| d.write(&p, text.as_bytes())).map(|_| Value::None).map_err(err)
            }
            ("os", "listdir") => {
                let entries = storage::raw(|d| d.list(&p)).map_err(err)?;
                let mut names: Vec<String> = entries.into_iter().map(|e| e.name).collect();
                names.sort();
                Ok(Value::list(names.iter().map(|n| Value::str(n)).collect()))
            }
            ("os", "mkdir") => storage::raw(|d| d.mkdir(&p)).map(|_| Value::None).map_err(err),
            ("os", "makedirs") => {
                let exist_ok = matches!(args.get(1), Some(Value::Bool(true)));
                if storage::raw(|d| Ok(d.exists(&p))).unwrap_or(false) {
                    return if exist_ok { Ok(Value::None) } else { Err(err(fat32::Error::AlreadyExists)) };
                }
                let mut cur = String::new();
                for part in p.split('/').filter(|s| !s.is_empty()) {
                    cur.push('/');
                    cur.push_str(part);
                    match storage::raw(|d| d.mkdir(&cur)) {
                        Ok(()) | Err(fat32::Error::AlreadyExists) => {}
                        Err(e) => return Err(py_error(e, &cur)),
                    }
                }
                Ok(Value::None)
            }
            ("os", "remove") => {
                if storage::raw(|d| d.stat(&p)).map_err(err)?.is_dir {
                    return Err(err(fat32::Error::IsAFolder));
                }
                storage::raw(|d| d.delete(&p)).map(|_| Value::None).map_err(err)
            }
            ("os", "rmdir") => {
                if !storage::raw(|d| d.stat(&p)).map_err(err)?.is_dir {
                    return Err(err(fat32::Error::NotAFolder));
                }
                storage::raw(|d| d.delete(&p)).map(|_| Value::None).map_err(err)
            }
            ("os", "rename") => {
                let to = self.path(args, 1)?;
                storage::raw(|d| d.rename(&p, &to)).map(|_| Value::None).map_err(err)
            }
            ("os", "getcwd") => Ok(Value::str(&self.cwd)),
            ("os", "chdir") => {
                if !storage::raw(|d| d.stat(&p)).map_err(err)?.is_dir {
                    return Err(err(fat32::Error::NotAFolder));
                }
                self.cwd = p;
                Ok(Value::None)
            }
            ("os", "path.exists") => Ok(Value::Bool(storage::raw(|d| Ok(d.exists(&p))).unwrap_or(false))),
            ("os", "path.isdir") => Ok(Value::Bool(storage::raw(|d| d.stat(&p)).is_ok_and(|e| e.is_dir))),
            ("os", "path.isfile") => Ok(Value::Bool(storage::raw(|d| d.stat(&p)).is_ok_and(|e| !e.is_dir))),
            ("os", "path.getsize") => storage::raw(|d| d.stat(&p)).map(|e| Value::Int(e.size as i64)).map_err(err),
            ("os", "path.abspath") => Ok(Value::str(&p)),
            _ => Err(format!("AttributeError: {module}.{function} is not available")),
        }
    }
}

impl Host for KernelHost {
    fn call(&mut self, module: &str, function: &str, args: &[Value]) -> Result<Value, String> {
        if (module, function) == ("os", "system") {
            // Only clearing the screen is supported (programs use it to redraw).
            let cmd = match args.first() {
                Some(Value::Str(c)) => c.trim().to_ascii_lowercase(),
                _ => String::new(),
            };
            return Ok(Value::Int(if cmd == "clear" || cmd == "cls" {
                console::clear_all();
                0
            } else {
                1
            }));
        }
        self.disk(module, function, args)
    }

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
