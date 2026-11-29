//! Programs: list the .aex files in /apps and run them with the interpreter.
//!
//! Running a program:
//!   read /apps/<name>.aex → check it's an AEX program → read its manifest
//!   → runtime must be "seed-python" → hand its SOURCE to the interpreter.
//! The program reaches the system only through `KernelHost` (print, input).

use crate::{console, storage};
use aex::Aex;
use alloc::boxed::Box;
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
    start(name, None, false);
}

/// The program that runs on the Home tab after boot, if it's installed.
pub const HOME_APP: &str = "files";

/// Start a program. `arg` is handed to it (`apps.arg()`, e.g. a file to
/// open); `home` makes it the Home tab's program. Returns its task, if it
/// runs as one (graphic shell).
pub fn start(name: &str, arg: Option<String>, home: bool) -> Option<crate::tasks::TaskId> {
    let path = path_of(name);
    let bytes = match storage::with(|d| d.read(&path)) {
        Ok(b) => b,
        Err(e) => {
            say!("run: {path}: {e}");
            return None;
        }
    };
    let aex = match Aex::parse(&bytes) {
        Ok(a) => a,
        Err(e) => {
            say!("run: {path}: {e}");
            return None;
        }
    };
    if aex.header.kind != aex::kind::PROGRAM {
        say!("run: {path} is a {}, not a program", aex::kind::name(aex.header.kind));
        return None;
    }
    let info = ProgramInfo::from_manifest(aex.text(aex::section::MANIFEST).unwrap_or(""));
    // "ainos-python": programs made before the rename (AInOS → SeedOS).
    if info.runtime != "seed-python" && info.runtime != "ainos-python" {
        say!("run: {path}: unknown runtime '{}'", info.runtime);
        return None;
    }
    let Some(source) = aex.text(aex::section::SOURCE) else {
        say!("run: {path} has no SOURCE section");
        return None;
    };

    // Bytecode: use the saved one if it matches the source; otherwise
    // compile now and save it into the program file for next time.
    let prepared = match script::prepare(source, aex.code_for(aex::arch::SEED_BYTECODE)) {
        Ok((prepared, fresh)) => {
            if let Some(code) = fresh {
                if let Ok(updated) = brain::with_bytecode(&bytes, code) {
                    let _ = storage::with(|d| d.write(&path, &updated));
                }
            }
            prepared
        }
        Err(e) => {
            say!("run: {path}: {e}");
            return None;
        }
    };

    // Capabilities come from the manifest (approved when the program was saved).
    let caps: Vec<String> = info.requires.iter().filter(|r| r.as_str() != "console").cloned().collect();
    let arg = arg.unwrap_or_default();

    if !crate::desktop::active() {
        // Text console: the program runs here until it ends.
        say!("--- {} {} (type quit or press Ctrl-C to leave) ---", info.name, info.version);
        let ending = run_prepared(&info.name, &prepared, &caps, arg);
        say!("{ending}");
        return None;
    }

    // Graphic shell: the program becomes a task with its own tab; the chat
    // stays usable while it runs. (Started with an argument — like the
    // editor with a file — it's a new window even if one is open.)
    if arg.is_empty() && !home {
        if let Some(id) = crate::desktop::find_running(&info.name) {
            crate::desktop::show_app(id);
            say!("{} is already running - switched to its tab.", info.name);
            return Some(id);
        }
    }
    let (name, version) = (info.name.clone(), info.version.clone());
    let task_name = name.clone();
    let id = crate::tasks::spawn(Box::new(move || {
        say!("--- {name} {version} (type quit or press Ctrl-C to leave) ---");
        let ending = run_prepared(&name, &prepared, &caps, arg);
        if let Some(id) = crate::tasks::current() {
            crate::desktop::app_finished(id, &format!("\n{ending}\n"));
        }
    }));
    crate::desktop::app_started(id, &task_name, home);
    if crate::tasks::current().is_none() && !home {
        say!("Started {} {} in a new tab.", task_name, info.version);
    }
    // Let it run until it first waits (from an app, the shell starts it next).
    crate::desktop::run_app(id);
    Some(id)
}

/// Run a prepared program to the end; returns the closing line
/// ("--- calculator finished ---").
fn run_prepared(name: &str, prepared: &script::Prepared, caps: &[String], arg: String) -> String {
    let caps: Vec<&str> = caps.iter().map(|c| c.as_str()).collect();
    let mut host = KernelHost { cwd: String::from("/home"), arg };
    match script::run_prepared(prepared, &mut host, &caps) {
        Ok(()) => format!("--- {name} finished ---"),
        Err(e) if e.kind == ErrorKind::Stopped => format!("--- {name} stopped ---"),
        Err(e) => format!("--- {name} crashed: {e} ---"),
    }
}

/// What programs may use from the kernel: the console, the clock, and —
/// if their manifest says "files" (the interpreter checks) — the data disk.
struct KernelHost {
    /// The program's current folder (os.getcwd / os.chdir).
    cwd: String,
    /// What it was started with (`apps.arg()`), e.g. a file to open.
    arg: String,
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
        if module == script::SCREEN {
            return crate::appscreen::call(function, args); // graphics (needs "screen" in requires)
        }
        if module == script::APPS {
            // Programs starting programs (needs "apps" in requires).
            return match function {
                "arg" => Ok(Value::str(&self.arg)),
                "start" => {
                    let name = match args.first() {
                        Some(Value::Str(n)) => String::from(&**n),
                        _ => return Err(String::from("TypeError: apps.start() needs a program name")),
                    };
                    let arg = match args.get(1) {
                        Some(Value::Str(a)) => Some(String::from(&**a)),
                        Some(Value::None) | None => None,
                        Some(v) => Some(v.display()),
                    };
                    Ok(Value::Bool(start(&name, arg, false).is_some()))
                }
                _ => Err(format!("AttributeError: apps has no '{function}' (it has start, arg)")),
            };
        }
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
        if crate::tasks::current().is_some() {
            return crate::tasks::sleep(seconds); // other apps and the chat keep going
        }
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
        // Real randomness if there's a virtio-rng device; the counter otherwise.
        crate::rng::u64().unwrap_or_else(|| crate::timer::ticks().wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }
}

// ---------------------------------------------------------------------------
// Versions: every change keeps the old version in /apps/.versions
// ---------------------------------------------------------------------------

pub const VERSIONS_FOLDER: &str = "/apps/.versions";

fn version_path(name: &str, version: &str) -> String {
    format!("{VERSIONS_FOLDER}/{name}-{version}.aex")
}

/// "1.10.0" → (1, 10, 0), for comparing versions.
fn version_key(v: &str) -> (u32, u32, u32) {
    let mut p = v.split('.').map(|x| x.parse().unwrap_or(0));
    (p.next().unwrap_or(0), p.next().unwrap_or(0), p.next().unwrap_or(0))
}

/// The program file's bytes.
pub fn read(name: &str) -> Result<Vec<u8>, String> {
    storage::with(|d| d.read(&path_of(name)))
}

/// Keep the old version, then write the new one.
pub fn save_new_version(name: &str, old_bytes: &[u8], old_version: &str, new_bytes: &[u8]) -> Result<(), String> {
    match storage::raw(|d| d.mkdir(VERSIONS_FOLDER)) {
        Ok(()) | Err(fat32::Error::AlreadyExists) => {}
        Err(e) => return Err(String::from(e.message())),
    }
    storage::with(|d| d.write(&version_path(name, old_version), old_bytes))?;
    storage::with(|d| d.write(&path_of(name), new_bytes))
}

/// Saved older versions of a program, oldest first.
pub fn saved_versions(name: &str) -> Vec<String> {
    let prefix = format!("{name}-");
    let mut versions: Vec<String> = storage::with(|d| d.list(VERSIONS_FOLDER))
        .unwrap_or_default()
        .into_iter()
        .filter_map(|e| e.name.strip_prefix(&prefix)?.strip_suffix(".aex").map(String::from))
        .collect();
    versions.sort_by_key(|v| version_key(v));
    versions
}

fn current(name: &str) -> Result<(Vec<u8>, brain::ProgramFile), String> {
    let bytes = read(name).map_err(|e| format!("{name}: {e}"))?;
    let program = brain::ProgramFile::parse(&bytes).map_err(|e| format!("{name}: {e}"))?;
    Ok((bytes, program))
}

/// `history <name>`: every version, what changed, which are saved.
pub fn history(name: &str) {
    let (_, program) = match current(name) {
        Ok(p) => p,
        Err(e) => return say!("history: {e}"),
    };
    let saved = saved_versions(name);
    say!("{name} — now version {}", program.info.version);
    let entries = program.history_entries();
    for (version, request) in &entries {
        let (version, request) = (version.clone(), request.clone());
        let mark = if version == program.info.version {
            String::from("  (current)")
        } else if saved.contains(&version) {
            format!("  (saved: restore {name} {version})")
        } else {
            String::new()
        };
        say!("  {version:<8} {request}{mark}");
    }
    // Saved versions this file doesn't know about (e.g. newer ones after an undo).
    for version in saved.iter().filter(|v| !entries.iter().any(|(e, _)| e == *v)) {
        let request = storage::with(|d| d.read(&version_path(name, version)))
            .ok()
            .and_then(|b| brain::ProgramFile::parse(&b).ok())
            .and_then(|p| p.history_entries().pop())
            .map(|(_, r)| r)
            .unwrap_or_default();
        say!("  {version:<8} {request}  (saved: restore {name} {version})");
    }
}

/// Put back a saved version (`version` = None: the newest older one).
pub fn restore(name: &str, version: Option<&str>) {
    let (bytes, program) = match current(name) {
        Ok(p) => p,
        Err(e) => return say!("restore: {e}"),
    };
    let now = program.info.version.clone();
    let saved = saved_versions(name);
    let target = match version {
        Some(v) => saved.iter().find(|s| s.as_str() == v).cloned(),
        None => saved.iter().rev().find(|s| version_key(s) < version_key(&now)).cloned(),
    };
    let Some(target) = target else {
        return match version {
            Some(v) => say!("No saved version {v} of {name}. See: history {name}"),
            None => say!("{name} {now} has no older version to go back to."),
        };
    };
    if !console::confirm(&format!("Switch {name} from {now} to {target}?"), true) {
        return say!("Nothing changed.");
    }
    let old = match storage::with(|d| d.read(&version_path(name, &target))) {
        Ok(b) => b,
        Err(e) => return say!("restore: {e}"),
    };
    // Keep the current version too, so you can come back to it.
    if let Err(e) = save_new_version(name, &bytes, &now, &old) {
        return say!("restore: {e}");
    }
    say!("{name} is now version {target}. ({now} is kept: restore {name} {now})");
}
