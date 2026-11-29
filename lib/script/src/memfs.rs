//! A pretend disk in memory, with the same `os` / `io` calls the SeedOS
//! kernel provides on the real disk. Used by the tests and by the builder's
//! trial run (so a program can create and read files without touching the
//! user's disk). Also home of `normalize`, shared with the kernel.

use crate::Value;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Make `path` absolute and clean: "notes/../a.txt" in "/home" → "/home/a.txt".
pub fn normalize(cwd: &str, path: &str) -> String {
    let full = if path.starts_with('/') { String::from(path) } else { format!("{cwd}/{path}") };
    let mut parts: Vec<&str> = Vec::new();
    for p in full.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            p => parts.push(p),
        }
    }
    let mut out = String::from("/");
    out.push_str(&parts.join("/"));
    out
}

fn parent(path: &str) -> &str {
    match path.rfind('/') {
        Some(0) | None => "/",
        Some(i) => &path[..i],
    }
}

fn not_found(p: &str) -> String {
    format!("FileNotFoundError: [Errno 2] No such file or directory: '{p}'")
}

/// Text arguments of an os call.
fn text(args: &[Value], i: usize) -> Result<String, String> {
    match args.get(i) {
        Some(Value::Str(s)) => Ok(String::from(&**s)),
        Some(v) => Err(format!("TypeError: expected a path string, not {}", v.type_name())),
        None => Err(String::from("TypeError: missing path argument")),
    }
}

pub struct MemoryFs {
    pub cwd: String,
    pub files: BTreeMap<String, String>,
    pub dirs: BTreeSet<String>,
}

impl Default for MemoryFs {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryFs {
    pub fn new() -> MemoryFs {
        let mut dirs = BTreeSet::new();
        dirs.insert(String::from("/"));
        MemoryFs { cwd: String::from("/"), files: BTreeMap::new(), dirs }
    }

    fn path(&self, args: &[Value], i: usize) -> Result<String, String> {
        Ok(normalize(&self.cwd, &text(args, i)?))
    }

    /// Handle `host.call(module, function, args)` for "os" and "io".
    pub fn call(&mut self, module: &str, function: &str, args: &[Value]) -> Result<Value, String> {
        let p0 = || -> Result<String, String> {
            match args.first() {
                None => Ok(self.cwd.clone()), // os.listdir() = current folder
                Some(_) => self.path(args, 0),
            }
        };
        match (module, function) {
            ("io", "read") => {
                let p = self.path(args, 0)?;
                if self.dirs.contains(&p) {
                    return Err(format!("IsADirectoryError: [Errno 21] Is a directory: '{p}'"));
                }
                self.files.get(&p).map(|t| Value::str(t)).ok_or_else(|| not_found(&p))
            }
            ("io", "write") => {
                let p = self.path(args, 0)?;
                if !self.dirs.contains(parent(&p)) {
                    return Err(not_found(&p));
                }
                if self.dirs.contains(&p) {
                    return Err(format!("IsADirectoryError: [Errno 21] Is a directory: '{p}'"));
                }
                self.files.insert(p, text(args, 1)?);
                Ok(Value::None)
            }
            ("os", "listdir") => {
                let p = p0()?;
                if !self.dirs.contains(&p) {
                    return Err(if self.files.contains_key(&p) {
                        format!("NotADirectoryError: [Errno 20] Not a directory: '{p}'")
                    } else {
                        not_found(&p)
                    });
                }
                let prefix = if p == "/" { String::from("/") } else { format!("{p}/") };
                let mut names: Vec<Value> = self
                    .dirs
                    .iter()
                    .chain(self.files.keys())
                    .filter(|x| x.len() > prefix.len() && x.starts_with(&prefix) && !x[prefix.len()..].contains('/'))
                    .map(|x| Value::str(&x[prefix.len()..]))
                    .collect();
                names.sort_by(|a, b| a.display().cmp(&b.display()));
                Ok(Value::list(names))
            }
            ("os", "mkdir" | "makedirs") => {
                let p = self.path(args, 0)?;
                let exist_ok = matches!(args.get(1), Some(Value::Bool(true)));
                if self.dirs.contains(&p) || self.files.contains_key(&p) {
                    if function == "makedirs" && exist_ok && self.dirs.contains(&p) {
                        return Ok(Value::None);
                    }
                    return Err(format!("FileExistsError: [Errno 17] File exists: '{p}'"));
                }
                if function == "makedirs" {
                    let mut cur = String::new();
                    for part in p.split('/').filter(|s| !s.is_empty()) {
                        cur.push('/');
                        cur.push_str(part);
                        self.dirs.insert(cur.clone());
                    }
                } else {
                    if !self.dirs.contains(parent(&p)) {
                        return Err(not_found(&p));
                    }
                    self.dirs.insert(p);
                }
                Ok(Value::None)
            }
            ("os", "remove") => {
                let p = self.path(args, 0)?;
                if self.dirs.contains(&p) {
                    return Err(format!("IsADirectoryError: [Errno 21] Is a directory: '{p}'"));
                }
                self.files.remove(&p).map(|_| Value::None).ok_or_else(|| not_found(&p))
            }
            ("os", "rmdir") => {
                let p = self.path(args, 0)?;
                if !self.dirs.contains(&p) {
                    return Err(not_found(&p));
                }
                let prefix = format!("{p}/");
                if self.dirs.iter().chain(self.files.keys()).any(|x| x.starts_with(&prefix)) {
                    return Err(format!("OSError: [Errno 66] Directory not empty: '{p}'"));
                }
                self.dirs.remove(&p);
                Ok(Value::None)
            }
            ("os", "rename") => {
                let (a, b) = (self.path(args, 0)?, self.path(args, 1)?);
                if let Some(t) = self.files.remove(&a) {
                    self.files.insert(b, t);
                    Ok(Value::None)
                } else if self.dirs.contains(&a) {
                    let prefix = format!("{a}/");
                    let moved_dirs: Vec<String> = self.dirs.iter().filter(|d| **d == a || d.starts_with(&prefix)).cloned().collect();
                    for d in moved_dirs {
                        self.dirs.remove(&d);
                        self.dirs.insert(format!("{b}{}", &d[a.len()..]));
                    }
                    let moved_files: Vec<String> = self.files.keys().filter(|f| f.starts_with(&prefix)).cloned().collect();
                    for f in moved_files {
                        let t = self.files.remove(&f).unwrap();
                        self.files.insert(format!("{b}{}", &f[a.len()..]), t);
                    }
                    Ok(Value::None)
                } else {
                    Err(not_found(&a))
                }
            }
            ("os", "getcwd") => Ok(Value::str(&self.cwd)),
            ("os", "chdir") => {
                let p = self.path(args, 0)?;
                if !self.dirs.contains(&p) {
                    return Err(not_found(&p));
                }
                self.cwd = p;
                Ok(Value::None)
            }
            ("os", "system") => Ok(Value::Int(0)),
            ("os", "path.exists") => Ok(Value::Bool({
                let p = self.path(args, 0)?;
                self.dirs.contains(&p) || self.files.contains_key(&p)
            })),
            ("os", "path.isdir") => Ok(Value::Bool(self.dirs.contains(&self.path(args, 0)?))),
            ("os", "path.isfile") => Ok(Value::Bool(self.files.contains_key(&self.path(args, 0)?))),
            ("os", "path.getsize") => {
                let p = self.path(args, 0)?;
                if self.dirs.contains(&p) {
                    return Ok(Value::Int(0));
                }
                self.files.get(&p).map(|t| Value::Int(t.len() as i64)).ok_or_else(|| not_found(&p))
            }
            ("os", "path.abspath") => Ok(Value::str(&self.path(args, 0)?)),
            _ => Err(format!("AttributeError: {module}.{function} is not available")),
        }
    }
}
