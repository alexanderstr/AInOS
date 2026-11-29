//! Built-in library modules: math, random, time, sys, string, os (+ os.path),
//! and the file functions behind open().
//!
//! Files: the disk is reached only through the Host (`host.call("os", ...)`),
//! and only if the program has the "files" capability (manifest `requires`).
//! Pure path helpers (os.path.join, basename...) need no capability.
//!
//! They behave like Python's own modules of the same name (the parts AI-written
//! programs commonly use), so `import math` / `from random import randint`
//! just work. None of them can touch anything outside the program; `time`
//! asks the Host for the clock, `random` for a starting value.

use crate::ast::Name;
use crate::interp::Interp;
use crate::value::{Value, number};
use crate::{Error, ErrorKind};
use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

type R<T> = Result<T, Error>;

/// Every library function, as "module.name".
const FUNCTIONS: &[&str] = &[
    "math.sqrt", "math.floor", "math.ceil", "math.pow", "math.fabs", "math.sin", "math.cos", "math.tan",
    "math.asin", "math.acos", "math.atan", "math.atan2", "math.log", "math.log10", "math.log2", "math.exp",
    "math.hypot", "math.trunc", "math.factorial", "math.gcd", "math.isclose", "math.degrees", "math.radians",
    "math.isnan", "math.isinf", "math.isqrt", "math.copysign", "math.fmod",
    "random.random", "random.randint", "random.randrange", "random.uniform", "random.choice", "random.shuffle",
    "random.sample", "random.seed",
    "time.time", "time.sleep", "time.monotonic", "time.perf_counter",
    "sys.exit",
    "os.listdir", "os.mkdir", "os.makedirs", "os.remove", "os.unlink", "os.rmdir", "os.rename", "os.getcwd",
    "os.chdir", "os.system",
    "os.path.join", "os.path.basename", "os.path.dirname", "os.path.splitext", "os.path.split", "os.path.exists",
    "os.path.isdir", "os.path.isfile", "os.path.getsize", "os.path.abspath",
];

/// Modules that can be imported (os.path counts as its own module).
const ALL_MODULES: [&str; 7] = ["math", "random", "time", "sys", "string", "os", "os.path"];

/// Constants: (module, name, value).
fn constant(module: &str, name: &str) -> Option<Value> {
    Some(match (module, name) {
        ("math", "pi") => Value::Float(core::f64::consts::PI),
        ("math", "e") => Value::Float(core::f64::consts::E),
        ("math", "tau") => Value::Float(core::f64::consts::TAU),
        ("math", "inf") => Value::Float(f64::INFINITY),
        ("math", "nan") => Value::Float(f64::NAN),
        ("string", "ascii_lowercase") => Value::str("abcdefghijklmnopqrstuvwxyz"),
        ("string", "ascii_uppercase") => Value::str("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
        ("string", "ascii_letters") => Value::str("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"),
        ("string", "digits") => Value::str("0123456789"),
        ("string", "hexdigits") => Value::str("0123456789abcdefABCDEF"),
        ("string", "octdigits") => Value::str("01234567"),
        ("string", "punctuation") => Value::str("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"),
        ("string", "whitespace") => Value::str(" \t\n\r\x0b\x0c"),
        ("sys", "maxsize") => Value::Int(i64::MAX),
        ("sys", "platform") => Value::str("seedos"),
        ("sys", "argv") => Value::list(alloc::vec![Value::str("program")]),
        ("os", "path") => Value::Lib("os.path"),
        ("os", "sep") => Value::str("/"),
        ("os", "name") => Value::str("posix"),
        ("os", "linesep") => Value::str("\n"),
        ("os", "curdir") => Value::str("."),
        ("os", "pardir") => Value::str(".."),
        ("os.path", "sep") => Value::str("/"),
        _ => return None,
    })
}

const CONSTANTS: &[(&str, &str)] = &[
    ("math", "pi"), ("math", "e"), ("math", "tau"), ("math", "inf"), ("math", "nan"),
    ("string", "ascii_lowercase"), ("string", "ascii_uppercase"), ("string", "ascii_letters"), ("string", "digits"),
    ("string", "hexdigits"), ("string", "octdigits"), ("string", "punctuation"), ("string", "whitespace"),
    ("sys", "maxsize"), ("sys", "platform"), ("sys", "argv"),
    ("os", "path"), ("os", "sep"), ("os", "name"), ("os", "linesep"), ("os", "curdir"), ("os", "pardir"), ("os.path", "sep"),
];

/// `module.name` as a value (a constant or a function), if it exists.
pub(crate) fn member(module: &str, name: &str) -> Option<Value> {
    if let Some(c) = constant(module, name) {
        return Some(c);
    }
    FUNCTIONS
        .iter()
        .find(|f| f.rsplit_once('.') == Some((module, name)))
        .map(|f| Value::Builtin(f))
}

/// All members of a module (for `from math import *`).
pub(crate) fn members(module: &'static str) -> Vec<(&'static str, Value)> {
    let mut out: Vec<(&'static str, Value)> = CONSTANTS
        .iter()
        .filter(|(m, _)| *m == module)
        .map(|(m, n)| (*n, constant(m, n).unwrap()))
        .collect();
    for f in FUNCTIONS {
        if let Some((m, n)) = f.rsplit_once('.') {
            if m == module {
                out.push((n, Value::Builtin(f)));
            }
        }
    }
    out
}

/// The module name as a 'static str.
pub(crate) fn module(name: &str) -> Option<&'static str> {
    ALL_MODULES.iter().copied().find(|m| *m == name)
}

/// How the common module functions are called, for clearer error messages
/// (the builder sends these to the model, which then fixes its code).
const SIGNATURES: &[(&str, &str)] = &[
    ("random.randint", "random.randint(low, high) - two whole numbers, e.g. random.randint(1, 6)"),
    ("random.uniform", "random.uniform(low, high)"),
    ("random.randrange", "random.randrange(stop) or random.randrange(start, stop) or random.randrange(start, stop, step)"),
    ("random.choice", "random.choice(list) - e.g. random.choice([-1, 1])"),
    ("random.sample", "random.sample(list, count)"),
    ("random.shuffle", "random.shuffle(list)"),
    ("math.pow", "math.pow(x, y)"),
    ("math.hypot", "math.hypot(x, y)"),
    ("math.gcd", "math.gcd(a, b)"),
    ("math.copysign", "math.copysign(x, y)"),
    ("math.fmod", "math.fmod(x, y)"),
    ("math.isclose", "math.isclose(a, b)"),
    ("time.sleep", "time.sleep(seconds)"),
];

/// "random.randint() got 1 argument; use random.randint(low, high) ..."
fn missing_argument(func: &str, given: usize) -> String {
    let s = if given == 1 { "" } else { "s" };
    match SIGNATURES.iter().find(|(name, _)| *name == func) {
        Some((_, how)) => format!("{func}() got {given} argument{s}; use {how}"),
        None => format!("{func}() is missing an argument (got {given})"),
    }
}

impl Interp<'_> {
    fn float_arg(&self, args: &[Value], i: usize, func: &str) -> R<f64> {
        let v = args.get(i).ok_or_else(|| self.err("TypeError", &missing_argument(func, args.len())))?;
        number(v).ok_or_else(|| self.err("TypeError", &format!("{func}() must be a number, not {}", v.type_name())))
    }

    fn whole_arg(&self, args: &[Value], i: usize, func: &str) -> R<i64> {
        match args.get(i) {
            Some(Value::Int(n)) => Ok(*n),
            Some(Value::Bool(b)) => Ok(*b as i64),
            Some(Value::Float(f)) if libm::trunc(*f) == *f => Ok(*f as i64),
            Some(v) => Err(self.err("TypeError", &format!("{func}() needs a whole number, not {}", v.type_name()))),
            None => Err(self.err("TypeError", &missing_argument(func, args.len()))),
        }
    }

    /// Next random number (xorshift64*), seeded from the Host on first use.
    fn next_random(&mut self) -> u64 {
        if self.rng == 0 {
            self.rng = self.host.entropy() | 1;
        }
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        self.rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A random float in [0, 1).
    fn random_float(&mut self) -> f64 {
        (self.next_random() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A random whole number in [low, high] (inclusive).
    fn random_between(&mut self, low: i64, high: i64) -> i64 {
        let span = (high - low) as u64 + 1;
        low + (self.next_random() % span) as i64
    }

    /// Call a library function, e.g. ("math", "sqrt").
    pub(crate) fn library(&mut self, module: &str, func: &str, args: Vec<Value>, kwargs: Vec<(Name, Value)>) -> R<Value> {
        let full = format!("{module}.{func}");
        let f = |i: usize| -> R<f64> { self.float_arg(&args, i, &full) };
        let domain = || self.err("ValueError", "math domain error");
        let float = |x: f64| Ok(Value::Float(x));
        match (module, func) {
            // ---- math ----
            ("math", "sqrt") => {
                let x = f(0)?;
                if x < 0.0 { Err(domain()) } else { float(libm::sqrt(x)) }
            }
            ("math", "floor") => Ok(Value::Int(libm::floor(f(0)?) as i64)),
            ("math", "ceil") => Ok(Value::Int(libm::ceil(f(0)?) as i64)),
            ("math", "trunc") => Ok(Value::Int(libm::trunc(f(0)?) as i64)),
            ("math", "pow") => float(libm::pow(f(0)?, f(1)?)),
            ("math", "fabs") => float(f(0)?.abs()),
            ("math", "sin") => float(libm::sin(f(0)?)),
            ("math", "cos") => float(libm::cos(f(0)?)),
            ("math", "tan") => float(libm::tan(f(0)?)),
            ("math", "asin") => float(libm::asin(f(0)?)),
            ("math", "acos") => float(libm::acos(f(0)?)),
            ("math", "atan") => float(libm::atan(f(0)?)),
            ("math", "atan2") => float(libm::atan2(f(0)?, f(1)?)),
            ("math", "log") => {
                let x = f(0)?;
                if x <= 0.0 {
                    return Err(domain());
                }
                match args.get(1) {
                    Some(_) => {
                        let base = f(1)?;
                        if base <= 0.0 || base == 1.0 { Err(domain()) } else { float(libm::log(x) / libm::log(base)) }
                    }
                    None => float(libm::log(x)),
                }
            }
            ("math", "log10") => {
                let x = f(0)?;
                if x <= 0.0 { Err(domain()) } else { float(libm::log10(x)) }
            }
            ("math", "log2") => {
                let x = f(0)?;
                if x <= 0.0 { Err(domain()) } else { float(libm::log2(x)) }
            }
            ("math", "exp") => float(libm::exp(f(0)?)),
            ("math", "hypot") => float(libm::hypot(f(0)?, f(1)?)),
            ("math", "degrees") => float(f(0)?.to_degrees()),
            ("math", "radians") => float(f(0)?.to_radians()),
            ("math", "isnan") => Ok(Value::Bool(f(0)?.is_nan())),
            ("math", "isinf") => Ok(Value::Bool(f(0)?.is_infinite())),
            ("math", "copysign") => float(libm::copysign(f(0)?, f(1)?)),
            ("math", "fmod") => float(libm::fmod(f(0)?, f(1)?)),
            ("math", "isclose") => {
                let (a, b) = (f(0)?, f(1)?);
                let kw = |k: &str| kwargs.iter().find(|(n, _)| &**n == k).and_then(|(_, v)| number(v));
                let rel = kw("rel_tol").unwrap_or(1e-9);
                let abs = kw("abs_tol").unwrap_or(0.0);
                Ok(Value::Bool(a == b || (a - b).abs() <= (rel * a.abs().max(b.abs())).max(abs)))
            }
            ("math", "factorial") => {
                let n = self.whole_arg(&args, 0, &full)?;
                if n < 0 {
                    return Err(self.err("ValueError", "factorial() not defined for negative values"));
                }
                let mut r: i64 = 1;
                for i in 2..=n {
                    r = r.checked_mul(i).ok_or_else(|| self.err("OverflowError", "factorial() result too large"))?;
                }
                Ok(Value::Int(r))
            }
            ("math", "gcd") => {
                let (mut a, mut b) = (self.whole_arg(&args, 0, &full)?.abs(), self.whole_arg(&args, 1, &full)?.abs());
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                Ok(Value::Int(a))
            }
            ("math", "isqrt") => {
                let n = self.whole_arg(&args, 0, &full)?;
                if n < 0 {
                    return Err(self.err("ValueError", "isqrt() argument must be nonnegative"));
                }
                let mut r = libm::sqrt(n as f64) as i64;
                while r * r > n {
                    r -= 1;
                }
                while (r + 1) * (r + 1) <= n {
                    r += 1;
                }
                Ok(Value::Int(r))
            }

            // ---- random ----
            ("random", "random") => float(self.random_float()),
            ("random", "uniform") => {
                let (a, b) = (f(0)?, f(1)?);
                let r = self.random_float();
                float(a + (b - a) * r)
            }
            ("random", "randint") => {
                let (a, b) = (self.whole_arg(&args, 0, &full)?, self.whole_arg(&args, 1, &full)?);
                if b < a {
                    return Err(self.err("ValueError", &format!("empty range in randint({a}, {b})")));
                }
                Ok(Value::Int(self.random_between(a, b)))
            }
            ("random", "randrange") => {
                let (start, stop, step) = match args.len() {
                    1 => (0, self.whole_arg(&args, 0, &full)?, 1),
                    2 => (self.whole_arg(&args, 0, &full)?, self.whole_arg(&args, 1, &full)?, 1),
                    _ => (self.whole_arg(&args, 0, &full)?, self.whole_arg(&args, 1, &full)?, self.whole_arg(&args, 2, &full)?),
                };
                let count = if step > 0 { (stop - start + step - 1) / step } else if step < 0 { (start - stop - step - 1) / -step } else { 0 };
                if count <= 0 {
                    return Err(self.err("ValueError", "empty range for randrange()"));
                }
                Ok(Value::Int(start + step * self.random_between(0, count - 1)))
            }
            ("random", "choice") => {
                let items = self.iterate(args.first().ok_or_else(|| self.err("TypeError", "choice() needs a sequence"))?)?;
                if items.is_empty() {
                    return Err(self.err("IndexError", "Cannot choose from an empty sequence"));
                }
                let i = self.random_between(0, items.len() as i64 - 1) as usize;
                Ok(items[i].clone())
            }
            ("random", "shuffle") => {
                let Some(Value::List(l)) = args.first() else {
                    return Err(self.err("TypeError", "shuffle() needs a list"));
                };
                let len = l.borrow().len();
                for i in (1..len).rev() {
                    let j = self.random_between(0, i as i64) as usize;
                    l.borrow_mut().swap(i, j);
                }
                Ok(Value::None)
            }
            ("random", "sample") => {
                let mut items = self.iterate(args.first().ok_or_else(|| self.err("TypeError", "sample() needs a sequence"))?)?;
                let k = self.whole_arg(&args, 1, &full)?;
                if k < 0 || k as usize > items.len() {
                    return Err(self.err("ValueError", "Sample larger than population or is negative"));
                }
                for i in 0..k as usize {
                    let j = self.random_between(i as i64, items.len() as i64 - 1) as usize;
                    items.swap(i, j);
                }
                items.truncate(k as usize);
                Ok(Value::list(items))
            }
            ("random", "seed") => {
                self.rng = match args.first() {
                    None | Some(Value::None) => self.host.entropy() | 1,
                    Some(Value::Int(n)) => (*n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                    Some(v) => v.display().bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3)) | 1,
                };
                Ok(Value::None)
            }

            // ---- time ----
            ("time", "time" | "monotonic" | "perf_counter") => float(self.host.time()),
            ("time", "sleep") => {
                let s = f(0)?;
                if s < 0.0 {
                    return Err(self.err("ValueError", "sleep length must be non-negative"));
                }
                if self.host.sleep(s) {
                    Ok(Value::None)
                } else {
                    Err(Error { kind: ErrorKind::Stopped, line: self.line, message: "stopped".into() })
                }
            }

            // ---- sys ----
            ("sys", "exit") => {
                if let Some(v) = args.first() {
                    if !matches!(v, Value::None | Value::Int(0)) {
                        self.host.print(&format!("{}\n", v.display()));
                    }
                }
                Err(Error { kind: ErrorKind::Stopped, line: self.line, message: "exit".into() })
            }

            // ---- os.path: pure helpers (no disk access) ----
            ("os.path", "join") => {
                let mut out = String::new();
                for a in &args {
                    let part = match a {
                        Value::Str(s) => s.clone(),
                        v => return Err(self.err("TypeError", &format!("join() needs strings, not {}", v.type_name()))),
                    };
                    if part.starts_with('/') {
                        out = String::from(&*part);
                    } else {
                        if !out.is_empty() && !out.ends_with('/') {
                            out.push('/');
                        }
                        out.push_str(&part);
                    }
                }
                Ok(Value::str(&out))
            }
            ("os.path", "basename" | "dirname" | "split") => {
                let p = self.str_arg(&args, 0, &full)?;
                let (dir, base) = match p.rfind('/') {
                    Some(0) => ("/", &p[1..]),
                    Some(i) => (&p[..i], &p[i + 1..]),
                    None => ("", &*p),
                };
                Ok(match func {
                    "basename" => Value::str(base),
                    "dirname" => Value::str(dir),
                    _ => Value::list(alloc::vec![Value::str(dir), Value::str(base)]),
                })
            }
            ("os.path", "splitext") => {
                let p = self.str_arg(&args, 0, &full)?;
                let name_start = p.rfind('/').map_or(0, |i| i + 1);
                let (root, ext) = match p[name_start..].rfind('.') {
                    Some(i) if i > 0 => p.split_at(name_start + i),
                    _ => (&*p, ""),
                };
                Ok(Value::list(alloc::vec![Value::str(root), Value::str(ext)]))
            }

            // ---- os / os.path on the disk: through the Host, needs "files" ----
            ("os" | "os.path", _) if func != "system" => {
                self.need_files(&full)?;
                let mut call_args = args.clone();
                if let Some((_, v)) = kwargs.iter().find(|(k, _)| &**k == "exist_ok") {
                    call_args.push(Value::Bool(v.truthy()));
                }
                let name = if module == "os.path" { format!("path.{func}") } else { String::from(func) };
                let name = if name == "unlink" { String::from("remove") } else { name };
                self.sync_files()?;
                self.host.call("os", &name, &call_args).map_err(|e| self.host_error(&e))
            }
            ("os", "system") => {
                // Only "clear"/"cls" do something: clear the screen.
                let cmd = self.str_arg(&args, 0, &full)?;
                self.host.call("os", "system", &[Value::Str(cmd)]).or(Ok(Value::Int(1)))
            }

            _ => Err(self.err("AttributeError", &format!("module '{module}' has no attribute '{func}'"))),
        }
    }

    fn str_arg(&self, args: &[Value], i: usize, func: &str) -> R<Rc<str>> {
        match args.get(i) {
            Some(Value::Str(s)) => Ok(s.clone()),
            Some(v) => Err(self.err("TypeError", &format!("{func}() needs a string, not {}", v.type_name()))),
            None => Err(self.err("TypeError", &missing_argument(func, args.len()))),
        }
    }

    /// The program must have the "files" capability to touch the disk.
    fn need_files(&self, what: &str) -> R<()> {
        if self.allowed(crate::FILES) {
            Ok(())
        } else {
            Err(self.err("PermissionError", &format!("{what}: this program may not use files (it needs \"files\" in its manifest's requires)")))
        }
    }

    /// Turn a Host error "FileNotFoundError: ..." into the matching exception.
    pub(crate) fn host_error(&self, msg: &str) -> Error {
        match msg.split_once(": ") {
            Some((kind, rest)) if kind.ends_with("Error") && !kind.contains(' ') => self.err(kind, rest),
            _ => self.err("OSError", msg),
        }
    }

    // ---- files ----

    /// `open(path, mode)`: read the file (or start empty) and return a file object.
    pub(crate) fn open_file(&mut self, path: &str, mode: &str) -> R<Value> {
        self.need_files("open()")?;
        let kind = if mode.contains('w') {
            'w'
        } else if mode.contains('a') {
            'a'
        } else if mode.contains('r') || mode.is_empty() {
            'r'
        } else {
            return Err(self.err("ValueError", &format!("invalid mode: '{mode}'")));
        };
        self.sync_files()?;
        let text = match kind {
            'w' => String::new(),
            _ => match self.host.call("io", "read", &[Value::str(path)]) {
                Ok(Value::Str(s)) => String::from(&*s),
                Ok(_) => String::new(),
                Err(e) if kind == 'a' && e.starts_with("FileNotFoundError") => String::new(),
                Err(e) => return Err(self.host_error(&e)),
            },
        };
        let pos = if kind == 'a' { text.len() } else { 0 };
        let file = Rc::new(core::cell::RefCell::new(crate::value::FileState {
            path: String::from(path),
            mode: kind,
            text,
            pos,
            changed: kind == 'w', // "w" creates/empties the file even if nothing is written
            closed: false,
        }));
        self.open_files.push(file.clone());
        Ok(Value::File(file))
    }

    /// Write every open file that has changes, so the disk is up to date
    /// before the program looks at it (like Python writing unreferenced files).
    fn sync_files(&mut self) -> R<()> {
        for f in self.open_files.clone() {
            let (path, text) = {
                let mut st = f.borrow_mut();
                if !st.changed || st.closed {
                    continue;
                }
                st.changed = false;
                (st.path.clone(), st.text.clone())
            };
            self.host.call("io", "write", &[Value::str(&path), Value::str(&text)]).map_err(|e| self.host_error(&e))?;
        }
        Ok(())
    }

    /// Write the file to disk (if it changed) and mark it closed.
    pub(crate) fn close_file(&mut self, f: &Rc<core::cell::RefCell<crate::value::FileState>>) -> R<()> {
        let (path, text) = {
            let mut st = f.borrow_mut();
            if st.closed {
                return Ok(());
            }
            st.closed = true;
            if !st.changed {
                return Ok(());
            }
            (st.path.clone(), st.text.clone())
        };
        self.open_files.retain(|o| !Rc::ptr_eq(o, f));
        self.host.call("io", "write", &[Value::str(&path), Value::str(&text)]).map(|_| ()).map_err(|e| self.host_error(&e))
    }

    pub(crate) fn file_method(&mut self, f: &Rc<core::cell::RefCell<crate::value::FileState>>, name: &str, args: &[Value]) -> R<Value> {
        if name == "close" {
            self.close_file(f)?;
            return Ok(Value::None);
        }
        let mut st = f.borrow_mut();
        if st.closed {
            return Err(self.err("ValueError", "I/O operation on closed file."));
        }
        let can_read = st.mode == 'r';
        let can_write = st.mode != 'r';
        let not = |what: &str| self.err("OSError", &format!("not {what}able (file opened with mode '{}')", st.mode));
        Ok(match name {
            "read" => {
                if !can_read {
                    return Err(not("read"));
                }
                let rest = &st.text[st.pos..];
                let n = match args.first() {
                    Some(Value::Int(n)) if *n >= 0 => rest.char_indices().nth(*n as usize).map_or(rest.len(), |(i, _)| i),
                    _ => rest.len(),
                };
                let out = Value::str(&rest[..n]);
                st.pos += n;
                out
            }
            "readline" => {
                if !can_read {
                    return Err(not("read"));
                }
                let rest = &st.text[st.pos..];
                let n = rest.find('\n').map_or(rest.len(), |i| i + 1);
                let out = Value::str(&rest[..n]);
                st.pos += n;
                out
            }
            "readlines" => {
                if !can_read {
                    return Err(not("read"));
                }
                let rest = String::from(&st.text[st.pos..]);
                st.pos = st.text.len();
                Value::list(rest.split_inclusive('\n').map(Value::str).collect())
            }
            "write" => {
                if !can_write {
                    return Err(not("writ"));
                }
                let text = match args.first() {
                    Some(Value::Str(s)) => s.clone(),
                    Some(v) => return Err(self.err("TypeError", &format!("write() argument must be str, not {}", v.type_name()))),
                    None => return Err(self.err("TypeError", "write() is missing an argument")),
                };
                st.text.push_str(&text);
                st.pos = st.text.len();
                st.changed = true;
                Value::Int(text.chars().count() as i64)
            }
            "writelines" => {
                if !can_write {
                    return Err(not("writ"));
                }
                drop(st);
                for line in self.iterate(args.first().unwrap_or(&Value::list(Vec::new())))? {
                    let mut st = f.borrow_mut();
                    st.text.push_str(&line.display());
                    st.changed = true;
                }
                Value::None
            }
            "flush" => Value::None,
            _ => return Err(self.err("AttributeError", &format!("files have no method '{name}'"))),
        })
    }

    /// Run `import ...` / `from ... import ...`.
    pub(crate) fn import_value(&self, module: &str, name: &str) -> R<Value> {
        member(module, name).ok_or_else(|| self.err("ImportError", &format!("cannot import name '{name}' from '{module}'")))
    }
}

/// Bind every member of `module` (for `from module import *`).
pub(crate) fn star_members(module: &str) -> Vec<(Rc<str>, Value)> {
    match crate::library::module(module) {
        Some(m) => members(m).into_iter().map(|(n, v)| (Rc::from(n), v)).collect(),
        None => Vec::new(),
    }
}
