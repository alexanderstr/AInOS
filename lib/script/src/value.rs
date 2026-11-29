//! Values: the data an SeedOS program works with.

use crate::ast::Function;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::cmp::Ordering;
use core::fmt::Write;

#[derive(Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    /// Lists (and tuples) are shared: two names can point to the same list.
    List(Rc<RefCell<Vec<Value>>>),
    Dict(Rc<RefCell<BTreeMap<Key, Value>>>),
    Func(Rc<Function>),
    /// A compiled function (bytecode.rs).
    Code(Rc<crate::bytecode::Code>),
    Builtin(&'static str),
    /// An OS API module such as `files` (only if the program may use it).
    Module(Rc<str>),
    /// A built-in library module: math, random, time, sys, string, os, os.path.
    Lib(&'static str),
    /// An open file (from `open()`).
    File(Rc<RefCell<FileState>>),
    /// A raised exception value: (kind, message), e.g. ("ValueError", "bad input").
    /// (One shared pointer, so this rare kind doesn't make every value bigger.)
    Exception(Rc<(Rc<str>, Rc<str>)>),
}

/// An open file. Its whole text is held in memory; changes are written to
/// the disk (through the Host) when the file is closed.
pub struct FileState {
    pub path: String,
    /// 'r' read, 'w' write (start empty), 'a' append
    pub mode: char,
    pub text: String,
    /// Read position (in bytes) for read()/readline().
    pub pos: usize,
    pub changed: bool,
    pub closed: bool,
}

/// Dictionary keys: whole numbers or strings.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Key {
    Int(i64),
    Str(Rc<str>),
}

impl Value {
    pub fn str(s: &str) -> Value {
        Value::Str(Rc::from(s))
    }

    pub fn list(items: Vec<Value>) -> Value {
        Value::List(Rc::new(RefCell::new(items)))
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Value::None => "None",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::List(_) => "list",
            Value::Dict(_) => "dict",
            Value::Func(_) | Value::Code(_) | Value::Builtin(_) => "function",
            Value::Module(_) | Value::Lib(_) => "module",
            Value::File(_) => "file",
            Value::Exception(..) => "exception",
        }
    }

    /// Python's idea of true/false: 0, "", [], None are false.
    pub fn truthy(&self) -> bool {
        match self {
            Value::None => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::List(l) => !l.borrow().is_empty(),
            Value::Dict(d) => !d.borrow().is_empty(),
            _ => true,
        }
    }

    pub fn to_key(&self) -> Option<Key> {
        match self {
            Value::Int(i) => Some(Key::Int(*i)),
            Value::Bool(b) => Some(Key::Int(*b as i64)),
            Value::Str(s) => Some(Key::Str(s.clone())),
            _ => None,
        }
    }

    /// Text as `print` shows it.
    pub fn display(&self) -> String {
        match self {
            Value::Str(s) => String::from(&**s),
            Value::Exception(e) => String::from(&*e.1),
            other => other.repr(),
        }
    }

    /// Text as Python's repr() shows it (strings get quotes).
    pub fn repr(&self) -> String {
        match self {
            Value::None => "None".into(),
            Value::Bool(true) => "True".into(),
            Value::Bool(false) => "False".into(),
            Value::Int(i) => format!("{i}"),
            Value::Float(f) => format_float(*f),
            Value::Str(s) => {
                let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
                let mut out = String::new();
                out.push(quote);
                for c in s.chars() {
                    match c {
                        '\n' => out.push_str("\\n"),
                        '\t' => out.push_str("\\t"),
                        '\\' => out.push_str("\\\\"),
                        c if c == quote => {
                            out.push('\\');
                            out.push(c);
                        }
                        c => out.push(c),
                    }
                }
                out.push(quote);
                out
            }
            Value::List(l) => {
                let items: Vec<String> = l.borrow().iter().map(|v| v.repr()).collect();
                format!("[{}]", items.join(", "))
            }
            Value::Dict(d) => {
                let items: Vec<String> = d.borrow().iter().map(|(k, v)| format!("{}: {}", k.to_value().repr(), v.repr())).collect();
                format!("{{{}}}", items.join(", "))
            }
            Value::Func(f) => format!("<function {}>", f.name),
            Value::Code(c) => format!("<function {}>", c.name),
            Value::Builtin(n) => format!("<built-in function {n}>"),
            Value::Module(n) => format!("<module {n}>"),
            Value::Lib(n) => format!("<module '{n}'>"),
            Value::File(f) => format!("<file '{}' mode '{}'>", f.borrow().path, f.borrow().mode),
            Value::Exception(e) => format!("{}({})", e.0, Value::Str(e.1.clone()).repr()),
        }
    }
}

impl Key {
    pub fn to_value(&self) -> Value {
        match self {
            Key::Int(i) => Value::Int(*i),
            Key::Str(s) => Value::Str(s.clone()),
        }
    }
}

/// Floats print like Python: 48.0, 0.1, 1e+20.
pub fn format_float(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let abs = f.abs();
    if abs != 0.0 && !(1e-4..1e16).contains(&abs) {
        // scientific notation, e.g. 1e+20
        let s = format!("{f:e}");
        return match s.split_once('e') {
            Some((m, e)) if !e.starts_with('-') => format!("{m}e+{e:0>2}"),
            Some((m, e)) => format!("{m}e-{:0>2}", &e[1..]),
            None => s,
        };
    }
    let mut s = String::new();
    let _ = write!(s, "{f}");
    if !s.contains('.') {
        s.push_str(".0");
    }
    s
}

/// Equality like Python's ==.
pub fn equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::None, Value::None) => true,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::List(x), Value::List(y)) => {
            let (x, y) = (x.borrow(), y.borrow());
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(a, b)| equal(a, b))
        }
        (Value::Dict(x), Value::Dict(y)) => {
            let (x, y) = (x.borrow(), y.borrow());
            x.len() == y.len() && x.iter().zip(y.iter()).all(|((ka, va), (kb, vb))| ka == kb && equal(va, vb))
        }
        _ => match (number(a), number(b)) {
            (Some(x), Some(y)) => x == y,
            _ => false,
        },
    }
}

/// Ordering for <, >, sorted(), min(), max().
pub fn compare(a: &Value, b: &Value) -> Option<Ordering> {
    match (a, b) {
        (Value::Str(x), Value::Str(y)) => Some(x.cmp(y)),
        (Value::List(x), Value::List(y)) => {
            let (x, y) = (x.borrow(), y.borrow());
            for (a, b) in x.iter().zip(y.iter()) {
                match compare(a, b)? {
                    Ordering::Equal => continue,
                    other => return Some(other),
                }
            }
            Some(x.len().cmp(&y.len()))
        }
        _ => {
            if let (Value::Int(x), Value::Int(y)) = (a, b) {
                return Some(x.cmp(y));
            }
            number(a)?.partial_cmp(&number(b)?)
        }
    }
}

/// The numeric value of ints, floats and bools.
pub fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Int(i) => Some(*i as f64),
        Value::Float(f) => Some(*f),
        Value::Bool(b) => Some(*b as i64 as f64),
        _ => None,
    }
}
