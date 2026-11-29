//! SeedOS Python: a small interpreter for the Python subset that AI-written
//! SeedOS programs use.
//!
//! Three stages (see the files):
//!   lexer.rs   text → tokens
//!   parser.rs  tokens → syntax tree (ast.rs)
//!   interp.rs  walk the tree and do what it says
//!
//! Supported: numbers, strings, lists, dicts, tuples (as lists), if/elif/else,
//! while, for, def (with defaults), return, break/continue, try/except/raise,
//! global, lambda, list comprehensions, f-strings, and the usual built-in
//! functions and string/list/dict methods, and the modules math, random,
//! time, sys, string and os, plus open() and `with` (see library.rs). Not supported: other imports, classes,
//! with, generators — the parser says so clearly, so the AI can fix its code.
//!
//! A program reaches the outside world only through the `Host` (print, input,
//! and OS modules like `files`) — that's where SeedOS checks permissions.

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod ast;
pub mod bytecode;
mod names;
mod interp;
mod lexer;
mod library;
pub mod memfs;
mod parser;
pub mod value;
mod vm;

use alloc::rc::Rc;
use alloc::string::{String, ToString};
pub use value::Value;

/// What the program can use from the system.
pub trait Host {
    /// Show text (no newline added).
    fn print(&mut self, text: &str);
    /// Show `prompt`, read one line. `None` = no more input (stops the program).
    fn input(&mut self, prompt: &str) -> Option<String>;
    /// An OS module function, e.g. `files.list("/")` → ("files", "list", args).
    /// Return `Err(message)` to raise an error in the program.
    fn call(&mut self, module: &str, function: &str, args: &[Value]) -> Result<Value, String> {
        let _ = args;
        Err(alloc::format!("{module}.{function}() is not available"))
    }
    /// Checked regularly; return true to stop the program (e.g. a key press).
    fn interrupted(&mut self) -> bool {
        false
    }
    /// Seconds since some fixed moment (for `time.time()`).
    fn time(&mut self) -> f64 {
        0.0
    }
    /// Wait `seconds` (for `time.sleep()`). Return false if interrupted.
    fn sleep(&mut self, seconds: f64) -> bool {
        let _ = seconds;
        true
    }
    /// A changing number to start the random generator (for `random`).
    fn entropy(&mut self) -> u64 {
        0x9E37_79B9_7F4A_7C15
    }
}

/// The built-in modules programs may import.
pub const MODULES: [&str; 6] = ["math", "random", "time", "sys", "string", "os"];

/// Capability a program needs (in its manifest's `requires`) to use files:
/// `open()` and the parts of `os` that touch the disk.
pub const FILES: &str = "files";

/// Capability for graphics: the `screen` module (drawing, keys, clicks),
/// which the Host provides.
pub const SCREEN: &str = "screen";

/// Capability to start other programs: the `apps` module (`apps.start(name,
/// arg)`, and `apps.arg()` for what this program was started with).
pub const APPS: &str = "apps";

#[derive(Debug, Clone, PartialEq)]
pub enum ErrorKind {
    /// The program text is not valid (found before running).
    Syntax,
    /// An error while running, e.g. ("ZeroDivisionError").
    Runtime(Rc<str>),
    /// The program was stopped (input ended, or interrupted).
    Stopped,
}

#[derive(Debug, Clone)]
pub struct Error {
    pub kind: ErrorKind,
    pub line: u32,
    pub message: String,
}

impl Error {
    pub fn syntax(line: u32, message: &str) -> Error {
        Error { kind: ErrorKind::Syntax, line, message: message.to_string() }
    }
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        match &self.kind {
            ErrorKind::Syntax => write!(f, "line {}: SyntaxError: {}", self.line, self.message),
            ErrorKind::Runtime(kind) => write!(f, "line {}: {kind}: {}", self.line, self.message),
            ErrorKind::Stopped => write!(f, "{}", self.message),
        }
    }
}

/// Check that a program is valid, without running it.
/// Also catches names that don't exist anywhere (a function SeedOS Python
/// doesn't have, a module used without `import`), even in code a test run
/// wouldn't reach.
pub fn check(source: &str) -> Result<(), Error> {
    let program = parser::parse(source)?;
    names::check(&program)
}

/// Default limit on program steps (protects against endless loops).
pub const DEFAULT_MAX_STEPS: u64 = 200_000_000;

/// Run a program. `modules` lists the OS modules it may use (e.g. ["files"]).
pub fn run(source: &str, host: &mut dyn Host, modules: &[&str]) -> Result<(), Error> {
    run_with_limit(source, host, modules, DEFAULT_MAX_STEPS)
}

/// Run with a step limit. Runs as bytecode (faster); a program the
/// compiler doesn't handle yet runs on the tree-walking interpreter.
pub fn run_with_limit(source: &str, host: &mut dyn Host, modules: &[&str], max_steps: u64) -> Result<(), Error> {
    let program = parser::parse(source)?;
    match bytecode::compile(&program) {
        Ok(code) => interp::Interp::new(host, modules, max_steps).run_code(&code),
        Err(_) => interp::Interp::new(host, modules, max_steps).run(&program),
    }
}

/// Run on the tree-walking interpreter only (for comparing with bytecode).
pub fn run_tree(source: &str, host: &mut dyn Host, modules: &[&str]) -> Result<(), Error> {
    let program = parser::parse(source)?;
    interp::Interp::new(host, modules, DEFAULT_MAX_STEPS).run(&program)
}

/// Compile a program to bytecode bytes (for an AEX file's CODE section).
/// Ok(None): valid, but the compiler doesn't handle it yet.
pub fn compile(source: &str) -> Result<Option<alloc::vec::Vec<u8>>, Error> {
    Ok(bytecode::compile_source(source)?.map(|code| bytecode::encode(&code, source)))
}

/// A program ready to run: bytecode, or (for code the compiler doesn't
/// handle yet) the syntax tree for the tree-walking interpreter.
pub enum Prepared {
    Bytecode(Rc<bytecode::Code>),
    Tree(alloc::vec::Vec<ast::Stmt>),
}

/// Get a program ready: use the saved bytecode if it was made from exactly
/// this source and format version; otherwise compile again. The second
/// value is new bytecode to save (when the saved one was missing or stale).
pub fn prepare(source: &str, saved: Option<&[u8]>) -> Result<(Prepared, Option<alloc::vec::Vec<u8>>), Error> {
    if let Some(code) = saved.and_then(|b| bytecode::decode(b, source)) {
        return Ok((Prepared::Bytecode(code), None));
    }
    let program = parser::parse(source)?;
    Ok(match bytecode::compile(&program) {
        Ok(code) => {
            let fresh = bytecode::encode(&code, source);
            (Prepared::Bytecode(code), Some(fresh))
        }
        Err(_) => (Prepared::Tree(program), None),
    })
}

/// Run a prepared program.
pub fn run_prepared(p: &Prepared, host: &mut dyn Host, modules: &[&str]) -> Result<(), Error> {
    let mut i = interp::Interp::new(host, modules, DEFAULT_MAX_STEPS);
    match p {
        Prepared::Bytecode(code) => i.run_code(code),
        Prepared::Tree(program) => i.run(program),
    }
}

#[cfg(test)]
mod tests;
