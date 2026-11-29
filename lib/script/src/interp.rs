//! Stage 3: the evaluator. Walks the syntax tree and does what it says.

use crate::ast::*;
use crate::value::{Key, Value, compare, equal, format_float, number};
use crate::{Error, ErrorKind, Host};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cell::RefCell;
use core::cmp::Ordering;

type R<T> = Result<T, Error>;

/// What happens after a statement.
enum Flow {
    Next,
    Return(Value),
    Break,
    Continue,
}

/// Local variables of a running function.
pub(crate) struct Frame {
    locals: BTreeMap<Name, Value>,
    /// Names declared `global` in this function.
    globals: Vec<Name>,
}

pub(crate) const BUILTINS: [&str; 45] = [
    "print", "input", "eval", "len", "int", "float", "str", "bool", "range", "abs", "min", "max", "sum", "round", "sorted",
    "reversed", "list", "dict", "enumerate", "zip", "ord", "chr", "isinstance", "any", "all", "repr", "type",
    "Exception", "ValueError", "TypeError", "ZeroDivisionError", "IndexError", "KeyError", "RuntimeError",
    "NameError", "KeyboardInterrupt", "tuple",
    "open", "OSError", "IOError", "FileNotFoundError", "FileExistsError", "IsADirectoryError", "NotADirectoryError", "PermissionError",
];

pub(crate) const MAX_DEPTH: usize = 200;

pub struct Interp<'h> {
    pub(crate) globals: BTreeMap<Name, Value>,
    pub(crate) host: &'h mut dyn Host,
    modules: Vec<Rc<str>>,
    steps: u64,
    max_steps: u64,
    pub(crate) depth: usize,
    pub(crate) line: u32,
    /// Random generator state (0 = not started yet; see library.rs).
    pub(crate) rng: u64,
    /// Files opened by the program (written to disk when closed, or at the end).
    pub(crate) open_files: Vec<Rc<RefCell<crate::value::FileState>>>,
    /// The exception being handled (for a bare `raise`).
    pub(crate) handling: Option<(Rc<str>, Rc<str>)>,
    /// The name "os" (for `import os.path`).
    os_name: Name,
}

impl<'h> Interp<'h> {
    pub fn new(host: &'h mut dyn Host, modules: &[&str], max_steps: u64) -> Interp<'h> {
        Interp {
            globals: BTreeMap::new(),
            host,
            modules: modules.iter().map(|m| Rc::from(*m)).collect(),
            steps: 0,
            max_steps,
            depth: 0,
            line: 0,
            rng: 0,
            open_files: Vec::new(),
            handling: None,
            os_name: Rc::from("os"),
        }
    }

    pub fn run(&mut self, program: &[Stmt]) -> R<()> {
        // Like Python: a file run as a program has __name__ == "__main__"
        // (so `if __name__ == "__main__": main()` works).
        self.globals.insert(Rc::from("__name__"), Value::str("__main__"));
        let mut frame = None;
        let result = self.block(program, &mut frame);
        // Like Python at exit: write any files the program left open.
        let files = core::mem::take(&mut self.open_files);
        for f in files {
            let _ = self.close_file(&f);
        }
        match result? {
            Flow::Next | Flow::Return(_) => Ok(()),
            Flow::Break | Flow::Continue => Err(self.err("SyntaxError", "'break' or 'continue' outside a loop")),
        }
    }

    /// Does the program have this capability (from its manifest's `requires`)?
    pub(crate) fn allowed(&self, capability: &str) -> bool {
        self.modules.iter().any(|m| &**m == capability)
    }

    pub(crate) fn err(&self, kind: &str, msg: &str) -> Error {
        Error { kind: ErrorKind::Runtime(Rc::from(kind)), line: self.line, message: msg.to_string() }
    }

    pub(crate) fn step(&mut self) -> R<()> {
        self.steps += 1;
        if self.steps > self.max_steps {
            return Err(self.err("RuntimeError", "program ran too long (step limit reached)"));
        }
        if self.steps % 4096 == 0 && self.host.interrupted() {
            return Err(Error { kind: ErrorKind::Stopped, line: self.line, message: "stopped".into() });
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Statements
    // -----------------------------------------------------------------------

    fn block(&mut self, stmts: &[Stmt], frame: &mut Option<Frame>) -> R<Flow> {
        for s in stmts {
            self.line = s.line;
            self.step()?;
            match self.statement(s, frame)? {
                Flow::Next => {}
                other => return Ok(other),
            }
        }
        Ok(Flow::Next)
    }

    fn statement(&mut self, s: &Stmt, frame: &mut Option<Frame>) -> R<Flow> {
        match &s.kind {
            StmtKind::Expr(e) => {
                self.eval(e, frame)?;
            }
            StmtKind::Assign(targets, value) => {
                let v = self.eval(value, frame)?;
                for t in targets {
                    self.assign(t, v.clone(), frame)?;
                }
            }
            StmtKind::AugAssign(target, op, value) => {
                let current = match target {
                    Target::Name(n) => self.lookup(n, frame)?,
                    Target::Index(obj, idx) => {
                        let (o, i) = (self.eval(obj, frame)?, self.eval(idx, frame)?);
                        self.index(&o, &i)?
                    }
                    Target::Tuple(_) => return Err(self.err("SyntaxError", "can't use += on several names")),
                };
                let rhs = self.eval(value, frame)?;
                let new = self.binary(&current, *op, &rhs)?;
                self.assign(target, new, frame)?;
            }
            StmtKind::If(branches, otherwise) => {
                for (cond, body) in branches {
                    if self.eval(cond, frame)?.truthy() {
                        return self.block(body, frame);
                    }
                }
                return self.block(otherwise, frame);
            }
            StmtKind::While(cond, body) => loop {
                self.line = s.line;
                self.step()?;
                if !self.eval(cond, frame)?.truthy() {
                    break;
                }
                match self.block(body, frame)? {
                    Flow::Break => break,
                    Flow::Return(v) => return Ok(Flow::Return(v)),
                    Flow::Next | Flow::Continue => {}
                }
            },
            StmtKind::For(target, iter, body) => {
                // `for i in range(...)` counts without building a list.
                if let Some((start, stop, step)) = self.as_range(iter, frame)? {
                    let mut i = start;
                    while (step > 0 && i < stop) || (step < 0 && i > stop) {
                        self.step()?;
                        self.assign(target, Value::Int(i), frame)?;
                        match self.block(body, frame)? {
                            Flow::Break => break,
                            Flow::Return(v) => return Ok(Flow::Return(v)),
                            Flow::Next | Flow::Continue => {}
                        }
                        i += step;
                    }
                    return Ok(Flow::Next);
                }
                let items = {
                    let it = self.eval(iter, frame)?;
                    self.iterate(&it)?
                };
                for item in items {
                    self.step()?;
                    self.assign(target, item, frame)?;
                    match self.block(body, frame)? {
                        Flow::Break => break,
                        Flow::Return(v) => return Ok(Flow::Return(v)),
                        Flow::Next | Flow::Continue => {}
                    }
                }
            }
            StmtKind::Def(f) => self.set(&f.name, Value::Func(f.clone()), frame),
            StmtKind::Return(e) => {
                let v = match e {
                    Some(e) => self.eval(e, frame)?,
                    None => Value::None,
                };
                return Ok(Flow::Return(v));
            }
            StmtKind::Break => return Ok(Flow::Break),
            StmtKind::Continue => return Ok(Flow::Continue),
            StmtKind::Pass => {}
            StmtKind::Global(names) => {
                if let Some(f) = frame {
                    f.globals.extend(names.iter().cloned());
                }
            }
            StmtKind::Try(body, handlers) => match self.block(body, frame) {
                Ok(flow) => return Ok(flow),
                Err(e) => {
                    let ErrorKind::Runtime(kind) = &e.kind else { return Err(e) };
                    let Some(h) = handlers.iter().find(|h| catches(&h.kinds, kind)) else { return Err(e) };
                    let msg: Rc<str> = Rc::from(e.message.as_str());
                    if let Some(name) = &h.name {
                        self.set(name, Value::Exception(Rc::new((kind.clone(), msg.clone()))), frame);
                    }
                    let previous = self.handling.replace((kind.clone(), msg));
                    let result = self.block(&h.body, frame);
                    self.handling = previous;
                    return result;
                }
            },
            StmtKind::Import(modules) => {
                for (module, alias) in modules {
                    // `import os.path` makes the name `os` available (like Python).
                    let (module, alias): (&str, &Name) = if &**module == "os.path" && alias == module {
                        ("os", &self.os_name)
                    } else {
                        (module, alias)
                    };
                    // `import screen`: a module the Host provides (allowed by the
                    // program's `requires`) — needs no import, but models write one.
                    if module == crate::SCREEN && self.allowed(module) {
                        let alias = alias.clone();
                        self.set(&alias, Value::Module(Rc::from(module)), frame);
                        continue;
                    }
                    let m = crate::library::module(module).ok_or_else(|| self.err("ImportError", &format!("no module named '{module}'")))?;
                    let alias = alias.clone();
                    self.set(&alias, Value::Lib(m), frame);
                }
            }
            StmtKind::With(items, body) => {
                let mut opened = Vec::new();
                for (e, target) in items {
                    let v = self.eval(e, frame)?;
                    if let Value::File(f) = &v {
                        opened.push(f.clone());
                    }
                    if let Some(t) = target {
                        self.assign(t, v, frame)?;
                    }
                }
                let result = self.block(body, frame);
                for f in &opened {
                    self.close_file(f)?; // close even if the block failed
                }
                return result;
            }
            StmtKind::FromImport(module, names, star) => {
                if *star {
                    for (name, value) in crate::library::star_members(module) {
                        self.set(&name, value, frame);
                    }
                }
                for (name, alias) in names {
                    let v = self.import_value(module, name)?;
                    self.set(alias, v, frame);
                }
            }
            StmtKind::Raise(e) => {
                let (kind, msg) = match e {
                    None => self.handling.clone().ok_or_else(|| self.err("RuntimeError", "no exception to re-raise"))?,
                    Some(e) => match self.eval(e, frame)? {
                        Value::Exception(e) => (e.0.clone(), e.1.clone()),
                        Value::Builtin(name) if is_exception(name) => (Rc::from(name), Rc::from("")),
                        other => return Err(self.err("TypeError", &format!("can't raise a {}", other.type_name()))),
                    },
                };
                return Err(Error { kind: ErrorKind::Runtime(kind), line: self.line, message: msg.to_string() });
            }
        }
        Ok(Flow::Next)
    }

    /// If `e` is a call to the built-in `range`, its (start, stop, step).
    fn as_range(&mut self, e: &Expr, frame: &mut Option<Frame>) -> R<Option<(i64, i64, i64)>> {
        let Expr::Call(f, args, kwargs) = e else { return Ok(None) };
        let Expr::Name(n) = &**f else { return Ok(None) };
        if &**n != "range" || !kwargs.is_empty() || self.is_defined(n, frame) {
            return Ok(None);
        }
        let mut nums = Vec::new();
        for a in args {
            let v = self.eval(a, frame)?;
            nums.push(self.int_arg(&v, "range")?);
        }
        let r = match nums.as_slice() {
            [stop] => (0, *stop, 1),
            [start, stop] => (*start, *stop, 1),
            [start, stop, step] if *step != 0 => (*start, *stop, *step),
            [_, _, _] => return Err(self.err("ValueError", "range() step must not be zero")),
            _ => return Err(self.err("TypeError", "range() takes 1 to 3 numbers")),
        };
        Ok(Some(r))
    }

    fn is_defined(&self, n: &Name, frame: &Option<Frame>) -> bool {
        frame.as_ref().is_some_and(|f| f.locals.contains_key(n)) || self.globals.contains_key(n)
    }

    // -----------------------------------------------------------------------
    // Variables
    // -----------------------------------------------------------------------

    fn set(&mut self, name: &Name, v: Value, frame: &mut Option<Frame>) {
        match frame {
            Some(f) if !f.globals.contains(name) => {
                f.locals.insert(name.clone(), v);
            }
            _ => {
                self.globals.insert(name.clone(), v);
            }
        }
    }

    pub(crate) fn lookup(&self, name: &Name, frame: &Option<Frame>) -> R<Value> {
        if let Some(f) = frame {
            if let Some(v) = f.locals.get(name) {
                return Ok(v.clone());
            }
        }
        if let Some(v) = self.globals.get(name) {
            return Ok(v.clone());
        }
        if let Some(b) = BUILTINS.iter().find(|b| ***b == **name) {
            return Ok(Value::Builtin(b));
        }
        if self.modules.iter().any(|m| m == name) {
            return Ok(Value::Module(name.clone()));
        }
        Err(self.err("NameError", &format!("name '{name}' is not defined")))
    }

    fn assign(&mut self, t: &Target, v: Value, frame: &mut Option<Frame>) -> R<()> {
        match t {
            Target::Name(n) => self.set(n, v, frame),
            Target::Index(obj, idx) => {
                let (o, i) = (self.eval(obj, frame)?, self.eval(idx, frame)?);
                match &o {
                    Value::List(l) => {
                        let mut l = l.borrow_mut();
                        let at = self.list_index(&i, l.len())?;
                        l[at] = v;
                    }
                    Value::Dict(d) => {
                        let k = i.to_key().ok_or_else(|| self.err("TypeError", "dict keys must be numbers or strings"))?;
                        d.borrow_mut().insert(k, v);
                    }
                    other => return Err(self.err("TypeError", &format!("can't assign items of a {}", other.type_name()))),
                }
            }
            Target::Tuple(targets) => {
                let items = self.iterate(&v)?;
                if items.len() != targets.len() {
                    return Err(self.err(
                        "ValueError",
                        &format!("expected {} values to unpack, got {}", targets.len(), items.len()),
                    ));
                }
                for (t, item) in targets.iter().zip(items) {
                    self.assign(t, item, frame)?;
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Expressions
    // -----------------------------------------------------------------------

    fn eval(&mut self, e: &Expr, frame: &mut Option<Frame>) -> R<Value> {
        Ok(match e {
            Expr::None => Value::None,
            Expr::Bool(b) => Value::Bool(*b),
            Expr::Int(i) => Value::Int(*i),
            Expr::Float(f) => Value::Float(*f),
            Expr::Str(s) => Value::Str(s.clone()),
            Expr::FStr(parts) => {
                let mut out = String::new();
                for p in parts {
                    match p {
                        FPart::Text(t) => out.push_str(t),
                        FPart::Expr(e, spec) => {
                            let v = self.eval(e, frame)?;
                            out.push_str(&self.format_value(&v, spec.as_deref().unwrap_or(""))?);
                        }
                    }
                }
                Value::str(&out)
            }
            Expr::Name(n) => self.lookup(n, frame)?,
            Expr::List(items) | Expr::Tuple(items) => {
                let mut v = Vec::with_capacity(items.len());
                for i in items {
                    v.push(self.eval(i, frame)?);
                }
                Value::list(v)
            }
            Expr::Dict(pairs) => {
                let mut d = BTreeMap::new();
                for (k, v) in pairs {
                    let key = self.eval(k, frame)?;
                    let key = key.to_key().ok_or_else(|| self.err("TypeError", "dict keys must be numbers or strings"))?;
                    let val = self.eval(v, frame)?;
                    d.insert(key, val);
                }
                Value::Dict(Rc::new(RefCell::new(d)))
            }
            Expr::ListComp(element, target, iter, cond) => {
                let it = self.eval(iter, frame)?;
                let mut out = Vec::new();
                for item in self.iterate(&it)? {
                    self.step()?;
                    self.assign(target, item, frame)?;
                    if let Some(c) = cond {
                        if !self.eval(c, frame)?.truthy() {
                            continue;
                        }
                    }
                    out.push(self.eval(element, frame)?);
                }
                Value::list(out)
            }
            Expr::Unary(op, e) => {
                let v = self.eval(e, frame)?;
                match (op, &v) {
                    (UnOp::Neg, Value::Int(i)) => Value::Int(i.checked_neg().ok_or_else(|| self.err("OverflowError", "number too large"))?),
                    (UnOp::Neg, Value::Float(f)) => Value::Float(-f),
                    (UnOp::Neg, Value::Bool(b)) => Value::Int(-(*b as i64)),
                    (UnOp::Pos, Value::Int(_) | Value::Float(_)) => v,
                    _ => return Err(self.err("TypeError", &format!("bad operand for unary minus/plus: {}", v.type_name()))),
                }
            }
            Expr::Binary(a, op, b) => {
                let (x, y) = (self.eval(a, frame)?, self.eval(b, frame)?);
                self.binary(&x, *op, &y)?
            }
            Expr::Compare(first, rest) => {
                let mut left = self.eval(first, frame)?;
                for (op, e) in rest {
                    let right = self.eval(e, frame)?;
                    if !self.compare_op(&left, *op, &right)? {
                        return Ok(Value::Bool(false));
                    }
                    left = right;
                }
                Value::Bool(true)
            }
            Expr::And(a, b) => {
                let x = self.eval(a, frame)?;
                if !x.truthy() { x } else { self.eval(b, frame)? }
            }
            Expr::Or(a, b) => {
                let x = self.eval(a, frame)?;
                if x.truthy() { x } else { self.eval(b, frame)? }
            }
            Expr::Not(e) => Value::Bool(!self.eval(e, frame)?.truthy()),
            Expr::IfElse(cond, yes, no) => {
                if self.eval(cond, frame)?.truthy() {
                    self.eval(yes, frame)?
                } else {
                    self.eval(no, frame)?
                }
            }
            Expr::Call(callee, args, kwargs) => {
                let mut arg_values = Vec::with_capacity(args.len());
                // Method call: obj.method(...)
                if let Expr::Attr(obj, method) = &**callee {
                    let o = self.eval(obj, frame)?;
                    for a in args {
                        arg_values.push(self.eval(a, frame)?);
                    }
                    let mut kw = Vec::new();
                    for (k, v) in kwargs {
                        kw.push((k.clone(), self.eval(v, frame)?));
                    }
                    if let Value::Lib(m) = o {
                        return self.library(m, method, arg_values, kw);
                    }
                    if let Value::Module(m) = &o {
                        let m = m.clone();
                        return self.host.call(&m, method, &arg_values).map_err(|msg| self.host_error(&msg));
                    }
                    return self.method(&o, method, arg_values, kw);
                }
                let f = self.eval(callee, frame)?;
                for a in args {
                    arg_values.push(self.eval(a, frame)?);
                }
                let mut kw = Vec::new();
                for (k, v) in kwargs {
                    kw.push((k.clone(), self.eval(v, frame)?));
                }
                self.call(&f, arg_values, kw)?
            }
            Expr::Attr(obj, name) => {
                let o = self.eval(obj, frame)?;
                if let Value::Lib(m) = o {
                    return crate::library::member(m, name)
                        .ok_or_else(|| self.err("AttributeError", &format!("module '{m}' has no attribute '{name}'")));
                }
                return Err(self.err("AttributeError", &format!("'{}' has no attribute '{name}' (only method calls are supported)", o.type_name())));
            }
            Expr::Index(obj, idx) => {
                let (o, i) = (self.eval(obj, frame)?, self.eval(idx, frame)?);
                self.index(&o, &i)?
            }
            Expr::Slice(obj, start, end) => {
                let o = self.eval(obj, frame)?;
                let s = match start {
                    Some(e) => Some(self.eval(e, frame)?),
                    None => None,
                };
                let en = match end {
                    Some(e) => Some(self.eval(e, frame)?),
                    None => None,
                };
                self.slice(&o, s, en)?
            }
            Expr::Lambda(f) => Value::Func(f.clone()),
        })
    }

    // -----------------------------------------------------------------------
    // Calls
    // -----------------------------------------------------------------------

    pub fn call(&mut self, f: &Value, args: Vec<Value>, kwargs: Vec<(Name, Value)>) -> R<Value> {
        match f {
            Value::Func(func) => self.call_function(func, args, kwargs),
            Value::Code(code) => self.call_code(code, args, kwargs),
            Value::Builtin(name) => self.builtin(name, args, kwargs),
            other => Err(self.err("TypeError", &format!("'{}' is not callable", other.type_name()))),
        }
    }

    fn call_function(&mut self, f: &Rc<Function>, args: Vec<Value>, kwargs: Vec<(Name, Value)>) -> R<Value> {
        if self.depth >= MAX_DEPTH {
            return Err(self.err("RecursionError", "too many nested function calls"));
        }
        if args.len() > f.params.len() {
            return Err(self.err("TypeError", &format!("{}() takes {} arguments but {} were given", f.name, f.params.len(), args.len())));
        }
        let mut locals = BTreeMap::new();
        let first_default = f.params.len() - f.defaults.len();
        let mut args = args.into_iter();
        for (i, p) in f.params.iter().enumerate() {
            let v = if let Some(a) = args.next() {
                a
            } else if let Some((_, v)) = kwargs.iter().find(|(k, _)| k == p) {
                v.clone()
            } else if i >= first_default {
                let mut no_frame = None;
                self.eval(&f.defaults[i - first_default], &mut no_frame)?
            } else {
                return Err(self.err("TypeError", &format!("{}() missing argument '{p}'", f.name)));
            };
            locals.insert(p.clone(), v);
        }
        if let Some((k, _)) = kwargs.iter().find(|(k, _)| !f.params.contains(k)) {
            return Err(self.err("TypeError", &format!("{}() got an unexpected argument '{k}'", f.name)));
        }

        let saved_line = self.line;
        self.depth += 1;
        let mut frame = Some(Frame { locals, globals: Vec::new() });
        let result = self.block(&f.body, &mut frame);
        self.depth -= 1;
        self.line = saved_line;
        match result? {
            Flow::Return(v) => Ok(v),
            _ => Ok(Value::None),
        }
    }

    fn builtin(&mut self, name: &str, args: Vec<Value>, kwargs: Vec<(Name, Value)>) -> R<Value> {
        if let Some((module, func)) = name.rsplit_once('.') {
            return self.library(module, func, args, kwargs); // e.g. `from math import sqrt`
        }
        let kw = |key: &str| kwargs.iter().find(|(k, _)| &**k == key).map(|(_, v)| v.clone());
        let arg = |i: usize| -> R<Value> {
            args.get(i).cloned().ok_or_else(|| self.err("TypeError", &format!("{name}() is missing an argument")))
        };
        Ok(match name {
            "print" => {
                let sep = kw("sep").map(|v| v.display()).unwrap_or_else(|| " ".into());
                let end = kw("end").map(|v| v.display()).unwrap_or_else(|| "\n".into());
                let text: Vec<String> = args.iter().map(|v| v.display()).collect();
                let mut out = text.join(&sep);
                out.push_str(&end);
                self.host.print(&out);
                Value::None
            }
            "input" => {
                let prompt = args.first().map(|v| v.display()).unwrap_or_default();
                match self.host.input(&prompt) {
                    Some(line) => Value::str(&line),
                    None => {
                        return Err(Error { kind: ErrorKind::Stopped, line: self.line, message: "input ended".into() });
                    }
                }
            }
            "len" => Value::Int(match &arg(0)? {
                Value::Str(s) => s.chars().count() as i64,
                Value::List(l) => l.borrow().len() as i64,
                Value::Dict(d) => d.borrow().len() as i64,
                other => return Err(self.err("TypeError", &format!("object of type '{}' has no len()", other.type_name()))),
            }),
            "int" => match args.first() {
                None => Value::Int(0),
                Some(Value::Int(i)) => Value::Int(*i),
                Some(Value::Bool(b)) => Value::Int(*b as i64),
                Some(Value::Float(f)) => {
                    if !f.is_finite() {
                        return Err(self.err("ValueError", "cannot convert infinity or NaN to integer"));
                    }
                    Value::Int(*f as i64)
                }
                Some(Value::Str(s)) => Value::Int(
                    s.trim().parse::<i64>().map_err(|_| self.err("ValueError", &format!("invalid literal for int() with base 10: {}", Value::Str(s.clone()).repr())))?,
                ),
                Some(other) => return Err(self.err("TypeError", &format!("int() can't convert {}", other.type_name()))),
            },
            "float" => match args.first() {
                None => Value::Float(0.0),
                Some(Value::Str(s)) => {
                    let t = s.trim().to_ascii_lowercase();
                    let f = match t.as_str() {
                        "inf" | "+inf" | "infinity" => f64::INFINITY,
                        "-inf" | "-infinity" => f64::NEG_INFINITY,
                        "nan" => f64::NAN,
                        _ => t.parse::<f64>().map_err(|_| self.err("ValueError", &format!("could not convert string to float: {}", Value::Str(s.clone()).repr())))?,
                    };
                    Value::Float(f)
                }
                Some(v) => Value::Float(number(v).ok_or_else(|| self.err("TypeError", &format!("float() can't convert {}", v.type_name())))?),
            },
            "str" => Value::str(&args.first().map(|v| v.display()).unwrap_or_default()),
            "repr" => Value::str(&arg(0)?.repr()),
            // eval("2 + 3 * 4"): work out ONE expression (what calculators need).
            // It runs in this same interpreter, so it can't do anything the
            // program couldn't do anyway; statements (import, x = 1) aren't allowed.
            "eval" => {
                let text = match arg(0)? {
                    Value::Str(s) => s,
                    v => return Err(self.err("TypeError", &format!("eval() needs a string, not {}", v.type_name()))),
                };
                let expr = crate::parser::parse_expression(text.trim())
                    .map_err(|e| self.err("SyntaxError", &format!("invalid expression: {}", e.message)))?;
                let mut frame = None;
                self.eval(&expr, &mut frame)?
            }
            "bool" => Value::Bool(args.first().is_some_and(|v| v.truthy())),
            "type" => Value::str(arg(0)?.type_name()),
            "range" => {
                let nums: Vec<i64> = args.iter().map(|v| self.int_arg(v, "range")).collect::<R<_>>()?;
                let (start, stop, step) = match nums.as_slice() {
                    [stop] => (0, *stop, 1),
                    [a, b] => (*a, *b, 1),
                    [a, b, s] if *s != 0 => (*a, *b, *s),
                    _ => return Err(self.err("TypeError", "range() takes 1 to 3 numbers, step not zero")),
                };
                let count = if step > 0 { (stop - start).max(0) / step } else { (start - stop).max(0) / -step };
                if count > 10_000_000 {
                    return Err(self.err("MemoryError", "range too large to make a list (use it in a for loop)"));
                }
                let mut v = Vec::new();
                let mut i = start;
                while (step > 0 && i < stop) || (step < 0 && i > stop) {
                    v.push(Value::Int(i));
                    i += step;
                }
                Value::list(v)
            }
            "abs" => match arg(0)? {
                Value::Int(i) => Value::Int(i.abs()),
                Value::Float(f) => Value::Float(f.abs()),
                Value::Bool(b) => Value::Int(b as i64),
                other => return Err(self.err("TypeError", &format!("bad operand for abs(): {}", other.type_name()))),
            },
            "min" | "max" => {
                let items = if args.len() == 1 { self.iterate(&args[0])? } else { args.clone() };
                let key_fn = kw("key");
                let mut best: Option<(Value, Value)> = None;
                for item in items {
                    let k = match &key_fn {
                        Some(f) => self.call(f, alloc::vec![item.clone()], Vec::new())?,
                        None => item.clone(),
                    };
                    let better = match &best {
                        None => true,
                        Some((bk, _)) => {
                            let ord = compare(&k, bk).ok_or_else(|| self.err("TypeError", "can't compare these values"))?;
                            if name == "min" { ord == Ordering::Less } else { ord == Ordering::Greater }
                        }
                    };
                    if better {
                        best = Some((k, item));
                    }
                }
                match best {
                    Some((_, v)) => v,
                    None => kw("default").ok_or_else(|| self.err("ValueError", &format!("{name}() of an empty sequence")))?,
                }
            }
            "sum" => {
                let mut total = args.get(1).cloned().unwrap_or(Value::Int(0));
                for item in self.iterate(&arg(0)?)? {
                    total = self.binary(&total, BinOp::Add, &item)?;
                }
                total
            }
            "round" => {
                let x = number(&arg(0)?).ok_or_else(|| self.err("TypeError", "round() needs a number"))?;
                match args.get(1) {
                    None | Some(Value::None) => Value::Int(round_half_even(x) as i64),
                    Some(d) => {
                        let digits = self.int_arg(d, "round")?;
                        let p = libm::pow(10.0, digits as f64);
                        Value::Float(round_half_even(x * p) / p)
                    }
                }
            }
            "sorted" => {
                let items = self.iterate(&arg(0)?)?;
                let sorted = self.sort(items, kw("key"), kw("reverse").is_some_and(|v| v.truthy()))?;
                Value::list(sorted)
            }
            "reversed" => {
                let mut items = self.iterate(&arg(0)?)?;
                items.reverse();
                Value::list(items)
            }
            "list" | "tuple" => match args.first() {
                None => Value::list(Vec::new()),
                Some(v) => Value::list(self.iterate(v)?),
            },
            "dict" => {
                let mut d = BTreeMap::new();
                if let Some(v) = args.first() {
                    match v {
                        Value::Dict(src) => d = src.borrow().clone(),
                        other => {
                            for pair in self.iterate(other)? {
                                let kv = self.iterate(&pair)?;
                                if kv.len() != 2 {
                                    return Err(self.err("ValueError", "dict() needs pairs"));
                                }
                                let k = kv[0].to_key().ok_or_else(|| self.err("TypeError", "dict keys must be numbers or strings"))?;
                                d.insert(k, kv[1].clone());
                            }
                        }
                    }
                }
                for (k, v) in &kwargs {
                    d.insert(Key::Str(k.clone()), v.clone());
                }
                Value::Dict(Rc::new(RefCell::new(d)))
            }
            "enumerate" => {
                let start = match args.get(1).or(kw("start").as_ref()) {
                    Some(v) => self.int_arg(v, "enumerate")?,
                    None => 0,
                };
                let items = self.iterate(&arg(0)?)?;
                Value::list(items.into_iter().enumerate().map(|(i, v)| Value::list(alloc::vec![Value::Int(start + i as i64), v])).collect())
            }
            "zip" => {
                let lists: Vec<Vec<Value>> = args.iter().map(|a| self.iterate(a)).collect::<R<_>>()?;
                let n = lists.iter().map(|l| l.len()).min().unwrap_or(0);
                Value::list((0..n).map(|i| Value::list(lists.iter().map(|l| l[i].clone()).collect())).collect())
            }
            "ord" => match arg(0)? {
                Value::Str(s) if s.chars().count() == 1 => Value::Int(s.chars().next().unwrap() as i64),
                _ => return Err(self.err("TypeError", "ord() expects a single character")),
            },
            "chr" => {
                let i = self.int_arg(&arg(0)?, "chr")?;
                let c = char::from_u32(i as u32).ok_or_else(|| self.err("ValueError", "chr() argument out of range"))?;
                Value::str(c.encode_utf8(&mut [0; 4]))
            }
            "isinstance" => {
                let v = arg(0)?;
                let types = match arg(1)? {
                    Value::List(l) => l.borrow().clone(),
                    t => alloc::vec![t],
                };
                // Tuples are lists in SeedOS Python, so isinstance(x, tuple) checks for a list.
                Value::Bool(types.iter().any(|t| match t {
                    Value::Builtin(n) => *n == v.type_name() || (*n == "tuple" && v.type_name() == "list"),
                    _ => false,
                }))
            }
            "open" => {
                let path = match args.first() {
                    Some(Value::Str(p)) => String::from(&**p),
                    _ => return Err(self.err("TypeError", "open() needs a file path")),
                };
                let mode = match args.get(1).or(kw("mode").as_ref()) {
                    Some(Value::Str(m)) => String::from(&**m),
                    _ => String::from("r"),
                };
                return self.open_file(&path, &mode);
            }
            "any" => Value::Bool(self.iterate(&arg(0)?)?.iter().any(|v| v.truthy())),
            "all" => Value::Bool(self.iterate(&arg(0)?)?.iter().all(|v| v.truthy())),
            exc if is_exception(exc) => {
                let msg = args.first().map(|v| v.display()).unwrap_or_default();
                Value::Exception(Rc::new((Rc::from(exc), Rc::from(msg.as_str()))))
            }
            other => return Err(self.err("NameError", &format!("unknown function '{other}'"))),
        })
    }

    pub(crate) fn method(&mut self, obj: &Value, name: &str, args: Vec<Value>, kwargs: Vec<(Name, Value)>) -> R<Value> {
        let kw = |key: &str| kwargs.iter().find(|(k, _)| &**k == key).map(|(_, v)| v.clone());
        let arg = |i: usize| -> R<Value> {
            args.get(i).cloned().ok_or_else(|| self.err("TypeError", &format!("{name}() is missing an argument")))
        };
        let str_arg = |i: usize| -> R<Rc<str>> {
            match arg(i)? {
                Value::Str(s) => Ok(s),
                other => Err(self.err("TypeError", &format!("{name}() expects a string, got {}", other.type_name()))),
            }
        };
        match obj {
            Value::Str(s) => Ok(match name {
                "upper" => Value::str(&s.to_uppercase()),
                "lower" => Value::str(&s.to_lowercase()),
                "strip" | "lstrip" | "rstrip" => {
                    let chars: Option<Vec<char>> = match args.first() {
                        Some(Value::Str(c)) => Some(c.chars().collect()),
                        _ => None,
                    };
                    let is_strip = |c: char| match &chars {
                        Some(set) => set.contains(&c),
                        None => c.is_whitespace(),
                    };
                    Value::str(match name {
                        "strip" => s.trim_matches(is_strip),
                        "lstrip" => s.trim_start_matches(is_strip),
                        _ => s.trim_end_matches(is_strip),
                    })
                }
                "split" => {
                    let parts: Vec<Value> = match args.first().or(kw("sep").as_ref()) {
                        None | Some(Value::None) => s.split_whitespace().map(Value::str).collect(),
                        Some(Value::Str(sep)) if !sep.is_empty() => {
                            let max = match args.get(1).or(kw("maxsplit").as_ref()) {
                                Some(v) => self.int_arg(v, "split")?,
                                None => -1,
                            };
                            if max < 0 {
                                s.split(&**sep).map(Value::str).collect()
                            } else {
                                s.splitn(max as usize + 1, &**sep).map(Value::str).collect()
                            }
                        }
                        _ => return Err(self.err("ValueError", "split() separator must be a non-empty string")),
                    };
                    Value::list(parts)
                }
                "splitlines" => Value::list(s.lines().map(Value::str).collect()),
                "join" => {
                    let items = self.iterate(&arg(0)?)?;
                    let mut parts = Vec::new();
                    for i in items {
                        match i {
                            Value::Str(t) => parts.push(String::from(&*t)),
                            other => return Err(self.err("TypeError", &format!("join() expects strings, found {}", other.type_name()))),
                        }
                    }
                    Value::str(&parts.join(s))
                }
                "replace" => Value::str(&s.replace(&*str_arg(0)?, &str_arg(1)?)),
                "startswith" => Value::Bool(s.starts_with(&*str_arg(0)?)),
                "endswith" => Value::Bool(s.ends_with(&*str_arg(0)?)),
                "find" | "index" => {
                    let needle = str_arg(0)?;
                    match s.find(&*needle) {
                        Some(b) => Value::Int(s[..b].chars().count() as i64),
                        None if name == "find" => Value::Int(-1),
                        None => return Err(self.err("ValueError", "substring not found")),
                    }
                }
                "count" => Value::Int(s.matches(&*str_arg(0)?).count() as i64),
                "isdigit" | "isnumeric" | "isdecimal" => Value::Bool(!s.is_empty() && s.chars().all(|c| c.is_ascii_digit())),
                "isalpha" => Value::Bool(!s.is_empty() && s.chars().all(|c| c.is_alphabetic())),
                "isalnum" => Value::Bool(!s.is_empty() && s.chars().all(|c| c.is_alphanumeric())),
                "isspace" => Value::Bool(!s.is_empty() && s.chars().all(|c| c.is_whitespace())),
                "isupper" => Value::Bool(s.chars().any(|c| c.is_uppercase()) && !s.chars().any(|c| c.is_lowercase())),
                "islower" => Value::Bool(s.chars().any(|c| c.is_lowercase()) && !s.chars().any(|c| c.is_uppercase())),
                "capitalize" => {
                    let mut c = s.chars();
                    Value::str(&match c.next() {
                        Some(f) => f.to_uppercase().chain(c.flat_map(|x| x.to_lowercase())).collect::<String>(),
                        None => String::new(),
                    })
                }
                "title" => {
                    let mut out = String::new();
                    let mut start = true;
                    for c in s.chars() {
                        if c.is_alphabetic() {
                            if start { out.extend(c.to_uppercase()) } else { out.extend(c.to_lowercase()) }
                            start = false;
                        } else {
                            out.push(c);
                            start = true;
                        }
                    }
                    Value::str(&out)
                }
                "ljust" | "rjust" | "center" | "zfill" => {
                    let width = self.int_arg(&arg(0)?, name)?.max(0) as usize;
                    let fill = match args.get(1) {
                        Some(Value::Str(f)) => f.chars().next().unwrap_or(' '),
                        _ if name == "zfill" => '0',
                        _ => ' ',
                    };
                    let align = match name {
                        "ljust" => '<',
                        "center" => '^',
                        _ => '>',
                    };
                    Value::str(&pad(s, width, fill, align))
                }
                "format" => {
                    // "{} and {}".format(a, b) — positional {} and {0} only
                    let mut out = String::new();
                    let mut next = 0;
                    let mut rest: &str = s;
                    while let Some(open) = rest.find('{') {
                        out.push_str(&rest[..open]);
                        let Some(close) = rest[open..].find('}') else { break };
                        let inner = &rest[open + 1..open + close];
                        let (field, spec) = inner.split_once(':').unwrap_or((inner, ""));
                        let index = if field.is_empty() {
                            next += 1;
                            next - 1
                        } else {
                            field.parse().map_err(|_| self.err("ValueError", "format() supports only {} and {0}-style fields"))?
                        };
                        let v = args.get(index).cloned().ok_or_else(|| self.err("IndexError", "format(): not enough arguments"))?;
                        out.push_str(&self.format_value(&v, spec)?);
                        rest = &rest[open + close + 1..];
                    }
                    out.push_str(rest);
                    Value::str(&out)
                }
                _ => return Err(self.err("AttributeError", &format!("strings have no method '{name}'"))),
            }),
            Value::List(l) => Ok(match name {
                "append" => {
                    l.borrow_mut().push(arg(0)?);
                    Value::None
                }
                "extend" => {
                    let items = self.iterate(&arg(0)?)?;
                    l.borrow_mut().extend(items);
                    Value::None
                }
                "insert" => {
                    let len = l.borrow().len() as i64;
                    let mut i = self.int_arg(&arg(0)?, "insert")?;
                    if i < 0 {
                        i = (len + i).max(0);
                    }
                    l.borrow_mut().insert(i.min(len) as usize, arg(1)?);
                    Value::None
                }
                "pop" => {
                    let len = l.borrow().len();
                    if len == 0 {
                        return Err(self.err("IndexError", "pop from empty list"));
                    }
                    let i = match args.first() {
                        Some(v) => self.list_index(v, len)?,
                        None => len - 1,
                    };
                    l.borrow_mut().remove(i)
                }
                "remove" => {
                    let target = arg(0)?;
                    let pos = l.borrow().iter().position(|v| equal(v, &target));
                    match pos {
                        Some(i) => {
                            l.borrow_mut().remove(i);
                            Value::None
                        }
                        None => return Err(self.err("ValueError", "list.remove(x): x not in list")),
                    }
                }
                "index" => {
                    let target = arg(0)?;
                    let pos = l.borrow().iter().position(|v| equal(v, &target));
                    Value::Int(pos.ok_or_else(|| self.err("ValueError", "value is not in list"))? as i64)
                }
                "count" => {
                    let target = arg(0)?;
                    Value::Int(l.borrow().iter().filter(|v| equal(v, &target)).count() as i64)
                }
                "sort" => {
                    let items = l.borrow().clone();
                    let sorted = self.sort(items, kw("key"), kw("reverse").is_some_and(|v| v.truthy()))?;
                    *l.borrow_mut() = sorted;
                    Value::None
                }
                "reverse" => {
                    l.borrow_mut().reverse();
                    Value::None
                }
                "clear" => {
                    l.borrow_mut().clear();
                    Value::None
                }
                "copy" => Value::list(l.borrow().clone()),
                _ => return Err(self.err("AttributeError", &format!("lists have no method '{name}'"))),
            }),
            Value::File(f) => self.file_method(f, name, &args),
            Value::Dict(d) => Ok(match name {
                "get" => {
                    let k = arg(0)?.to_key();
                    let found = k.and_then(|k| d.borrow().get(&k).cloned());
                    found.unwrap_or_else(|| args.get(1).cloned().unwrap_or(Value::None))
                }
                "keys" => Value::list(d.borrow().keys().map(|k| k.to_value()).collect()),
                "values" => Value::list(d.borrow().values().cloned().collect()),
                "items" => Value::list(d.borrow().iter().map(|(k, v)| Value::list(alloc::vec![k.to_value(), v.clone()])).collect()),
                "pop" => {
                    let k = arg(0)?.to_key().ok_or_else(|| self.err("TypeError", "bad dict key"))?;
                    let removed = d.borrow_mut().remove(&k);
                    match removed {
                        Some(v) => v,
                        None => args.get(1).cloned().ok_or_else(|| self.err("KeyError", &k.to_value().repr()))?,
                    }
                }
                "update" => {
                    if let Value::Dict(other) = arg(0)? {
                        let other = other.borrow().clone();
                        d.borrow_mut().extend(other);
                    }
                    Value::None
                }
                "setdefault" => {
                    let k = arg(0)?.to_key().ok_or_else(|| self.err("TypeError", "bad dict key"))?;
                    let default = args.get(1).cloned().unwrap_or(Value::None);
                    d.borrow_mut().entry(k).or_insert(default).clone()
                }
                "clear" => {
                    d.borrow_mut().clear();
                    Value::None
                }
                "copy" => Value::Dict(Rc::new(RefCell::new(d.borrow().clone()))),
                _ => return Err(self.err("AttributeError", &format!("dicts have no method '{name}'"))),
            }),
            other => Err(self.err("AttributeError", &format!("'{}' has no method '{name}'", other.type_name()))),
        }
    }

    // -----------------------------------------------------------------------
    // Operators
    // -----------------------------------------------------------------------

    pub(crate) fn binary(&self, a: &Value, op: BinOp, b: &Value) -> R<Value> {
        use Value::*;
        // Bools count as 0/1 in arithmetic.
        let a = &match a {
            Bool(x) => Int(*x as i64),
            other => other.clone(),
        };
        let b = &match b {
            Bool(x) => Int(*x as i64),
            other => other.clone(),
        };
        let overflow = || self.err("OverflowError", "number too large");
        Ok(match (a, op, b) {
            (Int(x), BinOp::Add, Int(y)) => Int(x.checked_add(*y).ok_or_else(overflow)?),
            (Int(x), BinOp::Sub, Int(y)) => Int(x.checked_sub(*y).ok_or_else(overflow)?),
            (Int(x), BinOp::Mul, Int(y)) => Int(x.checked_mul(*y).ok_or_else(overflow)?),
            (Int(x), BinOp::FloorDiv, Int(y)) => {
                if *y == 0 {
                    return Err(self.err("ZeroDivisionError", "integer division by zero"));
                }
                Int(x.div_euclid(*y) - if (x.rem_euclid(*y) != 0) && (*y < 0) { 1 } else { 0 })
            }
            (Int(x), BinOp::Mod, Int(y)) => {
                if *y == 0 {
                    return Err(self.err("ZeroDivisionError", "integer modulo by zero"));
                }
                let r = x % y;
                Int(if r != 0 && ((r < 0) != (*y < 0)) { r + y } else { r })
            }
            (Int(x), BinOp::Pow, Int(y)) if *y >= 0 => match u32::try_from(*y).ok().and_then(|e| x.checked_pow(e)) {
                Some(v) => Int(v),
                Option::None => Float(libm::pow(*x as f64, *y as f64)),
            },
            (Str(x), BinOp::Add, Str(y)) => {
                let mut s = String::from(&**x);
                s.push_str(y);
                Value::str(&s)
            }
            (Str(s), BinOp::Mul, Int(n)) | (Int(n), BinOp::Mul, Str(s)) => {
                let n = (*n).max(0) as usize;
                if s.len() * n > 10_000_000 {
                    return Err(self.err("MemoryError", "string too large"));
                }
                Value::str(&s.repeat(n))
            }
            (List(x), BinOp::Add, List(y)) => {
                let mut v = x.borrow().clone();
                v.extend(y.borrow().iter().cloned());
                Value::list(v)
            }
            (List(l), BinOp::Mul, Int(n)) | (Int(n), BinOp::Mul, List(l)) => {
                let items = l.borrow();
                let n = (*n).max(0) as usize;
                if items.len() * n > 10_000_000 {
                    return Err(self.err("MemoryError", "list too large"));
                }
                let mut v = Vec::with_capacity(items.len() * n);
                for _ in 0..n {
                    v.extend(items.iter().cloned());
                }
                Value::list(v)
            }
            (Str(_), BinOp::Mod, _) => return Err(self.err("TypeError", "'%' string formatting is not supported; use f-strings")),
            _ => {
                let (Some(x), Some(y)) = (number(a), number(b)) else {
                    return Err(self.err(
                        "TypeError",
                        &format!("unsupported operand types for {}: '{}' and '{}'", op_symbol(op), a.type_name(), b.type_name()),
                    ));
                };
                match op {
                    BinOp::Add => Float(x + y),
                    BinOp::Sub => Float(x - y),
                    BinOp::Mul => Float(x * y),
                    BinOp::Div => {
                        if y == 0.0 {
                            return Err(self.err("ZeroDivisionError", "division by zero"));
                        }
                        Float(x / y)
                    }
                    BinOp::FloorDiv => {
                        if y == 0.0 {
                            return Err(self.err("ZeroDivisionError", "float floor division by zero"));
                        }
                        Float(libm::floor(x / y))
                    }
                    BinOp::Mod => {
                        if y == 0.0 {
                            return Err(self.err("ZeroDivisionError", "float modulo"));
                        }
                        Float(x - y * libm::floor(x / y))
                    }
                    BinOp::Pow => Float(libm::pow(x, y)),
                }
            }
        })
    }

    pub(crate) fn compare_op(&self, a: &Value, op: CmpOp, b: &Value) -> R<bool> {
        let ord = || compare(a, b).ok_or_else(|| self.err("TypeError", &format!("can't compare '{}' with '{}'", a.type_name(), b.type_name())));
        Ok(match op {
            CmpOp::Eq => equal(a, b),
            CmpOp::Ne => !equal(a, b),
            CmpOp::Lt => ord()? == Ordering::Less,
            CmpOp::Le => ord()? != Ordering::Greater,
            CmpOp::Gt => ord()? == Ordering::Greater,
            CmpOp::Ge => ord()? != Ordering::Less,
            CmpOp::In | CmpOp::NotIn => {
                let found = match b {
                    Value::Str(s) => match a {
                        Value::Str(needle) => s.contains(&**needle),
                        _ => return Err(self.err("TypeError", "'in <string>' needs a string on the left")),
                    },
                    Value::List(l) => l.borrow().iter().any(|v| equal(v, a)),
                    Value::Dict(d) => a.to_key().is_some_and(|k| d.borrow().contains_key(&k)),
                    other => return Err(self.err("TypeError", &format!("'in' doesn't work on {}", other.type_name()))),
                };
                if op == CmpOp::In { found } else { !found }
            }
            CmpOp::Is | CmpOp::IsNot => {
                let same = match (a, b) {
                    (Value::None, Value::None) => true,
                    (Value::List(x), Value::List(y)) => Rc::ptr_eq(x, y),
                    (Value::Dict(x), Value::Dict(y)) => Rc::ptr_eq(x, y),
                    (Value::Bool(x), Value::Bool(y)) => x == y,
                    _ => false,
                };
                if op == CmpOp::Is { same } else { !same }
            }
        })
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    pub(crate) fn int_arg(&self, v: &Value, func: &str) -> R<i64> {
        match v {
            Value::Int(i) => Ok(*i),
            Value::Bool(b) => Ok(*b as i64),
            other => Err(self.err("TypeError", &format!("{func}() needs a whole number, got {}", other.type_name()))),
        }
    }

    pub(crate) fn list_index(&self, i: &Value, len: usize) -> R<usize> {
        let i = self.int_arg(i, "index")?;
        let at = if i < 0 { len as i64 + i } else { i };
        if at < 0 || at >= len as i64 {
            return Err(self.err("IndexError", "index out of range"));
        }
        Ok(at as usize)
    }

    pub(crate) fn index(&self, obj: &Value, i: &Value) -> R<Value> {
        match obj {
            Value::List(l) => {
                let l = l.borrow();
                Ok(l[self.list_index(i, l.len())?].clone())
            }
            Value::Str(s) => {
                let chars: Vec<char> = s.chars().collect();
                let c = chars[self.list_index(i, chars.len())?];
                Ok(Value::str(c.encode_utf8(&mut [0; 4])))
            }
            Value::Dict(d) => {
                let k = i.to_key().ok_or_else(|| self.err("TypeError", "dict keys must be numbers or strings"))?;
                d.borrow().get(&k).cloned().ok_or_else(|| self.err("KeyError", &i.repr()))
            }
            other => Err(self.err("TypeError", &format!("'{}' can't be indexed", other.type_name()))),
        }
    }

    pub(crate) fn slice(&self, obj: &Value, start: Option<Value>, end: Option<Value>) -> R<Value> {
        let bounds = |len: usize| -> R<(usize, usize)> {
            let fix = |v: Option<Value>, default: i64| -> R<usize> {
                let i = match v {
                    None | Some(Value::None) => default,
                    Some(v) => self.int_arg(&v, "slice")?,
                };
                let i = if i < 0 { len as i64 + i } else { i };
                Ok(i.clamp(0, len as i64) as usize)
            };
            let s = fix(start.clone(), 0)?;
            let e = fix(end.clone(), len as i64)?;
            Ok((s, e.max(s)))
        };
        match obj {
            Value::List(l) => {
                let l = l.borrow();
                let (s, e) = bounds(l.len())?;
                Ok(Value::list(l[s..e].to_vec()))
            }
            Value::Str(st) => {
                let chars: Vec<char> = st.chars().collect();
                let (s, e) = bounds(chars.len())?;
                Ok(Value::str(&chars[s..e].iter().collect::<String>()))
            }
            other => Err(self.err("TypeError", &format!("'{}' can't be sliced", other.type_name()))),
        }
    }

    /// The items of a list, string (characters) or dict (keys).
    pub(crate) fn iterate(&self, v: &Value) -> R<Vec<Value>> {
        match v {
            Value::List(l) => Ok(l.borrow().clone()),
            Value::Str(s) => Ok(s.chars().map(|c| Value::str(c.encode_utf8(&mut [0; 4]))).collect()),
            Value::Dict(d) => Ok(d.borrow().keys().map(|k| k.to_value()).collect()),
            Value::File(f) => {
                // `for line in f`: the remaining lines, each ending in "\n"
                let mut f = f.borrow_mut();
                let rest = String::from(&f.text[f.pos..]);
                f.pos = f.text.len();
                Ok(rest.split_inclusive('\n').map(Value::str).collect())
            }
            other => Err(self.err("TypeError", &format!("'{}' is not iterable", other.type_name()))),
        }
    }

    fn sort(&mut self, items: Vec<Value>, key: Option<Value>, reverse: bool) -> R<Vec<Value>> {
        let keys: Vec<Value> = match &key {
            Some(f) if !matches!(f, Value::None) => items.iter().map(|i| self.call(f, alloc::vec![i.clone()], Vec::new())).collect::<R<_>>()?,
            _ => items.clone(),
        };
        let mut order: Vec<usize> = (0..items.len()).collect();
        let mut failed = false;
        order.sort_by(|&a, &b| {
            compare(&keys[a], &keys[b]).unwrap_or_else(|| {
                failed = true;
                Ordering::Equal
            })
        });
        if failed {
            return Err(self.err("TypeError", "can't compare these values for sorting"));
        }
        if reverse {
            order.reverse();
        }
        Ok(order.into_iter().map(|i| items[i].clone()).collect())
    }

    /// Format a value for an f-string field: `{x:.2f}`, `{name:>10}`, `{n:5d}`.
    pub(crate) fn format_value(&self, v: &Value, spec: &str) -> R<String> {
        if spec.is_empty() {
            return Ok(v.display());
        }
        let mut chars = spec.chars().peekable();
        let mut fill = ' ';
        let mut align = None;
        let spec_chars: Vec<char> = spec.chars().collect();
        if spec_chars.len() >= 2 && matches!(spec_chars[1], '<' | '>' | '^') {
            fill = spec_chars[0];
            align = Some(spec_chars[1]);
            chars.next();
            chars.next();
        } else if matches!(spec_chars.first(), Some('<' | '>' | '^')) {
            align = chars.next();
        }
        let mut zero = false;
        if chars.peek() == Some(&'0') {
            zero = true;
            chars.next();
        }
        let mut width = 0usize;
        while let Some(c) = chars.peek().filter(|c| c.is_ascii_digit()) {
            width = width * 10 + c.to_digit(10).unwrap() as usize;
            chars.next();
        }
        let mut thousands = false;
        if chars.peek() == Some(&',') {
            thousands = true;
            chars.next();
        }
        let mut precision = None;
        if chars.peek() == Some(&'.') {
            chars.next();
            let mut p = 0;
            while let Some(c) = chars.peek().filter(|c| c.is_ascii_digit()) {
                p = p * 10 + c.to_digit(10).unwrap() as usize;
                chars.next();
            }
            precision = Some(p);
        }
        let kind = chars.next();
        let text = match kind {
            Some('f') | Some('F') | Some('%') => {
                let mut x = number(v).ok_or_else(|| self.err("ValueError", "format code 'f' needs a number"))?;
                if kind == Some('%') {
                    x *= 100.0;
                }
                let mut s = format!("{:.*}", precision.unwrap_or(6), x);
                if thousands {
                    s = add_thousands(&s);
                }
                if kind == Some('%') {
                    s.push('%');
                }
                s
            }
            Some('d') => match v {
                Value::Int(i) => if thousands { add_thousands(&format!("{i}")) } else { format!("{i}") },
                Value::Bool(b) => format!("{}", *b as i64),
                _ => return Err(self.err("ValueError", "format code 'd' needs a whole number")),
            },
            Some('e') => format!("{:.*e}", precision.unwrap_or(6), number(v).unwrap_or(0.0)),
            Some('s') | None => {
                let s = match v {
                    Value::Float(f) if precision.is_some() => format!("{:.*}", precision.unwrap(), f),
                    Value::Int(i) if thousands => add_thousands(&format!("{i}")),
                    Value::Float(f) if thousands => add_thousands(&format_float(*f)),
                    _ => v.display(),
                };
                match (v, precision) {
                    (Value::Str(_), Some(p)) => s.chars().take(p).collect(),
                    _ => s,
                }
            }
            Some(other) => return Err(self.err("ValueError", &format!("unsupported format code '{other}'"))),
        };
        let numeric = matches!(v, Value::Int(_) | Value::Float(_));
        let align = align.unwrap_or(if numeric { '>' } else { '<' });
        if zero && numeric && align == '>' {
            return Ok(pad(&text, width, '0', '>'));
        }
        Ok(pad(&text, width, fill, align))
    }
}

fn pad(s: &str, width: usize, fill: char, align: char) -> String {
    let len = s.chars().count();
    if len >= width {
        return s.into();
    }
    let gap = width - len;
    let (left, right) = match align {
        '<' => (0, gap),
        '^' => (gap / 2, gap - gap / 2),
        _ => (gap, 0),
    };
    let mut out = String::new();
    out.extend(core::iter::repeat_n(fill, left));
    out.push_str(s);
    out.extend(core::iter::repeat_n(fill, right));
    out
}

fn add_thousands(s: &str) -> String {
    let (sign, rest) = if let Some(r) = s.strip_prefix('-') { ("-", r) } else { ("", s) };
    let (int, frac) = rest.split_once('.').map(|(a, b)| (a, Some(b))).unwrap_or((rest, None));
    let mut out = String::new();
    for (i, c) in int.chars().enumerate() {
        if i > 0 && (int.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    let mut r = String::from(sign);
    r.push_str(&out);
    if let Some(f) = frac {
        r.push('.');
        r.push_str(f);
    }
    r
}

fn round_half_even(x: f64) -> f64 {
    let r = libm::round(x);
    if (x - libm::trunc(x)).abs() == 0.5 && r % 2.0 != 0.0 { r - x.signum() } else { r }
}

fn op_symbol(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::FloorDiv => "//",
        BinOp::Mod => "%",
        BinOp::Pow => "**",
    }
}

pub(crate) fn is_exception(name: &str) -> bool {
    matches!(
        name,
        "Exception" | "ValueError" | "TypeError" | "ZeroDivisionError" | "IndexError" | "KeyError" | "RuntimeError" | "NameError" | "KeyboardInterrupt"
            | "OSError" | "IOError" | "FileNotFoundError" | "FileExistsError" | "IsADirectoryError" | "NotADirectoryError" | "PermissionError"
    )
}

/// Does an `except` clause listing `kinds` catch an exception of `kind`?
pub(crate) fn catches(kinds: &[Name], kind: &str) -> bool {
    if kinds.is_empty() {
        return kind != "KeyboardInterrupt";
    }
    kinds.iter().any(|k| {
        let k: &str = k;
        k == kind
            || (k == "Exception" && kind != "KeyboardInterrupt")
            || (k == "ArithmeticError" && matches!(kind, "ZeroDivisionError" | "OverflowError"))
            || (k == "LookupError" && matches!(kind, "IndexError" | "KeyError"))
            || (matches!(k, "OSError" | "IOError" | "EnvironmentError")
                && matches!(kind, "OSError" | "FileNotFoundError" | "FileExistsError" | "IsADirectoryError" | "NotADirectoryError" | "PermissionError"))
    })
}
