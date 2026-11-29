//! The bytecode machine: runs compiled code (bytecode.rs).
//!
//! A small "virtual CPU" with a stack. Each instruction pops its inputs
//! from the stack and pushes its result:
//!
//! ```text
//! x = x + 1    →   LoadLocal 0   stack: [x]
//!                  Int 1         stack: [x, 1]
//!                  Binary Add    stack: [x+1]
//!                  StoreLocal 0  stack: []
//! ```
//!
//! The work itself (adding, comparing, calling built-ins and methods,
//! formatting) is done by the same code the tree-walking interpreter uses,
//! so both give exactly the same results. What's faster: function
//! variables live in numbered slots instead of a table searched by name,
//! and the program isn't re-read as a tree for every step.

use crate::ast::{Name, UnOp};
use crate::bytecode::{Code, Op};
use crate::interp::{Interp, catches, is_exception};
use crate::value::{FileState, Value};
use crate::{Error, ErrorKind};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cell::RefCell;

type R<T> = Result<T, Error>;
type File = Rc<RefCell<FileState>>;

/// A `for` loop in progress.
enum Iteration {
    Range { next: i64, stop: i64, step: i64 },
    Items { items: Vec<Value>, pos: usize },
}

/// A `try` (or `with`) in progress: where errors go, and how big the
/// stacks were when it started (so they can be put back).
struct TryBlock {
    handler: usize,
    /// `with` cleanup: catches every error, even "stopped".
    cleanup: bool,
    stack: usize,
    iters: usize,
    handling: usize,
}

/// One running piece of code (the program or a function call).
struct VmFrame {
    slots: Vec<Option<Value>>,
    stack: Vec<Value>,
    iters: Vec<Iteration>,
    tries: Vec<TryBlock>,
    /// Files of `with` items (None for items that aren't files).
    withs: Vec<Option<File>>,
    /// What `self.handling` was before each except block we're inside.
    handling_saved: Vec<Option<(Rc<str>, Rc<str>)>>,
    /// The error a try caught (for except matching / `as e` / re-raising).
    caught: Option<Error>,
}

impl Interp<'_> {
    /// Run a compiled program (like `run` for a syntax tree).
    pub fn run_code(&mut self, code: &Rc<Code>) -> R<()> {
        self.globals.insert(Rc::from("__name__"), Value::str("__main__"));
        let result = self.exec(code, Vec::new());
        // Like Python at exit: write any files the program left open.
        let files = core::mem::take(&mut self.open_files);
        for f in files {
            let _ = self.close_file(&f);
        }
        result.map(|_| ())
    }

    /// Call a compiled function.
    pub(crate) fn call_code(&mut self, f: &Rc<Code>, args: Vec<Value>, kwargs: Vec<(Name, Value)>) -> R<Value> {
        if self.depth >= crate::interp::MAX_DEPTH {
            return Err(self.err("RecursionError", "too many nested function calls"));
        }
        if args.len() > f.params.len() {
            return Err(self.err("TypeError", &format!("{}() takes {} arguments but {} were given", f.name, f.params.len(), args.len())));
        }
        let mut slots = alloc::vec![None; f.slots.len()];
        let first_default = f.params.len() - f.defaults.len();
        let mut args = args.into_iter();
        for (i, p) in f.params.iter().enumerate() {
            let v = if let Some(a) = args.next() {
                a
            } else if let Some((_, v)) = kwargs.iter().find(|(k, _)| k == p) {
                v.clone()
            } else if i >= first_default {
                self.exec(&f.defaults[i - first_default], Vec::new())?
            } else {
                return Err(self.err("TypeError", &format!("{}() missing argument '{p}'", f.name)));
            };
            slots[i] = Some(v);
        }
        if let Some((k, _)) = kwargs.iter().find(|(k, _)| !f.params.contains(k)) {
            return Err(self.err("TypeError", &format!("{}() got an unexpected argument '{k}'", f.name)));
        }
        let saved_line = self.line;
        self.depth += 1;
        let result = self.exec(f, slots);
        self.depth -= 1;
        self.line = saved_line;
        result
    }

    /// Run code until it returns. Errors go to the innermost try that
    /// catches them; with none left, they leave the function.
    fn exec(&mut self, code: &Rc<Code>, slots: Vec<Option<Value>>) -> R<Value> {
        let mut f = VmFrame {
            slots,
            stack: Vec::with_capacity(16),
            iters: Vec::new(),
            tries: Vec::new(),
            withs: Vec::new(),
            handling_saved: Vec::new(),
            caught: None,
        };
        let mut pc = 0usize;
        loop {
            let Some(op) = code.ops.get(pc) else {
                return Err(self.err("RuntimeError", "bytecode ran past its end"));
            };
            pc += 1;
            match self.op(code, &mut f, op, &mut pc) {
                Ok(None) => {}
                Ok(Some(v)) => {
                    self.leave(&mut f)?;
                    return Ok(v);
                }
                Err(e) => {
                    // Find a try that takes this error.
                    let catcher = loop {
                        match f.tries.pop() {
                            None => break None,
                            Some(t) if t.cleanup || matches!(e.kind, ErrorKind::Runtime(_)) => break Some(t),
                            Some(_) => {}
                        }
                    };
                    let Some(t) = catcher else {
                        let _ = self.leave(&mut f);
                        return Err(e);
                    };
                    f.stack.truncate(t.stack);
                    f.iters.truncate(t.iters);
                    while f.handling_saved.len() > t.handling {
                        self.handling = f.handling_saved.pop().flatten();
                    }
                    f.caught = Some(e);
                    pc = t.handler;
                }
            }
        }
    }

    /// Leaving a function: close its `with` files, restore the error being handled.
    fn leave(&mut self, f: &mut VmFrame) -> R<()> {
        while let Some(h) = f.handling_saved.pop() {
            self.handling = h;
        }
        let mut result = Ok(());
        while let Some(w) = f.withs.pop() {
            if let Some(file) = w {
                if let Err(e) = self.close_file(&file) {
                    result = Err(e);
                }
            }
        }
        result
    }

    fn pop(&self, f: &mut VmFrame) -> R<Value> {
        f.stack.pop().ok_or_else(|| self.err("RuntimeError", "bytecode error: empty stack"))
    }

    fn pop_n(&self, f: &mut VmFrame, n: usize) -> R<Vec<Value>> {
        if f.stack.len() < n {
            return Err(self.err("RuntimeError", "bytecode error: empty stack"));
        }
        Ok(f.stack.split_off(f.stack.len() - n))
    }

    /// Keyword arguments: their names, values from the stack.
    fn pop_kwargs(&self, f: &mut VmFrame, names: &[Name]) -> R<Vec<(Name, Value)>> {
        let values = self.pop_n(f, names.len())?;
        Ok(names.iter().cloned().zip(values).collect())
    }

    /// Do one instruction. Some(value) = the code returned.
    fn op(&mut self, code: &Rc<Code>, f: &mut VmFrame, op: &Op, pc: &mut usize) -> R<Option<Value>> {
        match op {
            Op::Line(n) => {
                self.line = *n;
                self.step()?;
            }
            Op::PushNone => f.stack.push(Value::None),
            Op::PushTrue => f.stack.push(Value::Bool(true)),
            Op::PushFalse => f.stack.push(Value::Bool(false)),
            Op::Int(i) => f.stack.push(Value::Int(*i)),
            Op::Float(x) => f.stack.push(Value::Float(*x)),
            Op::Str(s) => f.stack.push(Value::Str(s.clone())),
            Op::LoadLocal(i) => {
                let v = match &f.slots[*i as usize] {
                    Some(v) => v.clone(),
                    // Not set yet in this function: the program-level one (like the interpreter).
                    None => self.lookup(&code.slots[*i as usize], &None)?,
                };
                f.stack.push(v);
            }
            Op::StoreLocal(i) => {
                let v = self.pop(f)?;
                f.slots[*i as usize] = Some(v);
            }
            Op::LoadName(n) => {
                let v = self.lookup(n, &None)?;
                f.stack.push(v);
            }
            Op::StoreName(n) => {
                let v = self.pop(f)?;
                self.globals.insert(n.clone(), v);
            }
            Op::Pop => {
                self.pop(f)?;
            }
            Op::Dup => {
                let v = f.stack.last().cloned().ok_or_else(|| self.err("RuntimeError", "bytecode error: empty stack"))?;
                f.stack.push(v);
            }
            Op::Dup2 => {
                let two = self.pop_n(f, 2)?;
                f.stack.extend(two.iter().cloned());
                f.stack.extend(two);
            }
            Op::Rot3 => {
                let mut three = self.pop_n(f, 3)?;
                let top = three.pop().unwrap();
                f.stack.push(top);
                f.stack.extend(three);
            }
            Op::BuildList(n) => {
                let items = self.pop_n(f, *n as usize)?;
                f.stack.push(Value::list(items));
            }
            Op::BuildDict(n) => {
                let items = self.pop_n(f, 2 * *n as usize)?;
                let mut d = BTreeMap::new();
                let mut it = items.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    let key = k.to_key().ok_or_else(|| self.err("TypeError", "dict keys must be numbers or strings"))?;
                    d.insert(key, v);
                }
                f.stack.push(Value::Dict(Rc::new(RefCell::new(d))));
            }
            Op::BuildStr(n) => {
                let parts = self.pop_n(f, *n as usize)?;
                let mut out = String::new();
                for p in parts {
                    match p {
                        Value::Str(s) => out.push_str(&s),
                        other => out.push_str(&other.display()),
                    }
                }
                f.stack.push(Value::str(&out));
            }
            Op::Format(spec) => {
                let v = self.pop(f)?;
                let s = self.format_value(&v, spec.as_deref().unwrap_or(""))?;
                f.stack.push(Value::str(&s));
            }
            Op::Unary(u) => {
                let v = self.pop(f)?;
                let r = match (u, &v) {
                    (UnOp::Neg, Value::Int(i)) => Value::Int(i.checked_neg().ok_or_else(|| self.err("OverflowError", "number too large"))?),
                    (UnOp::Neg, Value::Float(x)) => Value::Float(-x),
                    (UnOp::Neg, Value::Bool(b)) => Value::Int(-(*b as i64)),
                    (UnOp::Pos, Value::Int(_) | Value::Float(_)) => v,
                    _ => return Err(self.err("TypeError", &format!("bad operand for unary minus/plus: {}", v.type_name()))),
                };
                f.stack.push(r);
            }
            Op::Binary(b) => {
                let y = self.pop(f)?;
                let x = self.pop(f)?;
                // Fast path: whole numbers, no overflow, no division by zero.
                // Everything else (and every error) goes the shared way.
                let fast = match (&x, &y) {
                    (Value::Int(a), Value::Int(c)) => int_op(*a, *b, *c),
                    _ => None,
                };
                let r = match fast {
                    Some(v) => Value::Int(v),
                    None => self.binary(&x, *b, &y)?,
                };
                f.stack.push(r);
            }
            Op::Not => {
                let v = self.pop(f)?;
                f.stack.push(Value::Bool(!v.truthy()));
            }
            Op::Compare(c) => {
                let y = self.pop(f)?;
                let x = self.pop(f)?;
                let r = match (&x, &y) {
                    (Value::Int(a), Value::Int(b)) if let Some(r) = int_compare(*a, *c, *b) => r,
                    _ => self.compare_op(&x, *c, &y)?,
                };
                f.stack.push(Value::Bool(r));
            }
            Op::CompareChain(c, to) => {
                let y = self.pop(f)?;
                let x = self.pop(f)?;
                if self.compare_op(&x, *c, &y)? {
                    f.stack.push(y);
                } else {
                    f.stack.push(Value::Bool(false));
                    *pc = *to as usize;
                }
            }
            Op::Jump(to) => *pc = *to as usize,
            Op::PopJumpIfFalse(to) => {
                if !self.pop(f)?.truthy() {
                    *pc = *to as usize;
                }
            }
            Op::JumpIfFalseOrPop(to) | Op::JumpIfTrueOrPop(to) => {
                let truthy = f.stack.last().ok_or_else(|| self.err("RuntimeError", "bytecode error: empty stack"))?.truthy();
                if truthy == matches!(op, Op::JumpIfTrueOrPop(_)) {
                    *pc = *to as usize;
                } else {
                    f.stack.pop();
                }
            }
            Op::Call(n, names) => {
                let kwargs = self.pop_kwargs(f, names)?;
                let args = self.pop_n(f, *n as usize)?;
                let callee = self.pop(f)?;
                let r = self.call(&callee, args, kwargs)?;
                f.stack.push(r);
            }
            Op::CallMethod(method, n, names) => {
                let kwargs = self.pop_kwargs(f, names)?;
                let args = self.pop_n(f, *n as usize)?;
                let obj = self.pop(f)?;
                let r = match obj {
                    Value::Lib(m) => self.library(m, method, args, kwargs)?,
                    Value::Module(m) => self.host.call(&m, method, &args).map_err(|msg| self.host_error(&msg))?,
                    o => self.method(&o, method, args, kwargs)?,
                };
                f.stack.push(r);
            }
            Op::Attr(name) => {
                let o = self.pop(f)?;
                let v = match o {
                    Value::Lib(m) => crate::library::member(m, name)
                        .ok_or_else(|| self.err("AttributeError", &format!("module '{m}' has no attribute '{name}'")))?,
                    o => {
                        return Err(self.err(
                            "AttributeError",
                            &format!("'{}' has no attribute '{name}' (only method calls are supported)", o.type_name()),
                        ));
                    }
                };
                f.stack.push(v);
            }
            Op::Index => {
                let i = self.pop(f)?;
                let o = self.pop(f)?;
                let r = self.index(&o, &i)?;
                f.stack.push(r);
            }
            Op::Slice(has_start, has_end) => {
                let end = if *has_end { Some(self.pop(f)?) } else { None };
                let start = if *has_start { Some(self.pop(f)?) } else { None };
                let o = self.pop(f)?;
                let r = self.slice(&o, start, end)?;
                f.stack.push(r);
            }
            Op::StoreIndex => {
                let i = self.pop(f)?;
                let o = self.pop(f)?;
                let v = self.pop(f)?;
                self.store_item(&o, &i, v)?;
            }
            Op::Unpack(n) => {
                let v = self.pop(f)?;
                let items = self.iterate(&v)?;
                if items.len() != *n as usize {
                    return Err(self.err("ValueError", &format!("expected {n} values to unpack, got {}", items.len())));
                }
                f.stack.extend(items.into_iter().rev());
            }
            Op::GetIter => {
                let v = self.pop(f)?;
                let items = self.iterate(&v)?;
                f.iters.push(Iteration::Items { items, pos: 0 });
            }
            Op::RangeIter(n) => {
                let args = self.pop_n(f, *n as usize)?;
                f.iters.push(self.range_iteration(args)?);
            }
            Op::ForIter(to) => {
                self.step()?;
                let next = match f.iters.last_mut() {
                    Some(Iteration::Range { next, stop, step }) => {
                        let i = *next;
                        if (*step > 0 && i < *stop) || (*step < 0 && i > *stop) {
                            *next += *step;
                            Some(Value::Int(i))
                        } else {
                            None
                        }
                    }
                    Some(Iteration::Items { items, pos }) => {
                        let item = items.get(*pos).cloned();
                        *pos += 1;
                        item
                    }
                    None => return Err(self.err("RuntimeError", "bytecode error: no loop")),
                };
                match next {
                    Some(v) => f.stack.push(v),
                    None => {
                        f.iters.pop();
                        *pc = *to as usize;
                    }
                }
            }
            Op::PopIter => {
                f.iters.pop();
            }
            Op::ListAppend => {
                let v = self.pop(f)?;
                match f.stack.last() {
                    Some(Value::List(l)) => l.borrow_mut().push(v),
                    _ => return Err(self.err("RuntimeError", "bytecode error: no list to append to")),
                }
            }
            Op::MakeFunction(i) => f.stack.push(Value::Code(code.children[*i as usize].clone())),
            Op::Return => return Ok(Some(self.pop(f)?)),
            Op::BreakOutside => {
                // In a function the interpreter just returns; in the program it's an error.
                if code.is_function {
                    return Ok(Some(Value::None));
                }
                return Err(self.err("SyntaxError", "'break' or 'continue' outside a loop"));
            }
            Op::SetupTry(to) | Op::SetupCleanup(to) => f.tries.push(TryBlock {
                handler: *to as usize,
                cleanup: matches!(op, Op::SetupCleanup(_)),
                stack: f.stack.len(),
                iters: f.iters.len(),
                handling: f.handling_saved.len(),
            }),
            Op::PopTry => {
                f.tries.pop();
            }
            Op::MatchExcept(kinds, next) => {
                let matched = match f.caught.as_ref().map(|e| &e.kind) {
                    Some(ErrorKind::Runtime(kind)) => catches(kinds, kind),
                    _ => false,
                };
                if !matched {
                    *pc = *next as usize;
                }
            }
            Op::LoadExc => {
                let (kind, msg) = caught_pair(f);
                f.stack.push(Value::Exception(Rc::new((kind, msg))));
            }
            Op::BeginHandler => {
                let pair = caught_pair(f);
                f.handling_saved.push(self.handling.replace(pair));
            }
            Op::EndHandler => {
                self.handling = f.handling_saved.pop().flatten();
            }
            Op::Reraise => {
                return Err(f.caught.take().unwrap_or_else(|| self.err("RuntimeError", "no exception to re-raise")));
            }
            Op::WithEnter => {
                let v = self.pop(f)?;
                f.withs.push(if let Value::File(file) = &v { Some(file.clone()) } else { None });
                f.stack.push(v);
            }
            Op::WithExit(n) => {
                for _ in 0..*n {
                    if let Some(Some(file)) = f.withs.pop() {
                        self.close_file(&file)?;
                    }
                }
            }
            Op::Import(module) => {
                let v = if &**module == crate::SCREEN && self.allowed(module) {
                    Value::Module(module.clone())
                } else {
                    let m = crate::library::module(module).ok_or_else(|| self.err("ImportError", &format!("no module named '{module}'")))?;
                    Value::Lib(m)
                };
                f.stack.push(v);
            }
            Op::ImportFrom(module, name) => {
                let v = self.import_value(module, name)?;
                f.stack.push(v);
            }
            Op::ImportStar(module) => {
                for (name, value) in crate::library::star_members(module) {
                    self.globals.insert(name, value);
                }
            }
            Op::Raise => {
                let (kind, msg) = match self.pop(f)? {
                    Value::Exception(e) => (e.0.clone(), e.1.clone()),
                    Value::Builtin(name) if is_exception(name) => (Rc::from(name), Rc::from("")),
                    other => return Err(self.err("TypeError", &format!("can't raise a {}", other.type_name()))),
                };
                return Err(Error { kind: ErrorKind::Runtime(kind), line: self.line, message: msg.to_string() });
            }
            Op::RaiseCurrent => {
                let (kind, msg) = self.handling.clone().ok_or_else(|| self.err("RuntimeError", "no exception to re-raise"))?;
                return Err(Error { kind: ErrorKind::Runtime(kind), line: self.line, message: msg.to_string() });
            }
        }
        Ok(None)
    }

    /// `for i in range(...)`: counts without a list — unless the program
    /// has its own `range`, which is then called like any function.
    fn range_iteration(&mut self, args: Vec<Value>) -> R<Iteration> {
        if self.globals.contains_key("range") {
            let range = self.lookup(&Rc::from("range"), &None)?;
            let v = self.call(&range, args, Vec::new())?;
            return Ok(Iteration::Items { items: self.iterate(&v)?, pos: 0 });
        }
        let mut nums = Vec::new();
        for a in &args {
            nums.push(self.int_arg(a, "range")?);
        }
        let (next, stop, step) = match nums.as_slice() {
            [stop] => (0, *stop, 1),
            [start, stop] => (*start, *stop, 1),
            [start, stop, step] if *step != 0 => (*start, *stop, *step),
            [_, _, _] => return Err(self.err("ValueError", "range() step must not be zero")),
            _ => return Err(self.err("TypeError", "range() takes 1 to 3 numbers")),
        };
        Ok(Iteration::Range { next, stop, step })
    }

    /// `obj[i] = v`
    fn store_item(&mut self, o: &Value, i: &Value, v: Value) -> R<()> {
        match o {
            Value::List(l) => {
                let mut l = l.borrow_mut();
                let at = self.list_index(i, l.len())?;
                l[at] = v;
            }
            Value::Dict(d) => {
                let k = i.to_key().ok_or_else(|| self.err("TypeError", "dict keys must be numbers or strings"))?;
                d.borrow_mut().insert(k, v);
            }
            other => return Err(self.err("TypeError", &format!("can't assign items of a {}", other.type_name()))),
        }
        Ok(())
    }
}

/// `a op b` for whole numbers, the same way the interpreter does it; None
/// when the shared code must handle it (overflow, division by zero, `/`, `**`).
#[inline]
fn int_op(a: i64, op: crate::ast::BinOp, b: i64) -> Option<i64> {
    use crate::ast::BinOp::*;
    match op {
        Add => a.checked_add(b),
        Sub => a.checked_sub(b),
        Mul => a.checked_mul(b),
        Mod if b != 0 => {
            let r = a % b;
            Some(if r != 0 && ((r < 0) != (b < 0)) { r + b } else { r })
        }
        FloorDiv if b != 0 && !(a == i64::MIN && b == -1) => Some(a.div_euclid(b) - if (a.rem_euclid(b) != 0) && (b < 0) { 1 } else { 0 }),
        _ => None,
    }
}

#[inline]
fn int_compare(a: i64, op: crate::ast::CmpOp, b: i64) -> Option<bool> {
    use crate::ast::CmpOp::*;
    Some(match op {
        Eq => a == b,
        Ne => a != b,
        Lt => a < b,
        Le => a <= b,
        Gt => a > b,
        Ge => a >= b,
        _ => return None,
    })
}

/// The caught error as (kind, message).
fn caught_pair(f: &VmFrame) -> (Rc<str>, Rc<str>) {
    match &f.caught {
        Some(Error { kind: ErrorKind::Runtime(k), message, .. }) => (k.clone(), Rc::from(message.as_str())),
        _ => (Rc::from("RuntimeError"), Rc::from("")),
    }
}
