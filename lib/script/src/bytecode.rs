//! Bytecode: a program turned into a list of simple instructions.
//!
//! The tree-walking interpreter (interp.rs) looks at the syntax tree again
//! for every step, and finds every variable by its name. The compiler below
//! does that work ONCE:
//!   - each function's variables get numbered "slots" (`score` → slot 0),
//!     so reading one is a single step instead of a search by name;
//!   - `if`, loops and `and`/`or` become plain jumps;
//!   - the result is a flat list of instructions for a small "virtual CPU"
//!     with a stack (vm.rs):  `x = x + 1`  →  LoadLocal 0, Int 1, Add, StoreLocal 0
//!
//! The instructions can be saved (`encode`) — SeedOS keeps them in the AEX
//! file's CODE section, with a fingerprint of the SOURCE they came from, so
//! a program is compiled once and recompiled only when its source changes.
//! `decode` checks everything it reads (jump targets, slot numbers...), so a
//! damaged CODE section is rejected instead of misbehaving.
//!
//! Python is still the program: the AI reads and edits SOURCE; this is only
//! a faster way to run it. Anything the compiler doesn't handle yet
//! (`Unsupported`) simply runs on the tree-walking interpreter instead.

use crate::Error;
use crate::ast::*;
use alloc::collections::BTreeSet;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

/// Bump when the instructions change: older saved bytecode is then
/// recompiled automatically.
pub const FORMAT_VERSION: u8 = 1;
const MAGIC: &[u8; 4] = b"SBC\0";

/// One instruction. Values move through a stack: instructions pop their
/// inputs from it and push their result.
#[derive(Clone, Debug)]
pub enum Op {
    /// A new statement starts on this line (also counts a step, so endless
    /// loops are caught and Ctrl-C works).
    Line(u32),
    PushNone,
    PushTrue,
    PushFalse,
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    /// Function variables, by slot number.
    LoadLocal(u32),
    StoreLocal(u32),
    /// Program-level variables, built-ins and modules, by name.
    LoadName(Name),
    StoreName(Name),
    Pop,
    Dup,
    /// Copy the top two values.
    Dup2,
    /// Move the top value under the next two (a b c → c a b).
    Rot3,
    BuildList(u32),
    /// Pairs of key, value.
    BuildDict(u32),
    /// Join this many strings (f-strings).
    BuildStr(u32),
    /// Format the top value for an f-string, with an optional spec (":.2f").
    Format(Option<Rc<str>>),
    Unary(UnOp),
    Binary(BinOp),
    Not,
    Compare(CmpOp),
    /// One link of `a < b < c`: false → push False and jump; true → keep b.
    CompareChain(CmpOp, u32),
    Jump(u32),
    PopJumpIfFalse(u32),
    /// `and` / `or`: keep the value and jump, or drop it and go on.
    JumpIfFalseOrPop(u32),
    JumpIfTrueOrPop(u32),
    /// Call: function, then the arguments, then the keyword arguments' values.
    Call(u32, Rc<[Name]>),
    /// Method call: object, then arguments, then keyword arguments' values.
    CallMethod(Name, u32, Rc<[Name]>),
    Attr(Name),
    Index,
    /// Slice: object, then start and end if present.
    Slice(bool, bool),
    /// Value, object, index → object[index] = value.
    StoreIndex,
    /// Split a list into this many values (first one ends on top).
    Unpack(u32),
    /// Start iterating over the top value.
    GetIter,
    /// `for ... in range(n)`: counts without making a list (n = 1 to 3 arguments).
    RangeIter(u32),
    /// Next item → push it; no more → end the iteration and jump.
    ForIter(u32),
    /// Leave a `for` loop early (break).
    PopIter,
    /// Add the top value to the list under it (list comprehensions).
    ListAppend,
    /// Make a function from code number n (a `def` or `lambda`).
    MakeFunction(u32),
    Return,
    /// `break`/`continue` outside a loop.
    BreakOutside,
    /// try: errors jump to the handler.
    SetupTry(u32),
    /// with: any error (even "stopped") jumps to the cleanup.
    SetupCleanup(u32),
    PopTry,
    /// Does the caught error match these kinds (empty = any)? No → jump.
    MatchExcept(Rc<[Name]>, u32),
    /// Push the caught error (for `except ... as e`).
    LoadExc,
    /// Enter / leave an except block (a bare `raise` re-raises its error).
    BeginHandler,
    EndHandler,
    /// No handler matched: pass the error on.
    Reraise,
    /// A `with` item: remember it if it's a file (to close it later).
    WithEnter,
    /// Close the files of the last n `with` items.
    WithExit(u32),
    Import(Name),
    ImportFrom(Name, Name),
    ImportStar(Name),
    Raise,
    /// A bare `raise`: the error being handled.
    RaiseCurrent,
}

/// Compiled code: the main program, or one function.
#[derive(Debug)]
pub struct Code {
    pub name: Name,
    pub params: Vec<Name>,
    /// Default values of the last parameters, each a tiny program.
    pub defaults: Vec<Rc<Code>>,
    /// Slot names (parameters first). Empty for the main program, whose
    /// variables are program-level (by name).
    pub slots: Vec<Name>,
    pub is_function: bool,
    pub ops: Vec<Op>,
    /// Functions defined inside (`MakeFunction` refers to them by number).
    pub children: Vec<Rc<Code>>,
}

/// Something the compiler doesn't handle yet: the program runs on the
/// tree-walking interpreter instead.
#[derive(Debug)]
pub struct Unsupported(pub String);

// ---------------------------------------------------------------------------
// Compiler
// ---------------------------------------------------------------------------

/// Compile a parsed program.
pub fn compile(program: &[Stmt]) -> Result<Rc<Code>, Unsupported> {
    let mut c = Compiler::new(Rc::from("<program>"), Vec::new(), false);
    c.stmts(program)?;
    c.emit(Op::PushNone);
    c.emit(Op::Return);
    Ok(Rc::new(c.finish(Vec::new())))
}

enum Block {
    /// A loop: where `continue` goes, the jumps `break` must patch, and
    /// whether it's a `for` (which has an iteration to end).
    Loop { continue_to: u32, breaks: Vec<usize>, is_for: bool },
    Try,
    Handler,
    With(u32),
}

struct Compiler {
    name: Name,
    params: Vec<Name>,
    slots: Vec<Name>,
    /// Names declared `global` in this function.
    globals: BTreeSet<Name>,
    is_function: bool,
    ops: Vec<Op>,
    children: Vec<Rc<Code>>,
    blocks: Vec<Block>,
}

impl Compiler {
    fn new(name: Name, params: Vec<Name>, is_function: bool) -> Compiler {
        Compiler { name, slots: params.clone(), params, globals: BTreeSet::new(), is_function, ops: Vec::new(), children: Vec::new(), blocks: Vec::new() }
    }

    fn finish(self, defaults: Vec<Rc<Code>>) -> Code {
        Code { name: self.name, params: self.params, defaults, slots: self.slots, is_function: self.is_function, ops: self.ops, children: self.children }
    }

    fn emit(&mut self, op: Op) -> usize {
        self.ops.push(op);
        self.ops.len() - 1
    }

    fn here(&self) -> u32 {
        self.ops.len() as u32
    }

    /// Point the jump at `at` to the current position.
    fn patch(&mut self, at: usize) {
        let to = self.here();
        match &mut self.ops[at] {
            Op::Jump(t)
            | Op::PopJumpIfFalse(t)
            | Op::JumpIfFalseOrPop(t)
            | Op::JumpIfTrueOrPop(t)
            | Op::CompareChain(_, t)
            | Op::ForIter(t)
            | Op::SetupTry(t)
            | Op::SetupCleanup(t)
            | Op::MatchExcept(_, t) => *t = to,
            _ => unreachable!("patching a non-jump"),
        }
    }

    // ---- variables ----

    fn slot(&self, name: &Name) -> Option<u32> {
        if !self.is_function || self.globals.contains(name) {
            return None;
        }
        self.slots.iter().position(|s| s == name).map(|i| i as u32)
    }

    fn load(&mut self, name: &Name) {
        match self.slot(name) {
            Some(i) => self.emit(Op::LoadLocal(i)),
            None => self.emit(Op::LoadName(name.clone())),
        };
    }

    fn store_name(&mut self, name: &Name) {
        match self.slot(name) {
            Some(i) => self.emit(Op::StoreLocal(i)),
            None => self.emit(Op::StoreName(name.clone())),
        };
    }

    /// Store the top value into a target (and drop it from the stack).
    fn store(&mut self, t: &Target) -> Result<(), Unsupported> {
        match t {
            Target::Name(n) => self.store_name(n),
            Target::Index(obj, idx) => {
                self.expr(obj)?;
                self.expr(idx)?;
                self.emit(Op::StoreIndex);
            }
            Target::Tuple(ts) => {
                self.emit(Op::Unpack(ts.len() as u32));
                for t in ts {
                    self.store(t)?;
                }
            }
        }
        Ok(())
    }

    // ---- statements ----

    fn stmts(&mut self, stmts: &[Stmt]) -> Result<(), Unsupported> {
        for s in stmts {
            self.stmt(s)?;
        }
        Ok(())
    }

    fn stmt(&mut self, s: &Stmt) -> Result<(), Unsupported> {
        self.emit(Op::Line(s.line));
        match &s.kind {
            StmtKind::Expr(e) => {
                self.expr(e)?;
                self.emit(Op::Pop);
            }
            StmtKind::Assign(targets, value) => {
                self.expr(value)?;
                for (i, t) in targets.iter().enumerate() {
                    if i + 1 < targets.len() {
                        self.emit(Op::Dup);
                    }
                    self.store(t)?;
                }
            }
            StmtKind::AugAssign(target, op, value) => match target {
                Target::Name(n) => {
                    self.load(n);
                    self.expr(value)?;
                    self.emit(Op::Binary(*op));
                    self.store_name(n);
                }
                Target::Index(obj, idx) => {
                    self.expr(obj)?;
                    self.expr(idx)?;
                    self.emit(Op::Dup2);
                    self.emit(Op::Index);
                    self.expr(value)?;
                    self.emit(Op::Binary(*op));
                    self.emit(Op::Rot3);
                    self.emit(Op::StoreIndex);
                }
                Target::Tuple(_) => return Err(Unsupported(String::from("+= on several names"))),
            },
            StmtKind::If(branches, otherwise) => {
                let mut ends = Vec::new();
                for (cond, body) in branches {
                    self.expr(cond)?;
                    let skip = self.emit(Op::PopJumpIfFalse(0));
                    self.stmts(body)?;
                    ends.push(self.emit(Op::Jump(0)));
                    self.patch(skip);
                }
                self.stmts(otherwise)?;
                for e in ends {
                    self.patch(e);
                }
            }
            StmtKind::While(cond, body) => {
                let top = self.here();
                self.emit(Op::Line(s.line));
                self.expr(cond)?;
                let exit = self.emit(Op::PopJumpIfFalse(0));
                self.blocks.push(Block::Loop { continue_to: top, breaks: Vec::new(), is_for: false });
                self.stmts(body)?;
                self.emit(Op::Jump(top));
                self.patch(exit);
                self.end_loop();
            }
            StmtKind::For(target, iter, body) => {
                self.iter(iter)?;
                let top = self.here();
                let next = self.emit(Op::ForIter(0));
                self.store(target)?;
                self.blocks.push(Block::Loop { continue_to: top, breaks: Vec::new(), is_for: true });
                self.stmts(body)?;
                self.emit(Op::Jump(top));
                self.patch(next);
                self.end_loop();
            }
            StmtKind::Def(f) => {
                let i = self.function(f)?;
                self.emit(Op::MakeFunction(i));
                self.store_name(&f.name);
            }
            StmtKind::Return(e) => {
                match e {
                    Some(e) => self.expr(e)?,
                    None => {
                        self.emit(Op::PushNone);
                    }
                }
                self.emit(Op::Return);
            }
            StmtKind::Break | StmtKind::Continue => self.jump_out(matches!(s.kind, StmtKind::Break)),
            StmtKind::Pass | StmtKind::Global(_) => {}
            StmtKind::Try(body, handlers) => {
                let setup = self.emit(Op::SetupTry(0));
                self.blocks.push(Block::Try);
                self.stmts(body)?;
                self.blocks.pop();
                self.emit(Op::PopTry);
                let mut ends = alloc::vec![self.emit(Op::Jump(0))];
                self.patch(setup);
                for h in handlers {
                    let kinds: Rc<[Name]> = h.kinds.clone().into();
                    let next = self.emit(Op::MatchExcept(kinds, 0));
                    if let Some(n) = &h.name {
                        self.emit(Op::LoadExc);
                        self.store_name(n);
                    }
                    self.emit(Op::BeginHandler);
                    self.blocks.push(Block::Handler);
                    self.stmts(&h.body)?;
                    self.blocks.pop();
                    self.emit(Op::EndHandler);
                    ends.push(self.emit(Op::Jump(0)));
                    self.patch(next);
                }
                self.emit(Op::Reraise);
                for e in ends {
                    self.patch(e);
                }
            }
            StmtKind::With(items, body) => {
                for (e, target) in items {
                    self.expr(e)?;
                    self.emit(Op::WithEnter);
                    match target {
                        Some(t) => self.store(t)?,
                        None => {
                            self.emit(Op::Pop);
                        }
                    }
                }
                let n = items.len() as u32;
                let setup = self.emit(Op::SetupCleanup(0));
                self.blocks.push(Block::With(n));
                self.stmts(body)?;
                self.blocks.pop();
                self.emit(Op::PopTry);
                self.emit(Op::WithExit(n));
                let end = self.emit(Op::Jump(0));
                self.patch(setup);
                self.emit(Op::WithExit(n));
                self.emit(Op::Reraise);
                self.patch(end);
            }
            StmtKind::Import(modules) => {
                for (module, alias) in modules {
                    // `import os.path` makes the name `os` available (like Python).
                    let (module, alias) = if &**module == "os.path" && alias == module {
                        (Rc::from("os"), Rc::from("os"))
                    } else {
                        (module.clone(), alias.clone())
                    };
                    self.emit(Op::Import(module));
                    self.store_name(&alias);
                }
            }
            StmtKind::FromImport(module, names, star) => {
                if *star {
                    if self.is_function {
                        return Err(Unsupported(String::from("import * inside a function")));
                    }
                    self.emit(Op::ImportStar(module.clone()));
                }
                for (name, alias) in names {
                    self.emit(Op::ImportFrom(module.clone(), name.clone()));
                    self.store_name(alias);
                }
            }
            StmtKind::Raise(e) => match e {
                Some(e) => {
                    self.expr(e)?;
                    self.emit(Op::Raise);
                }
                None => {
                    self.emit(Op::RaiseCurrent);
                }
            },
        }
        Ok(())
    }

    /// Push what a `for` iterates over (`range(...)` counts without a list).
    fn iter(&mut self, e: &Expr) -> Result<(), Unsupported> {
        if let Expr::Call(f, args, kwargs) = e {
            if let Expr::Name(n) = &**f {
                if &**n == "range" && kwargs.is_empty() && (1..=3).contains(&args.len()) && self.slot(n).is_none() {
                    for a in args {
                        self.expr(a)?;
                    }
                    self.emit(Op::RangeIter(args.len() as u32));
                    return Ok(());
                }
            }
        }
        self.expr(e)?;
        self.emit(Op::GetIter);
        Ok(())
    }

    fn end_loop(&mut self) {
        if let Some(Block::Loop { breaks, .. }) = self.blocks.pop() {
            for b in breaks {
                self.patch(b);
            }
        }
    }

    /// break / continue: leave the try/except/with blocks inside the loop first.
    fn jump_out(&mut self, is_break: bool) {
        let Some(loop_at) = self.blocks.iter().rposition(|b| matches!(b, Block::Loop { .. })) else {
            self.emit(Op::BreakOutside);
            return;
        };
        let inner: Vec<Op> = self.blocks[loop_at + 1..]
            .iter()
            .rev()
            .flat_map(|b| match b {
                Block::Try => alloc::vec![Op::PopTry],
                Block::Handler => alloc::vec![Op::EndHandler],
                Block::With(n) => alloc::vec![Op::PopTry, Op::WithExit(*n)],
                Block::Loop { .. } => alloc::vec![],
            })
            .collect();
        for op in inner {
            self.emit(op);
        }
        let (continue_to, is_for) = match &self.blocks[loop_at] {
            Block::Loop { continue_to, is_for, .. } => (*continue_to, *is_for),
            _ => unreachable!(),
        };
        if is_break {
            if is_for {
                self.emit(Op::PopIter);
            }
            let j = self.emit(Op::Jump(0));
            if let Block::Loop { breaks, .. } = &mut self.blocks[loop_at] {
                breaks.push(j);
            }
        } else {
            self.emit(Op::Jump(continue_to));
        }
    }

    /// Compile a function (def or lambda) into a child code; returns its number.
    fn function(&mut self, f: &Function) -> Result<u32, Unsupported> {
        let mut c = Compiler::new(f.name.clone(), f.params.clone(), true);
        // Its variables: everything it assigns, minus names declared global.
        let mut assigned = Vec::new();
        assigned_names(&f.body, &mut assigned, &mut c.globals);
        for n in assigned {
            if !c.globals.contains(&n) && !c.slots.contains(&n) {
                c.slots.push(n);
            }
        }
        c.stmts(&f.body)?;
        c.emit(Op::PushNone);
        c.emit(Op::Return);
        // Defaults are worked out when the function is called, at program level.
        let mut defaults = Vec::new();
        for d in &f.defaults {
            let mut dc = Compiler::new(Rc::from("<default>"), Vec::new(), false);
            dc.expr(d)?;
            dc.emit(Op::Return);
            defaults.push(Rc::new(dc.finish(Vec::new())));
        }
        self.children.push(Rc::new(c.finish(defaults)));
        Ok(self.children.len() as u32 - 1)
    }

    // ---- expressions ----

    fn expr(&mut self, e: &Expr) -> Result<(), Unsupported> {
        match e {
            Expr::None => {
                self.emit(Op::PushNone);
            }
            Expr::Bool(true) => {
                self.emit(Op::PushTrue);
            }
            Expr::Bool(false) => {
                self.emit(Op::PushFalse);
            }
            Expr::Int(i) => {
                self.emit(Op::Int(*i));
            }
            Expr::Float(f) => {
                self.emit(Op::Float(*f));
            }
            Expr::Str(s) => {
                self.emit(Op::Str(s.clone()));
            }
            Expr::FStr(parts) => {
                for p in parts {
                    match p {
                        FPart::Text(t) => {
                            self.emit(Op::Str(t.clone()));
                        }
                        FPart::Expr(e, spec) => {
                            self.expr(e)?;
                            self.emit(Op::Format(spec.as_deref().map(Rc::from)));
                        }
                    }
                }
                self.emit(Op::BuildStr(parts.len() as u32));
            }
            Expr::Name(n) => self.load(n),
            Expr::List(items) | Expr::Tuple(items) => {
                for i in items {
                    self.expr(i)?;
                }
                self.emit(Op::BuildList(items.len() as u32));
            }
            Expr::Dict(pairs) => {
                for (k, v) in pairs {
                    self.expr(k)?;
                    self.expr(v)?;
                }
                self.emit(Op::BuildDict(pairs.len() as u32));
            }
            Expr::ListComp(element, target, iter, cond) => {
                self.emit(Op::BuildList(0));
                self.expr(iter)?;
                self.emit(Op::GetIter);
                let top = self.here();
                let next = self.emit(Op::ForIter(0));
                self.store(target)?;
                if let Some(c) = cond {
                    self.expr(c)?;
                    self.emit(Op::PopJumpIfFalse(top));
                }
                self.expr(element)?;
                self.emit(Op::ListAppend);
                self.emit(Op::Jump(top));
                self.patch(next);
            }
            Expr::Unary(op, e) => {
                self.expr(e)?;
                self.emit(Op::Unary(*op));
            }
            Expr::Binary(a, op, b) => {
                self.expr(a)?;
                self.expr(b)?;
                self.emit(Op::Binary(*op));
            }
            Expr::Compare(first, rest) => {
                self.expr(first)?;
                let mut chain = Vec::new();
                for (i, (op, e)) in rest.iter().enumerate() {
                    self.expr(e)?;
                    if i + 1 < rest.len() {
                        chain.push(self.emit(Op::CompareChain(*op, 0)));
                    } else {
                        self.emit(Op::Compare(*op));
                    }
                }
                for c in chain {
                    self.patch(c);
                }
            }
            Expr::And(a, b) | Expr::Or(a, b) => {
                self.expr(a)?;
                let j = match e {
                    Expr::And(..) => self.emit(Op::JumpIfFalseOrPop(0)),
                    _ => self.emit(Op::JumpIfTrueOrPop(0)),
                };
                self.expr(b)?;
                self.patch(j);
            }
            Expr::Not(e) => {
                self.expr(e)?;
                self.emit(Op::Not);
            }
            Expr::IfElse(cond, yes, no) => {
                self.expr(cond)?;
                let skip = self.emit(Op::PopJumpIfFalse(0));
                self.expr(yes)?;
                let end = self.emit(Op::Jump(0));
                self.patch(skip);
                self.expr(no)?;
                self.patch(end);
            }
            Expr::Call(callee, args, kwargs) => {
                let names: Rc<[Name]> = kwargs.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>().into();
                if let Expr::Attr(obj, method) = &**callee {
                    self.expr(obj)?;
                    for a in args {
                        self.expr(a)?;
                    }
                    for (_, v) in kwargs {
                        self.expr(v)?;
                    }
                    self.emit(Op::CallMethod(method.clone(), args.len() as u32, names));
                } else {
                    self.expr(callee)?;
                    for a in args {
                        self.expr(a)?;
                    }
                    for (_, v) in kwargs {
                        self.expr(v)?;
                    }
                    self.emit(Op::Call(args.len() as u32, names));
                }
            }
            Expr::Attr(obj, name) => {
                self.expr(obj)?;
                self.emit(Op::Attr(name.clone()));
            }
            Expr::Index(obj, idx) => {
                self.expr(obj)?;
                self.expr(idx)?;
                self.emit(Op::Index);
            }
            Expr::Slice(obj, start, end) => {
                self.expr(obj)?;
                if let Some(s) = start {
                    self.expr(s)?;
                }
                if let Some(e) = end {
                    self.expr(e)?;
                }
                self.emit(Op::Slice(start.is_some(), end.is_some()));
            }
            Expr::Lambda(f) => {
                let i = self.function(f)?;
                self.emit(Op::MakeFunction(i));
            }
        }
        Ok(())
    }
}

/// Every name a function body gives a value to (and its `global` names).
fn assigned_names(stmts: &[Stmt], out: &mut Vec<Name>, globals: &mut BTreeSet<Name>) {
    fn target(t: &Target, out: &mut Vec<Name>) {
        match t {
            Target::Name(n) => out.push(n.clone()),
            Target::Tuple(ts) => ts.iter().for_each(|t| target(t, out)),
            Target::Index(..) => {}
        }
    }
    fn expr(e: &Expr, out: &mut Vec<Name>) {
        // List comprehension variables live in the function (like the interpreter).
        match e {
            Expr::ListComp(el, t, it, c) => {
                target(t, out);
                expr(el, out);
                expr(it, out);
                if let Some(c) = c {
                    expr(c, out);
                }
            }
            Expr::List(items) | Expr::Tuple(items) => items.iter().for_each(|i| expr(i, out)),
            Expr::Dict(pairs) => pairs.iter().for_each(|(k, v)| {
                expr(k, out);
                expr(v, out);
            }),
            Expr::Unary(_, a) | Expr::Not(a) | Expr::Attr(a, _) => expr(a, out),
            Expr::Binary(a, _, b) | Expr::And(a, b) | Expr::Or(a, b) | Expr::Index(a, b) => {
                expr(a, out);
                expr(b, out);
            }
            Expr::Compare(a, rest) => {
                expr(a, out);
                rest.iter().for_each(|(_, e)| expr(e, out));
            }
            Expr::IfElse(a, b, c) => {
                expr(a, out);
                expr(b, out);
                expr(c, out);
            }
            Expr::Call(f, args, kw) => {
                expr(f, out);
                args.iter().for_each(|a| expr(a, out));
                kw.iter().for_each(|(_, v)| expr(v, out));
            }
            Expr::Slice(a, b, c) => {
                expr(a, out);
                if let Some(b) = b {
                    expr(b, out);
                }
                if let Some(c) = c {
                    expr(c, out);
                }
            }
            Expr::FStr(parts) => parts.iter().for_each(|p| {
                if let FPart::Expr(e, _) = p {
                    expr(e, out);
                }
            }),
            _ => {}
        }
    }
    for s in stmts {
        match &s.kind {
            StmtKind::Expr(e) | StmtKind::Return(Some(e)) | StmtKind::Raise(Some(e)) => expr(e, out),
            StmtKind::Assign(ts, v) => {
                ts.iter().for_each(|t| target(t, out));
                expr(v, out);
            }
            StmtKind::AugAssign(t, _, v) => {
                target(t, out);
                expr(v, out);
            }
            StmtKind::If(branches, otherwise) => {
                for (c, b) in branches {
                    expr(c, out);
                    assigned_names(b, out, globals);
                }
                assigned_names(otherwise, out, globals);
            }
            StmtKind::While(c, b) => {
                expr(c, out);
                assigned_names(b, out, globals);
            }
            StmtKind::For(t, it, b) => {
                target(t, out);
                expr(it, out);
                assigned_names(b, out, globals);
            }
            StmtKind::Def(f) => out.push(f.name.clone()),
            StmtKind::Global(names) => names.iter().for_each(|n| {
                globals.insert(n.clone());
            }),
            StmtKind::Try(b, handlers) => {
                assigned_names(b, out, globals);
                for h in handlers {
                    if let Some(n) = &h.name {
                        out.push(n.clone());
                    }
                    assigned_names(&h.body, out, globals);
                }
            }
            StmtKind::Import(ms) => ms.iter().for_each(|(m, a)| out.push(if &**m == "os.path" && a == m { Rc::from("os") } else { a.clone() })),
            StmtKind::FromImport(_, names, _) => names.iter().for_each(|(_, a)| out.push(a.clone())),
            StmtKind::With(items, b) => {
                for (e, t) in items {
                    expr(e, out);
                    if let Some(t) = t {
                        target(t, out);
                    }
                }
                assigned_names(b, out, globals);
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Saving and loading (the AEX file's CODE section)
// ---------------------------------------------------------------------------

/// Fingerprint of a program's source (FNV-1a, 64 bits): saved bytecode is
/// only used if it was made from exactly this source.
pub fn source_hash(source: &str) -> u64 {
    source.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// Bytecode as bytes: magic, format version, source fingerprint, code.
pub fn encode(code: &Code, source: &str) -> Vec<u8> {
    let mut w = Vec::new();
    w.extend_from_slice(MAGIC);
    w.push(FORMAT_VERSION);
    w.extend_from_slice(&source_hash(source).to_le_bytes());
    write_code(&mut w, code);
    w
}

/// The saved code, if it's valid, of this format version, and made from
/// exactly `source`. Anything else → None (recompile).
pub fn decode(bytes: &[u8], source: &str) -> Option<Rc<Code>> {
    let mut r = Reader { b: bytes, pos: 0 };
    if r.take(4)? != MAGIC || r.u8()? != FORMAT_VERSION {
        return None;
    }
    if u64::from_le_bytes(r.take(8)?.try_into().ok()?) != source_hash(source) {
        return None;
    }
    let code = r.code(0)?;
    (r.pos == bytes.len()).then_some(code)
}

fn put_u32(w: &mut Vec<u8>, v: u32) {
    w.extend_from_slice(&v.to_le_bytes());
}

fn put_str(w: &mut Vec<u8>, s: &str) {
    put_u32(w, s.len() as u32);
    w.extend_from_slice(s.as_bytes());
}

fn put_names(w: &mut Vec<u8>, names: &[Name]) {
    put_u32(w, names.len() as u32);
    names.iter().for_each(|n| put_str(w, n));
}

fn bin_code(op: BinOp) -> u8 {
    match op {
        BinOp::Add => 0,
        BinOp::Sub => 1,
        BinOp::Mul => 2,
        BinOp::Div => 3,
        BinOp::FloorDiv => 4,
        BinOp::Mod => 5,
        BinOp::Pow => 6,
    }
}

fn bin_op(c: u8) -> Option<BinOp> {
    Some(match c {
        0 => BinOp::Add,
        1 => BinOp::Sub,
        2 => BinOp::Mul,
        3 => BinOp::Div,
        4 => BinOp::FloorDiv,
        5 => BinOp::Mod,
        6 => BinOp::Pow,
        _ => return None,
    })
}

const CMP_OPS: [CmpOp; 10] = [CmpOp::Eq, CmpOp::Ne, CmpOp::Lt, CmpOp::Le, CmpOp::Gt, CmpOp::Ge, CmpOp::In, CmpOp::NotIn, CmpOp::Is, CmpOp::IsNot];

fn cmp_code(op: CmpOp) -> u8 {
    CMP_OPS.iter().position(|o| *o == op).unwrap_or(0) as u8
}

fn write_code(w: &mut Vec<u8>, c: &Code) {
    put_str(w, &c.name);
    put_names(w, &c.params);
    put_names(w, &c.slots);
    w.push(c.is_function as u8);
    put_u32(w, c.defaults.len() as u32);
    c.defaults.iter().for_each(|d| write_code(w, d));
    put_u32(w, c.children.len() as u32);
    c.children.iter().for_each(|d| write_code(w, d));
    put_u32(w, c.ops.len() as u32);
    for op in &c.ops {
        write_op(w, op);
    }
}

fn write_op(w: &mut Vec<u8>, op: &Op) {
    let tag = |w: &mut Vec<u8>, t: u8| w.push(t);
    match op {
        Op::Line(n) => {
            tag(w, 0);
            put_u32(w, *n);
        }
        Op::PushNone => tag(w, 1),
        Op::PushTrue => tag(w, 2),
        Op::PushFalse => tag(w, 3),
        Op::Int(i) => {
            tag(w, 4);
            w.extend_from_slice(&i.to_le_bytes());
        }
        Op::Float(f) => {
            tag(w, 5);
            w.extend_from_slice(&f.to_bits().to_le_bytes());
        }
        Op::Str(s) => {
            tag(w, 6);
            put_str(w, s);
        }
        Op::LoadLocal(i) => {
            tag(w, 7);
            put_u32(w, *i);
        }
        Op::StoreLocal(i) => {
            tag(w, 8);
            put_u32(w, *i);
        }
        Op::LoadName(n) => {
            tag(w, 9);
            put_str(w, n);
        }
        Op::StoreName(n) => {
            tag(w, 10);
            put_str(w, n);
        }
        Op::Pop => tag(w, 11),
        Op::Dup => tag(w, 12),
        Op::Dup2 => tag(w, 13),
        Op::Rot3 => tag(w, 14),
        Op::BuildList(n) => {
            tag(w, 15);
            put_u32(w, *n);
        }
        Op::BuildDict(n) => {
            tag(w, 16);
            put_u32(w, *n);
        }
        Op::BuildStr(n) => {
            tag(w, 17);
            put_u32(w, *n);
        }
        Op::Format(spec) => {
            tag(w, 18);
            match spec {
                Some(s) => {
                    w.push(1);
                    put_str(w, s);
                }
                None => w.push(0),
            }
        }
        Op::Unary(u) => {
            tag(w, 19);
            w.push(matches!(u, UnOp::Pos) as u8);
        }
        Op::Binary(b) => {
            tag(w, 20);
            w.push(bin_code(*b));
        }
        Op::Not => tag(w, 21),
        Op::Compare(c) => {
            tag(w, 22);
            w.push(cmp_code(*c));
        }
        Op::CompareChain(c, t) => {
            tag(w, 23);
            w.push(cmp_code(*c));
            put_u32(w, *t);
        }
        Op::Jump(t) => {
            tag(w, 24);
            put_u32(w, *t);
        }
        Op::PopJumpIfFalse(t) => {
            tag(w, 25);
            put_u32(w, *t);
        }
        Op::JumpIfFalseOrPop(t) => {
            tag(w, 26);
            put_u32(w, *t);
        }
        Op::JumpIfTrueOrPop(t) => {
            tag(w, 27);
            put_u32(w, *t);
        }
        Op::Call(n, kw) => {
            tag(w, 28);
            put_u32(w, *n);
            put_names(w, kw);
        }
        Op::CallMethod(m, n, kw) => {
            tag(w, 29);
            put_str(w, m);
            put_u32(w, *n);
            put_names(w, kw);
        }
        Op::Attr(n) => {
            tag(w, 30);
            put_str(w, n);
        }
        Op::Index => tag(w, 31),
        Op::Slice(a, b) => {
            tag(w, 32);
            w.push(*a as u8 | (*b as u8) << 1);
        }
        Op::StoreIndex => tag(w, 33),
        Op::Unpack(n) => {
            tag(w, 34);
            put_u32(w, *n);
        }
        Op::GetIter => tag(w, 35),
        Op::RangeIter(n) => {
            tag(w, 36);
            put_u32(w, *n);
        }
        Op::ForIter(t) => {
            tag(w, 37);
            put_u32(w, *t);
        }
        Op::PopIter => tag(w, 38),
        Op::ListAppend => tag(w, 39),
        Op::MakeFunction(i) => {
            tag(w, 40);
            put_u32(w, *i);
        }
        Op::Return => tag(w, 41),
        Op::BreakOutside => tag(w, 42),
        Op::SetupTry(t) => {
            tag(w, 43);
            put_u32(w, *t);
        }
        Op::SetupCleanup(t) => {
            tag(w, 44);
            put_u32(w, *t);
        }
        Op::PopTry => tag(w, 45),
        Op::MatchExcept(kinds, t) => {
            tag(w, 46);
            put_names(w, kinds);
            put_u32(w, *t);
        }
        Op::LoadExc => tag(w, 47),
        Op::BeginHandler => tag(w, 48),
        Op::EndHandler => tag(w, 49),
        Op::Reraise => tag(w, 50),
        Op::WithEnter => tag(w, 51),
        Op::WithExit(n) => {
            tag(w, 52);
            put_u32(w, *n);
        }
        Op::Import(m) => {
            tag(w, 53);
            put_str(w, m);
        }
        Op::ImportFrom(m, n) => {
            tag(w, 54);
            put_str(w, m);
            put_str(w, n);
        }
        Op::ImportStar(m) => {
            tag(w, 55);
            put_str(w, m);
        }
        Op::Raise => tag(w, 56),
        Op::RaiseCurrent => tag(w, 57),
    }
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

/// Nesting limit for functions inside functions (guards against bad data).
const MAX_NESTING: usize = 64;
/// Size limits that a real program never reaches.
const MAX_ITEMS: u32 = 1 << 20;

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.b.get(self.pos..self.pos.checked_add(n)?)?;
        self.pos += n;
        Some(s)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn count(&mut self) -> Option<u32> {
        self.u32().filter(|n| *n <= MAX_ITEMS)
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn str(&mut self) -> Option<Rc<str>> {
        let n = self.count()? as usize;
        Some(Rc::from(core::str::from_utf8(self.take(n)?).ok()?))
    }
    fn names(&mut self) -> Option<Vec<Name>> {
        let n = self.count()?;
        (0..n).map(|_| self.str()).collect()
    }

    fn code(&mut self, depth: usize) -> Option<Rc<Code>> {
        if depth > MAX_NESTING {
            return None;
        }
        let name = self.str()?;
        let params = self.names()?;
        let slots = self.names()?;
        let is_function = self.u8()? == 1;
        let nd = self.count()?;
        let defaults = (0..nd).map(|_| self.code(depth + 1)).collect::<Option<Vec<_>>>()?;
        let nc = self.count()?;
        let children = (0..nc).map(|_| self.code(depth + 1)).collect::<Option<Vec<_>>>()?;
        let n = self.count()?;
        let mut ops = Vec::with_capacity(n as usize);
        for _ in 0..n {
            ops.push(self.op()?);
        }
        let code = Code { name, params, defaults, slots, is_function, ops, children };
        verify(&code).then(|| Rc::new(code))
    }

    fn op(&mut self) -> Option<Op> {
        Some(match self.u8()? {
            0 => Op::Line(self.u32()?),
            1 => Op::PushNone,
            2 => Op::PushTrue,
            3 => Op::PushFalse,
            4 => Op::Int(self.u64()? as i64),
            5 => Op::Float(f64::from_bits(self.u64()?)),
            6 => Op::Str(self.str()?),
            7 => Op::LoadLocal(self.u32()?),
            8 => Op::StoreLocal(self.u32()?),
            9 => Op::LoadName(self.str()?),
            10 => Op::StoreName(self.str()?),
            11 => Op::Pop,
            12 => Op::Dup,
            13 => Op::Dup2,
            14 => Op::Rot3,
            15 => Op::BuildList(self.count()?),
            16 => Op::BuildDict(self.count()?),
            17 => Op::BuildStr(self.count()?),
            18 => Op::Format(match self.u8()? {
                0 => None,
                1 => Some(self.str()?),
                _ => return None,
            }),
            19 => Op::Unary(if self.u8()? == 1 { UnOp::Pos } else { UnOp::Neg }),
            20 => Op::Binary(bin_op(self.u8()?)?),
            21 => Op::Not,
            22 => Op::Compare(*CMP_OPS.get(self.u8()? as usize)?),
            23 => Op::CompareChain(*CMP_OPS.get(self.u8()? as usize)?, self.u32()?),
            24 => Op::Jump(self.u32()?),
            25 => Op::PopJumpIfFalse(self.u32()?),
            26 => Op::JumpIfFalseOrPop(self.u32()?),
            27 => Op::JumpIfTrueOrPop(self.u32()?),
            28 => Op::Call(self.count()?, self.names()?.into()),
            29 => Op::CallMethod(self.str()?, self.count()?, self.names()?.into()),
            30 => Op::Attr(self.str()?),
            31 => Op::Index,
            32 => {
                let b = self.u8()?;
                Op::Slice(b & 1 != 0, b & 2 != 0)
            }
            33 => Op::StoreIndex,
            34 => Op::Unpack(self.count()?),
            35 => Op::GetIter,
            36 => Op::RangeIter(self.u32()?),
            37 => Op::ForIter(self.u32()?),
            38 => Op::PopIter,
            39 => Op::ListAppend,
            40 => Op::MakeFunction(self.u32()?),
            41 => Op::Return,
            42 => Op::BreakOutside,
            43 => Op::SetupTry(self.u32()?),
            44 => Op::SetupCleanup(self.u32()?),
            45 => Op::PopTry,
            46 => Op::MatchExcept(self.names()?.into(), self.u32()?),
            47 => Op::LoadExc,
            48 => Op::BeginHandler,
            49 => Op::EndHandler,
            50 => Op::Reraise,
            51 => Op::WithEnter,
            52 => Op::WithExit(self.count()?),
            53 => Op::Import(self.str()?),
            54 => Op::ImportFrom(self.str()?, self.str()?),
            55 => Op::ImportStar(self.str()?),
            56 => Op::Raise,
            57 => Op::RaiseCurrent,
            _ => return None,
        })
    }
}

/// Check loaded code before it may run: every jump lands inside the code,
/// every slot and function number exists, and the code ends in a return.
fn verify(c: &Code) -> bool {
    let n = c.ops.len() as u32;
    let jump_ok = |t: u32| t <= n;
    let ops_ok = c.ops.iter().all(|op| match op {
        Op::LoadLocal(i) | Op::StoreLocal(i) => (*i as usize) < c.slots.len(),
        Op::MakeFunction(i) => (*i as usize) < c.children.len(),
        Op::RangeIter(k) => (1..=3).contains(k),
        Op::Jump(t)
        | Op::PopJumpIfFalse(t)
        | Op::JumpIfFalseOrPop(t)
        | Op::JumpIfTrueOrPop(t)
        | Op::CompareChain(_, t)
        | Op::ForIter(t)
        | Op::SetupTry(t)
        | Op::SetupCleanup(t)
        | Op::MatchExcept(_, t) => jump_ok(*t),
        _ => true,
    });
    ops_ok && c.params.len() <= c.slots.len().max(c.params.len()) && matches!(c.ops.last(), Some(Op::Return))
}

/// A readable listing of the instructions (for `inspect`).
pub fn disassemble(c: &Code) -> String {
    let mut out = String::new();
    list(c, &mut out, 0);
    out
}

fn list(c: &Code, out: &mut String, depth: usize) {
    use core::fmt::Write;
    let pad = "  ".repeat(depth);
    let _ = writeln!(out, "{pad}code {} ({} slots: {})", c.name, c.slots.len(), c.slots.iter().map(|s| &**s).collect::<Vec<_>>().join(", "));
    for (i, op) in c.ops.iter().enumerate() {
        let _ = writeln!(out, "{pad}  {i:4}  {op:?}");
    }
    for child in &c.children {
        list(child, out, depth + 1);
    }
}

/// Compile source text (parse + compile). Errors are syntax errors; an
/// Unsupported program gives `Ok(None)`.
pub fn compile_source(source: &str) -> Result<Option<Rc<Code>>, Error> {
    let program = crate::parser::parse(source)?;
    Ok(compile(&program).ok())
}
