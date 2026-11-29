//! Check, before running, that every name a program uses exists.
//!
//! Why: the builder test-runs new programs, but only until they first ask for
//! input — code after that never runs during the test. A program that uses
//! `random.randint(...)` without `import random`, or a Python function SeedOS
//! Python doesn't have, would then crash later, in front of the user. This
//! check reads the whole program instead, so the builder can send the error
//! back to the model and get it fixed.
//!
//! A name is fine if the program gives it a value anywhere (assignment, def,
//! parameter, import, for, except ... as), or it's a built-in function, or a
//! capability module. It's checked by name only (not "before use"), so it
//! never rejects a working program.

use crate::Error;
use crate::ast::{Expr, FPart, Function, Stmt, StmtKind, Target};
use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::rc::Rc;
use alloc::vec::Vec;

/// Ok, or a NameError for the first module used without being imported.
pub fn check(program: &[Stmt]) -> Result<(), Error> {
    let mut w = Walker { bound: BTreeSet::new(), uses: Vec::new(), line: 0 };
    w.stmts(program);
    for (name, line) in &w.uses {
        if w.bound.contains(name) || BUILT_IN.contains(&&**name) || crate::interp::BUILTINS.contains(&&**name) {
            continue;
        }
        let hint = if crate::MODULES.contains(&&**name) {
            format!("add `import {name}` at the top")
        } else {
            String::from("SeedOS Python doesn't have it; write it yourself or use another way")
        };
        return Err(Error {
            kind: crate::ErrorKind::Runtime(Rc::from("NameError")),
            line: *line,
            message: format!("name '{name}' is not defined - {hint}"),
        });
    }
    Ok(())
}

/// Names that exist without being defined: set by the interpreter, or
/// capability modules a program may get from its manifest.
const BUILT_IN: [&str; 5] = ["__name__", "files", "console", "screen", "apps"];

struct Walker {
    /// Every name the program gives a value to (imports, assignments, defs...).
    bound: BTreeSet<Rc<str>>,
    /// Every name used, with its line.
    uses: Vec<(Rc<str>, u32)>,
    line: u32,
}

impl Walker {
    fn bind(&mut self, name: &Rc<str>) {
        self.bound.insert(name.clone());
    }

    fn target(&mut self, t: &Target) {
        match t {
            Target::Name(n) => self.bind(n),
            Target::Index(a, b) => {
                self.expr(a);
                self.expr(b);
            }
            Target::Tuple(ts) => ts.iter().for_each(|t| self.target(t)),
        }
    }

    fn function(&mut self, f: &Function) {
        f.params.iter().for_each(|p| self.bind(p));
        f.defaults.iter().for_each(|e| self.expr(e));
        self.stmts(&f.body);
    }

    fn stmts(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            self.line = s.line;
            match &s.kind {
                StmtKind::Expr(e) | StmtKind::Raise(Some(e)) | StmtKind::Return(Some(e)) => self.expr(e),
                StmtKind::Assign(targets, value) => {
                    targets.iter().for_each(|t| self.target(t));
                    self.expr(value);
                }
                StmtKind::AugAssign(t, _, value) => {
                    self.target(t);
                    self.expr(value);
                }
                StmtKind::If(branches, otherwise) => {
                    for (cond, body) in branches {
                        self.line = s.line;
                        self.expr(cond);
                        self.stmts(body);
                    }
                    self.stmts(otherwise);
                }
                StmtKind::While(cond, body) => {
                    self.expr(cond);
                    self.stmts(body);
                }
                StmtKind::For(t, iter, body) => {
                    self.target(t);
                    self.expr(iter);
                    self.stmts(body);
                }
                StmtKind::Def(f) => {
                    self.bind(&f.name);
                    self.function(f);
                }
                StmtKind::Global(names) => names.iter().for_each(|n| self.bind(n)),
                StmtKind::Try(body, handlers) => {
                    self.stmts(body);
                    for h in handlers {
                        if let Some(n) = &h.name {
                            self.bind(n);
                        }
                        self.stmts(&h.body);
                    }
                }
                StmtKind::Import(modules) => modules.iter().for_each(|(_, as_name)| self.bind(as_name)),
                StmtKind::FromImport(_, names, _) => names.iter().for_each(|(_, as_name)| self.bind(as_name)),
                StmtKind::With(items, body) => {
                    for (e, t) in items {
                        self.expr(e);
                        if let Some(t) = t {
                            self.target(t);
                        }
                    }
                    self.stmts(body);
                }
                StmtKind::Return(None) | StmtKind::Raise(None) | StmtKind::Break | StmtKind::Continue | StmtKind::Pass => {}
            }
        }
    }

    fn expr(&mut self, e: &Expr) {
        match e {
            Expr::Name(n) => self.uses.push((n.clone(), self.line)),
            Expr::None | Expr::Bool(_) | Expr::Int(_) | Expr::Float(_) | Expr::Str(_) => {}
            Expr::FStr(parts) => {
                for p in parts {
                    if let FPart::Expr(e, _) = p {
                        self.expr(e);
                    }
                }
            }
            Expr::List(items) | Expr::Tuple(items) => items.iter().for_each(|e| self.expr(e)),
            Expr::Dict(pairs) => {
                for (k, v) in pairs {
                    self.expr(k);
                    self.expr(v);
                }
            }
            Expr::ListComp(elem, t, iter, cond) => {
                self.target(t);
                self.expr(elem);
                self.expr(iter);
                if let Some(c) = cond {
                    self.expr(c);
                }
            }
            Expr::Unary(_, a) | Expr::Not(a) | Expr::Attr(a, _) => self.expr(a),
            Expr::Binary(a, _, b) | Expr::And(a, b) | Expr::Or(a, b) | Expr::Index(a, b) => {
                self.expr(a);
                self.expr(b);
            }
            Expr::Compare(a, rest) => {
                self.expr(a);
                rest.iter().for_each(|(_, e)| self.expr(e));
            }
            Expr::IfElse(a, b, c) => {
                self.expr(a);
                self.expr(b);
                self.expr(c);
            }
            Expr::Call(f, args, kwargs) => {
                self.expr(f);
                args.iter().for_each(|e| self.expr(e));
                kwargs.iter().for_each(|(_, e)| self.expr(e));
            }
            Expr::Slice(a, b, c) => {
                self.expr(a);
                if let Some(b) = b {
                    self.expr(b);
                }
                if let Some(c) = c {
                    self.expr(c);
                }
            }
            Expr::Lambda(f) => self.function(f),
        }
    }
}
