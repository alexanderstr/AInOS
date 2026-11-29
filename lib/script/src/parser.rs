//! Stage 2: the parser. Turns tokens into a syntax tree (see ast.rs).
//!
//! Recursive descent: one function per grammar rule. Operator precedence
//! comes from which function calls which — `term` (*, /) is called from
//! `arith` (+, -), so * binds tighter than +.

use crate::Error;
use crate::ast::*;
use crate::lexer::{Tok, Token, tokenize};
use alloc::boxed::Box;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

/// Parse a whole program.
pub fn parse(src: &str) -> Result<Vec<Stmt>, Error> {
    let tokens = tokenize(src)?;
    let mut p = Parser { tokens, pos: 0 };
    let mut program = Vec::new();
    while !p.at(&Tok::Eof) {
        if p.eat(&Tok::Newline) {
            continue;
        }
        program.extend(p.statement()?);
    }
    Ok(program)
}

/// Parse a single expression, e.g. "2 + 3 * 4" (for `eval`).
pub fn parse_expression(src: &str) -> Result<Expr, Error> {
    let tokens = tokenize(src)?;
    let mut p = Parser { tokens, pos: 0 };
    while p.eat(&Tok::Newline) {}
    if p.at(&Tok::Eof) {
        return Err(Error::syntax(1, "empty expression"));
    }
    let e = p.expr()?;
    while p.eat(&Tok::Newline) {}
    if !p.at(&Tok::Eof) {
        return Err(Error::syntax(1, "only one expression is allowed"));
    }
    Ok(e)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

type R<T> = Result<T, Error>;

/// Words that can't be used as names.
const KEYWORDS: [&str; 24] = [
    "if", "elif", "else", "while", "for", "in", "def", "return", "break", "continue", "pass", "and", "or", "not",
    "True", "False", "None", "try", "except", "raise", "global", "is", "lambda", "finally",
];

impl Parser {
    // ---- token helpers ----
    fn peek(&self) -> &Tok {
        &self.tokens[self.pos].tok
    }
    fn peek_at(&self, n: usize) -> &Tok {
        &self.tokens[(self.pos + n).min(self.tokens.len() - 1)].tok
    }
    fn line(&self) -> u32 {
        self.tokens[self.pos].line
    }
    fn at(&self, t: &Tok) -> bool {
        self.peek() == t
    }
    fn at_op(&self, op: &str) -> bool {
        matches!(self.peek(), Tok::Op(o) if *o == op)
    }
    fn at_word(&self, w: &str) -> bool {
        matches!(self.peek(), Tok::Name(n) if n == w)
    }
    fn advance(&mut self) -> Tok {
        let t = self.tokens[self.pos].tok.clone();
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        t
    }
    fn eat(&mut self, t: &Tok) -> bool {
        if self.at(t) {
            self.advance();
            true
        } else {
            false
        }
    }
    fn eat_op(&mut self, op: &str) -> bool {
        if self.at_op(op) {
            self.advance();
            true
        } else {
            false
        }
    }
    fn eat_word(&mut self, w: &str) -> bool {
        if self.at_word(w) {
            self.advance();
            true
        } else {
            false
        }
    }
    fn expect_op(&mut self, op: &str) -> R<()> {
        if self.eat_op(op) { Ok(()) } else { Err(self.error(&format!("expected '{op}'"))) }
    }
    fn name(&mut self) -> R<Name> {
        match self.advance() {
            Tok::Name(n) if !KEYWORDS.contains(&n.as_str()) => Ok(Rc::from(n.as_str())),
            _ => {
                self.pos -= 1;
                Err(self.error("expected a name"))
            }
        }
    }
    fn error(&self, msg: &str) -> Error {
        let found = match self.peek() {
            Tok::Name(n) => format!("'{n}'"),
            Tok::Op(o) => format!("'{o}'"),
            Tok::Int(i) => format!("{i}"),
            Tok::Float(f) => format!("{f}"),
            Tok::Str(_) | Tok::FStr(_) => "a string".into(),
            Tok::Newline => "end of line".into(),
            Tok::Indent => "indentation".into(),
            Tok::Dedent => "end of block".into(),
            Tok::Eof => "end of program".into(),
        };
        Error::syntax(self.line(), &format!("{msg} (found {found})"))
    }

    // ---- statements ----

    /// One statement; simple statements on one line may be separated by ';'.
    fn statement(&mut self) -> R<Vec<Stmt>> {
        let line = self.line();
        let kind = match self.peek() {
            Tok::Name(n) => match n.as_str() {
                "if" => return Ok(alloc::vec![self.if_statement()?]),
                "while" => {
                    self.advance();
                    let cond = self.expr()?;
                    let body = self.block()?;
                    if self.at_word("else") {
                        return Err(self.error("'while ... else' is not supported"));
                    }
                    return Ok(alloc::vec![Stmt { line, kind: StmtKind::While(cond, body) }]);
                }
                "for" => {
                    self.advance();
                    let target = self.target_list()?;
                    if !self.eat_word("in") {
                        return Err(self.error("expected 'in'"));
                    }
                    let iter = self.expr_list()?;
                    let body = self.block()?;
                    return Ok(alloc::vec![Stmt { line, kind: StmtKind::For(target, iter, body) }]);
                }
                "def" => {
                    self.advance();
                    let name = self.name()?;
                    self.expect_op("(")?;
                    let (params, defaults) = self.params(")")?;
                    self.expect_op(")")?;
                    if self.eat_op("->") {
                        self.expr()?; // type hint: ignored
                    }
                    let body = self.block()?;
                    let f = Function { name, params, defaults, body };
                    return Ok(alloc::vec![Stmt { line, kind: StmtKind::Def(Rc::new(f)) }]);
                }
                "try" => return Ok(alloc::vec![self.try_statement()?]),
                "class" => return Err(self.error("classes are not supported in SeedOS programs; use functions")),
                "with" => {
                    self.advance();
                    let mut items = Vec::new();
                    loop {
                        let e = self.expr()?;
                        let target = if self.eat_word("as") { Some(self.target_list()?) } else { None };
                        items.push((e, target));
                        if !self.eat_op(",") {
                            break;
                        }
                    }
                    let body = self.block()?;
                    return Ok(alloc::vec![Stmt { line, kind: StmtKind::With(items, body) }]);
                }
                "async" | "await" | "yield" => return Err(self.error("this keyword is not supported in SeedOS programs")),
                _ => self.simple_statement()?,
            },
            _ => self.simple_statement()?,
        };
        let mut out = alloc::vec![Stmt { line, kind }];
        while self.eat_op(";") {
            if self.at(&Tok::Newline) || self.at(&Tok::Eof) {
                break;
            }
            let line = self.line();
            out.push(Stmt { line, kind: self.simple_statement()? });
        }
        if !self.eat(&Tok::Newline) && !self.at(&Tok::Eof) && !self.at(&Tok::Dedent) {
            return Err(self.error("expected end of line"));
        }
        Ok(out)
    }

    /// A module name after `import` / `from`; only SeedOS's built-in modules exist.
    fn module_name(&mut self) -> R<Name> {
        let line = self.line();
        let name = self.name()?;
        let mut full = String::from(&*name);
        while self.eat_op(".") {
            full.push('.');
            full.push_str(&self.name()?);
        }
        if full == "os.path" {
            return Ok(Rc::from("os.path"));
        }
        if full.contains('.') || !(crate::MODULES.contains(&full.as_str()) || full == crate::SCREEN) {
            return Err(Error::syntax(
                line,
                &format!("'import {full}' is not available in SeedOS programs. Available: {}", crate::MODULES.join(", ")),
            ));
        }
        Ok(name)
    }

    fn simple_statement(&mut self) -> R<StmtKind> {
        if self.eat_word("import") {
            let mut modules = Vec::new();
            loop {
                let m = self.module_name()?;
                let alias = if self.eat_word("as") { self.name()? } else { m.clone() };
                modules.push((m, alias));
                if !self.eat_op(",") {
                    break;
                }
            }
            return Ok(StmtKind::Import(modules));
        }
        if self.eat_word("from") {
            let m = self.module_name()?;
            if !self.eat_word("import") {
                return Err(self.error("expected 'import'"));
            }
            if self.eat_op("*") {
                return Ok(StmtKind::FromImport(m, Vec::new(), true));
            }
            let parens = self.eat_op("(");
            let mut names = Vec::new();
            loop {
                let n = self.name()?;
                let alias = if self.eat_word("as") { self.name()? } else { n.clone() };
                names.push((n, alias));
                if !self.eat_op(",") || (parens && self.at_op(")")) {
                    break;
                }
            }
            if parens {
                self.expect_op(")")?;
            }
            return Ok(StmtKind::FromImport(m, names, false));
        }
        if self.eat_word("pass") {
            return Ok(StmtKind::Pass);
        }
        if self.eat_word("break") {
            return Ok(StmtKind::Break);
        }
        if self.eat_word("continue") {
            return Ok(StmtKind::Continue);
        }
        if self.eat_word("return") {
            if self.at(&Tok::Newline) || self.at_op(";") || self.at(&Tok::Eof) {
                return Ok(StmtKind::Return(None));
            }
            return Ok(StmtKind::Return(Some(self.expr_list()?)));
        }
        if self.eat_word("raise") {
            if self.at(&Tok::Newline) || self.at(&Tok::Eof) {
                return Ok(StmtKind::Raise(None));
            }
            return Ok(StmtKind::Raise(Some(self.expr()?)));
        }
        if self.eat_word("global") || self.eat_word("nonlocal") {
            let mut names = alloc::vec![self.name()?];
            while self.eat_op(",") {
                names.push(self.name()?);
            }
            return Ok(StmtKind::Global(names));
        }

        // Expression, assignment or augmented assignment.
        let first = self.expr_list()?;
        if let Some(op) = self.aug_op() {
            self.advance();
            let target = to_target(first).map_err(|m| self.error(m))?;
            let value = self.expr_list()?;
            return Ok(StmtKind::AugAssign(target, op, value));
        }
        if self.at_op(":") {
            // annotated assignment "x: int = 5": skip the type
            self.advance();
            self.expr()?;
            if !self.at_op("=") {
                return Ok(StmtKind::Pass);
            }
        }
        if self.at_op("=") {
            let mut targets = alloc::vec![first];
            let mut value;
            loop {
                self.expect_op("=")?;
                value = self.expr_list()?;
                if !self.at_op("=") {
                    break;
                }
                targets.push(value);
            }
            let targets = targets.into_iter().map(to_target).collect::<Result<Vec<_>, _>>().map_err(|m| self.error(m))?;
            return Ok(StmtKind::Assign(targets, value));
        }
        Ok(StmtKind::Expr(first))
    }

    fn aug_op(&self) -> Option<BinOp> {
        match self.peek() {
            Tok::Op("+=") => Some(BinOp::Add),
            Tok::Op("-=") => Some(BinOp::Sub),
            Tok::Op("*=") => Some(BinOp::Mul),
            Tok::Op("/=") => Some(BinOp::Div),
            Tok::Op("//=") => Some(BinOp::FloorDiv),
            Tok::Op("%=") => Some(BinOp::Mod),
            Tok::Op("**=") => Some(BinOp::Pow),
            _ => None,
        }
    }

    fn if_statement(&mut self) -> R<Stmt> {
        let line = self.line();
        self.advance(); // if
        let mut branches = alloc::vec![(self.expr()?, self.block()?)];
        let mut otherwise = Vec::new();
        loop {
            if self.eat_word("elif") {
                branches.push((self.expr()?, self.block()?));
            } else if self.eat_word("else") {
                otherwise = self.block()?;
                break;
            } else {
                break;
            }
        }
        Ok(Stmt { line, kind: StmtKind::If(branches, otherwise) })
    }

    fn try_statement(&mut self) -> R<Stmt> {
        let line = self.line();
        self.advance(); // try
        let body = self.block()?;
        let mut handlers = Vec::new();
        while self.eat_word("except") {
            let mut kinds = Vec::new();
            let mut name = None;
            if !self.at_op(":") {
                if self.eat_op("(") {
                    kinds.push(self.name()?);
                    while self.eat_op(",") {
                        kinds.push(self.name()?);
                    }
                    self.expect_op(")")?;
                } else {
                    kinds.push(self.name()?);
                }
                if self.eat_word("as") {
                    name = Some(self.name()?);
                }
            }
            handlers.push(Handler { kinds, name, body: self.block()? });
        }
        if self.eat_word("else") {
            return Err(self.error("'try ... else' is not supported"));
        }
        if self.eat_word("finally") {
            // Run `finally` as a normal block after the try (good enough here).
            let finally = self.block()?;
            let mut stmts = alloc::vec![Stmt { line, kind: StmtKind::Try(body, handlers) }];
            stmts.extend(finally);
            return Ok(Stmt { line, kind: StmtKind::If(alloc::vec![(Expr::Bool(true), stmts)], Vec::new()) });
        }
        if handlers.is_empty() {
            return Err(self.error("expected 'except'"));
        }
        Ok(Stmt { line, kind: StmtKind::Try(body, handlers) })
    }

    /// ":" then either an indented block, or simple statements on the same line.
    fn block(&mut self) -> R<Vec<Stmt>> {
        self.expect_op(":")?;
        if !self.eat(&Tok::Newline) {
            return self.statement(); // e.g.  if x: return 1
        }
        if !self.eat(&Tok::Indent) {
            return Err(self.error("expected an indented block"));
        }
        let mut stmts = Vec::new();
        while !self.eat(&Tok::Dedent) {
            if self.at(&Tok::Eof) {
                break;
            }
            if self.eat(&Tok::Newline) {
                continue;
            }
            stmts.extend(self.statement()?);
        }
        Ok(stmts)
    }

    fn params(&mut self, end: &str) -> R<(Vec<Name>, Vec<Expr>)> {
        let mut params = Vec::new();
        let mut defaults = Vec::new();
        while !self.at_op(end) {
            if self.at_op("*") {
                return Err(self.error("*args / **kwargs are not supported"));
            }
            params.push(self.name()?);
            if end == ")" && self.eat_op(":") {
                self.expr()?; // type hint: ignored
            }
            if self.eat_op("=") {
                defaults.push(self.expr()?);
            } else if !defaults.is_empty() {
                return Err(self.error("parameter without default after one with default"));
            }
            if !self.eat_op(",") {
                break;
            }
        }
        Ok((params, defaults))
    }

    /// Loop variable(s): `x` or `i, x`
    fn target_list(&mut self) -> R<Target> {
        let mut targets = Vec::new();
        loop {
            if self.eat_op("(") {
                targets.push(self.target_list()?);
                self.expect_op(")")?;
            } else {
                targets.push(Target::Name(self.name()?));
            }
            if !self.eat_op(",") || self.at_word("in") {
                break;
            }
        }
        Ok(if targets.len() == 1 { targets.pop().unwrap() } else { Target::Tuple(targets) })
    }

    // ---- expressions ----

    /// `a` or a bare tuple `a, b, c`.
    fn expr_list(&mut self) -> R<Expr> {
        let first = self.expr()?;
        if !self.at_op(",") {
            return Ok(first);
        }
        let mut items = alloc::vec![first];
        while self.eat_op(",") {
            if self.ends_expr() {
                break;
            }
            items.push(self.expr()?);
        }
        Ok(Expr::Tuple(items))
    }

    fn ends_expr(&self) -> bool {
        matches!(self.peek(), Tok::Newline | Tok::Eof | Tok::Op("=") | Tok::Op(")") | Tok::Op(":") | Tok::Op(";"))
    }

    pub fn expr(&mut self) -> R<Expr> {
        if self.eat_word("lambda") {
            let (params, defaults) = self.params(":")?;
            self.expect_op(":")?;
            let line = self.line();
            let body = self.expr()?;
            let f = Function { name: Rc::from("<lambda>"), params, defaults, body: alloc::vec![Stmt { line, kind: StmtKind::Return(Some(body)) }] };
            return Ok(Expr::Lambda(Rc::new(f)));
        }
        let value = self.or_expr()?;
        if self.at_word("if") {
            self.advance();
            let cond = self.or_expr()?;
            if !self.eat_word("else") {
                return Err(self.error("expected 'else'"));
            }
            let other = self.expr()?;
            return Ok(Expr::IfElse(Box::new(cond), Box::new(value), Box::new(other)));
        }
        Ok(value)
    }

    fn or_expr(&mut self) -> R<Expr> {
        let mut left = self.and_expr()?;
        while self.eat_word("or") {
            left = Expr::Or(Box::new(left), Box::new(self.and_expr()?));
        }
        Ok(left)
    }

    fn and_expr(&mut self) -> R<Expr> {
        let mut left = self.not_expr()?;
        while self.eat_word("and") {
            left = Expr::And(Box::new(left), Box::new(self.not_expr()?));
        }
        Ok(left)
    }

    fn not_expr(&mut self) -> R<Expr> {
        if self.eat_word("not") {
            return Ok(Expr::Not(Box::new(self.not_expr()?)));
        }
        self.comparison()
    }

    fn comparison(&mut self) -> R<Expr> {
        let first = self.arith()?;
        let mut rest = Vec::new();
        loop {
            let op = match self.peek() {
                Tok::Op("==") => CmpOp::Eq,
                Tok::Op("!=") => CmpOp::Ne,
                Tok::Op("<") => CmpOp::Lt,
                Tok::Op("<=") => CmpOp::Le,
                Tok::Op(">") => CmpOp::Gt,
                Tok::Op(">=") => CmpOp::Ge,
                Tok::Name(n) if n == "in" => CmpOp::In,
                Tok::Name(n) if n == "is" => {
                    if matches!(self.peek_at(1), Tok::Name(n) if n == "not") {
                        self.advance();
                        CmpOp::IsNot
                    } else {
                        CmpOp::Is
                    }
                }
                Tok::Name(n) if n == "not" && matches!(self.peek_at(1), Tok::Name(m) if m == "in") => {
                    self.advance();
                    CmpOp::NotIn
                }
                _ => break,
            };
            self.advance();
            rest.push((op, self.arith()?));
        }
        Ok(if rest.is_empty() { first } else { Expr::Compare(Box::new(first), rest) })
    }

    fn arith(&mut self) -> R<Expr> {
        let mut left = self.term()?;
        loop {
            let op = if self.eat_op("+") {
                BinOp::Add
            } else if self.eat_op("-") {
                BinOp::Sub
            } else {
                break;
            };
            left = Expr::Binary(Box::new(left), op, Box::new(self.term()?));
        }
        Ok(left)
    }

    fn term(&mut self) -> R<Expr> {
        let mut left = self.factor()?;
        loop {
            let op = if self.eat_op("*") {
                BinOp::Mul
            } else if self.eat_op("/") {
                BinOp::Div
            } else if self.eat_op("//") {
                BinOp::FloorDiv
            } else if self.eat_op("%") {
                BinOp::Mod
            } else {
                break;
            };
            left = Expr::Binary(Box::new(left), op, Box::new(self.factor()?));
        }
        Ok(left)
    }

    fn factor(&mut self) -> R<Expr> {
        if self.eat_op("-") {
            return Ok(Expr::Unary(UnOp::Neg, Box::new(self.factor()?)));
        }
        if self.eat_op("+") {
            return Ok(Expr::Unary(UnOp::Pos, Box::new(self.factor()?)));
        }
        let base = self.postfix()?;
        if self.eat_op("**") {
            return Ok(Expr::Binary(Box::new(base), BinOp::Pow, Box::new(self.factor()?)));
        }
        Ok(base)
    }

    fn postfix(&mut self) -> R<Expr> {
        let mut e = self.atom()?;
        loop {
            if self.eat_op("(") {
                let mut args = Vec::new();
                let mut kwargs = Vec::new();
                while !self.at_op(")") {
                    if self.at_op("*") {
                        return Err(self.error("*args in calls are not supported"));
                    }
                    if matches!(self.peek(), Tok::Name(_)) && matches!(self.peek_at(1), Tok::Op("=")) {
                        let name = self.name()?;
                        self.advance(); // =
                        kwargs.push((name, self.expr()?));
                    } else {
                        let arg = self.expr()?;
                        if self.at_word("for") {
                            // generator argument: sum(x for x in xs) → treat as a list comprehension
                            args.push(self.comprehension(arg)?);
                        } else {
                            args.push(arg);
                        }
                    }
                    if !self.eat_op(",") {
                        break;
                    }
                }
                self.expect_op(")")?;
                e = Expr::Call(Box::new(e), args, kwargs);
            } else if self.eat_op("[") {
                let start = if self.at_op(":") { None } else { Some(Box::new(self.expr()?)) };
                if self.eat_op(":") {
                    let end = if self.at_op("]") { None } else { Some(Box::new(self.expr()?)) };
                    if self.eat_op(":") {
                        return Err(self.error("slice steps (a[::2]) are not supported"));
                    }
                    self.expect_op("]")?;
                    e = Expr::Slice(Box::new(e), start, end);
                } else {
                    self.expect_op("]")?;
                    e = Expr::Index(Box::new(e), start.ok_or_else(|| self.error("expected an index"))?);
                }
            } else if self.eat_op(".") {
                e = Expr::Attr(Box::new(e), self.name()?);
            } else {
                return Ok(e);
            }
        }
    }

    fn comprehension(&mut self, element: Expr) -> R<Expr> {
        self.advance(); // for
        let target = self.target_list()?;
        if !self.eat_word("in") {
            return Err(self.error("expected 'in'"));
        }
        let iter = self.or_expr()?;
        let cond = if self.eat_word("if") { Some(Box::new(self.or_expr()?)) } else { None };
        if self.at_word("for") {
            return Err(self.error("nested comprehensions are not supported"));
        }
        Ok(Expr::ListComp(Box::new(element), Box::new(target), Box::new(iter), cond))
    }

    fn atom(&mut self) -> R<Expr> {
        let line = self.line();
        match self.advance() {
            Tok::Int(i) => Ok(Expr::Int(i)),
            Tok::Float(f) => Ok(Expr::Float(f)),
            Tok::Str(s) => {
                // "a" "b" → "ab"
                let mut s = s;
                while let Tok::Str(more) = self.peek() {
                    s.push_str(&more.clone());
                    self.advance();
                }
                Ok(Expr::Str(Rc::from(s.as_str())))
            }
            Tok::FStr(s) => Ok(Expr::FStr(fstring_parts(&s, line)?)),
            Tok::Name(n) => match n.as_str() {
                "True" => Ok(Expr::Bool(true)),
                "False" => Ok(Expr::Bool(false)),
                "None" => Ok(Expr::None),
                w if KEYWORDS.contains(&w) => {
                    self.pos -= 1;
                    Err(self.error("unexpected keyword"))
                }
                _ => Ok(Expr::Name(Rc::from(n.as_str()))),
            },
            Tok::Op("(") => {
                if self.eat_op(")") {
                    return Ok(Expr::Tuple(Vec::new()));
                }
                let first = self.expr()?;
                if self.at_word("for") {
                    let c = self.comprehension(first)?;
                    self.expect_op(")")?;
                    return Ok(c);
                }
                if self.eat_op(")") {
                    return Ok(first);
                }
                let mut items = alloc::vec![first];
                while self.eat_op(",") {
                    if self.at_op(")") {
                        break;
                    }
                    items.push(self.expr()?);
                }
                self.expect_op(")")?;
                Ok(Expr::Tuple(items))
            }
            Tok::Op("[") => {
                if self.eat_op("]") {
                    return Ok(Expr::List(Vec::new()));
                }
                let first = self.expr()?;
                if self.at_word("for") {
                    let c = self.comprehension(first)?;
                    self.expect_op("]")?;
                    return Ok(c);
                }
                let mut items = alloc::vec![first];
                while self.eat_op(",") {
                    if self.at_op("]") {
                        break;
                    }
                    items.push(self.expr()?);
                }
                self.expect_op("]")?;
                Ok(Expr::List(items))
            }
            Tok::Op("{") => {
                let mut pairs = Vec::new();
                while !self.at_op("}") {
                    let k = self.expr()?;
                    self.expect_op(":")?;
                    pairs.push((k, self.expr()?));
                    if !self.eat_op(",") {
                        break;
                    }
                }
                self.expect_op("}")?;
                Ok(Expr::Dict(pairs))
            }
            _ => {
                self.pos -= 1;
                Err(self.error("expected a value"))
            }
        }
    }
}

/// Turn a parsed expression into an assignment target.
fn to_target(e: Expr) -> Result<Target, &'static str> {
    match e {
        Expr::Name(n) => Ok(Target::Name(n)),
        Expr::Index(obj, idx) => Ok(Target::Index(*obj, *idx)),
        Expr::Tuple(items) | Expr::List(items) => Ok(Target::Tuple(items.into_iter().map(to_target).collect::<Result<_, _>>()?)),
        Expr::Attr(..) => Err("assigning to attributes is not supported"),
        _ => Err("can't assign to this"),
    }
}

/// Split f"total: {a + b:.2f}!" into text and expression parts.
fn fstring_parts(s: &str, line: u32) -> Result<Vec<FPart>, Error> {
    let mut parts = Vec::new();
    let mut text = String::new();
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '{' if chars.get(i + 1) == Some(&'{') => {
                text.push('{');
                i += 2;
            }
            '}' if chars.get(i + 1) == Some(&'}') => {
                text.push('}');
                i += 2;
            }
            '{' => {
                if !text.is_empty() {
                    parts.push(FPart::Text(Rc::from(text.as_str())));
                    text.clear();
                }
                // Find the matching '}' (respecting nested brackets and quotes).
                let mut depth = 0;
                let mut j = i + 1;
                let mut quote = None;
                let mut colon = None;
                while j < chars.len() {
                    let c = chars[j];
                    match (quote, c) {
                        (Some(q), c) if c == q => quote = None,
                        (Some(_), _) => {}
                        (None, '\'' | '"') => quote = Some(c),
                        (None, '(' | '[' | '{') => depth += 1,
                        (None, ')' | ']') => depth -= 1,
                        (None, '}') if depth == 0 => break,
                        (None, '}') => depth -= 1,
                        (None, ':') if depth == 0 && colon.is_none() => colon = Some(j),
                        (None, '!') if depth == 0 && chars.get(j + 1) != Some(&'=') && colon.is_none() => colon = Some(j),
                        _ => {}
                    }
                    j += 1;
                }
                if j >= chars.len() {
                    return Err(Error::syntax(line, "f-string: missing '}'"));
                }
                let expr_end = colon.unwrap_or(j);
                let code: String = chars[i + 1..expr_end].iter().collect();
                let spec = colon.map(|c| chars[c + 1..j].iter().collect::<String>());
                let spec = spec.map(|s| s.trim_start_matches(|c| c == 'r' || c == 's' || c == 'a').trim_start_matches(':').into());
                let tokens = tokenize(code.trim())?;
                let mut p = Parser { tokens, pos: 0 };
                let e = p.expr().map_err(|e| Error::syntax(line, &format!("in f-string: {}", e.message)))?;
                parts.push(FPart::Expr(e, spec));
                i = j + 1;
            }
            c => {
                text.push(c);
                i += 1;
            }
        }
    }
    if !text.is_empty() {
        parts.push(FPart::Text(Rc::from(text.as_str())));
    }
    Ok(parts)
}
