//! The syntax tree: what a program means, as a tree of nodes.
//!
//! `return a + b * 2` becomes  Return(Binary(Name(a), Add, Binary(Name(b), Mul, Int(2))))

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

pub type Name = Rc<str>;

#[derive(Debug)]
pub enum Expr {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    /// f"..." : literal text and {expression:format} parts
    FStr(Vec<FPart>),
    Name(Name),
    List(Vec<Expr>),
    Tuple(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    /// [expr for target in iterable if condition]
    ListComp(Box<Expr>, Box<Target>, Box<Expr>, Option<Box<Expr>>),
    Unary(UnOp, Box<Expr>),
    Binary(Box<Expr>, BinOp, Box<Expr>),
    /// a < b <= c  (chained comparisons)
    Compare(Box<Expr>, Vec<(CmpOp, Expr)>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
    /// value_if_true if condition else value_if_false
    IfElse(Box<Expr>, Box<Expr>, Box<Expr>),
    /// function(args, name=value)
    Call(Box<Expr>, Vec<Expr>, Vec<(Name, Expr)>),
    Attr(Box<Expr>, Name),
    Index(Box<Expr>, Box<Expr>),
    Slice(Box<Expr>, Option<Box<Expr>>, Option<Box<Expr>>),
    Lambda(Rc<Function>),
}

#[derive(Debug)]
pub enum FPart {
    Text(Rc<str>),
    Expr(Expr, Option<String>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UnOp {
    Neg,
    Pos,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
    Is,
    IsNot,
}

/// Something that can be assigned to.
#[derive(Debug)]
pub enum Target {
    Name(Name),
    Index(Expr, Expr),
    Tuple(Vec<Target>),
}

#[derive(Debug)]
pub struct Stmt {
    pub line: u32,
    pub kind: StmtKind,
}

#[derive(Debug)]
pub enum StmtKind {
    Expr(Expr),
    /// a = b = value
    Assign(Vec<Target>, Expr),
    /// a += value
    AugAssign(Target, BinOp, Expr),
    /// if / elif ... / else
    If(Vec<(Expr, Vec<Stmt>)>, Vec<Stmt>),
    While(Expr, Vec<Stmt>),
    For(Target, Expr, Vec<Stmt>),
    Def(Rc<Function>),
    Return(Option<Expr>),
    Break,
    Continue,
    Pass,
    Global(Vec<Name>),
    /// try: body  except [Kind] [as name]: handler ...
    Try(Vec<Stmt>, Vec<Handler>),
    Raise(Option<Expr>),
    /// import math, random as r   →  [(module, name to bind)]
    Import(Vec<(Name, Name)>),
    /// from math import sqrt, pi as PI  →  (module, [(member, name to bind)], `*`?)
    FromImport(Name, Vec<(Name, Name)>, bool),
    /// with open(path) as f: body   (files are closed when the block ends)
    With(Vec<(Expr, Option<Target>)>, Vec<Stmt>),
}

#[derive(Debug)]
pub struct Handler {
    /// Exception kinds this handler catches (empty = everything).
    pub kinds: Vec<Name>,
    pub name: Option<Name>,
    pub body: Vec<Stmt>,
}

#[derive(Debug)]
pub struct Function {
    pub name: Name,
    pub params: Vec<Name>,
    /// Default values for the LAST params.
    pub defaults: Vec<Expr>,
    pub body: Vec<Stmt>,
}
