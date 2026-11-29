//! Stage 1: the lexer. Cuts program text into tokens ("words").
//!
//! `if x > 2:\n    print(x)` becomes
//!   Name(if) Name(x) Op(>) Int(2) Op(:) Newline Indent Name(print) Op(() ...
//!
//! Python uses indentation for blocks, so the lexer tracks it and emits
//! Indent / Dedent tokens when it changes. Newlines inside brackets are
//! ignored (so a long list can span several lines).

use crate::Error;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Name(String),
    Int(i64),
    Float(f64),
    Str(String),
    /// f"..." — the raw text between the quotes; the parser splits out {expressions}.
    FStr(String),
    Op(&'static str),
    Newline,
    Indent,
    Dedent,
    Eof,
}

#[derive(Clone, Debug)]
pub struct Token {
    pub tok: Tok,
    pub line: u32,
}

const OPS: [&str; 39] = [
    "**=", "//=", "...", "**", "//", "==", "!=", "<=", ">=", "+=", "-=", "*=", "/=", "%=", "->", "(", ")", "[", "]",
    "{", "}", ",", ":", ".", ";", "+", "-", "*", "/", "%", "<", ">", "=", "&", "|", "^", "~", "@", "!",
];

pub fn tokenize(src: &str) -> Result<Vec<Token>, Error> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut indents = alloc::vec![0usize];
    let mut i = 0;
    let mut line = 1u32;
    let mut depth = 0i32; // open brackets
    let mut at_line_start = true;

    while i < chars.len() {
        // Indentation at the start of a logical line.
        if at_line_start && depth == 0 {
            let mut width = 0;
            let mut j = i;
            while j < chars.len() && (chars[j] == ' ' || chars[j] == '\t') {
                width += if chars[j] == '\t' { 4 } else { 1 };
                j += 1;
            }
            // Blank or comment-only lines don't count.
            if j >= chars.len() || chars[j] == '\n' || chars[j] == '#' || chars[j] == '\r' {
                while j < chars.len() && chars[j] != '\n' {
                    j += 1;
                }
                i = j;
                if i < chars.len() {
                    i += 1;
                    line += 1;
                }
                continue;
            }
            let current = *indents.last().unwrap();
            if width > current {
                indents.push(width);
                out.push(Token { tok: Tok::Indent, line });
            } else {
                while width < *indents.last().unwrap() {
                    indents.pop();
                    out.push(Token { tok: Tok::Dedent, line });
                }
                if width != *indents.last().unwrap() {
                    return Err(Error::syntax(line, "indentation doesn't match any outer block"));
                }
            }
            i = j;
            at_line_start = false;
        }

        let c = chars[i];
        match c {
            '\n' => {
                if depth == 0 {
                    push_newline(&mut out, line);
                    at_line_start = true;
                }
                line += 1;
                i += 1;
            }
            ' ' | '\t' | '\r' => i += 1,
            '#' => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '\\' if chars.get(i + 1) == Some(&'\n') => {
                // line continuation
                i += 2;
                line += 1;
            }
            '0'..='9' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '_') {
                    i += 1;
                }
                let mut is_float = false;
                if i < chars.len() && chars[i] == '.' && chars.get(i + 1).is_none_or(|c| c.is_ascii_digit() || !c.is_alphabetic()) {
                    is_float = true;
                    i += 1;
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
                    let mut j = i + 1;
                    if j < chars.len() && (chars[j] == '+' || chars[j] == '-') {
                        j += 1;
                    }
                    if j < chars.len() && chars[j].is_ascii_digit() {
                        is_float = true;
                        i = j;
                        while i < chars.len() && chars[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                }
                let text: String = chars[start..i].iter().filter(|c| **c != '_').collect();
                let tok = if is_float {
                    Tok::Float(text.parse().map_err(|_| Error::syntax(line, "bad number"))?)
                } else {
                    Tok::Int(text.parse().map_err(|_| Error::syntax(line, "number too large"))?)
                };
                out.push(Token { tok, line });
            }
            c if c.is_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let word: String = chars[start..i].iter().collect();
                // String prefixes: f"..", r"..", rf"..", b".."
                let lower = word.to_ascii_lowercase();
                if i < chars.len() && (chars[i] == '"' || chars[i] == '\'') && matches!(lower.as_str(), "f" | "r" | "rf" | "fr" | "b") {
                    let (text, end, lines) = read_string(&chars, i, lower.contains('r'), line)?;
                    let tok = if lower.contains('f') { Tok::FStr(text) } else { Tok::Str(text) };
                    out.push(Token { tok, line });
                    line += lines;
                    i = end;
                } else {
                    out.push(Token { tok: Tok::Name(word), line });
                }
            }
            '"' | '\'' => {
                let (text, end, lines) = read_string(&chars, i, false, line)?;
                out.push(Token { tok: Tok::Str(text), line });
                line += lines;
                i = end;
            }
            _ => {
                let rest: String = chars[i..chars.len().min(i + 3)].iter().collect();
                let op = OPS.iter().find(|op| rest.starts_with(**op)).ok_or_else(|| {
                    Error::syntax(line, &alloc::format!("unexpected character '{c}'"))
                })?;
                match *op {
                    "(" | "[" | "{" => depth += 1,
                    ")" | "]" | "}" => depth -= 1,
                    _ => {}
                }
                out.push(Token { tok: Tok::Op(op), line });
                i += op.chars().count();
            }
        }
    }
    push_newline(&mut out, line);
    while indents.len() > 1 {
        indents.pop();
        out.push(Token { tok: Tok::Dedent, line });
    }
    out.push(Token { tok: Tok::Eof, line });
    Ok(out)
}

fn push_newline(out: &mut Vec<Token>, line: u32) {
    if !matches!(out.last().map(|t| &t.tok), None | Some(Tok::Newline) | Some(Tok::Indent) | Some(Tok::Dedent)) {
        out.push(Token { tok: Tok::Newline, line });
    }
}

/// Read a string literal starting at the quote `chars[i]`.
/// Returns (text, index after it, number of newlines inside).
fn read_string(chars: &[char], i: usize, raw: bool, line: u32) -> Result<(String, usize, u32), Error> {
    let q = chars[i];
    let triple = chars.get(i + 1) == Some(&q) && chars.get(i + 2) == Some(&q);
    let mut j = if triple { i + 3 } else { i + 1 };
    let mut text = String::new();
    let mut lines = 0;
    loop {
        let Some(&c) = chars.get(j) else {
            return Err(Error::syntax(line, "string is never closed"));
        };
        if c == q && (!triple || (chars.get(j + 1) == Some(&q) && chars.get(j + 2) == Some(&q))) {
            return Ok((text, if triple { j + 3 } else { j + 1 }, lines));
        }
        if c == '\n' {
            if !triple {
                return Err(Error::syntax(line, "string is never closed (missing quote)"));
            }
            lines += 1;
        }
        if c == '\\' && !raw {
            j += 1;
            let e = *chars.get(j).ok_or_else(|| Error::syntax(line, "string is never closed"))?;
            match e {
                'n' => text.push('\n'),
                't' => text.push('\t'),
                'r' => text.push('\r'),
                '0' => text.push('\0'),
                '\\' | '\'' | '"' => text.push(e),
                '\n' => lines += 1,
                other => {
                    text.push('\\');
                    text.push(other);
                }
            }
        } else {
            text.push(c);
        }
        j += 1;
    }
}
