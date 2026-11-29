//! The brain: SeedOS's AI logic, on top of the language model.
//!
//! - `Router`: decides what a plain-language request means
//!   (create a program / run one / just answer).
//! - `Builder`: writes a program — prompt with the rules, pull the code out
//!   of the answer, check it with the interpreter, feed errors back, retry.
//! - `program_aex` / `ProgramInfo`: package a program as an .aex file and
//!   read the description back.
//!
//! The kernel decides; this library only proposes (no saving, no running).

#![no_std]

extern crate alloc;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use llm::{BpeTokenizer, ChatSession, Qwen, Sampler};

// ---------------------------------------------------------------------------
// Router: what does the user want?
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    /// Write a new program.
    Create,
    /// Run this existing program.
    Run(String),
    /// Just answer with text.
    Answer,
}

/// The router's decision, and whether it is sure (rules) or guessing (AI).
#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub action: Action,
    /// false = the model guessed; ask the user to confirm.
    pub sure: bool,
}

pub struct Router {
    session: ChatSession,
    /// The model's built-in preference for each option (measured with an
    /// empty request), subtracted from every decision ("calibration").
    bias: Vec<f32>,
}

const ROUTER_PROMPT: &str = "You sort requests for an operating system. Answer with a single number.";
const RUN_WORDS: [&str; 8] = ["run", "start", "open", "launch", "play", "use", "show", "load"];
const CREATE_WORDS: [&str; 7] = ["make", "create", "write", "build", "generate", "code", "develop"];
const THING_WORDS: [&str; 9] = ["program", "app", "application", "tool", "game", "utility", "calculator", "script", "editor"];
const QUESTION_WORDS: [&str; 12] = ["what", "how", "why", "when", "where", "who", "which", "explain", "is", "are", "can", "does"];

fn router_question(request: &str, apps: &[&str]) -> String {
    let list = if apps.is_empty() { String::from("(none)") } else { apps.join(", ") };
    format!(
        "Request: \"{request}\"\nExisting programs: {list}\n\nWhat should the system do?\n\
         1. Create a new program\n2. Run an existing program\n3. Answer a question\n\nAnswer with the number only."
    )
}

impl Router {
    pub fn new(model: &mut Qwen, tokenizer: &BpeTokenizer) -> Router {
        let session = ChatSession::new(model, tokenizer, ROUTER_PROMPT, |_, _| {});
        let bias = session.option_scores(model, tokenizer, &router_question("", &[]), 3);
        Router { session, bias }
    }

    /// Decide what `request` means, given the names of existing programs.
    pub fn decide(&self, model: &mut Qwen, tokenizer: &BpeTokenizer, request: &str, apps: &[&str]) -> Decision {
        let sure = |action| Decision { action, sure: true };
        let guess = |action| Decision { action, sure: false };
        let lower = request.to_lowercase();
        let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
        let has = |list: &[&str]| words.iter().any(|w| list.contains(w));
        let mentioned = apps.iter().find(|a| words.contains(&a.to_lowercase().as_str()));

        // Clear cases need no AI.
        if let Some(app) = mentioned {
            if has(&RUN_WORDS) && !has(&CREATE_WORDS) {
                return sure(Action::Run(app.to_string())); // "start the calculator"
            }
        }
        if has(&CREATE_WORDS) && has(&THING_WORDS) {
            return sure(Action::Create); // "make me a calculator", "write a program that..."
        }
        if request.trim_end().ends_with('?') || words.first().is_some_and(|w| QUESTION_WORDS.contains(w)) {
            return sure(Action::Answer); // "how do I reverse a list?"
        }

        // Unclear: ask the model, corrected for its built-in bias.
        let scores = self.session.option_scores(model, tokenizer, &router_question(request, apps), 3);
        let mut best = 0;
        for i in 0..3 {
            if scores[i] - self.bias[i] > scores[best] - self.bias[best] {
                best = i;
            }
        }
        guess(match best {
            0 => Action::Create,
            1 if !apps.is_empty() => {
                if let Some(app) = mentioned {
                    return guess(Action::Run(app.to_string()));
                }
                // Which one? Let the model pick from a numbered list.
                let options: Vec<String> = apps.iter().take(9).enumerate().map(|(i, a)| format!("{}. {a}", i + 1)).collect();
                let q = format!("Request: \"{request}\"\nWhich program?\n{}\n\nAnswer with the number only.", options.join("\n"));
                let pick = self.session.choose(model, tokenizer, &q, options.len());
                Action::Run(apps[pick].to_string())
            }
            1 => Action::Create, // "run" but nothing exists yet
            _ => Action::Answer,
        })
    }
}

// ---------------------------------------------------------------------------
// Builder: write a program that passes the interpreter's checks
// ---------------------------------------------------------------------------

/// The rules the model must follow (it is told exactly what SeedOS supports).
pub const BUILDER_PROMPT: &str = "You write programs for SeedOS, an operating system, in a small subset of Python.
Allowed: variables, numbers, strings, lists, dicts, if/elif/else, while, for, def, return, try/except, f-strings,
and the functions print, input, int, float, str, len, range, round, abs, min, max, sum, sorted.
Modules you may import: math, random, time, sys, string, os. No other imports, no classes.
Files: use open() (also with open(...) as f) and os: listdir, mkdir, remove, rename, getcwd, chdir, os.path.
The disk has the folders /home (the user's files), /apps (programs) and /system.
Programs run in a text console: read a line with input() and show text with print().
Interactive programs should keep running in a loop; SeedOS ends them when the user types quit.
Catch bad input with try/except and print a helpful message instead of crashing.
Keep the program short and simple. Do not repeat these instructions in the code.
Write the complete program in one ```python code block. Do not explain it.";

pub struct Builder {
    session: ChatSession,
    helper: ChatSession,
}

pub struct Program {
    pub source: String,
    /// How many tries it took (1 = first answer was valid).
    pub attempts: u32,
    /// Capabilities it needs, e.g. ["console", "files"] (goes into the manifest).
    pub requires: Vec<&'static str>,
}

/// Which capabilities a program's code uses: always "console"; "files"
/// if it uses open() or os.
pub fn needs(source: &str) -> Vec<&'static str> {
    let mut caps = alloc::vec!["console"];
    let uses_files = source.contains("open(") || source.lines().any(|l| {
        let l = l.trim_start();
        l.starts_with("import os") || l.starts_with("from os")
    });
    if uses_files {
        caps.push(script::FILES);
    }
    caps
}

/// What the builder reports while it works.
/// The reporter returns `false` to stop the builder (e.g. the user pressed Ctrl-C).
pub enum Progress<'a> {
    /// A piece of the model's answer.
    Text(&'a [u8]),
    /// A try failed the check; the builder will ask for a fix.
    Retry { attempt: u32, error: &'a str },
}

const MAX_ANSWER: usize = 1200;

impl Builder {
    pub fn new(model: &mut Qwen, tokenizer: &BpeTokenizer) -> Builder {
        Builder {
            session: ChatSession::new(model, tokenizer, BUILDER_PROMPT, |_, _| {}),
            helper: ChatSession::new(model, tokenizer, "Answer with as few words as possible.", |_, _| {}),
        }
    }

    /// Write a program for `request`. Checks it with the interpreter and asks
    /// the model to fix errors, up to `max_attempts` times.
    pub fn write_program(
        &self,
        model: &mut Qwen,
        tokenizer: &BpeTokenizer,
        sampler: &mut Sampler,
        request: &str,
        max_attempts: u32,
        mut report: impl FnMut(Progress) -> bool,
    ) -> Result<Program, String> {
        let mut question = format!("Write a SeedOS program: {request}");
        let mut last_error = String::new();
        for attempt in 1..=max_attempts {
            let answer = match self.generate(model, tokenizer, sampler, &question, &mut report) {
                Answer::Stopped => return Err(String::from("stopped")),
                Answer::Looped(text) => {
                    last_error = String::from("the answer started repeating itself");
                    if !report(Progress::Retry { attempt, error: &last_error }) {
                        return Err(String::from("stopped"));
                    }
                    let _ = text;
                    question = format!(
                        "Write a SeedOS program: {request}\nYour last answer got stuck repeating itself. \
                         Write a shorter program, without comments, in one ```python code block."
                    );
                    continue;
                }
                Answer::Done(text) => text,
            };
            let Some(code) = extract_code(&answer) else {
                last_error = String::from("the answer contained no ```python code block");
                if !report(Progress::Retry { attempt, error: &last_error }) {
                    return Err(String::from("stopped"));
                }
                question = format!("Write a SeedOS program: {request}\nReply with the program in one ```python code block.");
                continue;
            };
            match script::check(&code).and_then(|()| trial_run(&code)) {
                Ok(()) => return Ok(Program { requires: needs(&code), source: code, attempts: attempt }),
                Err(e) => {
                    last_error = e.to_string();
                    if !report(Progress::Retry { attempt, error: &last_error }) {
                        return Err(String::from("stopped"));
                    }
                    question = format!(
                        "This SeedOS program has an error: {last_error}\nRemember: only import math, random, time, sys, string; no classes.\n\
                         Fix it and reply with the complete program in one ```python code block.\n\n```python\n{code}\n```"
                    );
                }
            }
        }
        Err(format!("gave up after {max_attempts} tries; last error: {last_error}"))
    }

    /// Generate one answer; stop as soon as the code block is closed.
    /// Generate one answer. Stops as soon as the code block is closed, when
    /// the answer starts repeating itself, or when the reporter says stop.
    fn generate(&self, model: &mut Qwen, tokenizer: &BpeTokenizer, sampler: &mut Sampler, question: &str, report: &mut impl FnMut(Progress) -> bool) -> Answer {
        let mut answer = Vec::new();
        let mut stopped = false;
        let mut looped = false;
        self.session.ask_until(model, tokenizer, sampler, question, MAX_ANSWER, |piece| {
            answer.extend_from_slice(piece);
            if !report(Progress::Text(piece)) {
                stopped = true;
                return false;
            }
            if piece.contains(&b'\n') && is_repeating(&answer) {
                looped = true;
                return false;
            }
            !code_block_closed(&answer)
        });
        let text = String::from_utf8_lossy(&answer).into_owned();
        if stopped {
            Answer::Stopped
        } else if looped {
            Answer::Looped(text)
        } else {
            Answer::Done(text)
        }
    }

    /// A short lowercase name for a program, e.g. "calculator".
    /// First without AI: drop filler words and keep the main word(s).
    pub fn name_for(&self, model: &mut Qwen, tokenizer: &BpeTokenizer, request: &str) -> String {
        const FILLER: [&str; 48] = [
            "make", "me", "a", "an", "the", "write", "create", "build", "generate", "code", "develop", "program", "app",
            "application", "tool", "script", "simple", "basic", "small", "little", "new", "please", "for", "that", "which",
            "can", "to", "of", "with", "and", "my", "i", "want", "need", "would", "like", "some", "something", "lets",
            "let", "us", "could", "you", "in", "python", "ainos", "seed", "seedos",
        ];
        let lower = request.to_lowercase();
        let keep: Vec<&str> = lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|w| !w.is_empty() && !FILLER.contains(w))
            .take(2)
            .collect();
        if !keep.is_empty() {
            return keep.join("_").chars().take(24).collect();
        }

        let mut answer = Vec::new();
        let mut greedy = Sampler::new(0.0, 0.0, 1);
        let q = format!("Give a short name for this program, one lowercase word: \"{request}\". Reply with the name only.");
        self.helper.ask(model, tokenizer, &mut greedy, &q, 8, |p| answer.extend_from_slice(p));
        let text = String::from_utf8_lossy(&answer).to_lowercase();
        let name: String = text
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
            .find(|w| !w.is_empty())
            .unwrap_or("program")
            .chars()
            .take(20)
            .collect();
        if name.is_empty() { "program".into() } else { name }
    }
}

/// Run the program briefly with no keyboard input: it stops at the first
/// input(). Catches errors that only show when running (e.g. a name that
/// doesn't exist) before the user is asked to save it.
fn trial_run(code: &str) -> Result<(), script::Error> {
    /// No keyboard; files live on a pretend disk in memory (never the real one).
    struct Trial(script::memfs::MemoryFs);
    impl script::Host for Trial {
        fn print(&mut self, _: &str) {}
        fn input(&mut self, _: &str) -> Option<String> {
            None // "no more input": the program stops here
        }
        fn call(&mut self, module: &str, function: &str, args: &[script::Value]) -> Result<script::Value, String> {
            self.0.call(module, function, args)
        }
    }
    let mut disk = script::memfs::MemoryFs::new();
    for d in ["/home", "/apps", "/system"] {
        disk.dirs.insert(String::from(d));
    }
    match script::run_with_limit(code, &mut Trial(disk), &[script::FILES], 2_000_000) {
        Ok(()) => Ok(()),
        Err(e) if e.kind == script::ErrorKind::Stopped => Ok(()), // reached input(): fine
        Err(e) if e.message.contains("step limit") => Ok(()),     // still busy: fine
        Err(e) => Err(e),
    }
}

enum Answer {
    Done(String),
    /// The model got stuck repeating the same text.
    Looped(String),
    /// The user stopped it.
    Stopped,
}

/// Is the end of the answer a repeat of something earlier? (The last
/// 160 bytes already appeared before: the model is going in circles.)
fn is_repeating(answer: &[u8]) -> bool {
    const TAIL: usize = 160;
    if answer.len() < 3 * TAIL {
        return false;
    }
    let tail = &answer[answer.len() - TAIL..];
    answer[..answer.len() - TAIL].windows(TAIL).any(|w| w == tail)
}

/// Has the answer opened AND closed a ``` code block?
fn code_block_closed(answer: &[u8]) -> bool {
    let text = core::str::from_utf8(answer).unwrap_or("");
    text.matches("```").count() >= 2
}

/// The contents of the first ``` code block (prefers ```python).
pub fn extract_code(answer: &str) -> Option<String> {
    let start = answer.find("```")?;
    let after = &answer[start + 3..];
    let body_start = after.find('\n')? + 1; // skip "python"
    let body = &after[body_start..];
    let end = body.find("```").unwrap_or(body.len());
    let code = body[..end].trim_end();
    if code.trim().is_empty() { None } else { Some(format!("{code}\n")) }
}

// ---------------------------------------------------------------------------
// Programs as AEX files
// ---------------------------------------------------------------------------

/// What we know about a program from its manifest.
pub struct ProgramInfo {
    pub name: String,
    pub version: String,
    pub summary: String,
    pub runtime: String,
    pub requires: Vec<String>,
}

/// Package a program: MANIFEST + INTENT + HISTORY + SOURCE (no machine code).
pub fn program_aex(name: &str, request: &str, source: &str, built_by: &str, requires: &[&str]) -> Vec<u8> {
    let summary = request.replace('"', "'");
    let requires: Vec<String> = requires.iter().map(|r| format!("\"{r}\"")).collect();
    let requires = requires.join(", ");
    let manifest = format!(
        "name     = \"{name}\"\nkind     = \"program\"\nversion  = \"1.0.0\"\nruntime  = \"seed-python\"\n\
         summary  = \"{summary}\"\nrequires = [{requires}]\n\n[origin]\nbuilt_by = \"{built_by}\"\napproved = true\n"
    );
    let history = format!("[[history]]\nversion = \"1.0.0\"\nparent  = \"none\"\nprompts = [\"{summary}\"]\nsummary = \"Created.\"\n");
    let mut b = aex::Builder::new(aex::kind::PROGRAM, 0, 0, 0);
    b.add(aex::section::MANIFEST, aex::arch::ANY, manifest.into_bytes());
    b.add(aex::section::INTENT, aex::arch::ANY, format!("{request}\n").into_bytes());
    b.add(aex::section::HISTORY, aex::arch::ANY, history.into_bytes());
    b.add(aex::section::SOURCE, aex::arch::ANY, source.as_bytes().to_vec());
    b.build()
}

impl ProgramInfo {
    /// Read the manifest fields we need (simple `key = "value"` lines).
    pub fn from_manifest(text: &str) -> ProgramInfo {
        let field = |key: &str| -> String {
            text.lines()
                .find_map(|l| {
                    let (k, v) = l.split_once('=')?;
                    (k.trim() == key).then(|| v.trim().trim_matches('"').to_string())
                })
                .unwrap_or_default()
        };
        let requires = field("requires");
        ProgramInfo {
            name: field("name"),
            version: field("version"),
            summary: field("summary"),
            runtime: field("runtime"),
            requires: requires
                .trim_matches(|c| c == '[' || c == ']')
                .split(',')
                .map(|s| s.trim().trim_matches('"').to_string())
                .filter(|s| !s.is_empty())
                .collect(),
        }
    }
}
