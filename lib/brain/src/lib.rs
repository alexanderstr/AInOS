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

#![cfg_attr(not(test), no_std)]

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
    /// Change this existing program (write a new version).
    Change(String),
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
const CHANGE_WORDS: [&str; 14] = [
    "add", "change", "fix", "improve", "remove", "update", "modify", "extend", "support", "rename", "replace", "edit",
    "let", "allow",
];
const QUESTION_WORDS: [&str; 12] = ["what", "how", "why", "when", "where", "who", "which", "explain", "is", "are", "can", "does"];

fn router_question(request: &str, apps: &[&str]) -> String {
    let list = if apps.is_empty() { String::from("(none)") } else { apps.join(", ") };
    format!(
        "Request: \"{request}\"\nExisting programs: {list}\n\nWhat should the system do?\n\
         1. Create a new program\n2. Run an existing program\n3. Answer a question\n4. Change an existing program\n\nAnswer with the number only."
    )
}

impl Router {
    pub fn new(model: &mut Qwen, tokenizer: &BpeTokenizer) -> Router {
        let session = ChatSession::new(model, tokenizer, ROUTER_PROMPT, |_, _| {});
        let bias = session.option_scores(model, tokenizer, &router_question("", &[]), 4);
        Router { session, bias }
    }

    /// Decide what `request` means, given the names of existing programs.
    pub fn decide(&self, model: &mut Qwen, tokenizer: &BpeTokenizer, request: &str, apps: &[&str]) -> Decision {
        let sure = |action| Decision { action, sure: true };
        let guess = |action| Decision { action, sure: false };
        let lower = request.to_lowercase();
        let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
        let has = |list: &[&str]| words.iter().any(|w| list.contains(w));
        // A program is mentioned if its name appears, with or without underscores
        // ("file_manager" matches "file manager" and "filemanager").
        let mentioned = apps.iter().find(|a| {
            let a = a.to_lowercase();
            words.contains(&a.as_str())
                || (a.contains('_') && (lower.contains(&a.replace('_', " ")) || words.contains(&a.replace('_', "").as_str())))
                || lower.contains(&a)
        });

        // Clear cases need no AI.
        if let Some(app) = mentioned {
            if has(&CHANGE_WORDS) || (has(&CREATE_WORDS) && !has(&THING_WORDS)) {
                return sure(Action::Change(app.to_string())); // "add powers to the calculator"
            }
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
        let options = if apps.is_empty() { 3 } else { 4 };
        let scores = self.session.option_scores(model, tokenizer, &router_question(request, apps), options);
        let mut best = 0;
        for i in 0..options {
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
            3 => match mentioned {
                Some(app) => Action::Change(app.to_string()),
                None => {
                    let options: Vec<String> = apps.iter().take(9).enumerate().map(|(i, a)| format!("{}. {a}", i + 1)).collect();
                    let q = format!("Request: \"{request}\"\nWhich program should be changed?\n{}\n\nAnswer with the number only.", options.join("\n"));
                    let pick = self.session.choose(model, tokenizer, &q, options.len());
                    Action::Change(apps[pick].to_string())
                }
            },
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
For graphics and games use the screen module (no import): screen.width(), screen.height() in pixels;
screen.clear(color); screen.rect(x, y, w, h, color); screen.line(x1, y1, x2, y2, color);
screen.text(x, y, text, color) with 12x16-pixel letters; screen.key(seconds) waits at most that long
for a key and returns its name ('a', 'up', 'down', 'left', 'right', 'space', 'enter', 'esc') or '' if none;
screen.click(seconds) returns [x, y] or None. Colors: 'black', 'white', 'red', 'green', 'blue', 'yellow',
'orange', 'gray'. A game loop: draw the frame, then k = screen.key(0.05), then move things.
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
    if source.contains("screen.") {
        caps.push(script::SCREEN);
    }
    if source.contains("apps.") {
        caps.push(script::APPS);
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

/// Longest answer the builder accepts, in tokens (~250 lines of code).
const MAX_ANSWER: usize = 3000;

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
        let task = format!("Write a SeedOS program: {request}");
        self.attempts(model, tokenizer, sampler, task.clone(), task, max_attempts, &mut report)
    }

    /// Write a new version of an existing program: the model gets the current
    /// code and what it does, and writes the complete updated program.
    #[allow(clippy::too_many_arguments)]
    pub fn change_program(
        &self,
        model: &mut Qwen,
        tokenizer: &BpeTokenizer,
        sampler: &mut Sampler,
        source: &str,
        intent: &str,
        request: &str,
        max_attempts: u32,
        mut report: impl FnMut(Progress) -> bool,
    ) -> Result<Program, String> {
        let task = format!(
            "Here is a SeedOS program. What it does: {}\n\n```python\n{}\n```\n\nChange it: {request}\n\
             Keep everything else working. Reply with the complete updated program in one ```python code block.",
            intent.trim(),
            source.trim_end()
        );
        let again = format!("Change this SeedOS program ({}): {request}", intent.trim());
        self.attempts(model, tokenizer, sampler, task, again, max_attempts, &mut report)
    }

    /// Ask, check (syntax + trial run), and on failure ask again with the error.
    #[allow(clippy::too_many_arguments)]
    fn attempts(
        &self,
        model: &mut Qwen,
        tokenizer: &BpeTokenizer,
        sampler: &mut Sampler,
        first: String,
        again: String,
        max_attempts: u32,
        report: &mut impl FnMut(Progress) -> bool,
    ) -> Result<Program, String> {
        let request = again.as_str();
        let mut question = first;
        let mut last_error = String::new();
        for attempt in 1..=max_attempts {
            let answer = match self.generate(model, tokenizer, sampler, &question, report) {
                Answer::Stopped => return Err(String::from("stopped")),
                Answer::Looped(text) => {
                    last_error = String::from("the answer started repeating itself");
                    if !report(Progress::Retry { attempt, error: &last_error }) {
                        return Err(String::from("stopped"));
                    }
                    let _ = text;
                    question = format!(
                        "{request}\nYour last answer got stuck repeating itself. \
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
                question = format!("{request}\nReply with the complete program in one ```python code block.");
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
                        "This SeedOS program has an error: {last_error}\nRemember: only import math, random, time, sys, string, os; no classes.\n\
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
            if module == script::APPS {
                // A pretend launcher: no argument, starting does nothing.
                return Ok(match function {
                    "arg" => script::Value::str(""),
                    _ => script::Value::Bool(false),
                });
            }
            if module == script::SCREEN {
                // A pretend screen: drawing does nothing, nobody presses keys.
                return Ok(match function {
                    "width" => script::Value::Int(1000),
                    "height" => script::Value::Int(360),
                    "key" => script::Value::str(""),
                    "clear" | "rect" | "line" | "text" | "click" => script::Value::None,
                    _ => return Err(alloc::format!("AttributeError: screen has no '{function}'")),
                });
            }
            self.0.call(module, function, args)
        }
    }
    let mut disk = script::memfs::MemoryFs::new();
    for d in ["/home", "/apps", "/system"] {
        disk.dirs.insert(String::from(d));
    }
    match script::run_with_limit(code, &mut Trial(disk), &[script::FILES, script::SCREEN, script::APPS], 2_000_000) {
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

/// Text that is safe inside a TOML "string".
fn toml_text(s: &str) -> String {
    s.replace('\\', "/").replace('"', "'").replace('\n', " ")
}

/// One HISTORY entry: which version, made from what, by which request.
pub fn history_entry(version: &str, parent: &str, request: &str, summary: &str) -> String {
    format!(
        "[[history]]\nversion = \"{version}\"\nparent  = \"{}\"\nprompts = [\"{}\"]\nsummary = \"{}\"\n",
        toml_text(parent),
        toml_text(request),
        toml_text(summary)
    )
}

/// "1.2.3" → "1.3.0" (a change request adds a feature: minor version up).
pub fn next_version(v: &str) -> String {
    let mut parts = v.split('.').filter_map(|p| p.trim().parse::<u32>().ok());
    let (major, minor) = (parts.next().unwrap_or(1), parts.next().unwrap_or(0));
    format!("{major}.{}.0", minor + 1)
}

/// Short fingerprint of a file's bytes (FNV-1a, 64 bit) — identifies the
/// exact parent version in the history.
pub fn fingerprint(bytes: &[u8]) -> String {
    let h = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100_0000_01b3));
    format!("fnv64:{h:016x}")
}

/// Everything that goes into a program's AEX file.
pub struct ProgramSpec<'a> {
    pub name: &'a str,
    pub version: &'a str,
    /// One line for listings (the original request).
    pub summary: &'a str,
    /// What the program does now (original request + accepted changes).
    pub intent: &'a str,
    /// The whole HISTORY section (all entries).
    pub history: &'a str,
    pub source: &'a str,
    pub built_by: &'a str,
    pub requires: &'a [&'a str],
}

/// Package a program: MANIFEST + INTENT + HISTORY + SOURCE, plus CODE:
/// the source compiled to SeedOS bytecode (a cache — SOURCE stays the program).
pub fn build_aex(p: &ProgramSpec) -> Vec<u8> {
    let requires: Vec<String> = p.requires.iter().map(|r| format!("\"{r}\"")).collect();
    let manifest = format!(
        "name     = \"{}\"\nkind     = \"program\"\nversion  = \"{}\"\nruntime  = \"seed-python\"\n\
         summary  = \"{}\"\nrequires = [{}]\n\n[origin]\nbuilt_by = \"{}\"\napproved = true\n",
        p.name,
        p.version,
        toml_text(p.summary),
        requires.join(", "),
        toml_text(p.built_by)
    );
    let mut b = aex::Builder::new(aex::kind::PROGRAM, 0, 0, 0);
    b.add(aex::section::MANIFEST, aex::arch::ANY, manifest.into_bytes());
    b.add(aex::section::INTENT, aex::arch::ANY, p.intent.as_bytes().to_vec());
    b.add(aex::section::HISTORY, aex::arch::ANY, p.history.as_bytes().to_vec());
    b.add(aex::section::SOURCE, aex::arch::ANY, p.source.as_bytes().to_vec());
    if let Ok(Some(code)) = script::compile(p.source) {
        b.add(aex::section::CODE, aex::arch::SEED_BYTECODE, code);
    }
    b.build()
}

/// The same program file with new bytecode in its CODE section (everything
/// else kept exactly). Used when the saved bytecode was out of date.
pub fn with_bytecode(old: &[u8], code: Vec<u8>) -> Result<Vec<u8>, &'static str> {
    let a = aex::Aex::parse(old)?;
    let h = a.header;
    let mut b = aex::Builder::new(h.kind, h.load_address, h.entry, h.memory_size);
    for s in a.sections() {
        if !(s.kind == aex::section::CODE && s.arch == aex::arch::SEED_BYTECODE) {
            b.add(s.kind, s.arch, a.bytes(&s).to_vec());
        }
    }
    b.add(aex::section::CODE, aex::arch::SEED_BYTECODE, code);
    Ok(b.build())
}

/// A brand-new program, version 1.0.0.
pub fn program_aex(name: &str, request: &str, source: &str, built_by: &str, requires: &[&str]) -> Vec<u8> {
    build_aex(&ProgramSpec {
        name,
        version: "1.0.0",
        summary: request,
        intent: &format!("{request}\n"),
        history: &history_entry("1.0.0", "none", request, "Created."),
        source,
        built_by,
        requires,
    })
}

/// The parts of an existing program file we need to change it.
pub struct ProgramFile {
    pub info: ProgramInfo,
    pub intent: String,
    pub history: String,
    pub source: String,
}

impl ProgramFile {
    pub fn parse(bytes: &[u8]) -> Result<ProgramFile, &'static str> {
        let a = aex::Aex::parse(bytes)?;
        if a.header.kind != aex::kind::PROGRAM {
            return Err("not a program");
        }
        let text = |k| String::from(a.text(k).unwrap_or(""));
        Ok(ProgramFile {
            info: ProgramInfo::from_manifest(a.text(aex::section::MANIFEST).unwrap_or("")),
            intent: text(aex::section::INTENT),
            history: text(aex::section::HISTORY),
            source: text(aex::section::SOURCE),
        })
    }

    /// The versions recorded in HISTORY: (version, request).
    pub fn history_entries(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        let mut version = String::new();
        for line in self.history.lines() {
            let line = line.trim();
            if let Some(v) = line.strip_prefix("version") {
                version = v.trim_start_matches([' ', '=']).trim().trim_matches('"').into();
            } else if let Some(p) = line.strip_prefix("prompts") {
                let p = p.trim_start_matches([' ', '=']).trim().trim_matches(|c| c == '[' || c == ']');
                let first = p.split("\", \"").next().unwrap_or("").trim_matches('"');
                out.push((version.clone(), String::from(first)));
            }
        }
        out
    }
}

/// The next version of a program: same name, version up, intent and history
/// extended, parent = the old file's version and fingerprint.
/// Returns (file bytes, new version).
pub fn new_version_aex(old_bytes: &[u8], request: &str, new_source: &str, built_by: &str, requires: &[&str]) -> Result<(Vec<u8>, String), &'static str> {
    let old = ProgramFile::parse(old_bytes)?;
    let old_version = if old.info.version.is_empty() { String::from("1.0.0") } else { old.info.version.clone() };
    let version = next_version(&old_version);
    let parent = format!("{} {old_version} ({})", old.info.name, fingerprint(old_bytes));
    let intent = format!("{}\n- {}\n", old.intent.trim_end(), request.trim());
    let history = format!("{}\n\n{}", old.history.trim_end(), history_entry(&version, &parent, request, "Changed."));
    let bytes = build_aex(&ProgramSpec {
        name: &old.info.name,
        version: &version,
        summary: &old.info.summary,
        intent: &intent,
        history: &history,
        source: new_source,
        built_by,
        requires,
    });
    Ok((bytes, version))
}

// ---------------------------------------------------------------------------
// Diff: which lines changed between two versions
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq)]
pub enum DiffLine<'a> {
    Same(&'a str),
    Added(&'a str),
    Removed(&'a str),
}

/// Line-by-line difference (longest common subsequence).
pub fn diff<'a>(old: &'a str, new: &'a str) -> Vec<DiffLine<'a>> {
    let a: Vec<&str> = old.lines().collect();
    let b: Vec<&str> = new.lines().collect();
    let (n, m) = (a.len(), b.len());
    // lcs[i][j] = length of the longest common part of a[i..] and b[j..]
    let mut lcs = alloc::vec![0u32; (n + 1) * (m + 1)];
    let at = |i: usize, j: usize| i * (m + 1) + j;
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            lcs[at(i, j)] = if a[i] == b[j] { lcs[at(i + 1, j + 1)] + 1 } else { lcs[at(i + 1, j)].max(lcs[at(i, j + 1)]) };
        }
    }
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::new();
    while i < n && j < m {
        if a[i] == b[j] {
            out.push(DiffLine::Same(a[i]));
            i += 1;
            j += 1;
        } else if lcs[at(i + 1, j)] >= lcs[at(i, j + 1)] {
            out.push(DiffLine::Removed(a[i]));
            i += 1;
        } else {
            out.push(DiffLine::Added(b[j]));
            j += 1;
        }
    }
    out.extend(a[i..].iter().map(|l| DiffLine::Removed(l)));
    out.extend(b[j..].iter().map(|l| DiffLine::Added(l)));
    out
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions() {
        assert_eq!(next_version("1.0.0"), "1.1.0");
        assert_eq!(next_version("1.4.2"), "1.5.0");
        assert_eq!(next_version(""), "1.1.0");
    }

    #[test]
    fn line_diff() {
        let old = "a\nb\nc\nd";
        let new = "a\nB\nc\nd\ne";
        let d = diff(old, new);
        assert_eq!(
            d,
            [DiffLine::Same("a"), DiffLine::Removed("b"), DiffLine::Added("B"), DiffLine::Same("c"), DiffLine::Same("d"), DiffLine::Added("e")]
        );
    }

    #[test]
    fn create_then_change() {
        let v1 = program_aex("calc", "make me a calculator", "print('v1')\n", "test", &["console"]);
        let (v2, version) = new_version_aex(&v1, "add \"powers\" with ^", "print('v2')\n", "test", &["console", "files"]).unwrap();
        assert_eq!(version, "1.1.0");
        let p = ProgramFile::parse(&v2).unwrap();
        assert_eq!(p.info.name, "calc");
        assert_eq!(p.info.version, "1.1.0");
        assert_eq!(p.info.summary, "make me a calculator");
        assert_eq!(p.info.requires, ["console", "files"]);
        assert_eq!(p.source, "print('v2')\n");
        assert_eq!(p.intent, "make me a calculator\n- add \"powers\" with ^\n");
        assert_eq!(
            p.history_entries(),
            [("1.0.0".into(), "make me a calculator".into()), ("1.1.0".into(), "add 'powers' with ^".into())]
        );
        assert!(p.history.contains(&format!("parent  = \"calc 1.0.0 ({})\"", fingerprint(&v1))));
        // A third version builds on the second.
        let (_, v3) = new_version_aex(&v2, "add square roots", "print('v3')\n", "test", &["console"]).unwrap();
        assert_eq!(v3, "1.2.0");
    }
}
