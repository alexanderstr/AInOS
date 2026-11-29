//! The kernel's AI (ai.rs): the language model, and what happens when you type a
//! request in plain language.
//!
//!   request → Router (rules first, model if unclear) → you confirm if unsure
//!     create: Builder writes code → interpreter checks it → you approve
//!             → saved as /apps/<name>.aex → run it?
//!     run:    start the existing program
//!     answer: the assistant answers in text
//!
//! The model proposes; the kernel decides and asks you before saving.

use crate::{apps, console, smp, storage, timer};
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use bootinfo::BootInfo;
use brain::{Action, Builder, Progress, Router};
use llm::{BpeTokenizer, ChatSession, Gguf, Qwen, Sampler, Tokenizer, Transformer};

/// Fallback story model (used when no .gguf chat model is on the disk).
const STORY_MODEL_FILE: &str = "stories15M.bin";
const STORY_TOKENIZER_FILE: &str = "tokenizer.bin";
/// Longest answer, in tokens.
const MAX_ANSWER_TOKENS: usize = 512;
/// How long the finished splash stays visible, so you can actually see it.
const SPLASH_HOLD_SECONDS: f64 = 0.8;

pub enum Brain {
    /// A chat model from a .gguf file (e.g. Qwen2.5-Coder).
    Coder(Box<Coder>),
    /// The tiny story model: continues your text.
    Stories { transformer: Transformer, tokenizer: Tokenizer },
}

pub struct Coder {
    pub file: &'static str,
    pub model: Qwen<'static>,
    pub tokenizer: BpeTokenizer<'static>,
    assistant: ChatSession,
    router: Router,
    builder: Builder,
}

/// Turn the preloaded model files into a ready-to-run model, while the
/// splash screen shows progress. (The loader filled the bar to 90%.)
pub fn start(info: &'static BootInfo) -> Result<Brain, &'static str> {
    let splash = console::make_screen(info);
    let show = |status: &str, progress: f32| {
        if let Some(s) = &splash {
            gfx::splash::status(s, status);
            gfx::splash::progress(s, progress);
        }
    };

    say!("Starting language model...");
    show("Starting language model", 0.91);
    let start = timer::ticks();

    let gguf_file = info.files().iter().find(|f| f.name().to_ascii_lowercase().ends_with(".gguf"));
    let brain = match gguf_file {
        Some(file) => (|| {
            let gguf = Gguf::parse(file.data())?;
            let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
            let mut model = Qwen::from_gguf(&gguf)?;
            model.use_pool(&smp::POOL); // share the work with the other cores
            show("Reading system prompts", 0.93);
            let assistant = ChatSession::new(&mut model, &tokenizer, llm::DEFAULT_SYSTEM_PROMPT, |done, total| {
                show("Reading system prompts", 0.93 + 0.02 * done as f32 / total as f32);
            });
            show("Preparing the router", 0.95);
            let router = Router::new(&mut model, &tokenizer);
            show("Preparing the builder", 0.97);
            let builder = Builder::new(&mut model, &tokenizer);
            Ok(Brain::Coder(Box::new(Coder { file: file.name(), model, tokenizer, assistant, router, builder })))
        })(),
        None => (|| {
            let model = info.file(STORY_MODEL_FILE).ok_or("no model file preloaded")?;
            let tokenizer = info.file(STORY_TOKENIZER_FILE).ok_or("tokenizer file not preloaded")?;
            let transformer = Transformer::from_bytes(model.data())?;
            show("Starting language model", 0.97);
            let tokenizer = Tokenizer::from_bytes(tokenizer.data(), transformer.config.vocab_size)?;
            Ok(Brain::Stories { transformer, tokenizer })
        })(),
    };

    say!("Language model started in {:.1}s.", timer::seconds_since(start));
    show(if brain.is_ok() { "Ready" } else { "Language model not available" }, 1.0);
    if splash.is_some() {
        let hold = timer::ticks();
        while timer::seconds_since(hold) < SPLASH_HOLD_SECONDS {
            timer::wait();
        }
    }
    brain
}

/// One line about the model, for the boot banner.
pub fn describe(brain: &Result<Brain, &'static str>) {
    match brain {
        Ok(Brain::Coder(c)) => {
            let cfg = c.model.config;
            say!("Language model: {}", c.file);
            say!("  chat model, {} layers, width {}, {} tokens, context {}.", cfg.n_layers, cfg.dim, cfg.vocab_size, cfg.seq_len);
        }
        Ok(Brain::Stories { transformer, .. }) => {
            let cfg = transformer.config;
            say!("Language model: {STORY_MODEL_FILE} (story model, {} layers, width {}).", cfg.n_layers, cfg.dim);
        }
        Err(e) => say!("Language model: not available ({e})."),
    }
}

/// `ai <question>`: answer in text.
pub fn answer(brain: &mut Result<Brain, &'static str>, prompt: &str) {
    let brain = match brain {
        Ok(b) => b,
        Err(e) => return say!("ai: language model not available ({e})"),
    };
    if prompt.is_empty() {
        return say!("usage: ai <question>   e.g.  ai write a C function that reverses a string");
    }
    match brain {
        Brain::Coder(c) => {
            // Qwen's recommended settings for code: temperature 0.7, top-p 0.8.
            let mut sampler = Sampler::new(0.7, 0.8, timer::ticks()).with_repeat_penalty(1.05);
            let start = timer::ticks();
            let mut first: Option<u64> = None;
            let mut stopped = false;
            let (asked, answered) = c.assistant.ask_until(&mut c.model, &c.tokenizer, &mut sampler, prompt, MAX_ANSWER_TOKENS, |piece| {
                first.get_or_insert_with(timer::ticks);
                console::print_bytes(piece);
                stopped = console::interrupt_requested(); // Ctrl-C stops the answer
                !stopped
            });
            if stopped {
                say!("^C");
            }
            let total = timer::seconds_since(start);
            let reading = first.map_or(total, |t| (t - start) as f64 / timer::ticks_per_second() as f64);
            say!(
                "\n\n(read {asked} tokens in {reading:.1}s, wrote {answered} tokens in {:.1}s = {:.1} tokens/s)",
                total - reading,
                answered as f64 / (total - reading)
            );
        }
        Brain::Stories { transformer, tokenizer } => {
            let mut sampler = Sampler::new(1.0, 0.9, timer::ticks());
            let start = timer::ticks();
            let tokens = llm::generate(transformer, tokenizer, &mut sampler, prompt, 256, |piece| {
                if let [b] = piece {
                    if !(b.is_ascii_graphic() || b.is_ascii_whitespace()) {
                        return;
                    }
                }
                console::print_bytes(piece);
            });
            let secs = timer::seconds_since(start);
            say!("\n\n({tokens} tokens in {secs:.1}s = {:.0} tokens/s)", tokens as f64 / secs);
        }
    }
}

/// A line that isn't a command: figure out what it means and do it.
pub fn handle_request(brain: &mut Result<Brain, &'static str>, request: &str) {
    let coder = match brain {
        Ok(Brain::Coder(c)) => c,
        Ok(Brain::Stories { .. }) => return say!("Unknown command. (Plain-language requests need a chat model.) Type 'help'."),
        Err(e) => return say!("Unknown command, and the language model is not available ({e}). Type 'help'."),
    };

    let apps = apps::list();
    let names: Vec<&str> = apps.iter().map(|a| a.name.as_str()).collect();
    let decision = coder.router.decide(&mut coder.model, &coder.tokenizer, request, &names);
    let mut action = decision.action;

    if !decision.sure {
        // The model guessed: let the user confirm with one key.
        let run_target = match &action {
            Action::Run(n) | Action::Change(n) => n.clone(),
            _ => names.first().map(|n| String::from(*n)).unwrap_or_default(),
        };
        let default = match &action {
            Action::Create => '1',
            Action::Run(_) => '2',
            Action::Change(_) => '2',
            Action::Answer => '3',
        };
        console::print("Not sure what you mean: 1) create a program");
        if !run_target.is_empty() {
            console::print_fmt(format_args!("  2) run {run_target}"));
        }
        console::print_fmt(format_args!("  3) just answer   [Enter = {default}] "));
        let mut buf = [0u8; 8];
        let Some(choice) = console::read_line(&mut buf) else { return };
        action = match choice.trim().chars().next().unwrap_or(default) {
            '1' => Action::Create,
            '2' if !run_target.is_empty() => Action::Run(run_target),
            '3' => Action::Answer,
            _ => action,
        };
    }

    match action {
        Action::Answer => answer(brain, request),
        Action::Run(name) => apps::run(&name),
        Action::Create => create_program(coder, request),
        Action::Change(name) => change_program(coder, &name, request),
    }
}

/// Write a program with the builder, check it, ask, save it, offer to run it.
fn create_program(c: &mut Coder, request: &str) {
    say!("Writing a program for: \"{request}\"\n");
    say!("(Ctrl-C stops it)\n");
    let mut sampler = Sampler::new(0.2, 0.9, timer::ticks()).with_repeat_penalty(1.1);
    let start = timer::ticks();
    let result = c.builder.write_program(&mut c.model, &c.tokenizer, &mut sampler, request, 3, |p| match p {
        Progress::Text(t) => {
            console::print_bytes(t);
            !console::interrupt_requested()
        }
        Progress::Retry { attempt, error } => {
            say!("\n\n[try {attempt}: {error}]\n[asking the model to fix it...]\n");
            !console::interrupt_requested()
        }
    });
    let program = match result {
        Ok(p) => p,
        Err(e) if e == "stopped" => return say!("^C\nStopped. Nothing was saved."),
        Err(e) => return say!("\n\nCould not write a working program: {e}"),
    };
    let name = c.builder.name_for(&mut c.model, &c.tokenizer, request);
    say!(
        "\n\nThe code passed the check (try {}, {:.0}s). Name: {name}",
        program.attempts,
        timer::seconds_since(start)
    );

    let path = apps::path_of(&name);
    if program.requires.contains(&script::FILES)
        && !console::confirm("This program wants to read and change files on the data disk. Allow?", false)
    {
        return say!("Not saved (it needs file access to work).");
    }
    if storage::with(|d| Ok(d.exists(&path))).unwrap_or(false) && !console::confirm(&alloc::format!("{path} already exists. Replace it?"), false) {
        return say!("Not saved.");
    }
    if !console::confirm(&alloc::format!("Save it as {path}?"), true) {
        return say!("Not saved.");
    }
    let built_by = alloc::format!("{} (inside SeedOS)", c.file);
    let file = brain::program_aex(&name, request, &program.source, &built_by, &program.requires);
    match storage::with(|d| d.write(&path, &file)) {
        Ok(()) => say!("Saved {path} ({} bytes). Run it any time with: {name}", file.len()),
        Err(e) => return say!("Could not save: {e}"),
    }
    if console::confirm("Run it now?", true) {
        apps::run(&name);
    }
}

/// Write a new version of an existing program: the builder rewrites it, you
/// see what changed, approve it, and the old version is kept (undo works).
fn change_program(c: &mut Coder, name: &str, request: &str) {
    let old_bytes = match apps::read(name) {
        Ok(b) => b,
        Err(e) => return say!("{name}: {e}"),
    };
    let old = match brain::ProgramFile::parse(&old_bytes) {
        Ok(p) => p,
        Err(e) => return say!("{name}: {e}"),
    };
    say!("Changing {name} {}: \"{request}\"", old.info.version);
    say!("(Ctrl-C stops it)\n");
    let mut sampler = Sampler::new(0.2, 0.9, timer::ticks()).with_repeat_penalty(1.1);
    let start = timer::ticks();
    let result = c.builder.change_program(&mut c.model, &c.tokenizer, &mut sampler, &old.source, &old.intent, request, 3, |p| match p {
        Progress::Text(t) => {
            console::print_bytes(t);
            !console::interrupt_requested()
        }
        Progress::Retry { attempt, error } => {
            say!("\n\n[try {attempt}: {error}]\n[asking the model to fix it...]\n");
            !console::interrupt_requested()
        }
    });
    let program = match result {
        Ok(p) => p,
        Err(e) if e == "stopped" => return say!("^C\nStopped. Nothing was changed."),
        Err(e) => return say!("\n\nCould not write a working new version: {e}\n{name} is unchanged."),
    };
    say!("\n\nThe new version passed the check (try {}, {:.0}s).", program.attempts, timer::seconds_since(start));

    if !show_diff(&old.source, &program.source) {
        return say!("The model returned the same program: nothing to save.");
    }
    let had_files = old.info.requires.iter().any(|r| r == script::FILES);
    if program.requires.contains(&script::FILES)
        && !had_files
        && !console::confirm("The new version wants to read and change files on the data disk. Allow?", false)
    {
        return say!("Not saved (it needs file access to work). {name} is unchanged.");
    }
    let new_version = brain::next_version(&old.info.version);
    if !console::confirm(&alloc::format!("Save as {name} {new_version}? (version {} is kept)", old.info.version), true) {
        return say!("Not saved. {name} is unchanged.");
    }
    let built_by = alloc::format!("{} (inside SeedOS)", c.file);
    let (bytes, version) = match brain::new_version_aex(&old_bytes, request, &program.source, &built_by, &program.requires) {
        Ok(v) => v,
        Err(e) => return say!("Could not build the new version: {e}"),
    };
    match apps::save_new_version(name, &old_bytes, &old.info.version, &bytes) {
        Ok(()) => say!("Saved {name} {version}. Go back any time with: undo {name}"),
        Err(e) => return say!("Could not save: {e}"),
    }
    if console::confirm("Run it now?", true) {
        apps::run(name);
    }
}

/// Show what changed (+ added, - removed, with a line of context).
/// Returns false if nothing changed.
fn show_diff(old: &str, new: &str) -> bool {
    use brain::DiffLine::*;
    let d = brain::diff(old, new);
    let changed: Vec<bool> = d.iter().map(|l| !matches!(l, Same(_))).collect();
    let (added, removed) = d.iter().fold((0, 0), |(a, r), l| match l {
        Added(_) => (a + 1, r),
        Removed(_) => (a, r + 1),
        Same(_) => (a, r),
    });
    if added + removed == 0 {
        return false;
    }
    say!("\nWhat changed ({added} lines added, {removed} removed):");
    let near_change = |i: usize| changed[i.saturating_sub(1)..(i + 2).min(changed.len())].iter().any(|c| *c);
    let mut shown = 0;
    let mut skipped = false;
    for (i, line) in d.iter().enumerate() {
        if shown >= 80 {
            say!("  ... (more changes not shown)");
            break;
        }
        let (mark, text) = match line {
            Added(t) => ("+ ", *t),
            Removed(t) => ("- ", *t),
            Same(t) if near_change(i) => ("  ", *t),
            Same(_) => {
                skipped = true;
                continue;
            }
        };
        if skipped {
            say!("  ...");
            skipped = false;
        }
        say!("{mark}{text}");
        shown += 1;
    }
    true
}
