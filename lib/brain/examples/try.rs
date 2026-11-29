//! Try the brain on the Mac:
//!   cargo run --release --example try -- route "make me a calculator" [app1,app2]
//!   cargo run --release --example try -- build "make me a calculator"   (then type input for the program)
use brain::{Action, Builder, Progress, Router};
use llm::{BpeTokenizer, Gguf, Qwen, Sampler, WorkerPool};
use std::io::{BufRead, Write};

static POOL: WorkerPool = WorkerPool::new(std::thread::yield_now, || {});

/// Console + a pretend disk in memory (so programs can use files safely).
struct Terminal(script::memfs::MemoryFs);
impl script::Host for Terminal {
    fn call(&mut self, module: &str, function: &str, args: &[script::Value]) -> Result<script::Value, String> {
        self.0.call(module, function, args)
    }
    fn print(&mut self, text: &str) {
        print!("{text}");
        std::io::stdout().flush().unwrap();
    }
    fn input(&mut self, prompt: &str) -> Option<String> {
        self.print(prompt);
        let mut line = String::new();
        match std::io::stdin().lock().read_line(&mut line) {
            Ok(0) | Err(_) => None,
            Ok(_) => {
                let line = line.trim_end().to_string();
                println!("{line}"); // echo, so piped input shows up
                Some(line)
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = std::env::var("MODEL").unwrap_or_else(|_| "../../models/qwen2.5-coder-0.5b-instruct-q8_0.gguf".into());
    let bytes = std::fs::read(&path).unwrap();
    let gguf = Gguf::parse(&bytes).unwrap();
    let tokenizer = BpeTokenizer::from_gguf(&gguf).unwrap();
    let mut model = Qwen::from_gguf(&gguf).unwrap();
    for _ in 0..3 {
        std::thread::spawn(|| POOL.worker_loop());
    }
    while POOL.workers() < 3 {}
    model.use_pool(&POOL);

    match args[0].as_str() {
        "route" => {
            let router = Router::new(&mut model, &tokenizer);
            let apps: Vec<&str> = args.get(2).map(|a| a.split(',').filter(|s| !s.is_empty()).collect()).unwrap_or_default();
            let t = std::time::Instant::now();
            let decision = router.decide(&mut model, &tokenizer, &args[1], &apps);
            println!("{:<55} apps={apps:?} → {decision:?}  ({:.2}s)", format!("{:?}", args[1]), t.elapsed().as_secs_f64());
        }
        "build" => {
            let builder = Builder::new(&mut model, &tokenizer);
            let mut sampler = Sampler::new(0.2, 0.9, 42).with_repeat_penalty(1.1);
            let t = std::time::Instant::now();
            let result = builder.write_program(&mut model, &tokenizer, &mut sampler, &args[1], 3, |p| match p {
                Progress::Text(t) => {
                    print!("{}", String::from_utf8_lossy(t));
                    std::io::stdout().flush().unwrap();
                    true
                }
                Progress::Retry { attempt, error } => {
                    println!("\n--- attempt {attempt} failed: {error}\n");
                    true
                }
            });
            let name = builder.name_for(&mut model, &tokenizer, &args[1]);
            println!("\n\n=== name: {name}   ({:.1}s)", t.elapsed().as_secs_f64());
            match result {
                Ok(p) => {
                    println!("=== valid after {} attempt(s). Running it:\n", p.attempts);
                    let mut disk = script::memfs::MemoryFs::new();
                    for d in ["/home", "/home/docs", "/home/photos", "/apps", "/system"] {
                        disk.dirs.insert(d.into());
                    }
                    for (f, t) in [("/home/notes.txt", "hello"), ("/home/docs/plan.md", "# plan"), ("/apps/calculator.aex", "..."), ("/home/todo.txt", "buy milk")] {
                        disk.files.insert(f.into(), t.into());
                    }
                    disk.cwd = "/home".into();
                    if let Err(e) = script::run(&p.source, &mut Terminal(disk), &p.requires) {
                        println!("\n=== program stopped: {e}");
                    }
                }
                Err(e) => println!("=== failed: {e}"),
            }
        }
        "change" => {
            // try change <file.py> "<what it does>" "<change request>"
            let source = std::fs::read_to_string(&args[1]).unwrap();
            let builder = Builder::new(&mut model, &tokenizer);
            let mut sampler = Sampler::new(0.2, 0.9, 42).with_repeat_penalty(1.1);
            let t = std::time::Instant::now();
            let result = builder.change_program(&mut model, &tokenizer, &mut sampler, &source, &args[2], &args[3], 3, |p| match p {
                Progress::Text(_) => true,
                Progress::Retry { attempt, error } => {
                    println!("--- attempt {attempt} failed: {error}");
                    true
                }
            });
            println!("=== {:.1}s", t.elapsed().as_secs_f64());
            match result {
                Ok(p) => {
                    println!("=== valid after {} attempt(s). What changed:", p.attempts);
                    for l in brain::diff(&source, &p.source) {
                        match l {
                            brain::DiffLine::Added(t) => println!("+ {t}"),
                            brain::DiffLine::Removed(t) => println!("- {t}"),
                            brain::DiffLine::Same(_) => {}
                        }
                    }
                    println!("=== running it:");
                    if let Err(e) = script::run(&p.source, &mut Terminal(script::memfs::MemoryFs::new()), &p.requires) {
                        println!("\n=== program stopped: {e}");
                    }
                }
                Err(e) => println!("=== failed: {e}"),
            }
        }
        _ => {
            let _ = Action::Answer;
            eprintln!("usage: try route|build \"request\" [apps]");
        }
    }
}
