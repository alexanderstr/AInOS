//! Chat with a Qwen GGUF model on the Mac (for testing the SeedOS LLM engine).
//!
//!   cargo run --release --example chat -- "Write a function that reverses a string"
//!
//! Options:
//!   -m <path>   model file  (default ../../models/qwen2.5-coder-0.5b-instruct-q8_0.gguf)
//!   -t <float>  temperature (default 0.7; 0 = always the same answer)
//!   -p <float>  top-p       (default 0.8)
//!   -n <int>    max answer tokens (default 512)
//!   -c <int>    CPU cores to use (default 4)
//!   --tokenize  only show how the text is split into tokens

use llm::{BpeTokenizer, ChatSession, Gguf, Qwen, Sampler, WorkerPool};
use std::io::Write;
use std::time::{Instant, SystemTime};

/// Workers are plain threads here; inside SeedOS they are real CPU cores.
static POOL: WorkerPool = WorkerPool::new(std::thread::yield_now, || {});

fn main() {
    let mut model_path = String::from("../../models/qwen2.5-coder-0.5b-instruct-q8_0.gguf");
    let (mut temperature, mut top_p, mut max_tokens) = (0.7f32, 0.8f32, 512usize);
    let mut cores = 4usize;
    let mut tokenize_only = false;
    let mut prompt = String::new();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let value = || args.get(i + 1).cloned().unwrap_or_else(|| usage());
        match args[i].as_str() {
            "-m" => (model_path, i) = (value(), i + 1),
            "-t" => (temperature, i) = (value().parse().unwrap_or_else(|_| usage()), i + 1),
            "-p" => (top_p, i) = (value().parse().unwrap_or_else(|_| usage()), i + 1),
            "-n" => (max_tokens, i) = (value().parse().unwrap_or_else(|_| usage()), i + 1),
            "-c" => (cores, i) = (value().parse().unwrap_or_else(|_| usage()), i + 1),
            "--tokenize" => tokenize_only = true,
            text => prompt = text.to_string(),
        }
        i += 1;
    }
    if prompt.is_empty() {
        usage();
    }

    let start = Instant::now();
    let bytes = std::fs::read(&model_path).unwrap_or_else(|e| fail(&format!("{model_path}: {e}")));
    let gguf = Gguf::parse(&bytes).unwrap_or_else(|e| fail(e));
    let tokenizer = BpeTokenizer::from_gguf(&gguf).unwrap_or_else(|e| fail(e));

    if tokenize_only {
        let ids = tokenizer.encode(&prompt);
        for id in &ids {
            let mut piece = Vec::new();
            tokenizer.decode(*id, &mut piece);
            println!("{id:>7}  {:?}", String::from_utf8_lossy(&piece));
        }
        return;
    }

    let mut model = Qwen::from_gguf(&gguf).unwrap_or_else(|e| fail(e));
    for _ in 1..cores.max(1) {
        std::thread::spawn(|| POOL.worker_loop());
    }
    while POOL.workers() + 1 < cores {
        std::thread::yield_now();
    }
    model.use_pool(&POOL);
    eprintln!("{:?}\nloaded in {:.2}s, using {cores} cores\n", model.config, start.elapsed().as_secs_f64());

    let start = Instant::now();
    let session = ChatSession::new(&mut model, &tokenizer, llm::DEFAULT_SYSTEM_PROMPT, |_, _| {});
    eprintln!("system prompt processed in {:.1}s\n", start.elapsed().as_secs_f64());

    let seed = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_secs();
    let mut sampler = Sampler::new(temperature, top_p, seed);
    let mut out = std::io::stdout();
    let start = Instant::now();
    let mut first_token = None;
    let (prompt_tokens, answer_tokens) = session.ask(&mut model, &tokenizer, &mut sampler, &prompt, max_tokens, |piece| {
        first_token.get_or_insert_with(|| start.elapsed().as_secs_f64());
        out.write_all(piece).unwrap();
        out.flush().unwrap();
    });
    let total = start.elapsed().as_secs_f64();
    let read = first_token.unwrap_or(total);
    eprintln!(
        "\n\nquestion: {prompt_tokens} tokens in {read:.1}s ({:.1} tokens/s) · answer: {answer_tokens} tokens in {:.1}s ({:.1} tokens/s)",
        prompt_tokens as f64 / read,
        total - read,
        answer_tokens as f64 / (total - read)
    );
}

fn usage() -> ! {
    eprintln!("usage: chat [-m model.gguf] [-t temp] [-p top_p] [-n max_tokens] [-c cores] [--tokenize] \"your question\"");
    std::process::exit(1)
}

fn fail(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1)
}
