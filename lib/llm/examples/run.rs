//! Run the SeedOS LLM engine on the Mac (for testing and debugging).
//!
//!   cargo run --release --example run -- [options]
//!
//! Options:
//!   -m <path>   model file      (default ../../models/stories15M.bin)
//!   -z <path>   tokenizer file  (default ../../models/tokenizer.bin)
//!   -i <text>   prompt          (default "Once upon a time")
//!   -t <float>  temperature     (default 1.0; 0 = always the same output)
//!   -p <float>  top-p           (default 0.9)
//!   -n <int>    max tokens      (default 256)
//!   -s <int>    random seed     (default: current time)

use llm::{Sampler, Tokenizer, Transformer};
use std::io::Write;
use std::time::{Instant, SystemTime};

fn main() {
    let mut model = String::from("../../models/stories15M.bin");
    let mut tokenizer_path = String::from("../../models/tokenizer.bin");
    let mut prompt = String::from("Once upon a time");
    let mut temperature = 1.0f32;
    let mut top_p = 0.9f32;
    let mut steps = 256usize;
    let mut seed = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_secs();

    let args: Vec<String> = std::env::args().skip(1).collect();
    for pair in args.chunks(2) {
        let [flag, value] = pair else { usage() };
        match flag.as_str() {
            "-m" => model = value.clone(),
            "-z" => tokenizer_path = value.clone(),
            "-i" => prompt = value.clone(),
            "-t" => temperature = value.parse().unwrap_or_else(|_| usage()),
            "-p" => top_p = value.parse().unwrap_or_else(|_| usage()),
            "-n" => steps = value.parse().unwrap_or_else(|_| usage()),
            "-s" => seed = value.parse().unwrap_or_else(|_| usage()),
            _ => usage(),
        }
    }

    let model_bytes = std::fs::read(&model).unwrap_or_else(|e| fail(&format!("{model}: {e}")));
    let mut transformer = Transformer::from_bytes(&model_bytes).unwrap_or_else(|e| fail(e));
    drop(model_bytes); // the weights were copied out; free the raw file

    let tok_bytes = std::fs::read(&tokenizer_path).unwrap_or_else(|e| fail(&format!("{tokenizer_path}: {e}")));
    let tokenizer = Tokenizer::from_bytes(&tok_bytes, transformer.config.vocab_size).unwrap_or_else(|e| fail(e));
    let mut sampler = Sampler::new(temperature, top_p, seed);

    eprintln!("{:?}\n", transformer.config);

    let start = Instant::now();
    let mut out = std::io::stdout();
    let tokens = llm::generate(&mut transformer, &tokenizer, &mut sampler, &prompt, steps, |piece| {
        // Skip stray non-printable bytes (control characters) like llama2.c does.
        if let [b] = piece {
            if !(b.is_ascii_graphic() || b.is_ascii_whitespace()) {
                return;
            }
        }
        out.write_all(piece).unwrap();
        out.flush().unwrap();
    });
    let secs = start.elapsed().as_secs_f64();
    eprintln!("\n\n{tokens} tokens in {secs:.2}s = {:.1} tokens/s", tokens as f64 / secs);
}

fn usage() -> ! {
    eprintln!("usage: run [-m model] [-z tokenizer] [-i prompt] [-t temp] [-p top_p] [-n steps] [-s seed]");
    std::process::exit(1)
}

fn fail(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1)
}
