//! Run an SeedOS Python program on the Mac:  cargo run --example run -- program.py
use script::{Host, run};
use std::io::{BufRead, Write};

struct Terminal;

impl Host for Terminal {
    fn print(&mut self, text: &str) {
        print!("{text}");
        std::io::stdout().flush().unwrap();
    }
    fn time(&mut self) -> f64 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64()
    }
    fn sleep(&mut self, seconds: f64) -> bool {
        std::thread::sleep(std::time::Duration::from_secs_f64(seconds));
        true
    }
    fn entropy(&mut self) -> u64 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64
    }
    fn input(&mut self, prompt: &str) -> Option<String> {
        self.print(prompt);
        let mut line = String::new();
        match std::io::stdin().lock().read_line(&mut line) {
            Ok(0) | Err(_) => None,
            Ok(_) => Some(line.trim_end_matches(['\n', '\r']).to_string()),
        }
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: run <program.py>");
    let source = std::fs::read_to_string(&path).expect("can't read file");
    if let Err(e) = run(&source, &mut Terminal, &[]) {
        eprintln!("\n{e}");
        std::process::exit(1);
    }
}
