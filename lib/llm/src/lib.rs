//! The Ainos LLM engine — a Rust port of Andrej Karpathy's llama2.c.
//!
//! It runs Llama-style language models using only `core` + `alloc` (no
//! operating system needed), so the same code runs on the Mac for testing
//! and inside Ainos.
//!
//! How text generation works, in one loop:
//!   1. Tokenizer turns the prompt into numbers ("tokens").
//!   2. Transformer reads one token and outputs a score for every possible
//!      next token (32,000 of them for the tiny model).
//!   3. Sampler picks one next token from those scores.
//!   4. Tokenizer turns that token back into text; repeat from 2.

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod bpe;
pub mod gguf;
pub mod math;
pub mod parallel;
pub mod qwen;
pub mod sampler;
pub mod simd;
pub mod tokenizer;
pub mod transformer;

pub use bpe::BpeTokenizer;
pub use gguf::Gguf;
pub use parallel::WorkerPool;
pub use qwen::Qwen;
pub use sampler::Sampler;
pub use tokenizer::Tokenizer;
pub use transformer::{Config, Transformer};

use alloc::vec::Vec;

/// The default instructions for the built-in assistant (kept short: every
/// token here costs time once, at startup).
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are the coding assistant built into Ainos, an AI-native OS. Be concise.";

/// One message in Qwen's chat format:
/// `<|im_start|>role\ntext<|im_end|>\n`
fn chat_turn(t: &BpeTokenizer, role: &str, text: &str, out: &mut Vec<u32>) {
    out.push(t.im_start);
    out.extend(t.encode(role));
    out.extend(t.encode("\n"));
    out.extend(t.encode(text));
    out.push(t.im_end);
    out.extend(t.encode("\n"));
}

/// A chat with a fixed system prompt.
///
/// The system prompt is the same for every question, so it is run through
/// the network once (in `new`) and stays in the KV cache. Each `ask` starts
/// right after it, so only the question itself needs to be read.
pub struct ChatSession {
    system_tokens: usize,
}

impl ChatSession {
    /// Process the system prompt. `progress(done, total)` is called per token.
    pub fn new(model: &mut Qwen, tokenizer: &BpeTokenizer, system: &str, mut progress: impl FnMut(usize, usize)) -> ChatSession {
        let mut tokens = Vec::new();
        chat_turn(tokenizer, "system", system, &mut tokens);
        for (pos, &token) in tokens.iter().enumerate() {
            model.forward(token as usize, pos);
            progress(pos + 1, tokens.len());
        }
        ChatSession { system_tokens: tokens.len() }
    }

    /// Ask one question and stream the answer to `on_piece`. Each question is
    /// answered fresh (no memory of earlier questions yet).
    /// Returns (question tokens, answer tokens).
    pub fn ask(
        &self,
        model: &mut Qwen,
        tokenizer: &BpeTokenizer,
        sampler: &mut Sampler,
        question: &str,
        max_new_tokens: usize,
        mut on_piece: impl FnMut(&[u8]),
    ) -> (usize, usize) {
        let t = tokenizer;
        let mut prompt = Vec::new();
        chat_turn(t, "user", question, &mut prompt);
        prompt.push(t.im_start);
        prompt.extend(t.encode("assistant\n"));

        let max_pos = model.config.seq_len;
        let mut pos = self.system_tokens;
        if pos + prompt.len() >= max_pos {
            return (prompt.len(), 0);
        }

        // Read the question (fills the KV cache); only the last token's
        // scores matter: they give the first word of the answer.
        let mut next = 0;
        for (i, &token) in prompt.iter().enumerate() {
            let logits = model.forward(token as usize, pos);
            pos += 1;
            if i + 1 == prompt.len() {
                next = sampler.sample(logits) as u32;
            }
        }

        // Write the answer until the model ends its turn.
        let mut generated = 0;
        let mut bytes = Vec::new();
        while generated < max_new_tokens && pos < max_pos {
            if next == t.im_end || next == t.end_of_text {
                break;
            }
            bytes.clear();
            t.decode(next, &mut bytes);
            on_piece(&bytes);
            generated += 1;

            let logits = model.forward(next as usize, pos);
            pos += 1;
            next = sampler.sample(logits) as u32;
        }
        (prompt.len(), generated)
    }
}

/// Token 1 means "beginning of text" in Llama models.
pub const BOS: usize = 1;

/// Generate text after `prompt`, calling `on_piece` with each new bit of text
/// as it is produced. Stops after `steps` total tokens (prompt included) or
/// when the model starts a new text. Returns the number of tokens processed.
pub fn generate(
    transformer: &mut Transformer,
    tokenizer: &Tokenizer,
    sampler: &mut Sampler,
    prompt: &str,
    steps: usize,
    mut on_piece: impl FnMut(&[u8]),
) -> usize {
    let steps = steps.min(transformer.config.seq_len);
    let prompt_tokens = tokenizer.encode(prompt, true, false);

    let mut token = prompt_tokens[0];
    let mut pos = 0;
    while pos < steps {
        let logits = transformer.forward(token, pos);

        // While still inside the prompt, the next token is forced;
        // after that, the sampler chooses.
        let next = if pos + 1 < prompt_tokens.len() {
            prompt_tokens[pos + 1]
        } else {
            sampler.sample(logits)
        };
        pos += 1;

        // A new "beginning of text" token means the model finished.
        if next == BOS {
            break;
        }

        on_piece(tokenizer.decode(token, next));
        token = next;
    }
    pos
}
