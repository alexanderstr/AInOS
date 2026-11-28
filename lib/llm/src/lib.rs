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

pub mod math;
pub mod sampler;
pub mod tokenizer;
pub mod transformer;

pub use sampler::Sampler;
pub use tokenizer::Tokenizer;
pub use transformer::{Config, Transformer};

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
