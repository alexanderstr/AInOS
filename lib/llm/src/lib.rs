//! The SeedOS LLM engine — a Rust port of Andrej Karpathy's llama2.c.
//!
//! It runs Llama-style language models using only `core` + `alloc` (no
//! operating system needed), so the same code runs on the Mac for testing
//! and inside SeedOS.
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
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are the coding assistant built into SeedOS, an AI-native OS. Be concise.";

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
/// the network once and stays in the KV cache; each question starts right
/// after it. Several sessions (assistant, builder, router...) can share one
/// model: if another session used the cache since, the system prompt is
/// simply read again (`model.cache_owner` tracks whose it is).
pub struct ChatSession {
    id: u64,
    system: Vec<u32>,
}

/// Gives every session its own id.
static NEXT_SESSION_ID: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);

impl ChatSession {
    /// Process the system prompt. `progress(done, total)` is called per token.
    pub fn new(model: &mut Qwen, tokenizer: &BpeTokenizer, system: &str, progress: impl FnMut(usize, usize)) -> ChatSession {
        let mut tokens = Vec::new();
        chat_turn(tokenizer, "system", system, &mut tokens);
        let id = NEXT_SESSION_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let session = ChatSession { id, system: tokens };
        session.load(model, progress);
        session
    }

    /// Make sure this session's system prompt is in the model's KV cache.
    fn load(&self, model: &mut Qwen, mut progress: impl FnMut(usize, usize)) {
        if model.cache_owner == self.id {
            return;
        }
        for (pos, &token) in self.system.iter().enumerate() {
            model.forward(token as usize, pos);
            progress(pos + 1, self.system.len());
        }
        model.cache_owner = self.id;
    }

    /// The question plus the start of the answer, in chat format.
    fn question_tokens(t: &BpeTokenizer, question: &str) -> Vec<u32> {
        let mut prompt = Vec::new();
        chat_turn(t, "user", question, &mut prompt);
        prompt.push(t.im_start);
        prompt.extend(t.encode("assistant\n"));
        prompt
    }

    /// Run the question through the network; returns the scores for the
    /// first answer token and the next free position.
    fn read_question<'m>(&self, model: &'m mut Qwen, prompt: &[u32]) -> Option<(usize, &'m mut [f32])> {
        let mut pos = self.system.len();
        if pos + prompt.len() >= model.config.seq_len {
            return None;
        }
        for &token in &prompt[..prompt.len() - 1] {
            model.forward(token as usize, pos);
            pos += 1;
        }
        let logits = model.forward(*prompt.last()? as usize, pos);
        Some((pos + 1, logits))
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
        self.ask_until(model, tokenizer, sampler, question, max_new_tokens, |piece| {
            on_piece(piece);
            true
        })
    }

    /// Like `ask`, but `on_piece` returns false to stop the answer early.
    pub fn ask_until(
        &self,
        model: &mut Qwen,
        tokenizer: &BpeTokenizer,
        sampler: &mut Sampler,
        question: &str,
        max_new_tokens: usize,
        mut on_piece: impl FnMut(&[u8]) -> bool,
    ) -> (usize, usize) {
        let t = tokenizer;
        self.load(model, |_, _| {});
        let prompt = Self::question_tokens(t, question);
        let Some((mut pos, logits)) = self.read_question(model, &prompt) else {
            return (prompt.len(), 0);
        };
        let mut next = sampler.sample(logits) as u32;

        // Write the answer until the model ends its turn.
        let max_pos = model.config.seq_len;
        let mut generated = 0;
        let mut bytes = Vec::new();
        while generated < max_new_tokens && pos < max_pos {
            if next == t.im_end || next == t.end_of_text {
                break;
            }
            bytes.clear();
            t.decode(next, &mut bytes);
            generated += 1;
            if !on_piece(&bytes) {
                break;
            }
            let logits = model.forward(next as usize, pos);
            pos += 1;
            next = sampler.sample(logits) as u32;
        }
        (prompt.len(), generated)
    }

    /// Ask a multiple-choice question whose options are numbered 1..=count.
    /// Instead of letting the model write text, compare its scores for the
    /// tokens "1", "2", ... and return the best option (0-based).
    /// Reliable even for small models: they can only choose, not ramble.
    pub fn choose(&self, model: &mut Qwen, tokenizer: &BpeTokenizer, question: &str, count: usize) -> usize {
        let scores = self.option_scores(model, tokenizer, question, count);
        let mut best = 0;
        for (i, &s) in scores.iter().enumerate() {
            if s > scores[best] {
                best = i;
            }
        }
        best
    }

    /// The model's score for each answer "1".."count" (higher = preferred).
    pub fn option_scores(&self, model: &mut Qwen, tokenizer: &BpeTokenizer, question: &str, count: usize) -> Vec<f32> {
        self.load(model, |_, _| {});
        let prompt = Self::question_tokens(tokenizer, question);
        let mut scores = alloc::vec![f32::NEG_INFINITY; count.min(9)];
        let Some((_, logits)) = self.read_question(model, &prompt) else { return scores };
        for (i, score) in scores.iter_mut().enumerate() {
            let digit = [b'1' + i as u8];
            if let [id] = tokenizer.encode(core::str::from_utf8(&digit).unwrap()).as_slice() {
                *score = logits[*id as usize];
            }
        }
        scores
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
