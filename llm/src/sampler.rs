//! The sampler: picks the next token from the model's scores.
//!
//! - temperature 0: always pick the highest score (same output every time).
//! - temperature > 0: pick randomly, weighted by probability. Higher
//!   temperature = more surprising choices.
//! - top-p (e.g. 0.9): only choose among the most likely tokens that together
//!   make up 90% of the probability, cutting off the weird long tail.

use crate::transformer::softmax;
use alloc::vec::Vec;

pub struct Sampler {
    temperature: f32,
    top_p: f32,
    rng_state: u64,
    /// Scratch space for top-p: (probability, token id).
    candidates: Vec<(f32, usize)>,
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, seed: u64) -> Sampler {
        Sampler { temperature, top_p, rng_state: seed.max(1), candidates: Vec::new() }
    }

    pub fn sample(&mut self, logits: &mut [f32]) -> usize {
        if self.temperature == 0.0 {
            return argmax(logits);
        }
        for l in logits.iter_mut() {
            *l /= self.temperature;
        }
        softmax(logits);
        let coin = self.random_f32();
        if self.top_p <= 0.0 || self.top_p >= 1.0 {
            sample_from(logits.iter().copied().enumerate(), coin, 1.0)
        } else {
            self.sample_top_p(logits, coin)
        }
    }

    fn sample_top_p(&mut self, probs: &[f32], coin: f32) -> usize {
        // Tokens below this can't be in the top-p set; skip them early (speed).
        let cutoff = (1.0 - self.top_p) / (probs.len() - 1) as f32;
        self.candidates.clear();
        self.candidates
            .extend(probs.iter().enumerate().filter(|(_, p)| **p >= cutoff).map(|(i, &p)| (p, i)));
        self.candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        // Keep the most likely tokens until they add up to more than top_p.
        let mut total = 0.0;
        let mut last = self.candidates.len().saturating_sub(1);
        for (i, (p, _)) in self.candidates.iter().enumerate() {
            total += p;
            if total > self.top_p {
                last = i;
                break;
            }
        }
        let kept = &self.candidates[..=last];
        sample_from(kept.iter().map(|&(p, i)| (i, p)), coin, total)
    }

    /// Random number generator ("xorshift"): fast, simple, good enough here.
    fn random_u32(&mut self) -> u32 {
        self.rng_state ^= self.rng_state >> 12;
        self.rng_state ^= self.rng_state << 25;
        self.rng_state ^= self.rng_state >> 27;
        (self.rng_state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    /// Random number in [0, 1).
    fn random_f32(&mut self) -> f32 {
        (self.random_u32() >> 8) as f32 / 16_777_216.0
    }
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

/// Walk through (token, probability) pairs until the running total passes
/// `coin × total`. Likely tokens take up more of the range, so they win more.
fn sample_from(items: impl Iterator<Item = (usize, f32)>, coin: f32, total: f32) -> usize {
    let target = coin * total;
    let mut sum = 0.0;
    let mut last = 0;
    for (i, p) in items {
        sum += p;
        last = i;
        if target < sum {
            return i;
        }
    }
    last // rounding errors: fall back to the last one
}
