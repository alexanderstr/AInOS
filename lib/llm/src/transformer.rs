//! The transformer: the neural network that predicts the next token.
//!
//! File format (llama2.c ".bin"): a 28-byte header with 7 numbers (the
//! Config), then all weights as 32-bit floats, one table after another.

use crate::math::{expf, pow, sin_cos, sqrt};
use alloc::vec;
use alloc::vec::Vec;

/// The shape of the model, read from the file header.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Size of each token's vector ("width" of the model).
    pub dim: usize,
    /// Size of the hidden layer inside each feed-forward block.
    pub hidden_dim: usize,
    pub n_layers: usize,
    /// Attention "heads": parallel attention lookups per layer.
    pub n_heads: usize,
    /// Heads for keys/values (fewer than n_heads in some models, to save memory).
    pub n_kv_heads: usize,
    /// Number of distinct tokens the model knows.
    pub vocab_size: usize,
    /// Maximum text length (in tokens) the model can handle.
    pub seq_len: usize,
    /// Whether the input embedding table is reused for the final output scores.
    pub shared_weights: bool,
}

/// All learned numbers of the model. "l" = per layer.
struct Weights {
    token_embedding: Vec<f32>, // (vocab_size, dim)
    rms_att: Vec<f32>,         // l × (dim)
    wq: Vec<f32>,              // l × (dim, dim)
    wk: Vec<f32>,              // l × (kv_dim, dim)
    wv: Vec<f32>,              // l × (kv_dim, dim)
    wo: Vec<f32>,              // l × (dim, dim)
    rms_ffn: Vec<f32>,         // l × (dim)
    w1: Vec<f32>,              // l × (hidden_dim, dim)
    w2: Vec<f32>,              // l × (dim, hidden_dim)
    w3: Vec<f32>,              // l × (hidden_dim, dim)
    rms_final: Vec<f32>,       // (dim)
    classifier: Option<Vec<f32>>, // (vocab_size, dim); None = use token_embedding
}

/// Scratch memory used while computing one token.
struct State {
    x: Vec<f32>,   // the current token's vector, updated layer by layer
    xb: Vec<f32>,  // temporary (dim)
    xb2: Vec<f32>, // temporary (dim)
    hb: Vec<f32>,  // temporary (hidden_dim)
    hb2: Vec<f32>, // temporary (hidden_dim)
    q: Vec<f32>,   // attention query (dim)
    att: Vec<f32>, // attention scores (n_heads × seq_len)
    logits: Vec<f32>, // output: a score per vocabulary token
    // The "KV cache": keys and values of every previous token, so we don't
    // recompute them for each new token. (n_layers × seq_len × kv_dim)
    key_cache: Vec<f32>,
    value_cache: Vec<f32>,
}

pub struct Transformer {
    pub config: Config,
    weights: Weights,
    state: State,
}

impl Transformer {
    /// Build a transformer from the bytes of a llama2.c model file.
    pub fn from_bytes(data: &[u8]) -> Result<Transformer, &'static str> {
        if data.len() < 28 {
            return Err("model file too small");
        }
        let header = |i: usize| i32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
        let vocab = header(5);
        let config = Config {
            dim: header(0) as usize,
            hidden_dim: header(1) as usize,
            n_layers: header(2) as usize,
            n_heads: header(3) as usize,
            n_kv_heads: header(4) as usize,
            // A negative vocab size is the file's way of saying "not shared".
            vocab_size: vocab.unsigned_abs() as usize,
            seq_len: header(6) as usize,
            shared_weights: vocab > 0,
        };

        let c = &config;
        let head_size = c.dim / c.n_heads;
        let kv_dim = c.dim * c.n_kv_heads / c.n_heads;
        let l = c.n_layers;

        let mut reader = FloatReader { data, pos: 28 };
        let token_embedding = reader.take(c.vocab_size * c.dim)?;
        let rms_att = reader.take(l * c.dim)?;
        let wq = reader.take(l * c.dim * c.dim)?;
        let wk = reader.take(l * c.dim * kv_dim)?;
        let wv = reader.take(l * c.dim * kv_dim)?;
        let wo = reader.take(l * c.dim * c.dim)?;
        let rms_ffn = reader.take(l * c.dim)?;
        let w1 = reader.take(l * c.dim * c.hidden_dim)?;
        let w2 = reader.take(l * c.hidden_dim * c.dim)?;
        let w3 = reader.take(l * c.dim * c.hidden_dim)?;
        let rms_final = reader.take(c.dim)?;
        // Old files store precomputed rotation tables here; we compute them instead.
        reader.skip(c.seq_len * head_size)?;
        let classifier = if c.shared_weights {
            None
        } else {
            Some(reader.take(c.vocab_size * c.dim)?)
        };

        let state = State {
            x: vec![0.0; c.dim],
            xb: vec![0.0; c.dim],
            xb2: vec![0.0; c.dim],
            hb: vec![0.0; c.hidden_dim],
            hb2: vec![0.0; c.hidden_dim],
            q: vec![0.0; c.dim],
            att: vec![0.0; c.n_heads * c.seq_len],
            logits: vec![0.0; c.vocab_size],
            key_cache: vec![0.0; l * c.seq_len * kv_dim],
            value_cache: vec![0.0; l * c.seq_len * kv_dim],
        };

        Ok(Transformer {
            config,
            weights: Weights {
                token_embedding, rms_att, wq, wk, wv, wo, rms_ffn, w1, w2, w3, rms_final, classifier,
            },
            state,
        })
    }

    /// Run the network on one token at position `pos` in the text.
    /// Returns a score ("logit") for every possible next token.
    pub fn forward(&mut self, token: usize, pos: usize) -> &mut [f32] {
        let c = self.config;
        let w = &self.weights;
        let s = &mut self.state;

        let dim = c.dim;
        let hidden = c.hidden_dim;
        let head_size = dim / c.n_heads;
        let kv_dim = dim * c.n_kv_heads / c.n_heads;
        let kv_mul = c.n_heads / c.n_kv_heads; // query heads sharing one key/value head

        // 1. Embedding: start from this token's learned vector.
        s.x.copy_from_slice(&w.token_embedding[token * dim..(token + 1) * dim]);

        for l in 0..c.n_layers {
            // ---------------- Attention ----------------
            rmsnorm(&mut s.xb, &s.x, &w.rms_att[l * dim..(l + 1) * dim]);

            // Compute this token's query, key and value. Key and value go
            // straight into the cache at this position.
            let cache_off = l * c.seq_len * kv_dim + pos * kv_dim;
            matmul(&mut s.q, &s.xb, &w.wq[l * dim * dim..], dim, dim);
            matmul(&mut s.key_cache[cache_off..cache_off + kv_dim], &s.xb, &w.wk[l * dim * kv_dim..], dim, kv_dim);
            matmul(&mut s.value_cache[cache_off..cache_off + kv_dim], &s.xb, &w.wv[l * dim * kv_dim..], dim, kv_dim);

            // RoPE: rotate query and key by an angle that depends on the
            // position, so the model can tell word order.
            let k = &mut s.key_cache[cache_off..cache_off + kv_dim];
            for i in (0..dim).step_by(2) {
                let head_dim = (i % head_size) as f64;
                let freq = 1.0 / pow(10000.0, head_dim / head_size as f64);
                let (sin, cos) = sin_cos(pos as f64 * freq);
                let (sin, cos) = (sin as f32, cos as f32);
                rotate(&mut s.q[i..i + 2], cos, sin);
                if i < kv_dim {
                    rotate(&mut k[i..i + 2], cos, sin);
                }
            }

            // Each head: score every previous token, softmax, blend values.
            let layer_off = l * c.seq_len * kv_dim;
            for h in 0..c.n_heads {
                let q = &s.q[h * head_size..(h + 1) * head_size];
                let att = &mut s.att[h * c.seq_len..h * c.seq_len + pos + 1];
                let kv_head = (h / kv_mul) * head_size;

                for (t, score) in att.iter_mut().enumerate() {
                    let k_off = layer_off + t * kv_dim + kv_head;
                    let k = &s.key_cache[k_off..k_off + head_size];
                    *score = dot(q, k) / sqrt(head_size as f32);
                }
                softmax(att);

                let out = &mut s.xb[h * head_size..(h + 1) * head_size];
                out.fill(0.0);
                for (t, &a) in att.iter().enumerate() {
                    let v_off = layer_off + t * kv_dim + kv_head;
                    let v = &s.value_cache[v_off..v_off + head_size];
                    for (o, &vi) in out.iter_mut().zip(v) {
                        *o += a * vi;
                    }
                }
            }

            matmul(&mut s.xb2, &s.xb, &w.wo[l * dim * dim..], dim, dim);
            add(&mut s.x, &s.xb2); // residual connection

            // ---------------- Feed-forward ----------------
            rmsnorm(&mut s.xb, &s.x, &w.rms_ffn[l * dim..(l + 1) * dim]);
            matmul(&mut s.hb, &s.xb, &w.w1[l * dim * hidden..], dim, hidden);
            matmul(&mut s.hb2, &s.xb, &w.w3[l * dim * hidden..], dim, hidden);
            // SwiGLU: hb = silu(hb) * hb2
            for (a, &b) in s.hb.iter_mut().zip(&s.hb2) {
                *a = *a * (1.0 / (1.0 + expf(-*a))) * b;
            }
            matmul(&mut s.xb, &s.hb, &w.w2[l * dim * hidden..], hidden, dim);
            add(&mut s.x, &s.xb); // residual connection
        }

        // Final normalization, then a score for every vocabulary token.
        rmsnorm(&mut s.xb, &s.x, &w.rms_final);
        let classifier = w.classifier.as_ref().unwrap_or(&w.token_embedding);
        matmul(&mut s.logits, &s.xb, classifier, dim, c.vocab_size);
        &mut s.logits
    }
}

// ---------------------------------------------------------------------------
// Building blocks
// ---------------------------------------------------------------------------

/// Reads consecutive f32 tables out of the model file.
struct FloatReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl FloatReader<'_> {
    fn take(&mut self, count: usize) -> Result<Vec<f32>, &'static str> {
        let end = self.pos + count * 4;
        let bytes = self.data.get(self.pos..end).ok_or("model file is truncated")?;
        self.pos = end;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    fn skip(&mut self, count: usize) -> Result<(), &'static str> {
        self.pos += count * 4;
        if self.pos > self.data.len() { Err("model file is truncated") } else { Ok(()) }
    }
}

/// out = W · x, where W has `d` rows of `n` columns. This is where almost
/// all the time goes: one multiply-add per weight, per token.
fn matmul(out: &mut [f32], x: &[f32], w: &[f32], n: usize, d: usize) {
    for (i, o) in out[..d].iter_mut().enumerate() {
        *o = dot(&w[i * n..(i + 1) * n], x);
    }
}

/// Dot product, using NEON (see simd.rs).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    crate::simd::dot_f32(a, b)
}

/// Scale a vector to a standard size, then by learned per-element weights.
fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32]) {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / sqrt(mean_sq + 1e-5);
    for ((o, &xi), &wi) in out.iter_mut().zip(x).zip(weight) {
        *o = wi * (scale * xi);
    }
}

/// Turn scores into probabilities that add up to 1.
pub(crate) fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = expf(*v - max);
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (a, &b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

/// Rotate the 2D point (pair[0], pair[1]) by an angle given as cos/sin.
fn rotate(pair: &mut [f32], cos: f32, sin: f32) {
    let (a, b) = (pair[0], pair[1]);
    pair[0] = a * cos - b * sin;
    pair[1] = a * sin + b * cos;
}
