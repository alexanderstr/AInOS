//! The Qwen2 network (Qwen2.5 / Qwen2.5-Coder), reading GGUF files with
//! Q8_0 weights directly from memory (no copy).
//!
//! Same overall shape as the story model in transformer.rs — embedding,
//! N layers of attention + feed-forward, output scores — with these changes:
//!   - weights are Q8_0 blocks (8-bit numbers + one scale per 32 weights)
//!   - query/key/value have a bias
//!   - grouped-query attention: several query heads share one key/value head
//!   - RoPE rotates the two halves of each head (i with i + head_dim/2)

use crate::gguf::{Gguf, TYPE_F16, TYPE_F32, TYPE_Q4_0, TYPE_Q6_K, TYPE_Q8_0, Tensor};
use alloc::borrow::Cow;
use crate::math::{expf, sin_cos, sqrt};
use crate::parallel::{WorkerPool, share};
use crate::simd::{self, Q8_BLOCK_BYTES, QuantizedVec, f16_to_f32};
use crate::transformer::softmax;
use alloc::vec;
use alloc::vec::Vec;

/// KV-cache length cap. The models support 32K tokens, but the cache grows
/// with it: at 4096 tokens it is ~120 MB (1.5B) to ~300 MB (3B) — enough to
/// hold an existing program plus its rewritten version.
pub const MAX_CONTEXT: usize = 4096;

#[derive(Clone, Copy, Debug)]
pub struct QwenConfig {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub seq_len: usize,
    pub rope_theta: f64,
    pub norm_eps: f32,
}

/// A weight matrix: `rows` rows of `cols` numbers, still in the file's format.
struct Matrix<'a> {
    /// Usually borrowed straight from the file; owned if converted at load time.
    data: Cow<'a, [u8]>,
    kind: u32,
    rows: usize,
    cols: usize,
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    wq: Matrix<'a>,
    wk: Matrix<'a>,
    wv: Matrix<'a>,
    bq: Vec<f32>,
    bk: Vec<f32>,
    bv: Vec<f32>,
    wo: Matrix<'a>,
    ffn_norm: Vec<f32>,
    w_gate: Matrix<'a>,
    w_up: Matrix<'a>,
    w_down: Matrix<'a>,
}

struct State {
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    logits: Vec<f32>,
    key_cache: Vec<f32>,   // n_layers × seq_len × kv_dim
    value_cache: Vec<f32>, // n_layers × seq_len × kv_dim
    /// 1 / theta^(2i / head_dim) for each rotation pair i.
    inv_freq: Vec<f64>,
    /// The input of the current matrix multiply, converted to 8-bit blocks.
    xq: QuantizedVec,
}

pub struct Qwen<'a> {
    pub config: QwenConfig,
    embedding: Matrix<'a>,
    layers: Vec<Layer<'a>>,
    output_norm: Vec<f32>,
    output: Matrix<'a>,
    state: State,
    /// Extra CPU cores to share the matrix work with (None = one core).
    pool: Option<&'a WorkerPool>,
    /// Which ChatSession's system prompt is currently in the KV cache (0 = none).
    pub cache_owner: u64,
}

impl<'a> Qwen<'a> {
    pub fn from_gguf(g: &Gguf<'a>) -> Result<Qwen<'a>, &'static str> {
        if g.str("general.architecture") != Some("qwen2") {
            return Err("not a qwen2 model");
        }
        let need = |key| g.int(key).map(|v| v as usize).ok_or("missing model setting in GGUF");
        let embedding = matrix(g.tensor("token_embd.weight").ok_or("missing token_embd.weight")?)?;
        let dim = need("qwen2.embedding_length")?;
        let n_heads = need("qwen2.attention.head_count")?;
        let config = QwenConfig {
            dim,
            hidden_dim: need("qwen2.feed_forward_length")?,
            n_layers: need("qwen2.block_count")?,
            n_heads,
            n_kv_heads: need("qwen2.attention.head_count_kv")?,
            head_dim: dim / n_heads,
            vocab_size: embedding.rows,
            seq_len: need("qwen2.context_length")?.min(MAX_CONTEXT),
            rope_theta: g.float("qwen2.rope.freq_base").unwrap_or(1_000_000.0),
            norm_eps: g.float("qwen2.attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
        };
        if config.head_dim > 256 || config.head_dim % 2 != 0 || config.n_heads % config.n_kv_heads != 0 {
            return Err("unsupported head layout");
        }

        let t = |name: &str| -> Result<&Tensor<'a>, &'static str> { g.tensor(name).ok_or("missing tensor in GGUF") };
        let mut layers = Vec::with_capacity(config.n_layers);
        for l in 0..config.n_layers {
            let name = |part: &str| alloc::format!("blk.{l}.{part}");
            layers.push(Layer {
                attn_norm: floats(t(&name("attn_norm.weight"))?)?,
                wq: matrix(t(&name("attn_q.weight"))?)?,
                wk: matrix(t(&name("attn_k.weight"))?)?,
                wv: matrix(t(&name("attn_v.weight"))?)?,
                bq: floats(t(&name("attn_q.bias"))?)?,
                bk: floats(t(&name("attn_k.bias"))?)?,
                bv: floats(t(&name("attn_v.bias"))?)?,
                wo: matrix(t(&name("attn_output.weight"))?)?,
                ffn_norm: floats(t(&name("ffn_norm.weight"))?)?,
                w_gate: matrix(t(&name("ffn_gate.weight"))?)?,
                w_up: matrix(t(&name("ffn_up.weight"))?)?,
                w_down: matrix(t(&name("ffn_down.weight"))?)?,
            });
        }
        let output_norm = floats(t("output_norm.weight")?)?;
        // Some models reuse the embedding table for the output scores.
        let output = match g.tensor("output.weight") {
            Some(o) => matrix(o)?,
            None => matrix(t("token_embd.weight")?)?,
        };

        let c = &config;
        let kv_dim = c.n_kv_heads * c.head_dim;
        let state = State {
            x: vec![0.0; c.dim],
            xb: vec![0.0; c.dim],
            xb2: vec![0.0; c.dim],
            hb: vec![0.0; c.hidden_dim],
            hb2: vec![0.0; c.hidden_dim],
            q: vec![0.0; c.dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            att: vec![0.0; c.n_heads * c.seq_len],
            logits: vec![0.0; c.vocab_size],
            key_cache: vec![0.0; c.n_layers * c.seq_len * kv_dim],
            value_cache: vec![0.0; c.n_layers * c.seq_len * kv_dim],
            inv_freq: (0..c.head_dim / 2)
                .map(|i| 1.0 / crate::math::pow(c.rope_theta, (2 * i) as f64 / c.head_dim as f64))
                .collect(),
            xq: QuantizedVec::new(c.dim.max(c.hidden_dim)),
        };
        Ok(Qwen { config, embedding, layers, output_norm, output, state, pool: None, cache_owner: 0 })
    }

    /// Share the work with the workers of `pool` (other CPU cores).
    pub fn use_pool(&mut self, pool: &'a WorkerPool) {
        self.pool = Some(pool);
    }

    /// Run the network on one token at position `pos`; returns a score for
    /// every possible next token.
    pub fn forward(&mut self, token: usize, pos: usize) -> &mut [f32] {
        let c = self.config;
        let s = &mut self.state;
        let pool = self.pool;
        let hd = c.head_dim;
        let kv_dim = c.n_kv_heads * hd;
        let kv_mul = c.n_heads / c.n_kv_heads;

        // RoPE angles for this position (shared by all heads and layers).
        let mut cos = [0f32; 128];
        let mut sin = [0f32; 128];
        for (i, f) in s.inv_freq.iter().enumerate() {
            let (sn, cs) = sin_cos(pos as f64 * f);
            sin[i] = sn as f32;
            cos[i] = cs as f32;
        }

        row(&self.embedding, token, &mut s.x);

        for (l, layer) in self.layers.iter().enumerate() {
            // ---- Attention ----
            rmsnorm(&mut s.xb, &s.x, &layer.attn_norm, c.norm_eps);
            matvec(&mut s.q, &layer.wq, &s.xb, &mut s.xq, pool);
            matvec(&mut s.k, &layer.wk, &s.xb, &mut s.xq, pool);
            matvec(&mut s.v, &layer.wv, &s.xb, &mut s.xq, pool);
            add(&mut s.q, &layer.bq);
            add(&mut s.k, &layer.bk);
            add(&mut s.v, &layer.bv);

            for head in s.q.chunks_exact_mut(hd).chain(s.k.chunks_exact_mut(hd)) {
                rope_halves(head, &cos, &sin);
            }

            let layer_off = l * c.seq_len * kv_dim;
            let at = layer_off + pos * kv_dim;
            s.key_cache[at..at + kv_dim].copy_from_slice(&s.k);
            s.value_cache[at..at + kv_dim].copy_from_slice(&s.v);

            let scale = 1.0 / sqrt(hd as f32);
            for h in 0..c.n_heads {
                let q = &s.q[h * hd..(h + 1) * hd];
                let att = &mut s.att[h * c.seq_len..h * c.seq_len + pos + 1];
                let kv_head = (h / kv_mul) * hd;
                for (t, score) in att.iter_mut().enumerate() {
                    let k = &s.key_cache[layer_off + t * kv_dim + kv_head..][..hd];
                    *score = simd::dot_f32(q, k) * scale;
                }
                softmax(att);
                let out = &mut s.xb[h * hd..(h + 1) * hd];
                out.fill(0.0);
                for (t, &a) in att.iter().enumerate() {
                    let v = &s.value_cache[layer_off + t * kv_dim + kv_head..][..hd];
                    for (o, &vi) in out.iter_mut().zip(v) {
                        *o += a * vi;
                    }
                }
            }
            matvec(&mut s.xb2, &layer.wo, &s.xb, &mut s.xq, pool);
            add(&mut s.x, &s.xb2);

            // ---- Feed-forward (SwiGLU) ----
            rmsnorm(&mut s.xb, &s.x, &layer.ffn_norm, c.norm_eps);
            matvec(&mut s.hb, &layer.w_gate, &s.xb, &mut s.xq, pool);
            matvec(&mut s.hb2, &layer.w_up, &s.xb, &mut s.xq, pool);
            for (a, &b) in s.hb.iter_mut().zip(&s.hb2) {
                *a = *a / (1.0 + expf(-*a)) * b;
            }
            matvec(&mut s.xb, &layer.w_down, &s.hb, &mut s.xq, pool);
            add(&mut s.x, &s.xb);
        }

        rmsnorm(&mut s.xb, &s.x, &self.output_norm, c.norm_eps);
        matvec(&mut s.logits, &self.output, &s.xb, &mut s.xq, pool);
        &mut s.logits
    }
}

// ---------------------------------------------------------------------------
// Weight formats
// ---------------------------------------------------------------------------

fn matrix<'a>(t: &Tensor<'a>) -> Result<Matrix<'a>, &'static str> {
    if t.dims.len() != 2 {
        return Err("expected a 2D weight matrix");
    }
    let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
    if t.kind == TYPE_Q6_K {
        // Q6_K (used for the output table of some files): convert once to Q8_0,
        // so the fast 8-bit dot product can be used for it too.
        return Ok(Matrix { data: Cow::Owned(q6k_to_q8(t.data, rows, cols)), kind: TYPE_Q8_0, cols, rows });
    }
    if !matches!(t.kind, TYPE_Q8_0 | TYPE_Q4_0 | TYPE_F32 | TYPE_F16) {
        return Err("unsupported weight format");
    }
    Ok(Matrix { data: Cow::Borrowed(t.data), kind: t.kind, cols, rows })
}

/// Decode Q6_K blocks (256 weights in 210 bytes: 4 low bits + 2 high bits each,
/// 16 sub-scales, one 16-bit scale) and re-encode them as Q8_0 blocks.
fn q6k_to_q8(data: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols / 32 * Q8_BLOCK_BYTES);
    let mut values = [0f32; 256];
    for block in data.chunks_exact(210) {
        let (ql, rest) = block.split_at(128);
        let (qh, rest) = rest.split_at(64);
        let (scales, d) = rest.split_at(16);
        let d = f16_to_f32(u16::from_le_bytes([d[0], d[1]]));
        for half in 0..2 {
            let (ql, qh, sc) = (&ql[half * 64..], &qh[half * 32..], &scales[half * 8..]);
            let y = &mut values[half * 128..];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
            }
        }
        for chunk in values.chunks_exact(32) {
            let max = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = max / 127.0;
            let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
            out.extend_from_slice(&simd::f32_to_f16(scale).to_le_bytes());
            for &v in chunk {
                let r = v * inv;
                out.push((if r >= 0.0 { r + 0.5 } else { r - 0.5 }) as i8 as u8);
            }
        }
    }
    out
}

/// Small 1D tensors (norms, biases) are copied out as f32.
fn floats(t: &Tensor) -> Result<Vec<f32>, &'static str> {
    let mut out = vec![0.0; t.elements() as usize];
    match t.kind {
        TYPE_F32 => {
            for (o, b) in out.iter_mut().zip(t.data.chunks_exact(4)) {
                *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        TYPE_F16 => {
            for (o, b) in out.iter_mut().zip(t.data.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            }
        }
        _ => return Err("expected an F32/F16 vector"),
    }
    Ok(out)
}

/// out = W · x  (one dot product per row). Almost all the time goes here.
///
/// For Q8_0 weights, `x` is first converted to 8-bit blocks (`xq`), so every
/// row can use the fast 8-bit × 8-bit NEON dot product (see simd.rs).
/// With a worker pool, the rows are split between CPU cores: each core
/// computes its own slice of `out`, so they never write to the same place.
fn matvec(out: &mut [f32], w: &Matrix, x: &[f32], xq: &mut QuantizedVec, pool: Option<&WorkerPool>) {
    match w.kind {
        TYPE_Q8_0 => {
            xq.quantize(&x[..w.cols]);
            let xq: &QuantizedVec = xq;
            let row_bytes = w.cols / 32 * Q8_BLOCK_BYTES;
            let out = SharedOut(out[..w.rows].as_mut_ptr());
            let rows = |range: core::ops::Range<usize>| {
                for r in range {
                    let value = simd::dot_q8(&w.data[r * row_bytes..(r + 1) * row_bytes], xq);
                    // Safety: each row index belongs to exactly one core.
                    unsafe { out.get().add(r).write(value) };
                }
            };
            match pool {
                Some(pool) if pool.workers() > 0 => pool.run(&|i, n| rows(share(w.rows, i, n))),
                _ => rows(0..w.rows),
            }
        }
        TYPE_Q4_0 => {
            xq.quantize(&x[..w.cols]);
            let xq: &QuantizedVec = xq;
            let row_bytes = w.cols / 32 * simd::Q4_BLOCK_BYTES;
            let out = SharedOut(out[..w.rows].as_mut_ptr());
            let rows = |range: core::ops::Range<usize>| {
                for r in range {
                    let value = simd::dot_q4(&w.data[r * row_bytes..(r + 1) * row_bytes], xq);
                    // Safety: each row index belongs to exactly one core.
                    unsafe { out.get().add(r).write(value) };
                }
            };
            match pool {
                Some(pool) if pool.workers() > 0 => pool.run(&|i, n| rows(share(w.rows, i, n))),
                _ => rows(0..w.rows),
            }
        }
        TYPE_F32 => {
            for (r, o) in out[..w.rows].iter_mut().enumerate() {
                let row = &w.data[r * w.cols * 4..(r + 1) * w.cols * 4];
                *o = row
                    .chunks_exact(4)
                    .zip(x)
                    .map(|(b, xi)| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * xi)
                    .sum();
            }
        }
        _ => {
            for (r, o) in out[..w.rows].iter_mut().enumerate() {
                let row = &w.data[r * w.cols * 2..(r + 1) * w.cols * 2];
                *o = row.chunks_exact(2).zip(x).map(|(b, xi)| f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * xi).sum();
            }
        }
    }
}

/// The output array, shared between cores that each write their own rows.
struct SharedOut(*mut f32);
// Safety: cores write disjoint rows (see `matvec`).
unsafe impl Sync for SharedOut {}
unsafe impl Send for SharedOut {}
impl SharedOut {
    fn get(&self) -> *mut f32 {
        self.0
    }
}

/// Copy row `r` of a weight matrix out as f32 (used for the embedding lookup).
fn row(w: &Matrix, r: usize, out: &mut [f32]) {
    match w.kind {
        TYPE_Q4_0 => {
            let row_bytes = w.cols / 32 * simd::Q4_BLOCK_BYTES;
            let data = &w.data[r * row_bytes..(r + 1) * row_bytes];
            for (block, outs) in data.chunks_exact(simd::Q4_BLOCK_BYTES).zip(out.chunks_exact_mut(32)) {
                let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for j in 0..16 {
                    outs[j] = scale * ((block[2 + j] & 0x0F) as i32 - 8) as f32;
                    outs[j + 16] = scale * ((block[2 + j] >> 4) as i32 - 8) as f32;
                }
            }
        }
        TYPE_Q8_0 => {
            let row_bytes = w.cols / 32 * Q8_BLOCK_BYTES;
            let data = &w.data[r * row_bytes..(r + 1) * row_bytes];
            for (block, outs) in data.chunks_exact(Q8_BLOCK_BYTES).zip(out.chunks_exact_mut(32)) {
                let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for (o, &q) in outs.iter_mut().zip(&block[2..]) {
                    *o = scale * (q as i8) as f32;
                }
            }
        }
        TYPE_F32 => {
            for (o, b) in out.iter_mut().zip(w.data[r * w.cols * 4..].chunks_exact(4)) {
                *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        _ => {
            for (o, b) in out.iter_mut().zip(w.data[r * w.cols * 2..].chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Small building blocks
// ---------------------------------------------------------------------------

/// Rotate pairs (i, i + half) of one head by the position's angles.
fn rope_halves(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    let (a, b) = head.split_at_mut(half);
    for i in 0..half {
        let (x, y) = (a[i], b[i]);
        a[i] = x * cos[i] - y * sin[i];
        b[i] = x * sin[i] + y * cos[i];
    }
}

fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / sqrt(mean_sq + eps);
    for ((o, &xi), &wi) in out.iter_mut().zip(x).zip(weight) {
        *o = wi * (scale * xi);
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (a, &b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

#[cfg(test)]
mod tests {
    use crate::simd::f16_to_f32;

    #[test]
    fn f16_conversion() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8); // smallest subnormal
        assert_eq!(f16_to_f32(0x7BFF), 65504.0); // largest normal
    }
}
