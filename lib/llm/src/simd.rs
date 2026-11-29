//! NEON: the ARM CPU's vector unit — one instruction works on 16 bytes at once.
//!
//! Almost all LLM time is spent in dot products (multiply pairs of numbers,
//! add everything up). This file does them with NEON instead of one number
//! at a time:
//!
//! - `dot_f32`: 32-bit floats, 16 per loop step (4 registers × 4 lanes).
//! - `dot_q8`: 8-bit weights × 8-bit inputs using `SDOT` — a single
//!   instruction that multiplies 16 pairs of 8-bit numbers and adds them up.
//!   To use it, the input vector is first converted to 8-bit blocks too
//!   (`QuantizedVec`), once per matrix multiply.
//!
//! Requirement: ARMv8.4 "dotprod" (all Apple Silicon, and QEMU `-cpu host` on it).
//! Each NEON function has a plain version (`*_reference`) used by the tests.

use alloc::vec;
use alloc::vec::Vec;
use core::arch::aarch64::*;

/// Numbers per Q8_0 block, and bytes per weight block (2-byte scale + 32 bytes).
pub const BLOCK: usize = 32;
pub const Q8_BLOCK_BYTES: usize = 34;
/// Q4_0 block: 2-byte scale + 16 bytes holding 32 four-bit numbers.
/// Byte j holds weight j (low half) and weight j+16 (high half); value = nibble - 8.
pub const Q4_BLOCK_BYTES: usize = 18;

// ---------------------------------------------------------------------------
// 32-bit float dot product
// ---------------------------------------------------------------------------

/// Σ a[i]·b[i]
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    // Safety: dotprod/neon are present on every CPU SeedOS runs on (see top),
    // and all reads stay within `n`.
    unsafe { dot_f32_neon(a.as_ptr(), b.as_ptr(), n) }
}

#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: *const f32, b: *const f32, n: usize) -> f32 {
    unsafe {
        // Four independent accumulators let the CPU overlap the work.
        let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0;
        while i + 16 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
            s1 = vfmaq_f32(s1, vld1q_f32(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
            s2 = vfmaq_f32(s2, vld1q_f32(a.add(i + 8)), vld1q_f32(b.add(i + 8)));
            s3 = vfmaq_f32(s3, vld1q_f32(a.add(i + 12)), vld1q_f32(b.add(i + 12)));
            i += 16;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        while i < n {
            sum += *a.add(i) * *b.add(i);
            i += 1;
        }
        sum
    }
}

pub fn dot_f32_reference(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// ---------------------------------------------------------------------------
// 8-bit inputs
// ---------------------------------------------------------------------------

/// A vector stored like Q8_0 weights: blocks of 32 one-byte whole numbers,
/// each block with its own scale. value ≈ scale × q.
pub struct QuantizedVec {
    pub q: Vec<i8>,
    pub scales: Vec<f32>,
}

impl QuantizedVec {
    pub fn new(max_len: usize) -> QuantizedVec {
        QuantizedVec { q: vec![0; max_len], scales: vec![0.0; max_len / BLOCK] }
    }

    /// Convert `x` (length a multiple of 32): per block, scale = largest
    /// |value| / 127, then every value becomes round(value / scale).
    pub fn quantize(&mut self, x: &[f32]) {
        for (b, chunk) in x.chunks_exact(BLOCK).enumerate() {
            let max = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let scale = max / 127.0;
            let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
            self.scales[b] = scale;
            for (q, &v) in self.q[b * BLOCK..(b + 1) * BLOCK].iter_mut().zip(chunk) {
                let r = v * inv;
                *q = (if r >= 0.0 { r + 0.5 } else { r - 0.5 }) as i8;
            }
        }
    }
}

/// Dot product of one row of Q8_0 weights with a quantized input vector.
#[inline]
pub fn dot_q8(row: &[u8], x: &QuantizedVec) -> f32 {
    let blocks = row.len() / Q8_BLOCK_BYTES;
    assert!(x.scales.len() >= blocks);
    // Safety: see `dot_f32`; the assert keeps all reads in bounds.
    unsafe { dot_q8_neon(row.as_ptr(), x.q.as_ptr(), x.scales.as_ptr(), blocks) }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q8_neon(row: *const u8, xq: *const i8, xs: *const f32, blocks: usize) -> f32 {
    unsafe {
        let mut sum = vdupq_n_f32(0.0);
        for b in 0..blocks {
            let block = row.add(b * Q8_BLOCK_BYTES);
            let w_scale = f16_to_f32(u16::from_le_bytes([*block, *block.add(1)]));
            let w0 = vld1q_s8(block.add(2) as *const i8); // weights 0..16
            let w1 = vld1q_s8(block.add(18) as *const i8); // weights 16..32
            let x0 = vld1q_s8(xq.add(b * BLOCK));
            let x1 = vld1q_s8(xq.add(b * BLOCK + 16));
            // Two SDOTs: 32 multiply-adds of 8-bit numbers into 4 × 32-bit sums.
            let ints = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
            // Convert to float and apply both scales.
            sum = vmlaq_n_f32(sum, vcvtq_f32_s32(ints), w_scale * *xs.add(b));
        }
        vaddvq_f32(sum)
    }
}

/// Dot product of one row of Q4_0 weights with a quantized input vector.
#[inline]
pub fn dot_q4(row: &[u8], x: &QuantizedVec) -> f32 {
    let blocks = row.len() / Q4_BLOCK_BYTES;
    assert!(x.scales.len() >= blocks);
    // Safety: see `dot_f32`; the assert keeps all reads in bounds.
    unsafe { dot_q4_neon(row.as_ptr(), x.q.as_ptr(), x.scales.as_ptr(), blocks) }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_neon(row: *const u8, xq: *const i8, xs: *const f32, blocks: usize) -> f32 {
    unsafe {
        let mask = vdupq_n_u8(0x0F);
        let eight = vdupq_n_s8(8);
        let mut sum = vdupq_n_f32(0.0);
        for b in 0..blocks {
            let block = row.add(b * Q4_BLOCK_BYTES);
            let w_scale = f16_to_f32(u16::from_le_bytes([*block, *block.add(1)]));
            let packed = vld1q_u8(block.add(2));
            // Unpack: low halves are weights 0..16, high halves weights 16..32.
            let low = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), eight);
            let high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), eight);
            let x0 = vld1q_s8(xq.add(b * BLOCK));
            let x1 = vld1q_s8(xq.add(b * BLOCK + 16));
            let ints = vdotq_s32(vdotq_s32(vdupq_n_s32(0), low, x0), high, x1);
            sum = vmlaq_n_f32(sum, vcvtq_f32_s32(ints), w_scale * *xs.add(b));
        }
        vaddvq_f32(sum)
    }
}

/// The same computation, one number at a time (for tests).
pub fn dot_q4_reference(row: &[u8], x: &QuantizedVec) -> f32 {
    let mut total = 0.0;
    for (b, block) in row.chunks_exact(Q4_BLOCK_BYTES).enumerate() {
        let w_scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let mut ints = 0i32;
        for j in 0..16 {
            let byte = block[2 + j];
            ints += ((byte & 0x0F) as i32 - 8) * x.q[b * BLOCK + j] as i32;
            ints += ((byte >> 4) as i32 - 8) * x.q[b * BLOCK + 16 + j] as i32;
        }
        total += ints as f32 * w_scale * x.scales[b];
    }
    total
}

/// 32-bit float → 16-bit float (round to nearest), for building Q8_0 scales.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x7F_FFFF;
    if exp >= 31 {
        return sign | 0x7C00; // too big: infinity
    }
    if exp <= 0 {
        if exp < -10 {
            return sign; // too small: zero
        }
        let m = (mant | 0x80_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    let h = (sign as u32) | ((exp as u32) << 10) | (mant >> 13);
    // round to nearest
    (h + ((mant >> 12) & 1)) as u16
}

/// The same computation, one number at a time (for tests).
pub fn dot_q8_reference(row: &[u8], x: &QuantizedVec) -> f32 {
    let mut total = 0.0;
    for (b, block) in row.chunks_exact(Q8_BLOCK_BYTES).enumerate() {
        let w_scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let ints: i32 = block[2..].iter().zip(&x.q[b * BLOCK..]).map(|(&w, &xi)| (w as i8) as i32 * xi as i32).sum();
        total += ints as f32 * w_scale * x.scales[b];
    }
    total
}

/// 16-bit float → 32-bit float, by moving the bits around.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    match exp {
        0 if mant == 0 => f32::from_bits(sign),
        0 => {
            // subnormal: value = mant × 2^-24
            let v = mant as f32 * (1.0 / 16_777_216.0);
            if sign != 0 { -v } else { v }
        }
        31 => f32::from_bits(sign | 0x7F80_0000 | (mant << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple repeatable pseudo-random numbers for test data.
    fn noise(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*seed >> 8) as f32 / 8_388_608.0 - 1.0
    }

    #[test]
    fn f32_dot_matches_reference() {
        let mut seed = 1;
        for n in [0, 1, 7, 16, 64, 100, 896, 4864] {
            let a: Vec<f32> = (0..n).map(|_| noise(&mut seed)).collect();
            let b: Vec<f32> = (0..n).map(|_| noise(&mut seed)).collect();
            let (fast, slow) = (dot_f32(&a, &b), dot_f32_reference(&a, &b));
            assert!((fast - slow).abs() <= 1e-4 * (1.0 + slow.abs()), "n={n}: {fast} vs {slow}");
        }
    }

    #[test]
    fn q8_dot_matches_reference() {
        let mut seed = 7;
        for n in [32, 896, 4864] {
            // Random Q8_0 weight row: scale (as f16 0.01 = 0x211F) + random bytes.
            let mut row = Vec::new();
            for _ in 0..n / BLOCK {
                row.extend_from_slice(&0x211Fu16.to_le_bytes());
                row.extend((0..BLOCK).map(|_| (noise(&mut seed) * 127.0) as i8 as u8));
            }
            let x: Vec<f32> = (0..n).map(|_| noise(&mut seed) * 3.0).collect();
            let mut xq = QuantizedVec::new(n);
            xq.quantize(&x);
            let (fast, slow) = (dot_q8(&row, &xq), dot_q8_reference(&row, &xq));
            assert!((fast - slow).abs() <= 1e-3 * (1.0 + slow.abs()), "n={n}: {fast} vs {slow}");
        }
    }

    #[test]
    fn q4_dot_matches_reference() {
        let mut seed = 11;
        for n in [32, 2048, 11008] {
            let mut row = Vec::new();
            for _ in 0..n / BLOCK {
                row.extend_from_slice(&0x211Fu16.to_le_bytes());
                row.extend((0..16).map(|_| ((noise(&mut seed) + 1.0) * 127.0) as u8));
            }
            let x: Vec<f32> = (0..n).map(|_| noise(&mut seed) * 3.0).collect();
            let mut xq = QuantizedVec::new(n);
            xq.quantize(&x);
            let (fast, slow) = (dot_q4(&row, &xq), dot_q4_reference(&row, &xq));
            assert!((fast - slow).abs() <= 1e-3 * (1.0 + slow.abs()), "n={n}: {fast} vs {slow}");
        }
    }

    #[test]
    fn f16_round_trip() {
        for x in [0.0f32, 1.0, -2.5, 0.0123, 65504.0, 1e-5, 0.3333] {
            let back = f16_to_f32(f32_to_f16(x));
            assert!((back - x).abs() <= x.abs() * 1e-3 + 1e-7, "{x} -> {back}");
        }
    }

    #[test]
    fn quantize_is_close_to_original() {
        let mut seed = 3;
        let x: Vec<f32> = (0..896).map(|_| noise(&mut seed)).collect();
        let mut xq = QuantizedVec::new(896);
        xq.quantize(&x);
        for (i, &v) in x.iter().enumerate() {
            let back = xq.q[i] as f32 * xq.scales[i / BLOCK];
            assert!((back - v).abs() <= xq.scales[i / BLOCK] * 0.5 + 1e-6, "value {i}");
        }
    }
}
