//! Math functions for a world without an operating system.
//!
//! Rust's `sqrt`, `exp`, `sin`, `cos` live in the standard library, which
//! SeedOS cannot use. We use `libm` instead: a pure-Rust math library that
//! works anywhere. These small wrappers keep the rest of the code tidy.
//! The tests at the bottom check them against the Mac's own math library.

#[inline]
pub fn sqrt(x: f32) -> f32 {
    libm::sqrtf(x)
}

/// e^x for 32-bit floats.
#[inline]
pub fn expf(x: f32) -> f32 {
    libm::expf(x)
}

/// base^e (64-bit).
#[inline]
pub fn pow(base: f64, e: f64) -> f64 {
    libm::pow(base, e)
}

/// Returns (sin x, cos x) (64-bit).
#[inline]
pub fn sin_cos(x: f64) -> (f64, f64) {
    libm::sincos(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqrt_matches_std() {
        for i in 0..100_000 {
            let x = i as f32 * 0.37;
            assert_eq!(sqrt(x), x.sqrt(), "sqrt({x})");
        }
    }

    #[test]
    fn expf_matches_std() {
        for i in -10_000..10_000 {
            let x = i as f32 * 0.007; // -70 .. 70
            let (ours, real) = (expf(x), x.exp());
            assert!(((ours - real) / real).abs() < 1e-6, "exp({x}): {ours} vs {real}");
        }
    }

    #[test]
    fn sin_cos_match_std() {
        for i in 0..300_000 {
            let x = i as f64 * 0.001; // 0 .. 300
            let (s, c) = sin_cos(x);
            assert!((s - x.sin()).abs() < 1e-12, "sin({x})");
            assert!((c - x.cos()).abs() < 1e-12, "cos({x})");
        }
    }
}
