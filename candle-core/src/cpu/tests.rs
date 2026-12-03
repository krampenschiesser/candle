//! Correctness tests for the runtime-dispatched CPU kernels.
//!
//! The kernels are selected at runtime, so these tests exercise whichever tier
//! the host picks and are also meaningful on hosts without AVX-512 (where the
//! AVX2/NEON/SIMD128/scalar fallbacks run). The dot/sum references are
//! accumulated in f64; the elementwise kernels are checked bit-for-bit because
//! they are specified to match the scalar arithmetic exactly. The bf16
//! elementwise check is x86-64 only: the pre-existing NEON bf16 kernels
//! truncate instead of rounding to nearest even, which is out of scope here.
use half::{bf16, f16};

const LENGTHS: &[usize] = &[
    0, 1, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000,
];

// Small multiples of 1/8 and 1/16 so that the values are exactly representable
// in f16 and bf16.
fn gen_a(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + 11) % 41) as f32 - 20.0) * 0.125)
        .collect()
}

fn gen_b(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 53 + 7) % 37) as f32 - 18.0) * 0.0625)
        .collect()
}

fn dot_ref_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
}

fn dot_scale_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x as f64 * y as f64).abs())
        .sum()
}

fn dot_ref_f16(a: &[f16], b: &[f16]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x.to_f32() as f64 * y.to_f32() as f64)
        .sum()
}

fn dot_scale_f16(a: &[f16], b: &[f16]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x.to_f32() as f64 * y.to_f32() as f64).abs())
        .sum()
}

fn dot_ref_bf16(a: &[bf16], b: &[bf16]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x.to_f32() as f64 * y.to_f32() as f64)
        .sum()
}

fn dot_scale_bf16(a: &[bf16], b: &[bf16]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x.to_f32() as f64 * y.to_f32() as f64).abs())
        .sum()
}

fn assert_dot(what: &str, len: usize, got: f32, want: f64, scale: f64) {
    let diff = (got as f64 - want).abs();
    let tol = 1e-4 * (1.0 + scale);
    assert!(
        diff <= tol,
        "{what} (len {len}): got {got}, want {want}, diff {diff} > {tol}"
    );
}

#[test]
fn vec_dot_f32_matches_reference() {
    for &len in LENGTHS {
        let a = gen_a(len + 1);
        let b = gen_b(len + 1);
        let a = &a[1..1 + len];
        let b = &b[1..1 + len];
        let mut out = 0f32;
        unsafe { super::vec_dot_f32(a.as_ptr(), b.as_ptr(), &mut out, len) };
        assert_dot(
            "vec_dot_f32",
            len,
            out,
            dot_ref_f32(a, b),
            dot_scale_f32(a, b),
        );
    }
}

#[test]
fn vec_sum_f32_matches_reference() {
    for &len in LENGTHS {
        let a = gen_a(len + 1);
        let a = &a[1..1 + len];
        let mut out = 0f32;
        unsafe { super::vec_sum(a.as_ptr(), &mut out, len) };
        let want: f64 = a.iter().map(|&x| x as f64).sum();
        let scale: f64 = a.iter().map(|&x| (x as f64).abs()).sum();
        assert_dot("vec_sum", len, out, want, scale);
    }
}

#[test]
fn vec_dot_f16_matches_reference() {
    for &len in LENGTHS {
        let a: Vec<f16> = gen_a(len + 1).iter().map(|&x| f16::from_f32(x)).collect();
        let b: Vec<f16> = gen_b(len + 1).iter().map(|&x| f16::from_f32(x)).collect();
        let a = &a[1..1 + len];
        let b = &b[1..1 + len];
        let mut out = 0f32;
        unsafe { super::vec_dot_f16(a.as_ptr(), b.as_ptr(), &mut out, len) };
        assert_dot(
            "vec_dot_f16",
            len,
            out,
            dot_ref_f16(a, b),
            dot_scale_f16(a, b),
        );
    }
}

#[test]
fn vec_dot_bf16_matches_reference() {
    for &len in LENGTHS {
        let a: Vec<bf16> = gen_a(len + 1).iter().map(|&x| bf16::from_f32(x)).collect();
        let b: Vec<bf16> = gen_b(len + 1).iter().map(|&x| bf16::from_f32(x)).collect();
        let a = &a[1..1 + len];
        let b = &b[1..1 + len];
        let mut out = 0f32;
        unsafe { super::vec_dot_bf16(a.as_ptr(), b.as_ptr(), &mut out, len) };
        assert_dot(
            "vec_dot_bf16",
            len,
            out,
            dot_ref_bf16(a, b),
            dot_scale_bf16(a, b),
        );
    }
}

#[test]
fn vec_elementwise_f32_matches_scalar() {
    for &len in LENGTHS {
        let a = gen_a(len + 1);
        let b = gen_b(len + 1);
        let a = &a[1..1 + len];
        let b = &b[1..1 + len];

        let mut out = vec![0f32; len + 1];
        let dst = &mut out[1..1 + len];
        unsafe { super::vec_add_f32(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] + b[i]).to_bits(),
                "add f32 {len}/{i}"
            );
        }

        unsafe { super::vec_mul_f32(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] * b[i]).to_bits(),
                "mul f32 {len}/{i}"
            );
        }

        unsafe { super::vec_scalar_add_f32(0.75, a.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] + 0.75).to_bits(),
                "scalar add f32 {len}/{i}"
            );
        }

        unsafe { super::vec_scalar_mul_f32(-0.375, a.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] * -0.375).to_bits(),
                "scalar mul f32 {len}/{i}"
            );
        }

        // In-place operation must behave like the out-of-place one.
        let mut inplace = a.to_vec();
        let ptr = inplace.as_mut_ptr();
        unsafe { super::vec_add_f32(ptr, ptr, ptr, len) };
        for i in 0..len {
            assert_eq!(
                inplace[i].to_bits(),
                (a[i] + a[i]).to_bits(),
                "in-place add f32 {len}/{i}"
            );
        }
    }
}

#[test]
fn vec_elementwise_f64_matches_scalar() {
    for &len in LENGTHS {
        let a: Vec<f64> = gen_a(len + 1).iter().map(|&x| x as f64).collect();
        let b: Vec<f64> = gen_b(len + 1).iter().map(|&x| x as f64).collect();
        let a = &a[1..1 + len];
        let b = &b[1..1 + len];

        let mut out = vec![0f64; len + 1];
        let dst = &mut out[1..1 + len];
        unsafe { super::vec_add_f64(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] + b[i]).to_bits(),
                "add f64 {len}/{i}"
            );
        }

        unsafe { super::vec_mul_f64(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] * b[i]).to_bits(),
                "mul f64 {len}/{i}"
            );
        }

        unsafe { super::vec_scalar_add_f64(0.75, a.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] + 0.75).to_bits(),
                "scalar add f64 {len}/{i}"
            );
        }

        unsafe { super::vec_scalar_mul_f64(-0.375, a.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] * -0.375).to_bits(),
                "scalar mul f64 {len}/{i}"
            );
        }
    }
}

#[test]
fn vec_elementwise_f16_matches_scalar() {
    for &len in LENGTHS {
        let a: Vec<f16> = gen_a(len + 1).iter().map(|&x| f16::from_f32(x)).collect();
        let b: Vec<f16> = gen_b(len + 1).iter().map(|&x| f16::from_f32(x)).collect();
        let a = &a[1..1 + len];
        let b = &b[1..1 + len];

        let mut out = vec![f16::ZERO; len + 1];
        let dst = &mut out[1..1 + len];
        unsafe { super::vec_add_f16(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] + b[i]).to_bits(),
                "add f16 {len}/{i}"
            );
        }

        unsafe { super::vec_mul_f16(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] * b[i]).to_bits(),
                "mul f16 {len}/{i}"
            );
        }

        let scalar = f16::from_f32(0.75);
        unsafe { super::vec_scalar_add_f16(scalar, a.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] + scalar).to_bits(),
                "scalar add f16 {len}/{i}"
            );
        }

        let scalar = f16::from_f32(-0.375);
        unsafe { super::vec_scalar_mul_f16(scalar, a.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] * scalar).to_bits(),
                "scalar mul f16 {len}/{i}"
            );
        }
    }
}

// The NEON bf16 kernels round f32->bf16 by truncation rather than to nearest
// even, so a bit-for-bit comparison against `half` only holds on x86-64. That
// pre-existing divergence is deliberately left alone here.
#[cfg(target_arch = "x86_64")]
#[test]
fn vec_elementwise_bf16_matches_scalar() {
    for &len in LENGTHS {
        let a: Vec<bf16> = gen_a(len + 1).iter().map(|&x| bf16::from_f32(x)).collect();
        let b: Vec<bf16> = gen_b(len + 1).iter().map(|&x| bf16::from_f32(x)).collect();
        let a = &a[1..1 + len];
        let b = &b[1..1 + len];

        let mut out = vec![bf16::ZERO; len + 1];
        let dst = &mut out[1..1 + len];
        unsafe { super::vec_add_bf16(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] + b[i]).to_bits(),
                "add bf16 {len}/{i}"
            );
        }

        unsafe { super::vec_mul_bf16(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] * b[i]).to_bits(),
                "mul bf16 {len}/{i}"
            );
        }

        let scalar = bf16::from_f32(0.75);
        unsafe { super::vec_scalar_add_bf16(scalar, a.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] + scalar).to_bits(),
                "scalar add bf16 {len}/{i}"
            );
        }

        let scalar = bf16::from_f32(-0.375);
        unsafe { super::vec_scalar_mul_bf16(scalar, a.as_ptr(), dst.as_mut_ptr(), len) };
        for i in 0..len {
            assert_eq!(
                dst[i].to_bits(),
                (a[i] * scalar).to_bits(),
                "scalar mul bf16 {len}/{i}"
            );
        }
    }
}

// Exercise the 512-bit kernels directly so they stay covered even when the
// runtime dispatch is forced to the 256-bit tier.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx512_kernels_match_reference() {
    use super::{avx512, use_avx512, use_avx512_bf16};

    if !use_avx512() {
        return;
    }
    for &len in LENGTHS {
        let a = gen_a(len + 1);
        let b = gen_b(len + 1);
        let a = &a[1..1 + len];
        let b = &b[1..1 + len];

        let mut out = 0f32;
        unsafe { avx512::vec_dot_f32(a.as_ptr(), b.as_ptr(), &mut out, len) };
        assert_dot(
            "avx512 vec_dot_f32",
            len,
            out,
            dot_ref_f32(a, b),
            dot_scale_f32(a, b),
        );

        let mut sum = 0f32;
        unsafe { avx512::vec_sum(a.as_ptr(), &mut sum, len) };
        let want: f64 = a.iter().map(|&x| x as f64).sum();
        let scale: f64 = a.iter().map(|&x| (x as f64).abs()).sum();
        assert_dot("avx512 vec_sum", len, sum, want, scale);

        if use_avx512_bf16() {
            let ah: Vec<bf16> = gen_a(len + 1).iter().map(|&x| bf16::from_f32(x)).collect();
            let bh: Vec<bf16> = gen_b(len + 1).iter().map(|&x| bf16::from_f32(x)).collect();
            let ah = &ah[1..1 + len];
            let bh = &bh[1..1 + len];
            let mut out = 0f32;
            unsafe { avx512::vec_dot_bf16(ah.as_ptr(), bh.as_ptr(), &mut out, len) };
            assert_dot(
                "avx512 vec_dot_bf16",
                len,
                out,
                dot_ref_bf16(ah, bh),
                dot_scale_bf16(ah, bh),
            );
        }
    }
}
