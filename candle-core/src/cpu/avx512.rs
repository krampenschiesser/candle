//! 512-bit AVX-512 kernels for the generic CPU backend.
//!
//! These kernels mirror the 256-bit implementations in `avx.rs`, using full
//! 64-element blocks (four `__m512` registers of 16 `f32` lanes) and falling
//! back to a scalar remainder. They are only reachable through the runtime
//! dispatch in `cpu::mod`, which checks `avx512f` (and `avx512bf16` for the
//! bf16 kernels) before calling into this module.
//!
//! Dots and sums accumulate with hardware fused multiply-add; the f16/bf16
//! loads and stores use the AVX-512 float conversions, which round to nearest
//! even exactly like `half`'s software conversion, so elementwise results are
//! bit-identical to the scalar loops.
use super::{Cpu, CpuBF16, CpuF16};
use core::arch::x86_64::*;
use half::{bf16, f16};
use std::mem::transmute;

pub(crate) struct CurrentCpu {}
pub(crate) struct CurrentCpuF16 {}
pub(crate) struct CurrentCpuBF16 {}

const STEP: usize = 64;
const EPR: usize = 16;
const ARR: usize = STEP / EPR;

// f64 kernels use four `__m512d` registers of 8 lanes.
const STEP_F64: usize = 32;
const EPR_F64: usize = 8;
const ARR_F64: usize = STEP_F64 / EPR_F64;

impl Cpu for CurrentCpu {
    type Unit = __m512;
    type Array = [__m512; ARR];

    const STEP: usize = STEP;
    const EPR: usize = EPR;
    const ARR: usize = ARR;

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn zero() -> Self::Unit {
        _mm512_setzero_ps()
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn zero_array() -> Self::Array {
        [Self::zero(); ARR]
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn from_f32(v: f32) -> Self::Unit {
        _mm512_set1_ps(v)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load(mem_addr: *const f32) -> Self::Unit {
        _mm512_loadu_ps(mem_addr)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn vec_add(a: Self::Unit, b: Self::Unit) -> Self::Unit {
        _mm512_add_ps(a, b)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn vec_fma(a: Self::Unit, b: Self::Unit, c: Self::Unit) -> Self::Unit {
        _mm512_fmadd_ps(b, c, a)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn vec_store(mem_addr: *mut f32, a: Self::Unit) {
        _mm512_storeu_ps(mem_addr, a);
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn vec_reduce(mut x: Self::Array, y: *mut f32) {
        x[0] = _mm512_add_ps(x[0], x[1]);
        x[2] = _mm512_add_ps(x[2], x[3]);
        x[0] = _mm512_add_ps(x[0], x[2]);
        *y = _mm512_reduce_add_ps(x[0]);
    }
}

impl CpuF16 for CurrentCpuF16 {
    type Unit = __m512;
    type Array = [__m512; ARR];

    const STEP: usize = STEP;
    const EPR: usize = EPR;
    const ARR: usize = ARR;

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn zero() -> Self::Unit {
        _mm512_setzero_ps()
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn zero_array() -> Self::Array {
        [Self::zero(); ARR]
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn from_f32(v: f32) -> Self::Unit {
        _mm512_set1_ps(v)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load(mem_addr: *const f16) -> Self::Unit {
        _mm512_cvtph_ps(_mm256_loadu_si256(mem_addr as *const __m256i))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn vec_add(a: Self::Unit, b: Self::Unit) -> Self::Unit {
        _mm512_add_ps(a, b)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn vec_fma(a: Self::Unit, b: Self::Unit, c: Self::Unit) -> Self::Unit {
        _mm512_fmadd_ps(b, c, a)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn vec_store(mem_addr: *mut f16, a: Self::Unit) {
        _mm256_storeu_si256(
            mem_addr as *mut __m256i,
            _mm512_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT),
        );
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn vec_reduce(mut x: Self::Array, y: *mut f32) {
        x[0] = _mm512_add_ps(x[0], x[1]);
        x[2] = _mm512_add_ps(x[2], x[3]);
        x[0] = _mm512_add_ps(x[0], x[2]);
        *y = _mm512_reduce_add_ps(x[0]);
    }
}

impl CpuBF16 for CurrentCpuBF16 {
    type Unit = __m512;
    type Array = [__m512; ARR];

    const STEP: usize = STEP;
    const EPR: usize = EPR;
    const ARR: usize = ARR;

    #[inline]
    #[target_feature(enable = "avx512f,avx512bf16")]
    unsafe fn zero() -> Self::Unit {
        _mm512_setzero_ps()
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bf16")]
    unsafe fn zero_array() -> Self::Array {
        [Self::zero(); ARR]
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bf16")]
    unsafe fn from_f32(v: f32) -> Self::Unit {
        _mm512_set1_ps(v)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bf16")]
    unsafe fn load(mem_addr: *const bf16) -> Self::Unit {
        _mm512_cvtpbh_ps(transmute::<__m256i, __m256bh>(_mm256_loadu_si256(
            mem_addr as *const __m256i,
        )))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bf16")]
    unsafe fn vec_add(a: Self::Unit, b: Self::Unit) -> Self::Unit {
        _mm512_add_ps(a, b)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bf16")]
    unsafe fn vec_fma(a: Self::Unit, b: Self::Unit, c: Self::Unit) -> Self::Unit {
        _mm512_fmadd_ps(b, c, a)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bf16")]
    unsafe fn vec_store(mem_addr: *mut bf16, a: Self::Unit) {
        _mm256_storeu_si256(
            mem_addr as *mut __m256i,
            transmute::<__m256bh, __m256i>(_mm512_cvtneps_pbh(a)),
        );
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bf16")]
    unsafe fn vec_reduce(mut x: Self::Array, y: *mut f32) {
        x[0] = _mm512_add_ps(x[0], x[1]);
        x[2] = _mm512_add_ps(x[2], x[3]);
        x[0] = _mm512_add_ps(x[0], x[2]);
        *y = _mm512_reduce_add_ps(x[0]);
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_dot_f32(a_row: *const f32, b_row: *const f32, c: *mut f32, k: usize) {
    let mut sum = CurrentCpu::zero_array();
    let mut i = 0;
    while i + CurrentCpu::STEP <= k {
        for j in 0..CurrentCpu::ARR {
            sum[j] = CurrentCpu::vec_fma(
                sum[j],
                CurrentCpu::load(a_row.add(i + j * CurrentCpu::EPR)),
                CurrentCpu::load(b_row.add(i + j * CurrentCpu::EPR)),
            );
        }
        i += CurrentCpu::STEP;
    }
    CurrentCpu::vec_reduce(sum, c);
    while i < k {
        *c += *a_row.add(i) * (*b_row.add(i));
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_sum(row: *const f32, b: *mut f32, k: usize) {
    let mut sum = CurrentCpu::zero_array();
    let mut i = 0;
    while i + CurrentCpu::STEP <= k {
        for j in 0..CurrentCpu::ARR {
            sum[j] =
                CurrentCpu::vec_add(sum[j], CurrentCpu::load(row.add(i + j * CurrentCpu::EPR)));
        }
        i += CurrentCpu::STEP;
    }
    CurrentCpu::vec_reduce(sum, b);
    while i < k {
        *b += *row.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_dot_f16(a_row: *const f16, b_row: *const f16, c: *mut f32, k: usize) {
    let mut sum = CurrentCpuF16::zero_array();
    let mut i = 0;
    while i + CurrentCpuF16::STEP <= k {
        for j in 0..CurrentCpuF16::ARR {
            sum[j] = CurrentCpuF16::vec_fma(
                sum[j],
                CurrentCpuF16::load(a_row.add(i + j * CurrentCpuF16::EPR)),
                CurrentCpuF16::load(b_row.add(i + j * CurrentCpuF16::EPR)),
            );
        }
        i += CurrentCpuF16::STEP;
    }
    let mut sumf = 0.0f32;
    CurrentCpuF16::vec_reduce(sum, &mut sumf);
    while i < k {
        sumf += (*a_row.add(i)).to_f32() * (*b_row.add(i)).to_f32();
        i += 1;
    }
    *c = sumf;
}

#[target_feature(enable = "avx512f,avx512bf16")]
pub(crate) unsafe fn vec_dot_bf16(a_row: *const bf16, b_row: *const bf16, c: *mut f32, k: usize) {
    let mut sum = CurrentCpuBF16::zero_array();
    let mut i = 0;
    while i + CurrentCpuBF16::STEP <= k {
        for j in 0..CurrentCpuBF16::ARR {
            sum[j] = CurrentCpuBF16::vec_fma(
                sum[j],
                CurrentCpuBF16::load(a_row.add(i + j * CurrentCpuBF16::EPR)),
                CurrentCpuBF16::load(b_row.add(i + j * CurrentCpuBF16::EPR)),
            );
        }
        i += CurrentCpuBF16::STEP;
    }
    let mut sumf = 0.0f32;
    CurrentCpuBF16::vec_reduce(sum, &mut sumf);
    while i < k {
        sumf += (*a_row.add(i)).to_f32() * (*b_row.add(i)).to_f32();
        i += 1;
    }
    *c = sumf;
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_add_f32(a_row: *const f32, b_row: *const f32, c: *mut f32, k: usize) {
    let mut i = 0;
    while i + CurrentCpu::STEP <= k {
        for j in 0..CurrentCpu::ARR {
            let off = i + j * CurrentCpu::EPR;
            CurrentCpu::vec_store(
                c.add(off),
                CurrentCpu::vec_add(
                    CurrentCpu::load(a_row.add(off)),
                    CurrentCpu::load(b_row.add(off)),
                ),
            );
        }
        i += CurrentCpu::STEP;
    }
    while i < k {
        *c.add(i) = *a_row.add(i) + *b_row.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_mul_f32(a_row: *const f32, b_row: *const f32, c: *mut f32, k: usize) {
    let mut i = 0;
    while i + CurrentCpu::STEP <= k {
        for j in 0..CurrentCpu::ARR {
            let off = i + j * CurrentCpu::EPR;
            CurrentCpu::vec_store(
                c.add(off),
                _mm512_mul_ps(
                    CurrentCpu::load(a_row.add(off)),
                    CurrentCpu::load(b_row.add(off)),
                ),
            );
        }
        i += CurrentCpu::STEP;
    }
    while i < k {
        *c.add(i) = *a_row.add(i) * *b_row.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_scalar_add_f32(scalar: f32, xs: *const f32, ys: *mut f32, k: usize) {
    let sv = CurrentCpu::from_f32(scalar);
    let mut i = 0;
    while i + CurrentCpu::STEP <= k {
        for j in 0..CurrentCpu::ARR {
            let off = i + j * CurrentCpu::EPR;
            CurrentCpu::vec_store(
                ys.add(off),
                CurrentCpu::vec_add(CurrentCpu::load(xs.add(off)), sv),
            );
        }
        i += CurrentCpu::STEP;
    }
    while i < k {
        *ys.add(i) = *xs.add(i) + scalar;
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_scalar_mul_f32(scalar: f32, xs: *const f32, ys: *mut f32, k: usize) {
    let sv = CurrentCpu::from_f32(scalar);
    let mut i = 0;
    while i + CurrentCpu::STEP <= k {
        for j in 0..CurrentCpu::ARR {
            let off = i + j * CurrentCpu::EPR;
            CurrentCpu::vec_store(
                ys.add(off),
                _mm512_mul_ps(CurrentCpu::load(xs.add(off)), sv),
            );
        }
        i += CurrentCpu::STEP;
    }
    while i < k {
        *ys.add(i) = *xs.add(i) * scalar;
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_add_f16(a_row: *const f16, b_row: *const f16, c: *mut f16, k: usize) {
    let mut i = 0;
    while i + CurrentCpuF16::STEP <= k {
        for j in 0..CurrentCpuF16::ARR {
            let off = i + j * CurrentCpuF16::EPR;
            CurrentCpuF16::vec_store(
                c.add(off),
                CurrentCpuF16::vec_add(
                    CurrentCpuF16::load(a_row.add(off)),
                    CurrentCpuF16::load(b_row.add(off)),
                ),
            );
        }
        i += CurrentCpuF16::STEP;
    }
    while i < k {
        *c.add(i) = *a_row.add(i) + *b_row.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_mul_f16(a_row: *const f16, b_row: *const f16, c: *mut f16, k: usize) {
    let mut i = 0;
    while i + CurrentCpuF16::STEP <= k {
        for j in 0..CurrentCpuF16::ARR {
            let off = i + j * CurrentCpuF16::EPR;
            CurrentCpuF16::vec_store(
                c.add(off),
                _mm512_mul_ps(
                    CurrentCpuF16::load(a_row.add(off)),
                    CurrentCpuF16::load(b_row.add(off)),
                ),
            );
        }
        i += CurrentCpuF16::STEP;
    }
    while i < k {
        *c.add(i) = *a_row.add(i) * *b_row.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_scalar_add_f16(scalar: f16, xs: *const f16, ys: *mut f16, k: usize) {
    let sv = CurrentCpuF16::from_f32(scalar.to_f32());
    let mut i = 0;
    while i + CurrentCpuF16::STEP <= k {
        for j in 0..CurrentCpuF16::ARR {
            let off = i + j * CurrentCpuF16::EPR;
            CurrentCpuF16::vec_store(
                ys.add(off),
                CurrentCpuF16::vec_add(CurrentCpuF16::load(xs.add(off)), sv),
            );
        }
        i += CurrentCpuF16::STEP;
    }
    while i < k {
        *ys.add(i) = *xs.add(i) + scalar;
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_scalar_mul_f16(scalar: f16, xs: *const f16, ys: *mut f16, k: usize) {
    let sv = CurrentCpuF16::from_f32(scalar.to_f32());
    let mut i = 0;
    while i + CurrentCpuF16::STEP <= k {
        for j in 0..CurrentCpuF16::ARR {
            let off = i + j * CurrentCpuF16::EPR;
            CurrentCpuF16::vec_store(
                ys.add(off),
                _mm512_mul_ps(CurrentCpuF16::load(xs.add(off)), sv),
            );
        }
        i += CurrentCpuF16::STEP;
    }
    while i < k {
        *ys.add(i) = *xs.add(i) * scalar;
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bf16")]
pub(crate) unsafe fn vec_add_bf16(a_row: *const bf16, b_row: *const bf16, c: *mut bf16, k: usize) {
    let mut i = 0;
    while i + CurrentCpuBF16::STEP <= k {
        for j in 0..CurrentCpuBF16::ARR {
            let off = i + j * CurrentCpuBF16::EPR;
            CurrentCpuBF16::vec_store(
                c.add(off),
                CurrentCpuBF16::vec_add(
                    CurrentCpuBF16::load(a_row.add(off)),
                    CurrentCpuBF16::load(b_row.add(off)),
                ),
            );
        }
        i += CurrentCpuBF16::STEP;
    }
    while i < k {
        *c.add(i) = *a_row.add(i) + *b_row.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bf16")]
pub(crate) unsafe fn vec_mul_bf16(a_row: *const bf16, b_row: *const bf16, c: *mut bf16, k: usize) {
    let mut i = 0;
    while i + CurrentCpuBF16::STEP <= k {
        for j in 0..CurrentCpuBF16::ARR {
            let off = i + j * CurrentCpuBF16::EPR;
            CurrentCpuBF16::vec_store(
                c.add(off),
                _mm512_mul_ps(
                    CurrentCpuBF16::load(a_row.add(off)),
                    CurrentCpuBF16::load(b_row.add(off)),
                ),
            );
        }
        i += CurrentCpuBF16::STEP;
    }
    while i < k {
        *c.add(i) = *a_row.add(i) * *b_row.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bf16")]
pub(crate) unsafe fn vec_scalar_add_bf16(scalar: bf16, xs: *const bf16, ys: *mut bf16, k: usize) {
    let sv = CurrentCpuBF16::from_f32(scalar.to_f32());
    let mut i = 0;
    while i + CurrentCpuBF16::STEP <= k {
        for j in 0..CurrentCpuBF16::ARR {
            let off = i + j * CurrentCpuBF16::EPR;
            CurrentCpuBF16::vec_store(
                ys.add(off),
                CurrentCpuBF16::vec_add(CurrentCpuBF16::load(xs.add(off)), sv),
            );
        }
        i += CurrentCpuBF16::STEP;
    }
    while i < k {
        *ys.add(i) = *xs.add(i) + scalar;
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bf16")]
pub(crate) unsafe fn vec_scalar_mul_bf16(scalar: bf16, xs: *const bf16, ys: *mut bf16, k: usize) {
    let sv = CurrentCpuBF16::from_f32(scalar.to_f32());
    let mut i = 0;
    while i + CurrentCpuBF16::STEP <= k {
        for j in 0..CurrentCpuBF16::ARR {
            let off = i + j * CurrentCpuBF16::EPR;
            CurrentCpuBF16::vec_store(
                ys.add(off),
                _mm512_mul_ps(CurrentCpuBF16::load(xs.add(off)), sv),
            );
        }
        i += CurrentCpuBF16::STEP;
    }
    while i < k {
        *ys.add(i) = *xs.add(i) * scalar;
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_add_f64(a_row: *const f64, b_row: *const f64, c: *mut f64, k: usize) {
    let mut i = 0;
    while i + STEP_F64 <= k {
        for j in 0..ARR_F64 {
            let off = i + j * EPR_F64;
            _mm512_storeu_pd(
                c.add(off),
                _mm512_add_pd(
                    _mm512_loadu_pd(a_row.add(off)),
                    _mm512_loadu_pd(b_row.add(off)),
                ),
            );
        }
        i += STEP_F64;
    }
    while i < k {
        *c.add(i) = *a_row.add(i) + *b_row.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_mul_f64(a_row: *const f64, b_row: *const f64, c: *mut f64, k: usize) {
    let mut i = 0;
    while i + STEP_F64 <= k {
        for j in 0..ARR_F64 {
            let off = i + j * EPR_F64;
            _mm512_storeu_pd(
                c.add(off),
                _mm512_mul_pd(
                    _mm512_loadu_pd(a_row.add(off)),
                    _mm512_loadu_pd(b_row.add(off)),
                ),
            );
        }
        i += STEP_F64;
    }
    while i < k {
        *c.add(i) = *a_row.add(i) * *b_row.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_scalar_add_f64(scalar: f64, xs: *const f64, ys: *mut f64, k: usize) {
    let sv = _mm512_set1_pd(scalar);
    let mut i = 0;
    while i + STEP_F64 <= k {
        for j in 0..ARR_F64 {
            let off = i + j * EPR_F64;
            _mm512_storeu_pd(ys.add(off), _mm512_add_pd(_mm512_loadu_pd(xs.add(off)), sv));
        }
        i += STEP_F64;
    }
    while i < k {
        *ys.add(i) = *xs.add(i) + scalar;
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vec_scalar_mul_f64(scalar: f64, xs: *const f64, ys: *mut f64, k: usize) {
    let sv = _mm512_set1_pd(scalar);
    let mut i = 0;
    while i + STEP_F64 <= k {
        for j in 0..ARR_F64 {
            let off = i + j * EPR_F64;
            _mm512_storeu_pd(ys.add(off), _mm512_mul_pd(_mm512_loadu_pd(xs.add(off)), sv));
        }
        i += STEP_F64;
    }
    while i < k {
        *ys.add(i) = *xs.add(i) * scalar;
        i += 1;
    }
}
