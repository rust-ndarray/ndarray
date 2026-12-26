// Copyright 2014-2016 bluss and ndarray developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

use std::cmp;

use crate::LinalgScalar;

/// Fold over the manually unrolled `xs` with `f`
pub fn unrolled_fold<A, I, F>(mut xs: &[A], init: I, f: F) -> A
where
    A: Clone,
    I: Fn() -> A,
    F: Fn(A, A) -> A,
{
    // eightfold unrolled so that floating point can be vectorized
    // (even with strict floating point accuracy semantics)
    let mut acc = init();
    let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5, mut p6, mut p7) =
        (init(), init(), init(), init(), init(), init(), init(), init());
    while xs.len() >= 8 {
        p0 = f(p0, xs[0].clone());
        p1 = f(p1, xs[1].clone());
        p2 = f(p2, xs[2].clone());
        p3 = f(p3, xs[3].clone());
        p4 = f(p4, xs[4].clone());
        p5 = f(p5, xs[5].clone());
        p6 = f(p6, xs[6].clone());
        p7 = f(p7, xs[7].clone());

        xs = &xs[8..];
    }
    acc = f(acc.clone(), f(p0, p4));
    acc = f(acc.clone(), f(p1, p5));
    acc = f(acc.clone(), f(p2, p6));
    acc = f(acc.clone(), f(p3, p7));

    // make it clear to the optimizer that this loop is short
    // and can not be autovectorized.
    for (i, x) in xs.iter().enumerate() {
        if i >= 7 {
            break;
        }
        acc = f(acc.clone(), x.clone())
    }
    acc
}

/// Compute the dot product.
///
/// `xs` and `ys` must be the same length
pub fn unrolled_dot<A>(xs: &[A], ys: &[A]) -> A
where A: LinalgScalar
{
    debug_assert_eq!(xs.len(), ys.len());
    let len = cmp::min(xs.len(), ys.len());
    let xs = &xs[..len];
    let ys = &ys[..len];

    #[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]
    {
        use std::any::TypeId;
        if TypeId::of::<A>() == TypeId::of::<f64>()
            && len >= 48
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            // SAFETY: `TypeId::of::<A>() == TypeId::of::<f64>()` guarantees `A` is `f64`,
            // `xs` and `ys` both have length `len`, and AVX2+FMA support was verified above.
            unsafe {
                let xs_f64 = std::slice::from_raw_parts(xs.as_ptr().cast::<f64>(), len);
                let ys_f64 = std::slice::from_raw_parts(ys.as_ptr().cast::<f64>(), len);
                let res = dot_f64_avx2_fma(xs_f64, ys_f64);
                return std::ptr::read((&res as *const f64).cast::<A>());
            }
        }
        if TypeId::of::<A>() == TypeId::of::<f32>()
            && len >= 32
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            // SAFETY: `TypeId::of::<A>() == TypeId::of::<f32>()` guarantees `A` is `f32`,
            // `xs` and `ys` both have length `len`, and AVX2+FMA support was verified above.
            unsafe {
                let xs_f32 = std::slice::from_raw_parts(xs.as_ptr().cast::<f32>(), len);
                let ys_f32 = std::slice::from_raw_parts(ys.as_ptr().cast::<f32>(), len);
                let res = dot_f32_avx2_fma(xs_f32, ys_f32);
                return std::ptr::read((&res as *const f32).cast::<A>());
            }
        }
    }

    // eightfold unrolled so that floating point can be vectorized
    // (even with strict floating point accuracy semantics)
    let mut xs = xs;
    let mut ys = ys;
    let mut sum = A::zero();
    let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5, mut p6, mut p7) =
        (A::zero(), A::zero(), A::zero(), A::zero(), A::zero(), A::zero(), A::zero(), A::zero());
    while xs.len() >= 8 {
        p0 = p0 + xs[0] * ys[0];
        p1 = p1 + xs[1] * ys[1];
        p2 = p2 + xs[2] * ys[2];
        p3 = p3 + xs[3] * ys[3];
        p4 = p4 + xs[4] * ys[4];
        p5 = p5 + xs[5] * ys[5];
        p6 = p6 + xs[6] * ys[6];
        p7 = p7 + xs[7] * ys[7];

        xs = &xs[8..];
        ys = &ys[8..];
    }
    sum = sum + (p0 + p4);
    sum = sum + (p1 + p5);
    sum = sum + (p2 + p6);
    sum = sum + (p3 + p7);

    for (i, (&x, &y)) in xs.iter().zip(ys).enumerate() {
        if i >= 7 {
            break;
        }
        sum = sum + x * y;
    }
    sum
}

#[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f64_avx2_fma(xs: &[f64], ys: &[f64]) -> f64
{
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = xs.len();
    let xp = xs.as_ptr();
    let yp = ys.as_ptr();
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();

    let mut i = 0;
    while len - i >= 16 {
        let x0 = _mm256_loadu_pd(xp.add(i));
        let y0 = _mm256_loadu_pd(yp.add(i));
        acc0 = _mm256_fmadd_pd(x0, y0, acc0);

        let x1 = _mm256_loadu_pd(xp.add(i + 4));
        let y1 = _mm256_loadu_pd(yp.add(i + 4));
        acc1 = _mm256_fmadd_pd(x1, y1, acc1);

        let x2 = _mm256_loadu_pd(xp.add(i + 8));
        let y2 = _mm256_loadu_pd(yp.add(i + 8));
        acc2 = _mm256_fmadd_pd(x2, y2, acc2);

        let x3 = _mm256_loadu_pd(xp.add(i + 12));
        let y3 = _mm256_loadu_pd(yp.add(i + 12));
        acc3 = _mm256_fmadd_pd(x3, y3, acc3);

        i += 16;
    }

    let mut acc = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));

    while len - i >= 4 {
        let xv = _mm256_loadu_pd(xp.add(i));
        let yv = _mm256_loadu_pd(yp.add(i));
        acc = _mm256_fmadd_pd(xv, yv, acc);
        i += 4;
    }

    // Horizontal tree sum: (l0 + l1) + (l2 + l3)
    let lo = _mm256_castpd256_pd128(acc);
    let hi = _mm256_extractf128_pd::<1>(acc);
    let s01 = _mm_add_sd(lo, _mm_unpackhi_pd(lo, lo));
    let s23 = _mm_add_sd(hi, _mm_unpackhi_pd(hi, hi));
    let mut sum = _mm_cvtsd_f64(_mm_add_sd(s01, s23));

    while i < len {
        sum = (*xp.add(i)).mul_add(*yp.add(i), sum);
        i += 1;
    }
    sum
}

#[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2_fma(xs: &[f32], ys: &[f32]) -> f32
{
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = xs.len();
    let xp = xs.as_ptr();
    let yp = ys.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut i = 0;
    while len - i >= 32 {
        let x0 = _mm256_loadu_ps(xp.add(i));
        let y0 = _mm256_loadu_ps(yp.add(i));
        acc0 = _mm256_fmadd_ps(x0, y0, acc0);

        let x1 = _mm256_loadu_ps(xp.add(i + 8));
        let y1 = _mm256_loadu_ps(yp.add(i + 8));
        acc1 = _mm256_fmadd_ps(x1, y1, acc1);

        let x2 = _mm256_loadu_ps(xp.add(i + 16));
        let y2 = _mm256_loadu_ps(yp.add(i + 16));
        acc2 = _mm256_fmadd_ps(x2, y2, acc2);

        let x3 = _mm256_loadu_ps(xp.add(i + 24));
        let y3 = _mm256_loadu_ps(yp.add(i + 24));
        acc3 = _mm256_fmadd_ps(x3, y3, acc3);

        i += 32;
    }

    let mut acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));

    while len - i >= 8 {
        let xv = _mm256_loadu_ps(xp.add(i));
        let yv = _mm256_loadu_ps(yp.add(i));
        acc = _mm256_fmadd_ps(xv, yv, acc);
        i += 8;
    }

    // Horizontal tree sum: ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps::<1>(acc);
    let pair = _mm_hadd_ps(lo, hi);
    let quad = _mm_hadd_ps(pair, pair);
    let sum_v = _mm_add_ss(quad, _mm_movehdup_ps(quad));
    let mut sum = _mm_cvtss_f32(sum_v);

    while i < len {
        sum = (*xp.add(i)).mul_add(*yp.add(i), sum);
        i += 1;
    }
    sum
}

/// Compute pairwise equality
///
/// `xs` and `ys` must be the same length
pub fn unrolled_eq<A, B>(xs: &[A], ys: &[B]) -> bool
where A: PartialEq<B>
{
    debug_assert_eq!(xs.len(), ys.len());
    // eightfold unrolled for performance (this is not done by llvm automatically)
    let len = cmp::min(xs.len(), ys.len());
    let mut xs = &xs[..len];
    let mut ys = &ys[..len];

    while xs.len() >= 8 {
        if (xs[0] != ys[0])
            | (xs[1] != ys[1])
            | (xs[2] != ys[2])
            | (xs[3] != ys[3])
            | (xs[4] != ys[4])
            | (xs[5] != ys[5])
            | (xs[6] != ys[6])
            | (xs[7] != ys[7])
        {
            return false;
        }
        xs = &xs[8..];
        ys = &ys[8..];
    }

    for i in 0..xs.len() {
        if xs[i] != ys[i] {
            return false;
        }
    }

    true
}

#[cfg(test)]
mod tests
{
    use super::unrolled_dot;
    use alloc::vec;
    use alloc::vec::Vec;

    fn scalar_ref_f64(xs: &[f64], ys: &[f64]) -> f64
    {
        xs.iter().zip(ys).fold(0.0, |acc, (&x, &y)| acc + x * y)
    }

    fn scalar_ref_f32(xs: &[f32], ys: &[f32]) -> f32
    {
        xs.iter().zip(ys).fold(0.0, |acc, (&x, &y)| acc + x * y)
    }

    #[test]
    fn unrolled_dot_f64_lengths_and_positions()
    {
        // Cover every remainder mod 16 and mod 4, plus multi-chunk vectors.
        let lengths: Vec<usize> = (0..=67).chain([127, 128, 129, 255, 256, 257]).collect();
        for n in lengths {
            // Exact dyadic inputs: every element must contribute with zero loss.
            let xs: Vec<f64> = (0..n).map(|i| ((i % 19) as f64 - 9.0) * 0.25).collect();
            let ys: Vec<f64> = (0..n)
                .map(|i| (((i * 7) % 23) as f64 - 11.0) * 0.125)
                .collect();
            let got = unrolled_dot(&xs, &ys);
            let want = scalar_ref_f64(&xs, &ys);
            assert_eq!(got, want, "f64 exact mismatch at n={}", n);

            // Single-impulse test across every index catches dropped lanes/accumulators/tail.
            if n > 0 && n <= 67 {
                let mut impulse_x = vec![0.0f64; n];
                let mut impulse_y = vec![0.0f64; n];
                for idx in 0..n {
                    impulse_x[idx] = (idx as f64) + 1.5;
                    impulse_y[idx] = 2.0;
                    let got_imp = unrolled_dot(&impulse_x, &impulse_y);
                    assert_eq!(got_imp, ((idx as f64) + 1.5) * 2.0, "f64 impulse n={} idx={}", n, idx);
                    impulse_x[idx] = 0.0;
                    impulse_y[idx] = 0.0;
                }
            }
        }
    }

    #[test]
    fn unrolled_dot_f32_lengths_and_positions()
    {
        // Cover every remainder mod 32 and mod 8, plus multi-chunk vectors.
        let lengths: Vec<usize> = (0..=75).chain([127, 128, 129, 255, 256, 257]).collect();
        for n in lengths {
            let xs: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.25).collect();
            let ys: Vec<f32> = (0..n)
                .map(|i| (((i * 5) % 19) as f32 - 9.0) * 0.125)
                .collect();
            let got = unrolled_dot(&xs, &ys);
            let want = scalar_ref_f32(&xs, &ys);
            assert_eq!(got, want, "f32 exact mismatch at n={}", n);

            if n > 0 && n <= 73 {
                let mut impulse_x = vec![0.0f32; n];
                let mut impulse_y = vec![0.0f32; n];
                for idx in 0..n {
                    impulse_x[idx] = (idx as f32) + 1.5;
                    impulse_y[idx] = 2.0;
                    let got_imp = unrolled_dot(&impulse_x, &impulse_y);
                    assert_eq!(got_imp, ((idx as f32) + 1.5) * 2.0, "f32 impulse n={} idx={}", n, idx);
                    impulse_x[idx] = 0.0;
                    impulse_y[idx] = 0.0;
                }
            }
        }
    }

    #[test]
    fn unrolled_dot_non_exact_and_specials()
    {
        // Non-exact inputs exercising FMA + reassociation accuracy.
        let n = 259usize;
        let xs64: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.137 + 0.1) * if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let ys64: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.071 + 0.3) * if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let got64 = unrolled_dot(&xs64, &ys64);
        let ref64 = scalar_ref_f64(&xs64, &ys64);
        let scale64: f64 = xs64.iter().zip(&ys64).map(|(x, y)| (x * y).abs()).sum();
        assert!((got64 - ref64).abs() <= 1e-13 * scale64);

        let xs32: Vec<f32> = xs64.iter().map(|&v| v as f32).collect();
        let ys32: Vec<f32> = ys64.iter().map(|&v| v as f32).collect();
        let got32 = unrolled_dot(&xs32, &ys32);
        let ref32 = scalar_ref_f32(&xs32, &ys32);
        let scale32: f64 = xs32
            .iter()
            .zip(&ys32)
            .map(|(&x, &y)| ((x as f64) * (y as f64)).abs())
            .sum();
        assert!(((got32 as f64) - (ref32 as f64)).abs() <= 1e-5 * scale32);

        // NaN and Inf propagation across main loop, vector remainder, and scalar tail.
        for &pos in &[0usize, 5, 15, 19, 31, 35, 63, 66] {
            let mut y64 = vec![1.0f64; 67];
            y64[pos] = f64::NAN;
            assert!(unrolled_dot(&vec![1.0f64; 67], &y64).is_nan());

            y64[pos] = f64::INFINITY;
            assert!(unrolled_dot(&vec![1.0f64; 67], &y64).is_infinite());

            let mut y32 = vec![1.0f32; 75];
            y32[pos] = f32::NAN;
            assert!(unrolled_dot(&vec![1.0f32; 75], &y32).is_nan());

            y32[pos] = f32::INFINITY;
            assert!(unrolled_dot(&vec![1.0f32; 75], &y32).is_infinite());
        }

        // Non-float integer type keeps using generic scalar path.
        let xi: Vec<i32> = (1..=37).collect();
        let yi: Vec<i32> = (1..=37).rev().collect();
        assert_eq!(unrolled_dot(&xi, &yi), 9139);
    }
}
