#![feature(test)]

extern crate test;
use test::Bencher;

use ndarray::prelude::*;

const N: usize = 1024;
const X: usize = 64;
const Y: usize = 16;

fn bench_cumprod(bench: &mut Bencher, axis: Axis)
{
    let a = Array2::from_shape_fn((512, 128), |(i, j)| 1.0 + ((i + j) % 7) as f64 * 1e-6);
    bench.iter(|| a.cumprod(axis));
}

#[bench]
fn cumprod_rows(bench: &mut Bencher)
{
    bench_cumprod(bench, Axis(1));
}

#[bench]
fn cumprod_columns(bench: &mut Bencher)
{
    bench_cumprod(bench, Axis(0));
}

#[cfg(feature = "std")]
#[bench]
fn clip(bench: &mut Bencher)
{
    let mut a = Array::linspace(0.0..=127.0, N * 2)
        .into_shape_with_order([X, Y * 2])
        .unwrap();
    let min = 2.;
    let max = 5.;
    bench.iter(|| {
        a.mapv_inplace(|mut x| {
            if x < min {
                x = min
            }
            if x > max {
                x = max
            }
            x
        })
    });
}
