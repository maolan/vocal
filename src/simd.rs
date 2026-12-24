use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch};
use fearless_simd_macros::simd;

fn level() -> Level {
    if cfg!(miri) {
        Level::fallback()
    } else {
        Level::new()
    }
}

pub fn sum(buf: &[f32]) -> f32 {
    dispatch!(level(), simd => sum_kernel(simd, buf))
}

pub fn sum_of_squares(buf: &[f32]) -> f32 {
    dispatch!(level(), simd => sum_of_squares_kernel(simd, buf))
}

#[simd]
fn sum_kernel<S: Simd>(simd: S, buf: &[f32]) -> f32 {
    let mut acc = S::f32s::splat(simd, 0.0);
    let lane_count = S::f32s::LEN;
    let mut chunks = buf.chunks_exact(lane_count);
    for chunk in chunks.by_ref() {
        acc += S::f32s::from_slice(simd, chunk);
    }
    let mut sum = acc.reduce_sum();
    for &value in chunks.remainder() {
        sum += value;
    }
    sum
}

#[simd]
fn sum_of_squares_kernel<S: Simd>(simd: S, buf: &[f32]) -> f32 {
    let mut acc = S::f32s::splat(simd, 0.0);
    let lane_count = S::f32s::LEN;
    let mut chunks = buf.chunks_exact(lane_count);
    for chunk in chunks.by_ref() {
        let values = S::f32s::from_slice(simd, chunk);
        acc += values * values;
    }
    let mut sum = acc.reduce_sum();
    for &value in chunks.remainder() {
        sum += value * value;
    }
    sum
}
