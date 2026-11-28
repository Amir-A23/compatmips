//! `dot(candidate, query)`: `DIMS` int8 candidate lanes × int16 query
//! lanes, summed in int32.
//!
//! The int32 sum can't overflow: |c| ≤ 128 and |q| ≤ 32768, so each product
//! is at most 2^22, and 256 of them stay below 2^30.
//!
//! In WebAssembly with `simd128`, each 32-lane block is two 16-byte loads,
//! four widenings and four `i32x4.dot_i16x8_s` (8 multiply-adds each), into
//! two independent accumulators. Everywhere else it's a plain loop the
//! compiler vectorises.

use crate::record::{DIMS, Row};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    i16x8, i16x8_extend_high_i8x16, i16x8_extend_low_i8x16, i16x8_splat, i32x4_add,
    i32x4_dot_i16x8, i32x4_extract_lane, i32x4_shuffle, i32x4_splat, v128, v128_load,
};

/// A query vector, laid out for the fastest path on this target.
#[derive(Clone, Copy, Debug)]
pub struct Weights {
    /// One i16x8 per 8 lanes.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    lanes: [v128; DIMS / 8],
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    lanes: [i32; DIMS],
}

impl Weights {
    /// Prepare a query vector (once per search).
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    pub fn new(q: &[i16; DIMS]) -> Self {
        let mut lanes = [i16x8_splat(0); DIMS / 8];
        for (lane, w) in lanes.iter_mut().zip(q.as_chunks::<8>().0) {
            let [w0, w1, w2, w3, w4, w5, w6, w7] = *w;
            *lane = i16x8(w0, w1, w2, w3, w4, w5, w6, w7);
        }
        Self { lanes }
    }

    /// Prepare a query vector (once per search).
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    pub fn new(q: &[i16; DIMS]) -> Self {
        Self {
            lanes: q.map(i32::from),
        }
    }
}

/// The item's raw score for this query.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[allow(unsafe_code)]
pub fn dot(row: &Row, weights: &Weights) -> i32 {
    // DIMS is a multiple of 32 (checked in `record`), so there is no tail.
    let (pairs, _) = row.dims.as_chunks::<32>();
    let (w_pairs, _) = weights.lanes.as_chunks::<4>();
    // Two accumulators break the loop-carried dependency on one add chain.
    let mut acc0 = i32x4_splat(0);
    let mut acc1 = i32x4_splat(0);
    for (pair, [w0, w1, w2, w3]) in pairs.iter().zip(w_pairs) {
        let (b0, b1) = pair.split_at(16);
        // SAFETY: `b0` and `b1` each borrow 16 initialised bytes; WebAssembly
        // `v128.load` accepts any byte alignment (hence the allowed cast).
        #[allow(clippy::cast_ptr_alignment)]
        let (v0, v1) = unsafe {
            (
                v128_load(b0.as_ptr().cast::<v128>()),
                v128_load(b1.as_ptr().cast::<v128>()),
            )
        };
        acc0 = i32x4_add(
            acc0,
            i32x4_add(
                i32x4_dot_i16x8(i16x8_extend_low_i8x16(v0), *w0),
                i32x4_dot_i16x8(i16x8_extend_high_i8x16(v0), *w1),
            ),
        );
        acc1 = i32x4_add(
            acc1,
            i32x4_add(
                i32x4_dot_i16x8(i16x8_extend_low_i8x16(v1), *w2),
                i32x4_dot_i16x8(i16x8_extend_high_i8x16(v1), *w3),
            ),
        );
    }
    let acc = i32x4_add(acc0, acc1);
    let pairs = i32x4_add(acc, i32x4_shuffle::<2, 3, 0, 1>(acc, acc));
    let total = i32x4_add(pairs, i32x4_shuffle::<1, 0, 3, 2>(pairs, pairs));
    i32x4_extract_lane::<0>(total)
}

/// The item's raw score for this query.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
pub fn dot(row: &Row, w: &Weights) -> i32 {
    row.dims
        .iter()
        .zip(&w.lanes)
        .map(|(&c, &q)| i32::from(c) * q)
        .sum()
}

/// Reference implementation for tests: the definition, no layout tricks.
pub fn dot_reference(dims: &[i8; DIMS], q: &[i16; DIMS]) -> i32 {
    dims.iter()
        .zip(q)
        .map(|(&c, &w)| i32::from(c) * i32::from(w))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_reference_including_extremes() {
        let cases: [([i8; DIMS], [i16; DIMS]); 4] = [
            ([0; DIMS], [0; DIMS]),
            ([i8::MIN; DIMS], [i16::MIN; DIMS]),
            ([i8::MAX; DIMS], [i16::MIN; DIMS]),
            (
                core::array::from_fn(|i| i8::try_from(i % 100).unwrap_or(0) - 12),
                core::array::from_fn(|i| i16::try_from(i % 30).unwrap_or(0) * 1_000 - 9_000),
            ),
        ];
        for (dims, q) in cases {
            assert_eq!(
                dot(&Row { dims }, &Weights::new(&q)),
                dot_reference(&dims, &q)
            );
        }
    }

    #[test]
    fn unit_vector_sums_to_dims() {
        let lanes = i32::try_from(DIMS).unwrap_or(0);
        assert_eq!(
            dot(&Row { dims: [1; DIMS] }, &Weights::new(&[1; DIMS])),
            lanes
        );
    }
}
