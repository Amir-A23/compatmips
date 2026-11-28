//! 32-lane block inner product (`i8` candidate lanes × `i16` query lanes → `i32`).
//!
//! Overflow invariant: `|c| <= 128` and `|q| <= 32768`, so each product is at
//! most `2^22`, each pair sum in `_mm_madd_epi16` / `i32x4.dot_i16x8_s` is at
//! most `2^23`, and up to 256 lanes (8 blocks) stay within `[-2^30, +2^30]`,
//! well inside `i32`.
//!
//! Three backends share the same 32-byte `Block` layout, and each provides
//! `Weights` and [`dot`]:
//! - `wasm32` with `simd128`: `v128_load` + `i32x4_dot_i16x8` into two accumulators.
//! - `x86_64` (baseline SSE2): sign-extend via unpack + arithmetic shift, then
//!   `_mm_madd_epi16` into two accumulators.
//! - Portable scalar fallback on other targets.
//!
//! [`dot_fixed`] is the same product for a row whose block count is known at
//! compile time, which lets the loop unroll. The engine's scan is the only
//! place that chooses between the two (for 1, 2, 4 and 8 blocks).

use crate::schema::{BLOCK_LANES, MAX_DIMS};

const MAX_BLOCKS: usize = (MAX_DIMS as usize) / BLOCK_LANES;

/// 32 candidate lanes aligned to 32 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(32))]
pub(crate) struct Block(pub(crate) [i8; BLOCK_LANES]);

impl Default for Block {
    fn default() -> Self {
        Self([0; BLOCK_LANES])
    }
}

const _: () = assert!(size_of::<Block>() == BLOCK_LANES);

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use core::arch::wasm32::{
        i16x8, i16x8_extend_high_i8x16, i16x8_extend_low_i8x16, i16x8_splat, i32x4_add,
        i32x4_dot_i16x8, i32x4_extract_lane, i32x4_shuffle, i32x4_splat, v128, v128_load,
    };

    use super::{BLOCK_LANES, Block, MAX_BLOCKS};

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Weights {
        blocks: [[v128; 4]; MAX_BLOCKS],
        count: usize,
    }

    impl Weights {
        pub(crate) fn new(query: &[i16]) -> Self {
            let (chunks, rem) = query.as_chunks::<BLOCK_LANES>();
            assert!(
                rem.is_empty() && chunks.len() <= MAX_BLOCKS,
                "validated query length"
            );
            let mut blocks = [[i16x8_splat(0); 4]; MAX_BLOCKS];
            for (dst_block, src_block) in blocks.iter_mut().zip(chunks) {
                let (octets, _) = src_block.as_chunks::<8>();
                for (dst_vec, w) in dst_block.iter_mut().zip(octets) {
                    let [w0, w1, w2, w3, w4, w5, w6, w7] = *w;
                    *dst_vec = i16x8(w0, w1, w2, w3, w4, w5, w6, w7);
                }
            }
            Self {
                blocks,
                count: chunks.len(),
            }
        }

        #[expect(
            clippy::indexing_slicing,
            reason = "count <= MAX_BLOCKS is asserted in new"
        )]
        fn active(&self) -> &[[v128; 4]] {
            &self.blocks[..self.count]
        }
    }

    #[inline]
    #[expect(
        unsafe_code,
        reason = "v128_load reads two 16-byte halves of a 32-byte Block"
    )]
    fn dot_one(block: &Block, [w0, w1, w2, w3]: &[v128; 4]) -> (v128, v128) {
        let (b0, b1) = block.0.split_at(16);
        // SAFETY: `b0` and `b1` are each 16 initialized bytes; wasm `v128.load` supports any alignment.
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "v128_load accepts unaligned byte pointers"
        )]
        let (v0, v1) = unsafe {
            (
                v128_load(b0.as_ptr().cast::<v128>()),
                v128_load(b1.as_ptr().cast::<v128>()),
            )
        };
        let s0 = i32x4_add(
            i32x4_dot_i16x8(i16x8_extend_low_i8x16(v0), *w0),
            i32x4_dot_i16x8(i16x8_extend_high_i8x16(v0), *w1),
        );
        let s1 = i32x4_add(
            i32x4_dot_i16x8(i16x8_extend_low_i8x16(v1), *w2),
            i32x4_dot_i16x8(i16x8_extend_high_i8x16(v1), *w3),
        );
        (s0, s1)
    }

    #[inline]
    pub(crate) fn dot(row: &[Block], weights: &Weights) -> i32 {
        debug_assert_eq!(row.len(), weights.count);
        let mut acc0 = i32x4_splat(0);
        let mut acc1 = i32x4_splat(0);
        for (block, w) in row.iter().zip(weights.active()) {
            let (s0, s1) = dot_one(block, w);
            acc0 = i32x4_add(acc0, s0);
            acc1 = i32x4_add(acc1, s1);
        }
        let acc = i32x4_add(acc0, acc1);
        let pairs = i32x4_add(acc, i32x4_shuffle::<2, 3, 0, 1>(acc, acc));
        let total = i32x4_add(pairs, i32x4_shuffle::<1, 0, 3, 2>(pairs, pairs));
        i32x4_extract_lane::<0>(total)
    }
}

#[cfg(all(
    not(all(target_arch = "wasm32", target_feature = "simd128")),
    target_arch = "x86_64",
    target_feature = "sse2"
))]
mod imp {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_loadu_si128, _mm_madd_epi16, _mm_set_epi16,
        _mm_setzero_si128, _mm_shuffle_epi32, _mm_srai_epi16, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
    };

    use super::{BLOCK_LANES, Block, MAX_BLOCKS};

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Weights {
        blocks: [[__m128i; 4]; MAX_BLOCKS],
        count: usize,
    }

    impl Weights {
        #[expect(
            unsafe_code,
            reason = "SSE2 intrinsics are unsafe to call outside #[target_feature] functions"
        )]
        pub(crate) fn new(query: &[i16]) -> Self {
            let (chunks, rem) = query.as_chunks::<BLOCK_LANES>();
            assert!(
                rem.is_empty() && chunks.len() <= MAX_BLOCKS,
                "validated query length"
            );
            // SAFETY: SSE2 is part of the x86_64 baseline, so these intrinsics are
            // always available (`cfg(target_feature = "sse2")` above).
            let zero = unsafe { _mm_setzero_si128() };
            let mut blocks = [[zero; 4]; MAX_BLOCKS];
            for (dst_block, src_block) in blocks.iter_mut().zip(chunks) {
                let (octets, _) = src_block.as_chunks::<8>();
                for (dst_vec, w) in dst_block.iter_mut().zip(octets) {
                    let [w0, w1, w2, w3, w4, w5, w6, w7] = *w;
                    // `_mm_set_epi16` takes lanes from highest (7) to lowest (0).
                    // SAFETY: as above, SSE2 is always available.
                    *dst_vec = unsafe { _mm_set_epi16(w7, w6, w5, w4, w3, w2, w1, w0) };
                }
            }
            Self {
                blocks,
                count: chunks.len(),
            }
        }

        #[expect(
            clippy::indexing_slicing,
            reason = "count <= MAX_BLOCKS is asserted in new"
        )]
        fn active(&self) -> &[[__m128i; 4]] {
            &self.blocks[..self.count]
        }
    }

    #[inline]
    #[expect(
        unsafe_code,
        reason = "SSE2 16-byte loads and the _mm_madd_epi16 dot-product kernel"
    )]
    pub(crate) fn dot(row: &[Block], weights: &Weights) -> i32 {
        debug_assert_eq!(row.len(), weights.count);
        // SAFETY: SSE2 is part of the x86_64 baseline (`cfg(target_feature = "sse2")`),
        // and each load reads one of the two 16-byte halves of a `Block`;
        // `_mm_loadu_si128` supports any alignment.
        unsafe {
            let mut acc0 = _mm_setzero_si128();
            let mut acc1 = _mm_setzero_si128();
            for (block, [w0, w1, w2, w3]) in row.iter().zip(weights.active()) {
                let (b0, b1) = block.0.split_at(16);
                #[expect(
                    clippy::cast_ptr_alignment,
                    reason = "_mm_loadu_si128 supports any alignment"
                )]
                let (v0, v1) = (
                    _mm_loadu_si128(b0.as_ptr().cast::<__m128i>()),
                    _mm_loadu_si128(b1.as_ptr().cast::<__m128i>()),
                );

                let v0_lo = _mm_srai_epi16::<8>(_mm_unpacklo_epi8(v0, v0));
                let v0_hi = _mm_srai_epi16::<8>(_mm_unpackhi_epi8(v0, v0));
                let v1_lo = _mm_srai_epi16::<8>(_mm_unpacklo_epi8(v1, v1));
                let v1_hi = _mm_srai_epi16::<8>(_mm_unpackhi_epi8(v1, v1));

                acc0 = _mm_add_epi32(
                    acc0,
                    _mm_add_epi32(_mm_madd_epi16(v0_lo, *w0), _mm_madd_epi16(v0_hi, *w1)),
                );
                acc1 = _mm_add_epi32(
                    acc1,
                    _mm_add_epi32(_mm_madd_epi16(v1_lo, *w2), _mm_madd_epi16(v1_hi, *w3)),
                );
            }
            let acc = _mm_add_epi32(acc0, acc1);
            let sum2 = _mm_add_epi32(acc, _mm_shuffle_epi32::<0b01_00_11_10>(acc));
            let total = _mm_add_epi32(sum2, _mm_shuffle_epi32::<0b10_11_00_01>(sum2));
            _mm_cvtsi128_si32(total)
        }
    }
}

#[cfg(not(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "x86_64", target_feature = "sse2")
)))]
mod imp {
    use super::{BLOCK_LANES, Block, MAX_BLOCKS};

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Weights {
        blocks: [[i16; BLOCK_LANES]; MAX_BLOCKS],
        count: usize,
    }

    impl Weights {
        pub(crate) fn new(query: &[i16]) -> Self {
            let (chunks, rem) = query.as_chunks::<BLOCK_LANES>();
            assert!(
                rem.is_empty() && chunks.len() <= MAX_BLOCKS,
                "validated query length"
            );
            let mut blocks = [[0i16; BLOCK_LANES]; MAX_BLOCKS];
            for (dst, src) in blocks.iter_mut().zip(chunks) {
                *dst = *src;
            }
            Self {
                blocks,
                count: chunks.len(),
            }
        }

        #[expect(
            clippy::indexing_slicing,
            reason = "count <= MAX_BLOCKS is asserted in new"
        )]
        fn active(&self) -> &[[i16; BLOCK_LANES]] {
            &self.blocks[..self.count]
        }
    }

    #[inline]
    pub(crate) fn dot(row: &[Block], weights: &Weights) -> i32 {
        debug_assert_eq!(row.len(), weights.count);
        let mut total = 0i32;
        for (block, w_block) in row.iter().zip(weights.active()) {
            for (&c, &w) in block.0.iter().zip(w_block) {
                total += i32::from(c) * i32::from(w);
            }
        }
        total
    }
}

pub(crate) use imp::{Weights, dot};

/// [`dot`] for a row of exactly `N` blocks; the fixed length lets the loop unroll.
#[inline]
pub(crate) fn dot_fixed<const N: usize>(row: &[Block; N], weights: &Weights) -> i32 {
    dot(row, weights)
}

/// Scalar reference definition of the inner product for tests and oracles.
///
/// # Panics
/// Panics if `candidate.len() != query.len()`.
pub fn dot_reference(candidate: &[i8], query: &[i16]) -> i32 {
    assert_eq!(
        candidate.len(),
        query.len(),
        "candidate and query widths must match"
    );
    candidate
        .iter()
        .zip(query)
        .map(|(&c, &q)| i32::from(c) * i32::from(q))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blocks_of(dims: &[i8]) -> Vec<Block> {
        let (chunks, rem) = dims.as_chunks::<BLOCK_LANES>();
        assert!(rem.is_empty(), "test vectors are whole blocks");
        chunks.iter().map(|c| Block(*c)).collect()
    }

    #[test]
    fn matches_reference_at_every_width_and_extreme() {
        for blocks in 1..=MAX_BLOCKS {
            let dims = blocks * BLOCK_LANES;
            let cases: [(Vec<i8>, Vec<i16>); 5] = [
                (vec![0; dims], vec![0; dims]),
                (vec![i8::MIN; dims], vec![i16::MIN; dims]),
                (vec![i8::MAX; dims], vec![i16::MIN; dims]),
                (vec![i8::MIN; dims], vec![i16::MAX; dims]),
                (
                    (0..dims)
                        .map(|i| i8::try_from(i % 200).unwrap_or(0).wrapping_sub(97))
                        .collect(),
                    (0..dims)
                        .map(|i| {
                            let v = i32::try_from(i % 53).unwrap_or(0) * 1_100 - 27_000;
                            i16::try_from(v).unwrap_or(0)
                        })
                        .collect(),
                ),
            ];
            for (c, q) in cases {
                let row = blocks_of(&c);
                let w = Weights::new(&q);
                assert_eq!(dot(&row, &w), dot_reference(&c, &q), "dims {dims}");
            }

            // Every lane i maps to query[i].
            for lane in 0..dims {
                let mut c = vec![0i8; dims];
                let mut q = vec![0i16; dims];
                if let (Some(cl), Some(ql)) = (c.get_mut(lane), q.get_mut(lane)) {
                    *cl = -37;
                    *ql = 409;
                }
                assert_eq!(
                    dot(&blocks_of(&c), &Weights::new(&q)),
                    -37 * 409,
                    "lane {lane} of {dims}"
                );
            }
        }
    }

    #[test]
    fn fixed_width_matches_slice_width() {
        let c: Vec<i8> = (0..128)
            .map(|i| i8::try_from(i % 120).unwrap_or(0) - 60)
            .collect();
        let q: Vec<i16> = (0..128)
            .map(|i| i16::try_from(i * 37 % 500).unwrap_or(0) - 250)
            .collect();
        let row = blocks_of(&c);
        let w = Weights::new(&q);
        let (fixed, _) = row.as_chunks::<4>();
        assert_eq!(fixed.len(), 1);
        for f in fixed {
            assert_eq!(dot_fixed(f, &w), dot(&row, &w));
        }
    }
}
