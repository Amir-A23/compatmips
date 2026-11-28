//! A bounded best-`k` selection with deterministic ties.
//!
//! "Better" means a higher score, then the smaller id (byte order), so the
//! same input always gives the same output in the same order.

use core::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::record::Id;

/// One search result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Hit {
    /// Score (after any conflict penalty).
    pub score: i32,
    /// Item id.
    pub id: Id,
}

impl Hit {
    /// `Less` when `self` ranks before `other`.
    pub fn rank_cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .cmp(&self.score)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Heap entry whose `Ord` puts the *worst* hit on top, so the heap's root is
/// the one to evict.
#[derive(Debug, PartialEq, Eq)]
struct Worst(Hit);

impl Ord for Worst {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.rank_cmp(&other.0)
    }
}

impl PartialOrd for Worst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Keeps the best `cap` hits seen so far.
#[derive(Debug)]
pub struct TopK {
    cap: usize,
    heap: BinaryHeap<Worst>,
}

impl TopK {
    /// An empty selection of at most `cap` hits.
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            heap: BinaryHeap::with_capacity(cap),
        }
    }

    /// Whether `cap` hits are held.
    pub fn is_full(&self) -> bool {
        self.heap.len() >= self.cap
    }

    /// Number of hits held.
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    /// Whether no hits are held.
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// Minimum score that could possibly enter the selection, or `i32::MIN`
    /// while under capacity. Cached in a local by the scan loop so most
    /// items are rejected in one comparison without touching the heap.
    #[inline]
    pub fn threshold(&self) -> i32 {
        if self.cap == 0 {
            return i32::MAX;
        }
        if !self.is_full() {
            return i32::MIN;
        }
        match self.heap.peek() {
            Some(Worst(worst)) => worst.score,
            None => i32::MIN,
        }
    }

    /// Whether a candidate with this score and id would be kept. Cheap enough
    /// for the scan's inner loop: the id is only read on an exact score tie.
    #[inline]
    pub fn would_keep(&self, score: i32, id: &Id) -> bool {
        if self.cap == 0 {
            return false;
        }
        if !self.is_full() {
            return true;
        }
        match self.heap.peek() {
            Some(Worst(worst)) => score > worst.score || (score == worst.score && *id < worst.id),
            None => true,
        }
    }

    /// Insert a hit already verified by [`Self::would_keep`], returning the
    /// updated score threshold.
    #[inline]
    pub(crate) fn insert_verified(&mut self, hit: Hit) -> i32 {
        if self.is_full() {
            if let Some(mut root) = self.heap.peek_mut() {
                *root = Worst(hit);
            }
        } else {
            self.heap.push(Worst(hit));
        }
        self.threshold()
    }

    /// Offer a hit; returns whether it was kept.
    pub fn offer(&mut self, hit: Hit) -> bool {
        if !self.would_keep(hit.score, &hit.id) {
            return false;
        }
        let _ = self.insert_verified(hit);
        true
    }

    /// The kept hits, best first.
    pub fn into_sorted(self) -> Vec<Hit> {
        // `into_sorted_vec` is ascending by `Ord`, and the smallest `Worst`
        // is the best hit.
        self.heap
            .into_sorted_vec()
            .into_iter()
            .map(|Worst(h)| h)
            .collect()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    fn id(n: u8) -> Id {
        let mut out = [0u8; 16];
        out[15] = n;
        out
    }

    #[test]
    fn keeps_the_best_with_deterministic_ties() {
        let mut t = TopK::new(3);
        for (score, n) in [(5, 9), (7, 1), (5, 2), (1, 0), (7, 0), (5, 1)] {
            t.offer(Hit { score, id: id(n) });
        }
        let got: Vec<(i32, u8)> = t
            .into_sorted()
            .iter()
            .map(|h| (h.score, h.id[15]))
            .collect();
        assert_eq!(got, vec![(7, 0), (7, 1), (5, 1)]);
    }

    #[test]
    fn matches_a_full_sort() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for cap in [1usize, 2, 10, 100] {
            let all: Vec<Hit> = (0..1_000)
                .map(|_| Hit {
                    score: i32::try_from(next() % 50).unwrap(),
                    id: id(u8::try_from(next() % 256).unwrap()),
                })
                .collect();
            let mut t = TopK::new(cap);
            for h in &all {
                t.offer(*h);
            }
            let mut expected = all.clone();
            expected.sort_by(Hit::rank_cmp);
            expected.truncate(cap);
            assert_eq!(t.into_sorted(), expected, "cap {cap}");
        }
    }

    #[test]
    fn zero_capacity_keeps_nothing() {
        let mut t = TopK::new(0);
        assert!(!t.offer(Hit {
            score: i32::MAX,
            id: id(0)
        }));
        assert!(t.is_empty());
    }
}
