//! Bounded top-`k` selection with deterministic `(score DESC, id ASC)` tie-breaking.

use core::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::schema::Id;

/// One ranked search hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Hit {
    /// Final score (after any soft conflict penalty).
    pub score: i32,
    /// Item identifier.
    pub id: Id,
}

impl Hit {
    /// `Ordering::Less` when `self` ranks ahead of `other` (higher score, then smaller byte-order `id`).
    #[inline]
    pub fn rank_cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .cmp(&self.score)
            .then_with(|| self.id.cmp(&other.id))
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Worst(Hit);

impl Ord for Worst {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.rank_cmp(&other.0)
    }
}

impl PartialOrd for Worst {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Keeps the best `cap` hits seen so far.
#[derive(Debug)]
pub(crate) struct TopK {
    cap: usize,
    heap: BinaryHeap<Worst>,
}

impl TopK {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            cap,
            heap: BinaryHeap::with_capacity(cap),
        }
    }

    #[inline]
    pub(crate) fn is_full(&self) -> bool {
        self.heap.len() >= self.cap
    }

    /// Lowest score that could enter the selection, or `i32::MIN` while under capacity.
    #[inline]
    pub(crate) fn threshold(&self) -> i32 {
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

    /// Check whether `(score, id)` beats the current worst element.
    #[inline]
    pub(crate) fn would_keep(&self, score: i32, id: &Id) -> bool {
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

    /// Offer `hit`, inserting it if it beats the current worst hit and returning
    /// `(was_kept, updated_threshold)`.
    #[inline]
    pub(crate) fn offer(&mut self, hit: Hit) -> (bool, i32) {
        if !self.would_keep(hit.score, &hit.id) {
            return (false, self.threshold());
        }
        if self.is_full() {
            if let Some(mut root) = self.heap.peek_mut() {
                *root = Worst(hit);
            }
        } else {
            self.heap.push(Worst(hit));
        }
        (true, self.threshold())
    }

    /// Consume the heap into a vector ordered best-first.
    pub(crate) fn into_sorted(self) -> Vec<Hit> {
        self.heap
            .into_sorted_vec()
            .into_iter()
            .map(|Worst(h)| h)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(last: u8) -> Id {
        let mut b = [0u8; 16];
        b[15] = last;
        b
    }

    #[test]
    fn deterministic_tie_breaking_and_zero_cap() {
        let mut t = TopK::new(3);
        for (score, n) in [(5, 9), (7, 1), (5, 2), (1, 0), (7, 0), (5, 1)] {
            let _ = t.offer(Hit { score, id: id(n) });
        }
        let got: Vec<(i32, u8)> = t
            .into_sorted()
            .into_iter()
            .map(|h| (h.score, h.id[15]))
            .collect();
        assert_eq!(got, vec![(7, 0), (7, 1), (5, 1)]);

        let mut zero = TopK::new(0);
        assert_eq!(
            zero.offer(Hit {
                score: i32::MAX,
                id: id(0)
            }),
            (false, i32::MAX)
        );
        assert_eq!(zero.into_sorted(), Vec::new());
    }
}
