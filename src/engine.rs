//! Shard registry and the priority-ordered search.

use core::hash::BuildHasherDefault;
use std::collections::{HashMap, HashSet};

use crate::Error;
use crate::dot::dot;
use crate::filter::Distance;
use crate::query::Request;
use crate::shard::{Key, KeyHasher, Shard};
use crate::topk::{Hit, TopK};

type SeenSet = HashSet<Key, BuildHasherDefault<KeyHasher>>;

/// Most shards held at once.
pub const MAX_LIVE_SHARDS: usize = 4_096;
/// Bytes per encoded hit: id (16) + score (i32 LE).
pub const HIT_LEN: usize = 20;
/// Handles are positive `i32`s so they never collide with error codes.
const MAX_HANDLE: u32 = i32::MAX.unsigned_abs();

/// Holds shards and answers searches over them.
#[derive(Debug, Default)]
pub struct Engine {
    shards: HashMap<u32, Shard>,
    last_handle: u32,
}

impl Engine {
    /// An engine with no shards.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty shard and return its handle (never reused while live,
    /// never 0).
    ///
    /// # Errors
    /// [`Error::TooManyShards`] at [`MAX_LIVE_SHARDS`].
    pub fn create_shard(&mut self) -> Result<u32, Error> {
        if self.shards.len() >= MAX_LIVE_SHARDS {
            return Err(Error::TooManyShards);
        }
        // At most MAX_LIVE_SHARDS handles are taken, so this finds a free one quickly.
        let mut h = self.last_handle;
        loop {
            h = if h >= MAX_HANDLE { 1 } else { h + 1 };
            if !self.shards.contains_key(&h) {
                break;
            }
        }
        self.last_handle = h;
        self.shards.insert(h, Shard::new());
        Ok(h)
    }

    /// Drop a shard and free its memory.
    ///
    /// # Errors
    /// [`Error::UnknownShard`].
    pub fn drop_shard(&mut self, handle: u32) -> Result<(), Error> {
        self.shards
            .remove(&handle)
            .map(drop)
            .ok_or(Error::UnknownShard)
    }

    /// A shard, read-only.
    ///
    /// # Errors
    /// [`Error::UnknownShard`].
    pub fn shard(&self, handle: u32) -> Result<&Shard, Error> {
        self.shards.get(&handle).ok_or(Error::UnknownShard)
    }

    /// A shard, for loading or updating.
    ///
    /// # Errors
    /// [`Error::UnknownShard`].
    pub fn shard_mut(&mut self, handle: u32) -> Result<&mut Shard, Error> {
        self.shards.get_mut(&handle).ok_or(Error::UnknownShard)
    }

    /// Run a search request: the best `k` items, filling from the first shard
    /// before moving to the next (e.g. the viewer's own region, then nearby
    /// ones). Hits from an earlier shard are never displaced by a later one.
    ///
    /// # Errors
    /// Any parse error from [`Request::parse`], or [`Error::UnknownShard`].
    pub fn search(&self, request: &[u8]) -> Result<Vec<Hit>, Error> {
        let req = Request::parse(request)?;
        let shards = req
            .shards()
            .map(|h| self.shard(h))
            .collect::<Result<Vec<_>, _>>()?;

        // A distance filter with no viewer location matches nothing.
        if matches!(req.filters.distance, Distance::Nobody) {
            return Ok(Vec::new());
        }

        let mut hits: Vec<Hit> = Vec::with_capacity(req.k);
        // An item should live in one shard, but a caller's stale cache could
        // briefly hold it in two; skip already-picked ids in later shards so
        // duplicates never take slots from unique items.
        let mut seen: SeenSet = SeenSet::default();
        for (i, shard) in shards.into_iter().enumerate() {
            let remaining = req.k.saturating_sub(hits.len());
            if remaining == 0 {
                break;
            }
            let mut top = TopK::new(remaining);
            if i == 0 {
                scan(shard, &req, None, &mut top);
                hits.extend(top.into_sorted());
            } else {
                if seen.is_empty() && !hits.is_empty() {
                    seen.reserve(req.k);
                    seen.extend(hits.iter().map(|h| Key(h.id)));
                }
                let filter_seen = (!seen.is_empty()).then_some(&seen);
                scan(shard, &req, filter_seen, &mut top);
                let batch = top.into_sorted();
                seen.extend(batch.iter().map(|h| Key(h.id)));
                hits.extend(batch);
            }
        }
        Ok(hits)
    }
}

/// The hot loop. Keeps the current `TopK` score floor in a local so rejected
/// items never touch the heap, the conflict masks, the filter fields or the
/// id. That is exact: the conflict rule can only lower a score or drop an
/// item, never raise it.
///
/// When selective filters (ranges, distance) are set, the filter fields are
/// checked first so rejected items skip the dot product altogether.
fn scan(shard: &Shard, req: &Request<'_>, seen: Option<&SeenSet>, top: &mut TopK) {
    let view = shard.view();
    let mut threshold = top.threshold();

    if req.filters.has_selective_filter() {
        for (i, meta) in view.metas.iter().enumerate() {
            if !req.filters.passes(meta) {
                continue;
            }
            let (Some(row), Some(id), Some(&conflict)) =
                (view.rows.get(i), view.ids.get(i), view.conflicts.get(i))
            else {
                break;
            };
            let raw = dot(row, &req.weights);
            if raw < threshold || (raw == threshold && !top.would_keep(raw, id)) {
                continue;
            }
            let Some(score) = req.conflict.apply(conflict, raw) else {
                continue;
            };
            if (score != raw && !top.would_keep(score, id))
                || req.is_excluded(id)
                || seen.is_some_and(|s| s.contains(&Key(*id)))
            {
                continue;
            }
            threshold = top.insert_verified(Hit { score, id: *id });
        }
    } else {
        for (i, row) in view.rows.iter().enumerate() {
            let raw = dot(row, &req.weights);
            if raw < threshold {
                continue;
            }
            let (Some(id), Some(&conflict), Some(meta)) =
                (view.ids.get(i), view.conflicts.get(i), view.metas.get(i))
            else {
                break;
            };
            if raw == threshold && !top.would_keep(raw, id) {
                continue;
            }
            let Some(score) = req.conflict.apply(conflict, raw) else {
                continue;
            };
            if (score != raw && !top.would_keep(score, id))
                || !req.filters.passes(meta)
                || req.is_excluded(id)
                || seen.is_some_and(|s| s.contains(&Key(*id)))
            {
                continue;
            }
            threshold = top.insert_verified(Hit { score, id: *id });
        }
    }
}

/// Serialise hits as `n × (id 16 bytes + score i32 LE)` into `out`.
pub fn encode_hits(hits: &[Hit], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(hits.len() * HIT_LEN);
    for h in hits {
        out.extend_from_slice(&h.id);
        out.extend_from_slice(&h.score.to_le_bytes());
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn handles_are_positive_distinct_and_bounded() {
        let mut e = Engine::new();
        let a = e.create_shard().unwrap();
        let b = e.create_shard().unwrap();
        assert!(a > 0 && b > 0 && a != b);
        e.drop_shard(a).unwrap();
        assert_eq!(e.drop_shard(a), Err(Error::UnknownShard));
        e.last_handle = MAX_HANDLE; // wrap-around skips 0 and live handles
        let c = e.create_shard().unwrap();
        assert!(c >= 1 && c != b && i32::try_from(c).is_ok());
    }

    #[test]
    fn shard_limit() {
        let mut e = Engine::new();
        for _ in 0..MAX_LIVE_SHARDS {
            e.create_shard().unwrap();
        }
        assert_eq!(e.create_shard(), Err(Error::TooManyShards));
    }

    #[test]
    fn unknown_shard_in_request() {
        let e = Engine::new();
        let spec = crate::query::RequestSpec::new(10, [0; crate::record::DIMS], vec![42]);
        assert_eq!(e.search(&spec.encode().unwrap()), Err(Error::UnknownShard));
    }

    #[test]
    fn duplicate_item_across_shards_does_not_take_slots() {
        use crate::record::RecordSpec;
        let make = |n: u8, d0: i8| {
            let mut dims = [0i8; crate::record::DIMS];
            dims[0] = d0;
            RecordSpec::new([n; 16], dims).encode()
        };
        let mut e = Engine::new();
        let s1 = e.create_shard().unwrap();
        let s2 = e.create_shard().unwrap();
        // Item 1 is in both shards; item 2 only in shard 2.
        e.shard_mut(s1).unwrap().load(&make(1, 50)).unwrap();
        let mut s2_bytes = Vec::new();
        s2_bytes.extend_from_slice(&make(1, 100));
        s2_bytes.extend_from_slice(&make(2, 10));
        e.shard_mut(s2).unwrap().load(&s2_bytes).unwrap();

        let mut q = [0i16; crate::record::DIMS];
        q[0] = 1;
        let req = crate::query::RequestSpec::new(2, q, vec![s1, s2])
            .encode()
            .unwrap();
        let hits = e.search(&req).unwrap();
        let ids: Vec<_> = hits.iter().map(|h| h.id).collect();
        assert_eq!(ids, vec![[1; 16], [2; 16]]);
    }
}
