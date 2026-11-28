//! Shared deterministic PRNG and canonical brute-force reference oracle used
//! across integration, differential, and property-based tests.

#![allow(
    dead_code,
    unreachable_pub,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    missing_docs
)]

use compatmips::{
    Explanation, Geo, Hit, Id, Query, Record, Schema, ShardMode, dot_reference, haversine_km,
};

/// Distance slack in km matching `src/filter.rs` (`1` metre).
const DISTANCE_SLACK_KM: f64 = 0.001;

/// Deterministic xorshift64 PRNG for reproducible randomized tests.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, bound: usize) -> usize {
        usize::try_from(self.next_u64() % u64::try_from(bound).unwrap()).unwrap()
    }

    pub fn chance(&mut self, pct: usize) -> bool {
        self.below(100) < pct
    }

    pub fn i8(&mut self) -> i8 {
        i8::try_from(i64::try_from(self.below(256)).unwrap() - 128).unwrap()
    }

    pub fn i16(&mut self, span: i32) -> i16 {
        let width = usize::try_from(2 * span + 1).unwrap();
        let val = i32::try_from(self.below(width)).unwrap() - span;
        i16::try_from(val).unwrap()
    }

    pub fn int(&mut self, lo: i32, hi: i32) -> i32 {
        let width = usize::try_from(i64::from(hi) - i64::from(lo) + 1).unwrap();
        let off = i64::try_from(self.below(width)).unwrap();
        i32::try_from(i64::from(lo) + off).unwrap()
    }

    pub fn sparse_u64(&mut self, max_bits: usize) -> u64 {
        let mut mask = 0u64;
        for _ in 0..self.below(4) {
            mask |= 1u64 << self.below(max_bits);
        }
        mask
    }

    pub fn group_mask(&mut self) -> u32 {
        let a = 1u32 << self.below(4);
        if self.chance(30) {
            a | (1u32 << self.below(4))
        } else {
            a
        }
    }

    pub fn id(&mut self) -> Id {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&self.next_u64().to_le_bytes());
        out[8..].copy_from_slice(&self.next_u64().to_le_bytes());
        out
    }

    pub fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next_u64().to_le_bytes()[0]).collect()
    }

    pub fn schema(&mut self) -> Schema {
        let dims = [32u16, 64, 96, 128, 160, 192, 224, 256][self.below(8)];
        let gates = u8::try_from(self.below(5)).unwrap();
        let spans = u8::try_from(self.below(9)).unwrap();
        let geo = self.chance(75);
        Schema::new(dims, gates, spans, geo).unwrap()
    }
}

/// Evaluate the two-way geographic rule plainly from first principles.
pub fn reference_distance_passes(query: &Query, item_geo: Option<Geo>) -> (bool, Option<f64>) {
    if !query.schema.geo() {
        return (true, None);
    }
    match (query.location, query.radius_m, item_geo) {
        (None, 0, g) => (g.is_none_or(|geo| geo.max_radius_m == 0), None),
        (None, _, _) => (false, None),
        (Some(_), r, None) => (r == 0 || query.missing_geo_passes, None),
        (Some((qlat, qlng)), r, Some(g)) => {
            let km = haversine_km(qlat, qlng, g.lat(), g.lng());
            let viewer_ok = r == 0 || km <= f64::from(r) / 1_000.0 + DISTANCE_SLACK_KM;
            let item_ok = g.max_radius_m == 0
                || km <= f64::from(g.max_radius_m) / 1_000.0 + DISTANCE_SLACK_KM;
            (viewer_ok && item_ok, Some(km))
        }
    }
}

/// Canonical brute-force explanation for one item in `shards[shard_pos]`.
pub fn reference_explain(
    query: &Query,
    shards: &[Vec<Record>],
    shard_pos: Option<usize>,
    item: &Record,
    excl_set: &[Id],
) -> Explanation {
    let raw_score = dot_reference(&item.dims, &query.query);
    let conflict_bits = (item.conflict.has & query.conflict.rejects())
        | (query.conflict.has() & item.conflict.rejects);
    let conflict_excluded = (conflict_bits & query.conflict.exclude_mask()) != 0;
    let penalized = !conflict_excluded && (conflict_bits & query.conflict.penalty_mask()) != 0;
    let conflict_penalty = if penalized {
        query.conflict.penalty()
    } else {
        0
    };
    let final_score = (!conflict_excluded).then(|| raw_score.saturating_sub(conflict_penalty));

    let gates_passed: Vec<bool> = query
        .gates
        .iter()
        .zip(&item.gates)
        .map(|(q, it)| q.matches(*it))
        .collect();

    let spans_passed: Vec<bool> = query
        .spans
        .iter()
        .zip(&item.spans)
        .map(|(q, &it)| q.allows(it))
        .collect();

    let (distance_passed, distance_km) = reference_distance_passes(query, item.geo);
    let excluded = query.exclude_ids.contains(&item.id) || excl_set.contains(&item.id);
    let shadowed_by_earlier_shard = match shard_pos {
        Some(idx) => shards[..idx]
            .iter()
            .any(|prev| prev.iter().any(|r| r.id == item.id)),
        None => false,
    };

    let eligible = !conflict_excluded
        && gates_passed.iter().all(|&ok| ok)
        && spans_passed.iter().all(|&ok| ok)
        && distance_passed
        && !excluded
        && !shadowed_by_earlier_shard;

    Explanation {
        raw_score,
        final_score,
        conflict_bits,
        conflict_excluded,
        conflict_penalty,
        gates_passed,
        spans_passed,
        distance_passed,
        distance_km,
        excluded,
        shadowed_by_earlier_shard,
        eligible,
    }
}

/// Canonical brute-force search oracle across `shards` (ordered matching `query.shards`).
pub fn reference_search(query: &Query, shards: &[Vec<Record>], excl_set: &[Id]) -> Vec<Hit> {
    let k = usize::from(query.k);
    match query.shard_mode {
        ShardMode::Priority => {
            let mut out = Vec::new();
            for (idx, shard) in shards.iter().enumerate() {
                let remaining = k.saturating_sub(out.len());
                if remaining == 0 {
                    break;
                }
                let mut shard_hits: Vec<Hit> = shard
                    .iter()
                    .filter_map(|item| {
                        let exp = reference_explain(query, shards, Some(idx), item, excl_set);
                        (exp.eligible).then(|| Hit {
                            score: exp.final_score.unwrap(),
                            id: item.id,
                        })
                    })
                    .collect();
                shard_hits.sort_by(Hit::rank_cmp);
                shard_hits.truncate(remaining);
                out.extend(shard_hits);
            }
            out
        }
        ShardMode::Global => {
            let mut all_hits: Vec<Hit> = Vec::new();
            for (idx, shard) in shards.iter().enumerate() {
                for item in shard {
                    let exp = reference_explain(query, shards, Some(idx), item, excl_set);
                    if exp.eligible {
                        all_hits.push(Hit {
                            score: exp.final_score.unwrap(),
                            id: item.id,
                        });
                    }
                }
            }
            all_hits.sort_by(Hit::rank_cmp);
            all_hits.truncate(k);
            all_hits
        }
    }
}
