//! Differential test: the engine against a brute-force reference (filter
//! everything, score everything, sort, take the best), over many random
//! shards, items, filters, conflicts and exclusions.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, missing_docs)]

use compatmips::dot::dot_reference;
use compatmips::filter::{ConflictMode, Radius, Range};
use compatmips::record::{ATTRS, DIMS, Id, RecordSpec, UNKNOWN};
use compatmips::{Engine, Hit, RequestSpec};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn chance(&mut self, pct: u64) -> bool {
        self.below(100) < pct
    }
    fn i8(&mut self) -> i8 {
        i8::try_from(i64::try_from(self.below(256)).unwrap() - 128).unwrap()
    }
    fn i16(&mut self, span: i64) -> i16 {
        i16::try_from(
            i64::try_from(self.below(u64::try_from(2 * span + 1).unwrap())).unwrap() - span,
        )
        .unwrap()
    }
    fn int(&mut self, lo: i32, hi: i32) -> i32 {
        let span = u64::try_from(i64::from(hi) - i64::from(lo) + 1).unwrap();
        i32::try_from(i64::from(lo) + i64::try_from(self.below(span)).unwrap()).unwrap()
    }
    /// A few bits out of `bits`.
    fn sparse(&mut self, bits: u32) -> u64 {
        let mut m = 0u64;
        for _ in 0..self.below(3) {
            m |= 1 << self.below(u64::from(bits));
        }
        m
    }
    /// Group masks: one or two of four groups.
    fn groups(&mut self) -> u32 {
        let a = 1u32 << self.below(4);
        if self.chance(30) {
            a | (1 << self.below(4))
        } else {
            a
        }
    }
    fn id(&mut self) -> Id {
        let mut id = [0u8; 16];
        id[..8].copy_from_slice(&self.next().to_le_bytes());
        id[8..].copy_from_slice(&self.next().to_le_bytes());
        id
    }
}

/// Shard centres, 1e-5 degrees.
const CENTRES: [(i32, i32); 4] = [
    (315_000, 10_169_000),
    (5_410_000, 1_003_300),
    (-3_386_000, 15_120_000),
    (4_071_000, -7_400_000),
];

fn random_item(rng: &mut Rng, centre: (i32, i32)) -> RecordSpec {
    let mut r = RecordSpec::new(rng.id(), core::array::from_fn(|_| rng.i8()));
    r.groups = rng.groups();
    r.accepts = if rng.chance(30) {
        u32::MAX
    } else {
        rng.groups()
    };
    r.has = rng.sparse(64);
    r.rejects = rng.sparse(64);
    r.attrs = core::array::from_fn(|_| {
        if rng.chance(15) {
            UNKNOWN
        } else {
            rng.int(-1_000, 3_000)
        }
    });
    r.location = rng.chance(90).then(|| {
        (
            centre.0 + rng.int(-15_000, 15_000),
            centre.1 + rng.int(-15_000, 15_000),
        )
    });
    r
}

/// The rules, written plainly.
fn passes(spec: &RequestSpec, m: &RecordSpec) -> bool {
    let groups_ok = m.groups & spec.accepts != 0 && spec.groups & m.accepts != 0;
    let ranges_ok = spec.ranges.iter().zip(&m.attrs).all(|(r, &v)| {
        if v == UNKNOWN {
            r.unknown_passes
        } else {
            r.min <= v && v <= r.max
        }
    });
    let distance_ok = match (spec.radius_m, spec.location, m.location) {
        (0, _, _) => true,
        (_, None, _) => false,
        (_, Some(_), None) => spec.location_unknown_passes,
        (radius, Some((lat, lng)), Some((item_lat, item_lng))) => {
            Radius::new(lat, lng, radius).contains(item_lat, item_lng)
        }
    };
    groups_ok && ranges_ok && distance_ok
}

/// The score after the conflict rule, or `None` if the item is dropped.
fn reference_score(spec: &RequestSpec, m: &RecordSpec) -> Option<i32> {
    let base = dot_reference(&m.dims, &spec.query);
    let conflict = m.has & spec.rejects != 0 || m.rejects & spec.has != 0;
    match (spec.conflict, conflict) {
        (_, false) | (ConflictMode::Off, true) => Some(base),
        (ConflictMode::Penalty(p), true) => Some(base.saturating_sub(p)),
        (ConflictMode::Exclude, true) => None,
    }
}

fn reference(spec: &RequestSpec, shards: &[Vec<RecordSpec>]) -> Vec<Hit> {
    let mut out: Vec<Hit> = Vec::new();
    for shard in shards {
        let remaining = usize::from(spec.k).saturating_sub(out.len());
        if remaining == 0 {
            break;
        }
        let mut hits: Vec<Hit> = shard
            .iter()
            .filter(|m| passes(spec, m) && !spec.exclude.contains(&m.id))
            .filter_map(|m| reference_score(spec, m).map(|score| Hit { score, id: m.id }))
            .collect();
        hits.sort_by(Hit::rank_cmp);
        hits.truncate(remaining);
        out.extend(hits);
    }
    out
}

#[test]
fn engine_matches_brute_force() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for round in 0..60 {
        let mut engine = Engine::new();
        let mut shards: Vec<Vec<RecordSpec>> = Vec::new();
        let mut handles = Vec::new();
        for &centre in &CENTRES {
            let n = usize::try_from(rng.below(if round % 5 == 0 { 30 } else { 600 })).unwrap();
            let items: Vec<RecordSpec> = (0..n).map(|_| random_item(&mut rng, centre)).collect();
            let h = engine.create_shard().unwrap();
            let bytes: Vec<u8> = items.iter().flat_map(RecordSpec::encode).collect();
            engine.shard_mut(h).unwrap().load(&bytes).unwrap();
            handles.push(h);
            shards.push(items);
        }

        for _ in 0..25 {
            let home = usize::try_from(rng.below(4)).unwrap();
            let mut order: Vec<usize> = vec![home];
            order.extend((0..4).filter(|&c| c != home));
            let mut spec = RequestSpec::new(
                1 + u16::try_from(rng.below(150)).unwrap(),
                core::array::from_fn(|_| rng.i16(32_000)),
                order.iter().map(|&c| handles[c]).collect(),
            );
            spec.groups = rng.groups();
            spec.accepts = if rng.chance(30) {
                u32::MAX
            } else {
                rng.groups()
            };
            spec.has = rng.sparse(64);
            spec.rejects = rng.sparse(64);
            spec.conflict = match rng.below(3) {
                0 => ConflictMode::Off,
                1 => ConflictMode::Penalty(if rng.chance(50) {
                    50_000_000
                } else {
                    rng.int(0, 500_000)
                }),
                _ => ConflictMode::Exclude,
            };
            for r in &mut spec.ranges[..ATTRS] {
                if rng.chance(30) {
                    let a = rng.int(-1_000, 3_000);
                    let b = rng.int(-1_000, 3_000);
                    *r = Range {
                        min: a.min(b),
                        max: a.max(b),
                        unknown_passes: rng.chance(50),
                    };
                }
            }
            spec.location = rng.chance(85).then(|| {
                (
                    CENTRES[home].0 + rng.int(-10_000, 10_000),
                    CENTRES[home].1 + rng.int(-10_000, 10_000),
                )
            });
            spec.radius_m = if rng.chance(30) {
                1 + u32::try_from(rng.below(30_000)).unwrap()
            } else {
                0
            };
            spec.location_unknown_passes = rng.chance(30);
            spec.exclude = shards[home]
                .iter()
                .filter(|_| rng.chance(10))
                .map(|m| m.id)
                .collect();

            let expected = reference(
                &spec,
                &order.iter().map(|&c| shards[c].clone()).collect::<Vec<_>>(),
            );
            let got = engine.search(&spec.encode().unwrap()).unwrap();
            assert_eq!(got, expected, "round {round}");
        }
    }
}

#[test]
fn first_shard_is_never_displaced() {
    let mut rng = Rng(7);
    let mut engine = Engine::new();
    let weak: Vec<RecordSpec> = (0..50)
        .map(|_| RecordSpec::new(rng.id(), [1; DIMS]))
        .collect();
    let strong: Vec<RecordSpec> = (0..50)
        .map(|_| RecordSpec::new(rng.id(), [100; DIMS]))
        .collect();
    let own = engine.create_shard().unwrap();
    let other = engine.create_shard().unwrap();
    for (h, items) in [(own, &weak), (other, &strong)] {
        let bytes: Vec<u8> = items.iter().flat_map(RecordSpec::encode).collect();
        engine.shard_mut(h).unwrap().load(&bytes).unwrap();
    }

    let hits = engine
        .search(
            &RequestSpec::new(60, [1; DIMS], vec![own, other])
                .encode()
                .unwrap(),
        )
        .unwrap();
    assert_eq!(hits.len(), 60);
    // All 50 from the first shard come first, despite lower scores; 10 others fill.
    let lanes = i32::try_from(DIMS).unwrap();
    assert!(hits[..50].iter().all(|h| h.score == lanes));
    assert!(hits[50..].iter().all(|h| h.score == 100 * lanes));
}

#[test]
fn ties_break_by_id_on_both_scan_paths() {
    let mut rng = Rng(11);
    let mut engine = Engine::new();
    let h = engine.create_shard().unwrap();
    // 300 items with only four distinct vectors: scores tie in large groups.
    let items: Vec<RecordSpec> = (0..300)
        .map(|_| {
            let mut r = random_item(&mut rng, CENTRES[0]);
            r.dims = [i8::try_from(rng.below(4)).unwrap(); DIMS];
            r.groups = 1;
            r.accepts = u32::MAX;
            r
        })
        .collect();
    let bytes: Vec<u8> = items.iter().flat_map(RecordSpec::encode).collect();
    engine.shard_mut(h).unwrap().load(&bytes).unwrap();

    for selective in [false, true] {
        for k in [1u16, 7, 40, 150] {
            let mut spec = RequestSpec::new(k, [1; DIMS], vec![h]);
            if selective {
                spec.ranges[0] = Range {
                    min: -1_000,
                    max: 3_000,
                    unknown_passes: true,
                };
            }
            let expected = reference(&spec, std::slice::from_ref(&items));
            let got = engine.search(&spec.encode().unwrap()).unwrap();
            assert_eq!(got, expected, "k {k}, selective {selective}");
        }
    }
}
