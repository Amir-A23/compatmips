//! Property-based tests (proptest). Each property is checked on generated
//! inputs, and a failure is shrunk to a minimal counterexample.
//!
//! - Records and requests survive an encode/parse round trip.
//! - Parsing arbitrary bytes returns `Ok` or `Err`, never a panic.
//! - The dot product equals the scalar definition.
//! - A search equals a brute-force reference (filter, score, sort, truncate).
//! - A sequence of loads, upserts and removes leaves the engine equal to a
//!   simple model, and a rejected batch changes nothing.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, missing_docs)]

use std::collections::BTreeMap;

use compatmips::dot::{Weights, dot, dot_reference};
use compatmips::filter::{ConflictMode, Range};
use compatmips::record::{ATTRS, DIMS, Id, RECORD_LEN, RecordSpec, Row, UNKNOWN, parse};
use compatmips::{Engine, Hit, Request, RequestSpec};
use proptest::collection::vec;
use proptest::prelude::*;

fn config() -> ProptestConfig {
    ProptestConfig {
        cases: 256,
        ..ProptestConfig::default()
    }
}

// ---------------------------------------------------------------- strategies

/// Small id space, so duplicates and removals of held ids are common.
fn id() -> impl Strategy<Value = Id> {
    (0u8..24).prop_map(|n| {
        let mut id = [0u8; 16];
        id[15] = n;
        id
    })
}

fn dims() -> impl Strategy<Value = [i8; DIMS]> {
    // A few distinct values, so score ties are frequent.
    prop_oneof![
        vec(any::<i8>(), DIMS),
        vec(-2i8..=2, DIMS),
        vec(prop_oneof![Just(i8::MIN), Just(i8::MAX)], DIMS),
    ]
    .prop_map(|v| v.try_into().unwrap())
}

fn query() -> impl Strategy<Value = [i16; DIMS]> {
    prop_oneof![
        vec(any::<i16>(), DIMS),
        vec(-3i16..=3, DIMS),
        vec(prop_oneof![Just(i16::MIN), Just(i16::MAX)], DIMS),
    ]
    .prop_map(|v| v.try_into().unwrap())
}

fn mask32() -> impl Strategy<Value = u32> {
    prop_oneof![Just(u32::MAX), 1u32..16]
}

fn mask64() -> impl Strategy<Value = u64> {
    prop_oneof![Just(0u64), (0u32..64).prop_map(|b| 1u64 << b), any::<u64>()]
}

fn attr() -> impl Strategy<Value = i32> {
    prop_oneof![Just(UNKNOWN), -50i32..50, any::<i32>()]
}

fn location() -> impl Strategy<Value = Option<(i32, i32)>> {
    prop_oneof![
        Just(None),
        (-9_000_000i32..=9_000_000, -18_000_000i32..=18_000_000).prop_map(Some),
    ]
}

prop_compose! {
    fn record()(
        id in id(),
        dims in dims(),
        groups in mask32(),
        accepts in mask32(),
        has in mask64(),
        rejects in mask64(),
        attrs in vec(attr(), ATTRS),
        location in location(),
    ) -> RecordSpec {
        RecordSpec { id, dims, groups, accepts, has, rejects, attrs: attrs.try_into().unwrap(), location }
    }
}

fn range() -> impl Strategy<Value = Range> {
    prop_oneof![
        Just(Range::OPEN),
        (-60i32..60, -60i32..60, any::<bool>()).prop_map(|(a, b, unknown_passes)| Range {
            min: a.min(b),
            max: a.max(b),
            unknown_passes,
        }),
    ]
}

fn conflict() -> impl Strategy<Value = ConflictMode> {
    prop_oneof![
        Just(ConflictMode::Off),
        Just(ConflictMode::Exclude),
        prop_oneof![Just(0), Just(i32::MAX), 0i32..100_000].prop_map(ConflictMode::Penalty),
    ]
}

prop_compose! {
    /// A request without a distance filter (distance is covered by the
    /// differential tests and the unit tests in `filter`).
    fn request(shards: Vec<u32>)(
        k in 1u16..40,
        query in query(),
        groups in mask32(),
        accepts in mask32(),
        has in mask64(),
        rejects in mask64(),
        conflict in conflict(),
        ranges in vec(range(), ATTRS),
        exclude in vec(id(), 0..6),
    ) -> RequestSpec {
        let mut r = RequestSpec::new(k, query, shards.clone());
        r.groups = groups;
        r.accepts = accepts;
        r.has = has;
        r.rejects = rejects;
        r.conflict = conflict;
        r.ranges = ranges.try_into().unwrap();
        r.exclude = exclude;
        r
    }
}

// ---------------------------------------------------------------- reference

fn passes(spec: &RequestSpec, m: &RecordSpec) -> bool {
    m.groups & spec.accepts != 0
        && spec.groups & m.accepts != 0
        && spec.ranges.iter().zip(&m.attrs).all(|(r, &v)| {
            if v == UNKNOWN {
                r.unknown_passes
            } else {
                r.min <= v && v <= r.max
            }
        })
}

fn score(spec: &RequestSpec, m: &RecordSpec) -> Option<i32> {
    let base = dot_reference(&m.dims, &spec.query);
    let conflict = m.has & spec.rejects != 0 || m.rejects & spec.has != 0;
    match (spec.conflict, conflict) {
        (_, false) | (ConflictMode::Off, true) => Some(base),
        (ConflictMode::Penalty(p), true) => Some(base.saturating_sub(p)),
        (ConflictMode::Exclude, true) => None,
    }
}

/// Shards in priority order; each fills only the slots the previous left.
/// An id already returned is skipped in later shards.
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
            .filter(|m| !out.iter().any(|h| h.id == m.id))
            .filter_map(|m| score(spec, m).map(|score| Hit { score, id: m.id }))
            .collect();
        hits.sort_by(Hit::rank_cmp);
        hits.truncate(remaining);
        out.extend(hits);
    }
    out
}

/// Keeps the last record per id, in first-seen order (what a valid batch is).
fn unique(records: Vec<RecordSpec>) -> Vec<RecordSpec> {
    let mut seen = BTreeMap::new();
    let mut out: Vec<RecordSpec> = Vec::new();
    for r in records {
        if let Some(&i) = seen.get(&r.id) {
            out[i] = r;
        } else {
            seen.insert(r.id, out.len());
            out.push(r);
        }
    }
    out
}

fn bytes(records: &[RecordSpec]) -> Vec<u8> {
    records.iter().flat_map(RecordSpec::encode).collect()
}

// ---------------------------------------------------------------- properties

proptest! {
    #![proptest_config(config())]

    #[test]
    fn record_round_trips(r in record()) {
        let p = parse(&r.encode()).unwrap();
        prop_assert_eq!(p.id, r.id);
        prop_assert_eq!(p.row.dims, r.dims);
        prop_assert_eq!((p.conflict.has, p.conflict.rejects), (r.has, r.rejects));
        prop_assert_eq!((p.meta.groups, p.meta.accepts), (r.groups, r.accepts));
        prop_assert_eq!(p.meta.attrs, r.attrs);
        prop_assert_eq!(p.meta.has_location(), r.location.is_some());
    }

    #[test]
    fn request_round_trips(spec in request(vec![1, 7])) {
        let bytes = spec.encode().unwrap();
        let r = Request::parse(&bytes).unwrap();
        prop_assert_eq!(r.k, usize::from(spec.k));
        prop_assert_eq!(r.shards().collect::<Vec<_>>(), vec![1, 7]);
        prop_assert_eq!(r.filters.ranges.to_vec(), spec.ranges.to_vec());
        prop_assert_eq!(r.conflict.mode, spec.conflict);
        prop_assert_eq!((r.filters.groups, r.filters.accepts), (spec.groups, spec.accepts));
        for id in &spec.exclude {
            prop_assert!(r.is_excluded(id));
        }
    }

    #[test]
    fn parsing_arbitrary_bytes_never_panics(junk in vec(any::<u8>(), 0..(3 * RECORD_LEN))) {
        if let Ok(rec) = <&[u8; RECORD_LEN]>::try_from(junk.get(..RECORD_LEN).unwrap_or(&[])) {
            let _ = parse(rec);
        }
        let _ = Request::parse(&junk);
        let mut engine = Engine::new();
        let h = engine.create_shard().unwrap();
        let _ = engine.shard_mut(h).unwrap().load(&junk);
        let _ = engine.shard_mut(h).unwrap().upsert(&junk);
        let _ = engine.shard_mut(h).unwrap().remove(&junk);
        let _ = engine.search(&junk);
    }

    #[test]
    fn dot_equals_definition(d in dims(), q in query()) {
        prop_assert_eq!(dot(&Row { dims: d }, &Weights::new(&q)), dot_reference(&d, &q));
    }

    #[test]
    fn search_equals_brute_force(
        first in vec(record(), 0..30),
        second in vec(record(), 0..30),
        spec in request(vec![]),
    ) {
        let shards = [unique(first), unique(second)];
        let mut engine = Engine::new();
        let mut handles = Vec::new();
        for items in &shards {
            let h = engine.create_shard().unwrap();
            engine.shard_mut(h).unwrap().load(&bytes(items)).unwrap();
            handles.push(h);
        }
        let mut spec = spec;
        spec.shards = handles;
        let got = engine.search(&spec.encode().unwrap()).unwrap();
        prop_assert_eq!(got, reference(&spec, &shards));
    }

    /// A random sequence of operations, checked against a map from id to
    /// record. Batches that contain a duplicate id must be refused and must
    /// leave the shard unchanged.
    #[test]
    fn updates_match_a_model(ops in vec((0u8..3, vec(record(), 0..8)), 1..12), probe in query()) {
        let mut engine = Engine::new();
        let h = engine.create_shard().unwrap();
        let mut model: BTreeMap<Id, RecordSpec> = BTreeMap::new();

        for (op, batch) in ops {
            let has_duplicate = unique(batch.clone()).len() != batch.len();
            let shard = engine.shard_mut(h).unwrap();
            match op {
                0 => {
                    let result = shard.load(&bytes(&batch));
                    prop_assert_eq!(result.is_err(), has_duplicate);
                    if !has_duplicate {
                        model = batch.into_iter().map(|r| (r.id, r)).collect();
                    }
                }
                1 => {
                    let result = shard.upsert(&bytes(&batch));
                    prop_assert_eq!(result.is_err(), has_duplicate);
                    if !has_duplicate {
                        model.extend(batch.into_iter().map(|r| (r.id, r)));
                    }
                }
                _ => {
                    let ids: Vec<u8> = batch.iter().flat_map(|r| r.id).collect();
                    let held = batch.iter().filter(|r| model.contains_key(&r.id)).map(|r| r.id).collect::<std::collections::BTreeSet<_>>();
                    prop_assert_eq!(shard.remove(&ids).unwrap(), held.len());
                    for id in held {
                        model.remove(&id);
                    }
                }
            }
            prop_assert_eq!(engine.shard(h).unwrap().len(), model.len());

            // Every held item is returned exactly once, with the model's score.
            let k = u16::try_from(model.len().max(1)).unwrap();
            let spec = RequestSpec::new(k, probe, vec![h]);
            let items: Vec<RecordSpec> = model.values().copied().collect();
            let got = engine.search(&spec.encode().unwrap()).unwrap();
            prop_assert_eq!(got, reference(&spec, &[items]));
        }
    }

    /// Many equal scores, with and without a selective filter (which takes
    /// the scan's other code path): ties must be broken by id, as in the
    /// reference.
    #[test]
    fn ties_are_broken_by_id(
        items in vec((id(), 0i8..3, any::<bool>()), 1..40),
        k in 1u16..20,
        selective in any::<bool>(),
    ) {
        let records = unique(items.into_iter().map(|(id, v, in_range)| {
            let mut r = RecordSpec::new(id, [v; DIMS]);
            r.attrs[0] = if in_range { 0 } else { 100 };
            r
        }).collect());
        let mut engine = Engine::new();
        let h = engine.create_shard().unwrap();
        engine.shard_mut(h).unwrap().load(&bytes(&records)).unwrap();
        let mut spec = RequestSpec::new(k, [1; DIMS], vec![h]);
        if selective {
            spec.ranges[0] = Range { min: -10, max: 10, unknown_passes: false };
        }
        let got = engine.search(&spec.encode().unwrap()).unwrap();
        prop_assert_eq!(got, reference(&spec, &[records]));
    }
}
