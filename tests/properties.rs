//! Property-based tests (`proptest`) verifying wire round-trips, empty/extreme
//! span invariants, SIMD dot products across all widths, full search & explain
//! parity against the shared brute-force oracle (including distance), stateful
//! shard/exclusion-set mutation models, and untrusted-byte safety.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, missing_docs)]

mod common;

use std::collections::{BTreeMap, BTreeSet};

use common::{reference_explain, reference_search};
use compatmips::ffi::{
    cm_engine_create, cm_engine_drop, cm_explain, cm_input, cm_release_buffers, cm_search,
    cm_shard_create, cm_shard_extend, cm_shard_load, cm_shard_remove, cm_shard_upsert,
};
use compatmips::wire::{decode_batch, decode_query, encode_batch, encode_query};
use compatmips::{
    Conflict, ConflictRule, Engine, Gate, Geo, Id, MAX_LAT, MAX_LNG, Query, Record, ScanOrder,
    Schema, ShardMode, Span, SpanFilter,
};
use proptest::collection::vec;
use proptest::prelude::*;

fn config() -> ProptestConfig {
    ProptestConfig {
        cases: 192,
        ..ProptestConfig::default()
    }
}

// ---------------------------------------------------------------------------
// Strategies
// ---------------------------------------------------------------------------

fn small_id() -> impl Strategy<Value = Id> {
    (0u8..24).prop_map(|n| {
        let mut id = [0u8; 16];
        id[15] = n;
        id
    })
}

fn arb_schema() -> impl Strategy<Value = Schema> {
    (
        prop_oneof![Just(32u16), Just(64), Just(96), Just(128), Just(256)],
        0u8..=4,
        0u8..=6,
        any::<bool>(),
    )
        .prop_map(|(dims, gates, spans, geo)| Schema::new(dims, gates, spans, geo).unwrap())
}

fn arb_dims(len: usize) -> impl Strategy<Value = Vec<i8>> {
    prop_oneof![
        vec(any::<i8>(), len),
        vec(-2i8..=2, len),
        vec(prop_oneof![Just(i8::MIN), Just(i8::MAX)], len),
    ]
}

fn arb_query_vec(len: usize) -> impl Strategy<Value = Vec<i16>> {
    prop_oneof![
        vec(any::<i16>(), len),
        vec(-3i16..=3, len),
        vec(prop_oneof![Just(i16::MIN), Just(i16::MAX)], len),
    ]
}

fn arb_gate() -> impl Strategy<Value = Gate> {
    let mask = || prop_oneof![Just(u32::MAX), 1u32..16, Just(0u32)];
    (mask(), mask()).prop_map(|(groups, accepts)| Gate { groups, accepts })
}

fn arb_opt_span() -> impl Strategy<Value = Option<Span>> {
    prop_oneof![
        Just(None),
        Just(Some(Span::ALL)),
        Just(Some(Span::exact(i32::MIN))),
        Just(Some(Span::exact(i32::MAX))),
        (-60i32..=60).prop_map(|v| Some(Span::exact(v))),
        (-60i32..=60, -60i32..=60).prop_map(|(a, b)| Span::new(a.min(b), a.max(b))),
    ]
}

fn arb_span_filter() -> impl Strategy<Value = SpanFilter> {
    (arb_opt_span(), any::<bool>()).prop_map(|(span, missing_passes)| SpanFilter {
        span,
        missing_passes,
    })
}

fn arb_geo() -> impl Strategy<Value = Option<Geo>> {
    prop_oneof![
        Just(None),
        (
            -MAX_LAT..=MAX_LAT,
            -MAX_LNG..=MAX_LNG,
            prop_oneof![Just(0u32), 500u32..50_000],
        )
            .prop_map(|(lat, lng, r)| Geo::new(lat, lng, r)),
    ]
}

fn arb_conflict() -> impl Strategy<Value = Conflict> {
    let m = || prop_oneof![Just(0u64), (0u32..8).prop_map(|b| 1u64 << b), any::<u64>()];
    (m(), m()).prop_map(|(has, rejects)| Conflict { has, rejects })
}

fn arb_conflict_rule() -> impl Strategy<Value = ConflictRule> {
    let m = || prop_oneof![Just(0u64), Just(u64::MAX), 0u64..256];
    (
        m(),
        m(),
        m(),
        m(),
        prop_oneof![Just(0i32), 1i32..50_000, Just(i32::MAX)],
    )
        .prop_map(|(has, rejects, exclude_mask, penalty_mask, raw_pen)| {
            let penalty = if penalty_mask == 0 { 0 } else { raw_pen };
            ConflictRule::new(has, rejects, exclude_mask, penalty_mask, penalty).unwrap()
        })
}

fn arb_record(schema: Schema) -> impl Strategy<Value = Record> {
    (
        small_id(),
        arb_dims(usize::from(schema.dims())),
        arb_conflict(),
        vec(arb_gate(), usize::from(schema.gates())),
        vec(arb_opt_span(), usize::from(schema.spans())),
        if schema.geo() {
            arb_geo().boxed()
        } else {
            Just(None).boxed()
        },
    )
        .prop_map(|(id, dims, conflict, gates, spans, geo)| Record {
            id,
            dims,
            conflict,
            gates,
            spans,
            geo,
        })
}

fn arb_query(schema: Schema, shards: Vec<u32>) -> impl Strategy<Value = Query> {
    let loc_strat = if schema.geo() {
        prop_oneof![
            Just((None, 0u32, false)),
            Just((None, 5_000u32, false)),
            (
                (-MAX_LAT..=MAX_LAT, -MAX_LNG..=MAX_LNG).prop_map(Some),
                prop_oneof![Just(0u32), 1_000u32..50_000],
                any::<bool>(),
            ),
        ]
        .boxed()
    } else {
        Just((None, 0u32, false)).boxed()
    };

    (
        1u16..35,
        arb_query_vec(usize::from(schema.dims())),
        prop_oneof![Just(ShardMode::Priority), Just(ShardMode::Global)],
        prop_oneof![
            Just(ScanOrder::Auto),
            Just(ScanOrder::DotFirst),
            Just(ScanOrder::FilterFirst),
        ],
        vec(arb_gate(), usize::from(schema.gates())),
        vec(arb_span_filter(), usize::from(schema.spans())),
        arb_conflict_rule(),
        loc_strat,
        vec(small_id(), 0..6),
    )
        .prop_map(
            move |(
                k,
                qvec,
                shard_mode,
                scan_order,
                gates,
                spans,
                conflict,
                (location, radius_m, missing_geo_passes),
                exclude_ids,
            )| Query {
                schema,
                k,
                query: qvec,
                shards: shards.clone(),
                shard_mode,
                scan_order,
                gates,
                spans,
                conflict,
                location,
                radius_m,
                missing_geo_passes,
                exclude_set: None,
                exclude_ids,
            },
        )
}

fn dedup_records(records: Vec<Record>) -> Vec<Record> {
    let mut pos: BTreeMap<Id, usize> = BTreeMap::new();
    let mut out: Vec<Record> = Vec::new();
    for r in records {
        if let Some(&i) = pos.get(&r.id) {
            out[i] = r;
        } else {
            pos.insert(r.id, out.len());
            out.push(r);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------

proptest! {
    #![proptest_config(config())]

    #[test]
    fn batch_and_query_survive_wire_round_trip(
        (schema, recs, q) in arb_schema().prop_flat_map(|s| {
            (Just(s), vec(arb_record(s), 0..16), arb_query(s, vec![1, 4]))
        })
    ) {
        let unique = dedup_records(recs);
        let batch_bytes = encode_batch(schema, &unique).unwrap();
        let (got_schema, got_recs) = decode_batch(&batch_bytes).unwrap();
        prop_assert_eq!(got_schema, schema);
        prop_assert_eq!(got_recs, unique);

        let q_bytes = encode_query(&q).unwrap();
        let got_q = decode_query(&q_bytes).unwrap();
        prop_assert_eq!(got_q.schema, q.schema);
        prop_assert_eq!(got_q.k, q.k);
        prop_assert_eq!(got_q.shard_mode, q.shard_mode);
        prop_assert_eq!(got_q.scan_order, q.scan_order);
        prop_assert_eq!(got_q.gates, q.gates);
        prop_assert_eq!(got_q.spans, q.spans);
        prop_assert_eq!(got_q.conflict, q.conflict);
        prop_assert_eq!(got_q.location, q.location);
        prop_assert_eq!(got_q.radius_m, q.radius_m);
        for id in &q.exclude_ids {
            prop_assert!(got_q.exclude_ids.contains(id));
        }
    }

    #[test]
    fn missing_spans_never_pass_required_filters(
        lo in any::<i32>(),
        hi in any::<i32>(),
    ) {
        let (a, b) = (lo.min(hi), lo.max(hi));
        let span = Span::new(a, b).unwrap();
        prop_assert!(!SpanFilter::required(span).allows(None));
        prop_assert!(!SpanFilter::required(Span::ALL).allows(None));
        prop_assert!(SpanFilter::optional(span).allows(None));
        prop_assert!(SpanFilter::OPEN.allows(None));
    }

    #[test]
    fn search_and_explain_match_oracle(
        (schema, raw_s1, raw_s2, q_base, set_ids) in arb_schema().prop_flat_map(|s| {
            (
                Just(s),
                vec(arb_record(s), 0..25),
                vec(arb_record(s), 0..25),
                arb_query(s, vec![]),
                vec(small_id(), 0..5),
            )
        })
    ) {
        let s1_items = dedup_records(raw_s1);
        let s2_items = dedup_records(raw_s2);
        let mut engine = Engine::with_seed(0x1234_5678);
        let h1 = engine.create_shard(schema).unwrap();
        let h2 = engine.create_shard(schema).unwrap();
        engine.shard_mut(h1).unwrap().load(&s1_items).unwrap();
        engine.shard_mut(h2).unwrap().load(&s2_items).unwrap();

        let ex_h = engine.create_exclusions().unwrap();
        engine.exclusions_add(ex_h, &set_ids).unwrap();

        let mut q = q_base;
        q.shards = vec![h1, h2];
        q.exclude_set = Some(ex_h);

        let shards = [s1_items, s2_items];
        let expected = reference_search(&q, &shards, &set_ids);
        let got = engine.search(&q).unwrap();
        prop_assert_eq!(&got, &expected);

        for (pos, &h) in [h1, h2].iter().enumerate() {
            for item in &shards[pos] {
                let got_exp = engine.explain(&q, h, &item.id).unwrap().unwrap();
                let exp_oracle = reference_explain(&q, &shards, Some(pos), item, &set_ids);
                prop_assert_eq!(got_exp.eligible, exp_oracle.eligible);
                prop_assert_eq!(got_exp.final_score, exp_oracle.final_score);
                prop_assert_eq!(got_exp.gates_passed, exp_oracle.gates_passed);
                prop_assert_eq!(got_exp.spans_passed, exp_oracle.spans_passed);
                prop_assert_eq!(got_exp.distance_passed, exp_oracle.distance_passed);
            }
        }
    }

    #[test]
    fn stateful_operations_match_btree_model(
        (schema, ops, probe_qvec) in arb_schema().prop_flat_map(|s| {
            (
                Just(s),
                vec((0u8..5, vec(arb_record(s), 0..8)), 1..14),
                arb_query_vec(usize::from(s.dims())),
            )
        })
    ) {
        let mut engine = Engine::with_seed(999);
        let h = engine.create_shard(schema).unwrap();
        let mut model: BTreeMap<Id, Record> = BTreeMap::new();

        for (op, batch) in ops {
            let has_batch_dup = dedup_records(batch.clone()).len() != batch.len();
            match op {
                0 => {
                    // load
                    let res = engine.shard_mut(h).unwrap().load(&batch);
                    prop_assert_eq!(res.is_err(), has_batch_dup);
                    if !has_batch_dup {
                        model = batch.into_iter().map(|r| (r.id, r)).collect();
                    }
                }
                1 => {
                    // upsert
                    let res = engine.shard_mut(h).unwrap().upsert(&batch);
                    prop_assert_eq!(res.is_err(), has_batch_dup);
                    if !has_batch_dup {
                        model.extend(batch.into_iter().map(|r| (r.id, r)));
                    }
                }
                2 => {
                    // extend
                    let overlaps_held = batch.iter().any(|r| model.contains_key(&r.id));
                    let res = engine.shard_mut(h).unwrap().extend(&batch);
                    prop_assert_eq!(res.is_err(), has_batch_dup || overlaps_held);
                    if !has_batch_dup && !overlaps_held {
                        model.extend(batch.into_iter().map(|r| (r.id, r)));
                    }
                }
                3 => {
                    // remove
                    let ids: Vec<Id> = batch.iter().map(|r| r.id).collect();
                    let held: BTreeSet<Id> = ids
                        .iter()
                        .copied()
                        .filter(|id| model.contains_key(id))
                        .collect();
                    let removed = engine.shard_mut(h).unwrap().remove(&ids);
                    prop_assert_eq!(removed, held.len());
                    for id in held {
                        model.remove(&id);
                    }
                }
                _ => {
                    // staging swap_shard reload
                    if !has_batch_dup {
                        let staging = engine.create_shard(schema).unwrap();
                        engine.shard_mut(staging).unwrap().load(&batch).unwrap();
                        engine.swap_shard(h, staging).unwrap();
                        model = batch.into_iter().map(|r| (r.id, r)).collect();
                    }
                }
            }

            prop_assert_eq!(engine.shard(h).unwrap().len(), model.len());
            for (id, rec) in &model {
                let fetched = engine.get_record(h, id).unwrap();
                prop_assert_eq!(fetched.as_ref(), Some(rec));
            }

            let k = u16::try_from(model.len().max(1)).unwrap();
            let q = Query::new(schema, k, probe_qvec.clone(), vec![h]);
            let model_items: Vec<Record> = model.values().cloned().collect();
            prop_assert_eq!(engine.search(&q).unwrap(), reference_search(&q, &[model_items], &[]));
        }
    }

    #[test]
    fn arbitrary_bytes_never_panic_in_wire_or_ffi(junk in vec(any::<u8>(), 0..600)) {
        let _ = decode_batch(&junk);
        let _ = decode_query(&junk);

        let eng = u32::try_from(cm_engine_create(1, 2)).unwrap();
        let sh = u32::try_from(cm_shard_create(eng, 128, 1, 4, 1)).unwrap();
        if let Ok(len_u32) = u32::try_from(junk.len()) {
            let ptr = cm_input(len_u32);
            if !ptr.is_null() {
                #[expect(unsafe_code, reason = "copying proptest junk bytes into cm_input")]
                unsafe {
                    core::ptr::copy_nonoverlapping(junk.as_ptr(), ptr, junk.len());
                }
                let _ = cm_shard_load(eng, sh);
                let _ = cm_shard_extend(eng, sh);
                let _ = cm_shard_upsert(eng, sh);
                let _ = cm_shard_remove(eng, sh);
                let _ = cm_search(eng);
                let _ = cm_explain(eng, sh);
            }
        }
        let _ = cm_engine_drop(eng);
        cm_release_buffers();
    }
}
