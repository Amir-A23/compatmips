//! Differential tests comparing `Engine` (typed, wire, and FFI paths) against
//! the shared brute-force oracle across varied schemas, scan orders, shard
//! modes, two-way filters, split conflicts, and exclusion sets.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, missing_docs)]

mod common;

use common::{Rng, reference_explain, reference_search};
use compatmips::wire::{encode_batch, encode_query, load_shard_wire};
use compatmips::{
    Conflict, ConflictRule, Engine, Gate, Geo, Hit, Id, Query, Record, ScanOrder, Schema,
    ShardMode, Span, SpanFilter,
};

const CENTRES: [(i32, i32); 4] = [
    (315_000, 10_169_000),
    (5_410_000, 1_003_300),
    (-3_386_000, 15_120_000),
    (4_071_000, -7_400_000),
];

fn random_span(rng: &mut Rng) -> Option<Span> {
    if rng.chance(18) {
        None
    } else if rng.chance(25) {
        Some(Span::exact(rng.int(-1_000, 3_000)))
    } else {
        let a = rng.int(-1_000, 3_000);
        let b = rng.int(-1_000, 3_000);
        Span::new(a.min(b), a.max(b))
    }
}

fn random_record(rng: &mut Rng, schema: Schema, centre: (i32, i32)) -> Record {
    let dims: Vec<i8> = (0..schema.dims()).map(|_| rng.i8()).collect();
    let mut rec = Record::for_schema(schema, rng.id(), dims);
    rec.conflict = Conflict {
        has: rng.sparse_u64(64),
        rejects: rng.sparse_u64(64),
    };
    for g in &mut rec.gates {
        *g = Gate {
            groups: rng.group_mask(),
            accepts: if rng.chance(30) {
                u32::MAX
            } else {
                rng.group_mask()
            },
        };
    }
    for s in &mut rec.spans {
        *s = random_span(rng);
    }
    if schema.geo() && rng.chance(88) {
        let lat = centre.0 + rng.int(-18_000, 18_000);
        let lng = centre.1 + rng.int(-18_000, 18_000);
        let item_radius = if rng.chance(35) {
            1_000 + u32::try_from(rng.below(35_000)).unwrap()
        } else {
            0
        };
        rec.geo = Geo::new(lat, lng, item_radius);
    }
    rec
}

fn random_query(
    rng: &mut Rng,
    schema: Schema,
    shards: Vec<u32>,
    home_centre: (i32, i32),
    excl_handle: Option<u32>,
    inline_excl: Vec<Id>,
) -> Query {
    let k = u16::try_from(1 + rng.below(120)).unwrap();
    let qvec: Vec<i16> = (0..schema.dims()).map(|_| rng.i16(32_000)).collect();
    let mut q = Query::new(schema, k, qvec, shards);
    q.shard_mode = if rng.chance(50) {
        ShardMode::Priority
    } else {
        ShardMode::Global
    };
    q.scan_order = match rng.below(3) {
        0 => ScanOrder::Auto,
        1 => ScanOrder::DotFirst,
        _ => ScanOrder::FilterFirst,
    };
    for g in &mut q.gates {
        *g = Gate {
            groups: rng.group_mask(),
            accepts: if rng.chance(30) {
                u32::MAX
            } else {
                rng.group_mask()
            },
        };
    }
    for sf in &mut q.spans {
        if rng.chance(35) {
            *sf = SpanFilter {
                span: random_span(rng),
                missing_passes: rng.chance(50),
            };
        }
    }
    let has = rng.sparse_u64(64);
    let rejects = rng.sparse_u64(64);
    q.conflict = match rng.below(4) {
        0 => ConflictRule::OFF,
        1 => ConflictRule::exclude(has, rejects),
        2 => ConflictRule::penalize(
            has,
            rejects,
            if rng.chance(50) {
                50_000_000
            } else {
                rng.int(0, 400_000)
            },
        )
        .unwrap(),
        _ => {
            // Split hard + soft conflict bits in one rule.
            let penalty = rng.int(1, 250_000);
            ConflictRule::new(
                has,
                rejects,
                0x0000_ffff_0000_ffff,
                0xffff_0000_ffff_0000,
                penalty,
            )
            .unwrap()
        }
    };
    if schema.geo() {
        q.location = rng.chance(85).then(|| {
            (
                home_centre.0 + rng.int(-10_000, 10_000),
                home_centre.1 + rng.int(-10_000, 10_000),
            )
        });
        q.radius_m = if rng.chance(40) {
            1 + u32::try_from(rng.below(30_000)).unwrap()
        } else {
            0
        };
        q.missing_geo_passes = rng.chance(30);
    }
    q.exclude_set = excl_handle;
    q.exclude_ids = inline_excl;
    q
}

#[test]
fn engine_matches_oracle_across_schemas_modes_and_scan_orders() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);

    for round in 0u64..48 {
        let schema = rng.schema();
        let mut engine = Engine::with_seed(u128::from(round) + 1);
        let mut shards_data: Vec<Vec<Record>> = Vec::new();
        let mut handles = Vec::new();

        for (c_idx, &centre) in CENTRES.iter().enumerate() {
            // Mix small shards and >512-item shards so `ScanOrder::Auto`'s strided probe runs.
            let n = if round % 4 == 0 {
                rng.below(35)
            } else {
                520 + rng.below(240)
            };
            let mut recs: Vec<Record> = (0..n)
                .map(|_| random_record(&mut rng, schema, centre))
                .collect();
            // Inject an occasional cross-shard duplicate to exercise deduplication in both modes.
            if c_idx > 0 && !shards_data[0].is_empty() && !recs.is_empty() && rng.chance(40) {
                recs[0].id = shards_data[0][0].id;
            }
            let h = engine.create_shard(schema).unwrap();
            if rng.chance(50) {
                engine.shard_mut(h).unwrap().load(&recs).unwrap();
            } else {
                let batch = encode_batch(schema, &recs).unwrap();
                load_shard_wire(engine.shard_mut(h).unwrap(), &batch).unwrap();
            }
            handles.push(h);
            shards_data.push(recs);
        }

        let excl_handle = engine.create_exclusions().unwrap();
        let held_excl: Vec<Id> = shards_data[0]
            .iter()
            .filter(|_| rng.chance(8))
            .map(|r| r.id)
            .collect();
        engine.exclusions_add(excl_handle, &held_excl).unwrap();

        for q_idx in 0..16 {
            let home = rng.below(CENTRES.len());
            let mut order = vec![home];
            order.extend((0..CENTRES.len()).filter(|&i| i != home));

            let inline_excl: Vec<Id> = shards_data[home]
                .iter()
                .filter(|_| rng.chance(8))
                .map(|r| r.id)
                .collect();
            let use_set = rng.chance(60);

            let ordered_handles: Vec<u32> = order.iter().map(|&i| handles[i]).collect();
            let ordered_shards: Vec<Vec<Record>> =
                order.iter().map(|&i| shards_data[i].clone()).collect();

            let q = random_query(
                &mut rng,
                schema,
                ordered_handles,
                CENTRES[home],
                use_set.then_some(excl_handle),
                inline_excl,
            );
            let active_set: &[Id] = if use_set { &held_excl } else { &[] };
            let expected = reference_search(&q, &ordered_shards, active_set);

            // Check Auto, DotFirst, and FilterFirst all return identical hits.
            for scan_order in [ScanOrder::Auto, ScanOrder::DotFirst, ScanOrder::FilterFirst] {
                let mut q_ord = q.clone();
                q_ord.scan_order = scan_order;
                let (got, stats) = engine.search_with_stats(&q_ord).unwrap();
                assert_eq!(
                    got, expected,
                    "round {round} query {q_idx} schema {schema:?} order {scan_order:?}"
                );
                assert_eq!(stats.returned, got.len());
            }

            // Check wire round-trip produces the exact same query behavior.
            let wire_q = compatmips::wire::decode_query(&encode_query(&q).unwrap()).unwrap();
            assert_eq!(engine.search(&wire_q).unwrap(), expected);

            // Spot-check `explain` against the oracle on the first item of each shard.
            for (pos, &s_idx) in order.iter().enumerate() {
                if let Some(first_item) = shards_data[s_idx].first() {
                    let got_exp = engine
                        .explain(&q, handles[s_idx], &first_item.id)
                        .unwrap()
                        .unwrap();
                    let exp_oracle =
                        reference_explain(&q, &ordered_shards, Some(pos), first_item, active_set);
                    assert_eq!(got_exp.raw_score, exp_oracle.raw_score);
                    assert_eq!(got_exp.final_score, exp_oracle.final_score);
                    assert_eq!(got_exp.gates_passed, exp_oracle.gates_passed);
                    assert_eq!(got_exp.spans_passed, exp_oracle.spans_passed);
                    assert_eq!(got_exp.distance_passed, exp_oracle.distance_passed);
                    assert_eq!(got_exp.excluded, exp_oracle.excluded);
                    assert_eq!(
                        got_exp.shadowed_by_earlier_shard,
                        exp_oracle.shadowed_by_earlier_shard
                    );
                    assert_eq!(got_exp.eligible, exp_oracle.eligible);
                }
            }
        }
    }
}

#[test]
fn ties_break_by_id_across_all_scan_orders_and_shard_modes() {
    let mut rng = Rng(11);
    let schema = Schema::new(64, 1, 2, false).unwrap();
    let mut engine = Engine::with_seed(99);
    let s1 = engine.create_shard(schema).unwrap();
    let s2 = engine.create_shard(schema).unwrap();

    let make_tied = |rng: &mut Rng, count: usize| -> Vec<Record> {
        (0..count)
            .map(|_| {
                let v = i8::try_from(rng.below(4)).unwrap();
                let mut r = Record::for_schema(schema, rng.id(), vec![v; 64]);
                r.spans[0] = Some(Span::exact(rng.int(0, 10)));
                r
            })
            .collect()
    };

    let items1 = make_tied(&mut rng, 300);
    let items2 = make_tied(&mut rng, 300);
    engine.shard_mut(s1).unwrap().load(&items1).unwrap();
    engine.shard_mut(s2).unwrap().load(&items2).unwrap();

    for mode in [ShardMode::Priority, ShardMode::Global] {
        for order in [ScanOrder::Auto, ScanOrder::DotFirst, ScanOrder::FilterFirst] {
            for k in [1u16, 7, 40, 150] {
                let mut q = Query::new(schema, k, vec![1; 64], vec![s1, s2]);
                q.shard_mode = mode;
                q.scan_order = order;
                q.spans[0] = SpanFilter::required(Span::new(0, 5).unwrap());

                let expected = reference_search(&q, &[items1.clone(), items2.clone()], &[]);
                let got = engine.search(&q).unwrap();
                assert_eq!(got, expected, "mode {mode:?} order {order:?} k {k}");
            }
        }
    }
}

#[test]
fn prefix_consistency_holds_in_global_mode_with_duplicates() {
    let schema = Schema::new(32, 0, 0, false).unwrap();
    let mut engine = Engine::with_seed(5);
    let s1 = engine.create_shard(schema).unwrap();
    let s2 = engine.create_shard(schema).unwrap();

    let x = [1u8; 16];
    let y = [2u8; 16];
    let z = [3u8; 16];

    // X is in s1 (score 50) and also in s2 (stale score 100); Y is in s1 (80); Z is in s2 (70).
    engine
        .shard_mut(s1)
        .unwrap()
        .load(&[
            Record::for_schema(schema, x, vec![50; 32]),
            Record::for_schema(schema, y, vec![80; 32]),
        ])
        .unwrap();
    engine
        .shard_mut(s2)
        .unwrap()
        .load(&[
            Record::for_schema(schema, x, vec![100; 32]),
            Record::for_schema(schema, z, vec![70; 32]),
        ])
        .unwrap();

    let mut qvec = vec![0i16; 32];
    qvec[0] = 1;
    let mut q1 = Query::new(schema, 1, qvec.clone(), vec![s1, s2]);
    q1.shard_mode = ShardMode::Global;
    let mut q2 = q1.clone();
    q2.k = 2;
    let mut q3 = q1.clone();
    q3.k = 3;

    let top1 = engine.search(&q1).unwrap();
    let top2 = engine.search(&q2).unwrap();
    let top3 = engine.search(&q3).unwrap();

    assert_eq!(top1, &top2[..1]);
    assert_eq!(top2, &top3[..2]);
    assert_eq!(
        top3,
        vec![
            Hit { score: 80, id: y },
            Hit { score: 70, id: z },
            Hit { score: 50, id: x },
        ]
    );
}
