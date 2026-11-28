//! Untrusted-input robustness and transactional rollback tests across wire and FFI entry points.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, missing_docs)]

mod common;

use common::Rng;
use compatmips::ffi::{
    MAX_INPUT, cm_engine_create, cm_engine_drop, cm_exclusions_drop, cm_input, cm_release_buffers,
    cm_search, cm_shard_create, cm_shard_load, cm_shard_swap,
};
use compatmips::wire::{
    BATCH_HEADER_LEN, QUERY_HEADER_LEN, decode_batch, decode_query, encode_batch, encode_query,
    extend_shard_wire, load_shard_wire, upsert_shard_wire,
};
use compatmips::{Engine, Error, Geo, Query, Record, Schema, Span};

fn sample_record(rng: &mut Rng, schema: Schema) -> Record {
    let mut r = Record::for_schema(schema, rng.id(), vec![3; usize::from(schema.dims())]);
    r.spans[0] = Some(Span::exact(500));
    r.geo = Geo::point(315_000, 10_169_000);
    r
}

#[test]
fn mutated_wire_inputs_never_panic_and_failed_batches_leave_shard_intact() {
    let mut rng = Rng(0xDEAD_BEEF_CAFE_F00D);
    let schema = Schema::DEFAULT;
    let mut engine = Engine::with_seed(42);
    let h = engine.create_shard(schema).unwrap();

    let base_records: Vec<Record> = (0..40).map(|_| sample_record(&mut rng, schema)).collect();
    let base_batch = encode_batch(schema, &base_records).unwrap();
    load_shard_wire(engine.shard_mut(h).unwrap(), &base_batch).unwrap();

    let valid_q = Query::new(schema, 20, vec![1; 128], vec![h]);
    let valid_q_bytes = encode_query(&valid_q).unwrap();
    let baseline_hits = engine.search(&valid_q).unwrap();

    for i in 0..10_000 {
        let len = match i % 4 {
            0 => rng.below(240),
            1 => BATCH_HEADER_LEN + compatmips::wire::record_len(schema) * (1 + rng.below(3)),
            2 => valid_q_bytes.len(),
            _ => QUERY_HEADER_LEN + 256 + 8 + 32 + 4 + 16 * rng.below(4),
        };
        let junk = rng.bytes(len);
        let _ = decode_batch(&junk);
        let _ = decode_query(&junk);
        let _ = upsert_shard_wire(engine.shard_mut(h).unwrap(), &junk);
        let _ = extend_shard_wire(engine.shard_mut(h).unwrap(), &junk);

        let mut mutated_q = valid_q_bytes.clone();
        let pos = rng.below(mutated_q.len());
        mutated_q[pos] ^= rng.bytes(1)[0];
        if let Ok(q) = decode_query(&mutated_q) {
            let _ = engine.search(&q);
        }
    }

    // Reload clean baseline and verify mid-batch corruption rolls back completely.
    load_shard_wire(engine.shard_mut(h).unwrap(), &base_batch).unwrap();
    let mut bad_batch = base_batch.clone();
    // Corrupt the 5th record's geo: set latitude to 0 while longitude stays i32::MIN (if unset) or out of range.
    let fifth_geo_start = BATCH_HEADER_LEN + 5 * compatmips::wire::record_len(schema) - 12;
    bad_batch[fifth_geo_start..fifth_geo_start + 4].copy_from_slice(&i32::MAX.to_le_bytes());
    assert_eq!(
        load_shard_wire(engine.shard_mut(h).unwrap(), &bad_batch),
        Err(Error::BadRecord)
    );
    assert_eq!(engine.search(&valid_q).unwrap(), baseline_hits);
}

#[test]
fn oversized_headers_and_bad_ffi_handles_are_rejected_cleanly() {
    let schema = Schema::DEFAULT;
    let q = Query::new(schema, 10, vec![0; 128], vec![1]);

    // Claim u32::MAX inline exclusions in a small buffer.
    let mut bad_excl = encode_query(&q).unwrap();
    bad_excl[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(decode_query(&bad_excl), Err(Error::TooManyExclusions));

    // Claim u16::MAX shards.
    let mut bad_shards = encode_query(&q).unwrap();
    bad_shards[16..18].copy_from_slice(&u16::MAX.to_le_bytes());
    assert_eq!(decode_query(&bad_shards), Err(Error::BadQuery));

    // Claim u32::MAX records in CMR2 header.
    let mut bad_batch = encode_batch(schema, &[]).unwrap();
    bad_batch[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(decode_batch(&bad_batch), Err(Error::TooManyRecords));

    // FFI boundary checks.
    assert!(cm_input(u32::try_from(MAX_INPUT + 1).unwrap()).is_null());
    assert_eq!(cm_engine_drop(999_999), Error::UnknownEngine.code());

    let eng = u32::try_from(cm_engine_create(1, 1)).unwrap();
    assert_eq!(cm_shard_create(eng, 48, 1, 1, 1), Error::BadSchema.code());
    assert_eq!(cm_shard_swap(eng, 1, 1), Error::UnknownShard.code());
    assert_eq!(
        cm_exclusions_drop(eng, 42),
        Error::UnknownExclusionSet.code()
    );
    assert_eq!(cm_shard_load(999_999, 1), Error::UnknownEngine.code());
    assert_eq!(cm_search(999_999), Error::UnknownEngine.code());
    assert_eq!(cm_engine_drop(eng), 0);
    cm_release_buffers();
}
