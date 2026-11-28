//! Fuzz sequences of FFI and engine operations: no panics, and any rejected
//! mutation must leave all live shards unchanged.

#![no_main]

use compatmips::ffi::{
    cm_engine_create, cm_engine_drop, cm_exclusions_add, cm_exclusions_create,
    cm_exclusions_remove, cm_explain, cm_input, cm_output_len, cm_output_ptr, cm_release_buffers,
    cm_search, cm_search_stats, cm_shard_create, cm_shard_drop, cm_shard_extend, cm_shard_get,
    cm_shard_len, cm_shard_load, cm_shard_remove, cm_shard_swap, cm_shard_upsert,
};
use compatmips::wire::encode_query;
use compatmips::{Query, Schema};
use libfuzzer_sys::fuzz_target;

const MAX_FUZZ_SHARDS: usize = 4;

fn write_ffi_input(payload: &[u8]) -> bool {
    let Ok(len) = u32::try_from(payload.len()) else {
        return false;
    };
    let ptr = cm_input(len);
    if ptr.is_null() {
        return false;
    }
    unsafe {
        core::ptr::copy_nonoverlapping(payload.as_ptr(), ptr, payload.len());
    }
    true
}

fn snapshot(eng: u32, schema: Schema, shards: &[u32]) -> Vec<(i32, Vec<u8>)> {
    shards
        .iter()
        .map(|&sh| {
            let len = cm_shard_len(eng, sh);
            let k = u16::try_from(len.clamp(1, 1_000)).unwrap_or(1);
            let q = Query::new(schema, k, vec![1; usize::from(schema.dims())], vec![sh]);
            let q_bytes = encode_query(&q).unwrap_or_default();
            let mut hits_bytes = Vec::new();
            if write_ffi_input(&q_bytes) && cm_search(eng) >= 0 {
                let out_len = usize::try_from(cm_output_len()).unwrap_or(0);
                let out_ptr = cm_output_ptr();
                hits_bytes = unsafe { core::slice::from_raw_parts(out_ptr, out_len) }.to_vec();
            }
            (len, hits_bytes)
        })
        .collect()
}

fuzz_target!(|data: &[u8]| {
    let Some((&schema_byte, mut rest)) = data.split_first() else {
        return;
    };
    let dims = [32u16, 64, 128, 256][usize::from(schema_byte & 0b11)];
    let gates = (schema_byte >> 2) & 0b11;
    let spans = (schema_byte >> 4) & 0b111;
    let geo = (schema_byte >> 7) != 0;
    let Ok(schema) = Schema::new(dims, gates, spans, geo) else {
        return;
    };

    let eng_rc = cm_engine_create(0x1122_3344, 0x5566_7788);
    let Ok(eng) = u32::try_from(eng_rc) else {
        return;
    };
    let excl = u32::try_from(cm_exclusions_create(eng)).unwrap_or(0);
    let mut shards: Vec<u32> = Vec::new();

    while let [op, idx_byte, lo, hi, tail @ ..] = rest {
        let len = usize::from(u16::from_le_bytes([*lo, *hi])).min(tail.len());
        let (payload, next) = tail.split_at(len);
        rest = next;

        if shards.len() < MAX_FUZZ_SHARDS && (shards.is_empty() || *op % 9 == 8) {
            let rc = cm_shard_create(
                eng,
                u32::from(schema.dims()),
                u32::from(schema.gates()),
                u32::from(schema.spans()),
                u32::from(schema.geo()),
            );
            if let Ok(sh) = u32::try_from(rc) {
                shards.push(sh);
            }
        }
        let Some(&sh) = shards.get(usize::from(*idx_byte) % shards.len().max(1)) else {
            continue;
        };

        let before = snapshot(eng, schema, &shards);
        if !write_ffi_input(payload) {
            continue;
        }

        let rc = match op % 11 {
            0 => cm_shard_load(eng, sh),
            1 => cm_shard_upsert(eng, sh),
            2 => cm_shard_extend(eng, sh),
            3 => cm_shard_remove(eng, sh),
            4 => cm_shard_get(eng, sh),
            5 => cm_exclusions_add(eng, excl),
            6 => cm_exclusions_remove(eng, excl),
            7 => cm_search(eng),
            8 => cm_search_stats(eng),
            9 => cm_explain(eng, sh),
            _ => {
                if shards.len() >= 2 {
                    let other = shards[(usize::from(*idx_byte) + 1) % shards.len()];
                    let swap_rc = cm_shard_swap(eng, sh, other);
                    if swap_rc >= 0 {
                        shards.retain(|&x| x != other);
                    }
                    swap_rc
                } else {
                    let drop_rc = cm_shard_drop(eng, sh);
                    if drop_rc >= 0 {
                        shards.retain(|&x| x != sh);
                    }
                    drop_rc
                }
            }
        };

        // Failed shard mutations (ops 0..=3) must leave every shard snapshot identical.
        if matches!(op % 11, 0..=3) && rc < 0 {
            assert_eq!(
                snapshot(eng, schema, &shards),
                before,
                "failed shard mutation changed live shard state"
            );
        }
    }

    let _ = cm_engine_drop(eng);
    cm_release_buffers();
});
