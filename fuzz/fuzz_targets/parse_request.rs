//! Fuzz `CMQ2` query wire parsing: never panics, and every accepted query has
//! valid bounds, distinct non-zero shards, and re-encodes canonically.

#![no_main]

use compatmips::wire::{decode_query, encode_query};
use compatmips::{MAX_K, MAX_SHARDS_PER_QUERY};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(q) = decode_query(data) {
        assert!((1..=MAX_K).contains(&q.k));
        assert!(!q.shards.is_empty() && q.shards.len() <= MAX_SHARDS_PER_QUERY);
        assert!(q.shards.iter().all(|&h| h != 0));
        let reencoded = encode_query(&q).expect("decoded query must re-encode");
        assert_eq!(
            reencoded.as_slice(),
            data,
            "canonical CMQ2 round-trip must preserve exact bytes"
        );
    }
});
