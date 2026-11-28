//! Request parsing never panics, and anything it accepts is within limits.

#![no_main]

use compatmips::Request;
use compatmips::query::{MAX_K, MAX_SHARDS_PER_REQUEST};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(r) = Request::parse(data) {
        assert!((1..=MAX_K).contains(&r.k));
        let shards: Vec<u32> = r.shards().collect();
        assert!(!shards.is_empty() && shards.len() <= MAX_SHARDS_PER_REQUEST);
        assert!(shards.iter().all(|&h| h != 0));
        let mut sorted = shards.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), shards.len(), "shard handles are distinct");
    }
});
