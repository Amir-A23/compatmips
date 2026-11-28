//! Random sequences of engine operations on fuzzer-chosen bytes.
//!
//! The input is read as a list of operations: one opcode byte, one shard
//! byte, a 16-bit length, then that many payload bytes. Every operation must
//! return `Ok` or `Err` without panicking, and an operation that fails must
//! leave the engine unchanged (checked with a probe search before and after).

#![no_main]

use compatmips::record::DIMS;
use compatmips::{Engine, RequestSpec};
use libfuzzer_sys::fuzz_target;

const MAX_SHARDS: usize = 4;

fn probe(engine: &Engine, handles: &[u32]) -> Vec<(usize, Vec<compatmips::Hit>)> {
    handles
        .iter()
        .map(|&h| {
            let len = engine.shard(h).map_or(0, compatmips::shard::Shard::len);
            let k = u16::try_from(len.clamp(1, 1_000)).unwrap_or(1_000);
            let req = RequestSpec::new(k, [1; DIMS], vec![h])
                .encode()
                .unwrap_or_default();
            (len, engine.search(&req).unwrap_or_default())
        })
        .collect()
}

fuzz_target!(|data: &[u8]| {
    let mut engine = Engine::new();
    let mut handles: Vec<u32> = Vec::new();
    let mut rest = data;

    while let [op, shard, lo, hi, tail @ ..] = rest {
        let len = usize::from(u16::from_le_bytes([*lo, *hi])).min(tail.len());
        let (payload, next) = tail.split_at(len);
        rest = next;

        if handles.len() < MAX_SHARDS
            && (handles.is_empty() || *op % 8 == 7)
            && let Ok(h) = engine.create_shard()
        {
            handles.push(h);
        }
        let Some(&h) = handles.get(usize::from(*shard) % handles.len().max(1)) else {
            continue;
        };

        let before = probe(&engine, &handles);
        let result = match op % 7 {
            0 => engine.shard_mut(h).and_then(|s| s.load(payload)),
            1 => engine.shard_mut(h).and_then(|s| s.upsert(payload)),
            2 => engine.shard_mut(h).and_then(|s| s.extend(payload)),
            3 => engine.shard_mut(h).and_then(|s| s.remove(payload)),
            4 => engine.search(payload).map(|hits| hits.len()),
            5 => {
                // A well-formed search over every shard, with fuzzer-chosen k.
                let k = u16::from(*shard).max(1);
                RequestSpec::new(k, [1; DIMS], handles.clone())
                    .encode()
                    .and_then(|req| engine.search(&req))
                    .map(|hits| {
                        assert!(hits.len() <= usize::from(k));
                        hits.len()
                    })
            }
            _ => engine.drop_shard(h).map(|()| {
                handles.retain(|&x| x != h);
                0
            }),
        };
        if result.is_err() {
            assert_eq!(
                probe(&engine, &handles),
                before,
                "a failed operation changed the engine"
            );
        }
    }
});
