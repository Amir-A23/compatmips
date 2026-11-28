//! Untrusted-input robustness: random and mutated bytes into every entry
//! point must come back as `Ok` or `Err`, never a panic, and a refused batch
//! must leave the engine exactly as it was.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, missing_docs)]

use compatmips::query::HEADER_LEN;
use compatmips::record::{DIMS, RECORD_LEN, RecordSpec};
use compatmips::{Engine, Request, RequestSpec};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % u64::try_from(n).unwrap()).unwrap()
    }
    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next().to_le_bytes()[0]).collect()
    }
}

fn valid_record(rng: &mut Rng) -> [u8; RECORD_LEN] {
    let mut id = [0u8; 16];
    id.copy_from_slice(&rng.bytes(16));
    let mut r = RecordSpec::new(id, [3; DIMS]);
    r.attrs[0] = 500;
    r.encode()
}

#[test]
fn garbage_never_panics_and_refusals_change_nothing() {
    let mut rng = Rng(0xDEAD_BEEF_CAFE_F00D);
    let mut engine = Engine::new();
    let h = engine.create_shard().unwrap();
    let base: Vec<u8> = (0..50).flat_map(|_| valid_record(&mut rng)).collect();
    engine.shard_mut(h).unwrap().load(&base).unwrap();
    let valid_request = RequestSpec::new(20, [1; DIMS], vec![h]).encode().unwrap();
    let before = engine.search(&valid_request).unwrap();

    for i in 0..20_000 {
        let len = match i % 4 {
            0 => rng.below(200),
            1 => RECORD_LEN * (1 + rng.below(4)),
            2 => valid_request.len(),
            _ => HEADER_LEN + 4 + 16 * rng.below(4),
        };
        let junk = rng.bytes(len);

        // Every call returns; nothing panics.
        let _ = Request::parse(&junk);
        let _ = engine.search(&junk);
        let shard = engine.shard_mut(h).unwrap();
        let _ = shard.upsert(&junk);
        let _ = shard.remove(&junk);

        // Mutate one byte of a valid request: refused or answered, never a panic.
        let mut mutated = valid_request.clone();
        let at = rng.below(mutated.len());
        mutated[at] = rng.bytes(1)[0];
        let _ = engine.search(&mutated);
    }

    // Junk that happened to parse could have changed the shard; reload and
    // confirm a refused load leaves it intact.
    engine.shard_mut(h).unwrap().load(&base).unwrap();
    let mut bad = base.clone();
    // One item in the middle with half a location (latitude set, longitude unknown).
    bad[RECORD_LEN * 8 - 8..RECORD_LEN * 8 - 4].copy_from_slice(&0i32.to_le_bytes());
    assert!(engine.shard_mut(h).unwrap().load(&bad).is_err());
    assert_eq!(engine.search(&valid_request).unwrap(), before);
}

#[test]
fn oversized_counts_are_refused_before_allocation() {
    // Claims 2^32 - 1 exclusions in a tiny buffer.
    let mut req = RequestSpec::new(10, [0; DIMS], vec![1]).encode().unwrap();
    req[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(Request::parse(&req).is_err());
    // Claims 65535 shards.
    let mut req = RequestSpec::new(10, [0; DIMS], vec![1]).encode().unwrap();
    req[6..8].copy_from_slice(&u16::MAX.to_le_bytes());
    assert!(Request::parse(&req).is_err());
}
