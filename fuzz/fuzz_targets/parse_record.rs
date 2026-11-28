//! Fuzz `CMR2` batch and single-record wire parsing: never panics, and every
//! accepted batch re-encodes to the exact input bytes.

#![no_main]

use compatmips::wire::{decode_batch, encode_batch};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok((schema, records)) = decode_batch(data) {
        let reencoded = encode_batch(schema, &records).expect("decoded batch must re-encode");
        assert_eq!(
            reencoded.as_slice(),
            data,
            "canonical CMR2 round-trip must preserve exact bytes"
        );
    }
});
