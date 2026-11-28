//! Any 176-byte (at 128 lanes) input either fails to parse or round-trips
//! exactly: parsing never panics and never changes a valid record.

#![no_main]

use compatmips::record::{RECORD_LEN, RecordSpec, parse};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some(rec) = data.first_chunk::<RECORD_LEN>() else {
        return;
    };
    if let Ok(p) = parse(rec) {
        let spec = RecordSpec {
            id: p.id,
            dims: p.row.dims,
            groups: p.meta.groups,
            accepts: p.meta.accepts,
            has: p.conflict.has,
            rejects: p.conflict.rejects,
            attrs: p.meta.attrs,
            location: p.meta.has_location().then_some((p.meta.lat, p.meta.lng)),
        };
        assert_eq!(
            &spec.encode(),
            rec,
            "a valid record must re-encode to the same bytes"
        );
    }
});
