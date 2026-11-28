//! Cross-language wire fixture.
//!
//! Encodes a fixed record batch and query and compares the bytes with
//! `tests/fixtures/wire-golden.json`. `js/test.mjs` builds the same inputs
//! through the JavaScript SDK and must produce the same bytes, so a change to
//! the wire layout in either language fails one of the two suites.
//!
//! Regenerate the fixture after an intended layout change with
//! `COMPATMIPS_BLESS=1 cargo test --test golden`.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, missing_docs)]

use std::fmt::Write as _;

use compatmips::wire::{decode_batch, decode_query, encode_batch, encode_query};
use compatmips::{
    Conflict, ConflictRule, Gate, Geo, Query, Record, ScanOrder, Schema, ShardMode, Span,
    SpanFilter,
};

/// The committed fixture, compiled in so the test also runs under WASI, where
/// wasmtime gives the test no access to host files.
const FIXTURE_JSON: &str = include_str!("fixtures/wire-golden.json");

/// Where bless mode writes a regenerated fixture (native runs only).
const FIXTURE_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/wire-golden.json"
);

fn schema() -> Schema {
    Schema::new(32, 2, 3, true).unwrap()
}

/// Id `01 02 .. 10`, the UUID `01020304-0506-0708-090a-0b0c0d0e0f10`.
fn ascending_id() -> [u8; 16] {
    core::array::from_fn(|i| u8::try_from(i + 1).unwrap())
}

fn records() -> Vec<Record> {
    let s = schema();
    let mut a = Record::for_schema(
        s,
        ascending_id(),
        (0..32).map(|i| i8::try_from(i - 16).unwrap()).collect(),
    );
    a.conflict = Conflict {
        has: 0b1010,
        rejects: 1 << 40,
    };
    a.gates[0] = Gate {
        groups: 1,
        accepts: 6,
    };
    a.spans = vec![
        Some(Span::new(100, 200).unwrap()),
        None,
        Some(Span::exact(-5)),
    ];
    a.geo = Geo::new(315_000, 10_169_000, 2_500);

    let mut b = Record::for_schema(
        s,
        [0xff; 16],
        (0..32)
            .map(|i| i8::try_from(i * 7 % 256 - 128).unwrap())
            .collect(),
    );
    b.spans = vec![None, Some(Span::ALL), Some(Span::exact(7))];
    vec![a, b]
}

fn query() -> Query {
    let s = schema();
    let mut q = Query::new(
        s,
        25,
        (0..32)
            .map(|i| i16::try_from(i * 1_000 - 16_000).unwrap())
            .collect(),
        vec![3, 1],
    );
    q.shard_mode = ShardMode::Global;
    q.scan_order = ScanOrder::FilterFirst;
    q.gates[0] = Gate {
        groups: 2,
        accepts: 1,
    };
    q.spans = vec![
        SpanFilter::optional(Span::new(150, 160).unwrap()),
        SpanFilter::OPEN,
        SpanFilter::required(Span::new(-10, 10).unwrap()),
    ];
    q.conflict = ConflictRule::new(1, 2, 0xff, 0xff00, 500).unwrap();
    q.location = Some((315_500, 10_169_000));
    q.radius_m = 5_000;
    q.missing_geo_passes = true;
    q.exclude_set = Some(9);
    q.exclude_ids = vec![[0xff; 16], ascending_id()];
    q
}

fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut s, b| {
            write!(s, "{b:02x}").unwrap();
            s
        })
}

/// The value of `"key": "<hex>"` in the fixture (a flat JSON object).
fn fixture_field<'a>(json: &'a str, key: &str) -> &'a str {
    let tag = format!("\"{key}\": \"");
    let start = json.find(&tag).unwrap() + tag.len();
    let len = json[start..].find('"').unwrap();
    &json[start..start + len]
}

#[test]
fn rust_encoding_matches_the_shared_fixture() {
    let batch = encode_batch(schema(), &records()).unwrap();
    let query_bytes = encode_query(&query()).unwrap();

    // The bytes decode back to the inputs (with exclusions sorted).
    assert_eq!(decode_batch(&batch).unwrap(), (schema(), records()));
    let mut expected = query();
    expected.exclude_ids.sort_unstable();
    assert_eq!(decode_query(&query_bytes).unwrap(), expected);

    if std::env::var_os("COMPATMIPS_BLESS").is_some() {
        let json = format!(
            "{{\n  \"note\": \"Bytes encoded by tests/golden.rs. js/test.mjs encodes the same inputs and must match. Regenerate with COMPATMIPS_BLESS=1 cargo test --test golden.\",\n  \"batch\": \"{}\",\n  \"query\": \"{}\"\n}}\n",
            hex(&batch),
            hex(&query_bytes)
        );
        std::fs::write(FIXTURE_PATH, json).unwrap();
        // The compiled-in copy is now stale; run the test again to check the new file.
        return;
    }

    assert_eq!(
        hex(&batch),
        fixture_field(FIXTURE_JSON, "batch"),
        "CMR2 bytes changed"
    );
    assert_eq!(
        hex(&query_bytes),
        fixture_field(FIXTURE_JSON, "query"),
        "CMQ2 bytes changed"
    );
}
