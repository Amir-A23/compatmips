# compatmips

compatmips is a K-MIPS (top-k maximum inner product search) calculation engine
for reciprocal recommender systems. It returns the `k` highest-scoring items for
a query by exact inner product, subject to eligibility rules that are evaluated
in both directions.

The engine is written in Rust with no runtime dependencies and compiles to a native
library or to a WebAssembly module of approximately 60 KB.

This project was spun out off a more specialized implement for a private application, it does work fine on webassembly hooks like supabase for example.

## Overview

Reciprocal recommenders match two parties who must each be acceptable to the
other, for example tenants and housemates, candidates and employers, or mentors
and mentees. compatmips is designed for the retrieval stage of such systems:

1. The application encodes each item as an 8-bit integer vector and each query
   as a 16-bit integer vector, such that their inner product approximates the
   application's compatibility score.
2. compatmips scans all items in the requested shards, applies the eligibility
   rules, and returns the top `k` items by score.
3. The application rescores the returned shortlist with its full compatibility
   function.

compatmips does not contain matching logic. The method for deriving vectors from
a pairwise compatibility function is described in
[docs/technique.md](docs/technique.md).

## Features

* Exact search. Every item in the requested shards is evaluated; results are
  deterministic, with ties ordered by item id.
* Reciprocal eligibility rules:
  * Group membership and acceptance masks, checked in both directions.
  * Conflict masks, which either apply a score penalty or exclude the item.
  * Inclusive ranges on four integer attributes.
  * Distance from the query location (bounding box followed by haversine).
* Sharding. Items are partitioned into shards (for example by region), and a
  query fills results from shards in the order given.
* Incremental updates through load, upsert and remove operations. Each batch
  is validated in full before it is applied, so a rejected batch leaves the
  shard unchanged. See [Concurrency](#concurrency).
* Configurable vector width of 32, 64, 128 (default) or 256 lanes.
* Validation of all input. Malformed records and requests are rejected with an
  error code; the engine does not panic on invalid input.

## Getting started

### Prerequisites

* Rust 1.88 or later.
* For the WebAssembly build: the `wasm32-unknown-unknown` target.
* For the JavaScript tests, benchmark and example: Node.js 20 or later.

### Building

```bash
# Native library
cargo build --release

# WebAssembly module (target/wasm32-unknown-unknown/release/compatmips.wasm)
rustup target add wasm32-unknown-unknown
cargo build --release --target wasm32-unknown-unknown
```

To select a different vector width, enable one of the `dims32`, `dims64` or
`dims256` features.

## Usage

### JavaScript

```js
import { CompatMips, encodeRecords } from "./js/compatmips.mjs";

const engine = await CompatMips.create(wasmBytes);
const shard = engine.createShard();
engine.load(shard, encodeRecords(items, engine.dims));

const hits = engine.search({
  k: 200,
  query,                       // Int16 values, length engine.dims
  shards: [shard],
  groups: 0b01,                // Groups the querying party belongs to
  accepts: 0b10,               // Groups the querying party accepts
  has: 0b100n,                 // Traits of the querying party
  rejects: 0b001n,             // Traits the querying party does not accept
  conflict: "penalty",
  penalty: 1_000_000_000,
  ranges: [{ min: 0, max: 1200 }],
  location: [315_000, 10_169_000],
  radiusM: 5_000,
  exclude: previouslySeenIds,
});
// hits: [{ id, score }], ordered by descending score.
```

### Rust

```rust
use compatmips::record::RecordSpec;
use compatmips::{Engine, RequestSpec};

let mut engine = Engine::new();
let shard = engine.create_shard()?;
let bytes: Vec<u8> = items.iter().flat_map(RecordSpec::encode).collect();
engine.shard_mut(shard)?.load(&bytes)?;

let mut request = RequestSpec::new(200, query, vec![shard]);
request.accepts = 0b10;
let hits = engine.search(&request.encode()?)?;
```

## Data model

Each item is serialized as a fixed-size record of `16 + DIMS + 48` bytes.

| Field     | Type          | Description                                                   |
|-----------|---------------|---------------------------------------------------------------|
| `id`      | 16 bytes      | Item identifier, for example a UUID.                          |
| `vector`  | `i8 × DIMS`   | Candidate vector.                                             |
| `groups`  | `u32`         | Groups the item belongs to.                                   |
| `accepts` | `u32`         | Groups the item accepts.                                      |
| `has`     | `u64`         | Traits of the item.                                           |
| `rejects` | `u64`         | Traits the item does not accept.                              |
| `attrs`   | `i32 × 4`     | Integer attributes. `i32::MIN` denotes an unknown value.      |
| location  | `i32 × 2`     | Latitude and longitude in units of 1e-5 degrees. `i32::MIN` denotes no location. |

A request contains the query vector, `k`, the list of shards, the querying
party's groups, acceptance mask and traits, the conflict mode, up to four
ranges, an optional radius, and a list of excluded ids.

An item is returned only if all of the following hold:

* `item.groups & query.accepts != 0` and `query.groups & item.accepts != 0`.
* Each attribute lies within its range, or is unknown and the range permits
  unknown values.
* The item is within the radius, if one is given.
* The item is not excluded, and is not removed by the conflict rule.

A conflict exists when `item.has & query.rejects` or `item.rejects & query.has`
is non-zero. The binary formats are specified in [src/record.rs](src/record.rs)
and [src/query.rs](src/query.rs).

## Performance

Measured with `node js/bench.mjs`: WebAssembly build, single thread, Node.js 24,
128 lanes, `k` = 100, randomly generated data. Times are median latency per
query.

| Items     | Load time | No filters | Group filter | Range and 5 km radius | Conflict penalty |
|-----------|-----------|------------|--------------|-----------------------|------------------|
| 100,000   | 10 ms     | 0.57 ms    | 0.62 ms      | 0.47 ms               | 0.58 ms          |
| 1,000,000 | 123 ms    | 5.19 ms    | 5.38 ms      | 4.83 ms               | 5.25 ms          |

Retrieval quality depends on how closely the vectors approximate the
application's scoring function. In the reference example
(`node examples/fit-and-search.mjs`; 20,000 synthetic profiles, fitted model
R² = 0.927), the shortlist contained 96.9% of the true top 20 results at
`k` = 100 and 99.5% at `k` = 200.

## Documentation

* [docs/technique.md](docs/technique.md): deriving query and candidate vectors
  from a pairwise compatibility function, fitting weights, quantization, and
  evaluating recall.
* [examples/fit-and-search.mjs](examples/fit-and-search.mjs): an end-to-end
  example on synthetic data.
* API reference: `cargo doc --open`.

## Testing

```bash
cargo test                                # Unit, differential, property and robustness tests
cargo test --features dims32              # Repeat for dims64 and dims256
cargo clippy --all-targets
cargo build --release --target wasm32-unknown-unknown
node --test js/test.mjs                   # WebAssembly build against a JavaScript reference
cargo +nightly fuzz run engine_ops        # Requires cargo-fuzz; see fuzz/
```

The test suite consists of the following:

* Unit tests for each module.
* Differential tests, which compare each search against a brute-force
  reference implementation over randomized shards, filters, conflict rules,
  ties and exclusions.
* Property-based tests ([tests/properties.rs](tests/properties.rs), using
  proptest), which check encoding round trips, parsing of arbitrary input,
  search results against the reference, tie ordering, and sequences of load,
  upsert and remove operations against a model. Failing cases are shrunk to a
  minimal example, and seeds of past failures are kept in
  `tests/properties.proptest-regressions`.
* Robustness tests, which submit randomized and mutated input to every entry
  point.
* Coverage-guided fuzz targets ([fuzz/](fuzz/), using cargo-fuzz and
  libFuzzer) for record parsing, request parsing and sequences of engine
  operations. A failed operation must leave the engine unchanged. Continuous
  integration runs each target for 60 seconds.

The library is not tested under Miri. Native builds contain no `unsafe` code
(it is denied crate-wide), and the only `unsafe` blocks are the 128-bit loads
in the WebAssembly SIMD path, which Miri does not support. Those loads read
16 bytes from 16-byte halves of a fixed-size 32-byte block, and the WebAssembly
build is tested against a reference implementation in `js/test.mjs`.

## Concurrency

The engine performs no internal synchronization.

* Updates are all-or-nothing, not concurrent. `load`, `upsert` and `remove`
  validate the entire batch before modifying the shard, so a failed call has
  no effect. This is a guarantee about failure, not about isolation from
  concurrent readers.
* In Rust, searches take `&Engine` and updates take `&mut Engine`, so the
  borrow checker prevents a search from running during an update. To serve
  searches from multiple threads while updating, wrap the engine in a
  `std::sync::RwLock`, or build a replacement shard and swap it in.
* In WebAssembly, each module instance is single-threaded and calls cannot
  overlap. To search during a long load, load into a new shard and switch
  queries to it when the load completes.
* The JavaScript `loadChunked` method is not all-or-nothing across chunks. If
  a chunk is rejected, the shard is emptied.

## Limits

| Parameter                 | Limit                     |
|---------------------------|---------------------------|
| Items per shard           | 4,000,000                 |
| Shards                    | 4,096 live; 64 per query  |
| `k`                       | 1 to 1,000                |
| Excluded ids per query    | 2,000,000                 |
| Input size per call       | 256 MiB                   |

Item ids are hashed without a random seed. Ids should be generated by the
application rather than supplied by end users.

## License

Copyright (C) 2026 Amir.

compatmips is licensed under the GNU General Public License, version 3. See
[LICENSE](LICENSE) for the full text.

This program is distributed in the hope that it will be useful, but WITHOUT
ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
