# compatmips

`compatmips` is an exact K-MIPS (top-k maximum inner product search) retrieval engine for reciprocal recommender systems. Given a querying party and one or more shards of candidate items, it evaluates exact inner products and two-sided eligibility rules, returning the top `k` items ordered deterministically by `(score DESC, id ASC)`.

The library is written in Rust with zero runtime dependencies and compiles to a native Rust library (`x86_64` SSE2 and portable scalar) or to a standalone WebAssembly module (about 110 KB with `simd128`).

## Overview

Reciprocal recommenders match two parties who must each be acceptable to the other, for example housemates, candidates and employers, or mentors and mentees. `compatmips` handles the retrieval stage of that pipeline:

1. The application encodes each item as an `int8` vector and each query as an `int16` vector so that `dot(query, item)` approximates the smooth terms of its pairwise compatibility function.
2. `compatmips` evaluates every item in the queried shards against two-sided eligibility constraints and boolean conflict rules, returning a top-`k` shortlist.
3. The application rescores that shortlist with its full domain scoring function.

The mathematical derivation for turning a pairwise compatibility function into candidate and query vectors is covered in [docs/technique.md](docs/technique.md), and internal design details are documented in [ARCHITECTURE.md](ARCHITECTURE.md).

## Features

* Exact, deterministic search. Every item in the queried shards is evaluated, and ties break by ascending 16-byte item ID.
* Runtime per-shard schemas. `Schema::new(dims, gates, spans, geo)` sets the vector width (`32..=256` lanes in steps of 32), the number of set gates (`0..=4`) and span slots (`0..=16`), and geographic support, with no compile-time feature flags. Unused columns allocate zero bytes.
* Two-sided eligibility and conflict primitives:
  * Gates (`0..=4`): conjunctive `(groups, accepts)` 32-bit masks checked in both directions. Every gate must pass (for example market side and spoken language).
  * Spans (`0..=16`): closed `i32` intervals `[lo, hi]` that cover scalar ranges, one-sided bounds, two-way point-in-range pairs and date or band overlaps through `a.lo <= b.hi && b.lo <= a.hi`. A missing value is `None`, not a reserved number.
  * Two-way distance (`Geo`): a bounding-box pre-check followed by great-circle (haversine) distance, enforcing both the viewer's search radius and the item's optional travel or service radius. A query with a radius but no location matches no item.
  * Split conflict masks (`ConflictRule`): 64-bit `(has, rejects)` trait masks with hard exclusions (`exclude_mask`) and a flat demotion (`penalty_mask` and `penalty`) in the same query.
* Tiered and global multi-shard search. `ShardMode::Priority` fills from the first shard before consulting the next; `ShardMode::Global` merges a true top `k` across shards.
* Stateful and inline exclusions. Session blocklists can live inside the engine as exclusion sets, which avoids copying them across WebAssembly memory on every query, alongside inline per-query exclusions.
* All-or-nothing mutations and atomic reloads. `load`, `extend` and `upsert` validate a whole batch before committing, and `swap_shard` swaps a filled staging shard into a live handle with the same schema.
* Diagnostics. `get` returns stored records, `search_with_stats` collects per-stage counters, and `explain` reports why one item matched or missed, using the same checks as the search.
* A strict JavaScript SDK. Unknown keys, out-of-range numbers, wrong vector lengths and non-boolean flags throw a `CompatMipsError` instead of being ignored or coerced.

## Getting Started

### Prerequisites

* Rust 1.88 or later.
* For WebAssembly builds: `rustup target add wasm32-unknown-unknown`.
* For JavaScript tests, benchmarks, and examples: Node.js 20 or later.

### Building

```bash
# Native Rust library
cargo build --release

# WebAssembly module (target/wasm32-unknown-unknown/release/compatmips.wasm)
cargo build --release --target wasm32-unknown-unknown
```

## Usage

### JavaScript / WebAssembly

```js
import { CompatMips } from "./js/compatmips.mjs";

const engine = await CompatMips.create(wasmBytes);
const schema = { dims: 128, gates: 2, spans: 4, geo: true };
const shard = engine.createShard(schema);

engine.load(shard, items);

const hits = engine.search({
  k: 200,
  query,                         // Int16Array or number[], length 128
  shards: [shard],
  shardMode: "priority",         // "priority" (tiered) or "global" (merged)
  gates: [
    { groups: 0b01, accepts: 0b10 }, // Gate 0: role / market side
    { groups: 0b01, accepts: 0b01 }, // Gate 1: shared language
  ],
  spans: [
    { max: 1500 },               // Slot 0: item rent <= 1500
    [160, 190],                  // Slot 1: lease window overlaps [160, 190]
    [25, 35],                    // Slot 2: item age in [25, 35]
    28,                          // Slot 3: viewer age 28 in item's accepted range
  ],
  conflict: {
    has: 0n,
    rejects: 0b11n,
    excludeMask: 0b01n,          // Bit 0 clash drops the item
    penaltyMask: 0b10n,          // Bit 1 clash subtracts penalty
    penalty: 500,
  },
  location: [315_000, 10_169_000],
  radiusM: 5_000,
  exclude: [viewerId],
});

// Inspect why a specific item matched or missed:
const report = engine.explain(shard, candidateId, { k: 1, query, shards: [shard] });
```

TypeScript declarations are included at [js/compatmips.d.ts](js/compatmips.d.ts). The SDK rejects any key the declarations do not list, so a misspelled filter such as `radiusKm` throws rather than silently widening the results.

### Native Rust

```rust
use compatmips::{
    ConflictRule, Engine, Gate, Geo, Query, Record, Schema, ShardMode, Span, SpanFilter,
};

let schema = Schema::new(128, 2, 2, true)?;
let mut engine = Engine::new();
let shard = engine.create_shard(schema)?;

let mut rec = Record::for_schema(schema, [1; 16], vec![10; 128]);
rec.gates[0] = Gate { groups: 0b01, accepts: 0b10 };
rec.spans[0] = Some(Span::exact(1_200));
rec.spans[1] = Some(Span::new(25, 35).unwrap());
rec.geo = Geo::new(315_000, 10_169_000, 15_000);
engine.shard_mut(shard)?.load(&[rec])?;

let mut query = Query::new(schema, 50, vec![2; 128], vec![shard]);
query.shard_mode = ShardMode::Global;
query.gates[0] = Gate { groups: 0b10, accepts: 0b01 };
query.spans[0] = SpanFilter::required(Span::at_most(1_500));
query.spans[1] = SpanFilter::required(Span::exact(28));
query.conflict = ConflictRule::penalize(0, 0b01, 100)?;
query.location = Some((315_500, 10_169_000));
query.radius_m = 10_000;

let hits = engine.search(&query)?;
```

## Schema and Wire Format

Each shard is created with a `Schema` (`Schema::new(dims, gates, spans, geo)`). Binary payloads (`CMR2` record batches and `CMQ2` queries, implemented in [src/wire.rs](src/wire.rs)) carry a 4-byte magic and an 8-byte `Schema` header so version or width mismatches are rejected immediately.

Under `Schema::DEFAULT` (`dims = 128, gates = 1, spans = 4, geo = true`), a serialized record body is `212` bytes:

| Field | Wire Type | Description |
|---|---|---|
| `id` | `16` bytes | Item identifier (compared in unsigned byte order). |
| `dims` | `i8 × dims` | Candidate vector (`32..=256` lanes). |
| `has`, `rejects` | `u64 × 2` | Item traits and refused counterpart traits. |
| `gates` | `(u32, u32) × gates` | Per-gate `(groups, accepts)` masks. |
| `spans` | `(i32, i32) × spans` | Closed `[lo, hi]` intervals (`(1, 0)` encodes `None`). |
| `geo` | `i32, i32, u32` | `lat`, `lng` (`1e-5` deg) and `max_radius_m` (omitted when `!geo`). |

## Performance

Measured with `node js/bench.mjs` (WebAssembly `simd128` build, single thread, Node.js 24, `Schema::DEFAULT` with 128 lanes, `k = 100`, randomized data):

| Items | Chunked load | No filters | Two-way gate | Spans + 5 km radius | Split conflict |
|---|---|---|---|---|---|
| 100,000 | ~19 ms | ~0.61 ms | ~0.68 ms | ~0.99 ms | ~0.64 ms |
| 1,000,000 | ~205 ms | ~5.55 ms | ~5.84 ms | ~9.95 ms | ~5.56 ms |

## Documentation and Examples

* [docs/technique.md](docs/technique.md): deriving query and candidate vectors, lane budgeting, 1-slot vs. 2-slot span modeling, quantization, and measuring recall.
* [ARCHITECTURE.md](ARCHITECTURE.md): four-layer module layout, memory/reload trade-offs, and versioning policy.
* [CHANGELOG.md](CHANGELOG.md): release history and `v0.2.0` migration notes.
* [examples/domains.mjs](examples/domains.mjs): housemates, jobs/candidates, and mentoring models.
* [examples/fit-and-search.mjs](examples/fit-and-search.mjs): ridge-regression surrogate fitting and Recall@20 evaluation on synthetic profiles.

## Testing

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo build --release --target wasm32-unknown-unknown
node --test js/test.mjs
node examples/domains.mjs
node examples/fit-and-search.mjs 5000
```

The test suite includes:
* Unit tests per module, including the SipHash-2-4 test vectors for the keyed hash tables and a check that the search and `explain` filter paths agree.
* Differential tests ([tests/differential.rs](tests/differential.rs)) comparing typed, wire and `explain` results with a brute-force reference implementation ([tests/common/mod.rs](tests/common/mod.rs)) across randomized schemas, shard modes and scan orders. `js/test.mjs` does the same for the WebAssembly build against a JavaScript reference.
* Property-based tests ([tests/properties.rs](tests/properties.rs)) for wire round trips, span edge cases, equivalence with a B-tree model under random mutations, and arbitrary byte inputs.
* A cross-language fixture ([tests/fixtures/wire-golden.json](tests/fixtures/wire-golden.json)): [tests/golden.rs](tests/golden.rs) and `js/test.mjs` encode the same record batch and query and must produce its exact bytes.
* Robustness tests ([tests/robustness.rs](tests/robustness.rs)) and `libFuzzer` targets ([fuzz/](fuzz/)) over `CMR2` batches, `CMQ2` queries and FFI operation sequences.

`unsafe` code is denied crate-wide except for the 128-bit SIMD loads/intrinsics in [src/dot.rs](src/dot.rs) (`wasm32` `simd128` and `x86_64` `sse2`) and `#[unsafe(no_mangle)]` exports in [src/ffi.rs](src/ffi.rs). CI runs native tests, Miri (`x86_64`), `wasm32-wasip1` under Wasmtime, Node.js WebAssembly tests, and fuzzing.

## Memory and Concurrency

* Locking. `Engine` has no internal locks. In Rust, `search` takes `&Engine` and mutations take `&mut Engine`; wrap `Engine` in `std::sync::RwLock` for concurrent reads from several threads.
* Reloads. Use `loadChunked` into a staging shard followed by `swapShard(live, staging)` (`Engine::swap_shard` in Rust) to replace data atomically without holding a full-shard wire buffer in memory.
* WebAssembly hosting. Linear memory never shrinks once grown. `compatmips` suits stateful workers or services where shards stay resident across many queries; loading large shards on every request inside memory-limited serverless isolates (for example 150 MB edge functions) is only practical for small datasets.
* Panics. Release builds abort on panic, which traps the WebAssembly instance. The SDK then reports `trapped` and refuses further calls with `ErrorCode.Trapped`, so create a new `CompatMips` instance.
* Hash seeding. Internal id hash tables use keyed SipHash-2-4. Native `Engine::new()` seeds from the OS `RandomState`; bare `wasm32-unknown-unknown` needs an explicit seed, which `CompatMips.create` supplies (128 bits from `crypto.getRandomValues`).

## Limits

| Parameter | Limit |
|---|---|
| Vector width (`dims`) | `32..=256` (multiple of 32) |
| Set gates (`gates`) | `0..=4` |
| Span slots (`spans`) | `0..=16` |
| Items per shard | `4,000,000` |
| Live shards / exclusion sets | `4,096` each (`64` shards per query) |
| Live engines (FFI) | `256` |
| `k` | `1..=1,000` |
| Excluded IDs | `2,000,000` |
| FFI input buffer per call | `256 MiB` |

## License

Copyright 2026 Amir.

`compatmips` is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for the full text.

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied, including, without limitation, any warranties or conditions of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A PARTICULAR PURPOSE. You are solely responsible for determining the appropriateness of using or redistributing the software and assume any risks associated with doing so. See Section 7 (Disclaimer of Warranty) and Section 8 (Limitation of Liability) of the License, and the License for the specific language governing permissions and limitations.
