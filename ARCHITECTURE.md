# Architecture

`compatmips` is an in-memory retrieval engine for reciprocal recommender systems. Given a query party and one or more shards of candidate items, it evaluates exact inner products and two-sided eligibility rules and returns the top `k` items ordered by `(score DESC, id ASC)`.

## Division of responsibility

Reciprocal compatibility models mix smooth preferences, boolean deal-breakers and hard eligibility rules. Each kind of rule has one mechanism.

1. Smooth and additive terms (`dot`). Trait similarity, shared needs and per-category asymmetric friction (`habit × sensitivity`) expand into an inner product over `dims` lanes (`32..=256`, in steps of 32). Candidates store `i8` lanes, queries supply `i16` lanes, and products accumulate in `i32`. Because `|c| <= 128` and `|q| <= 32768`, 256 lanes sum to at most `2^30`, which cannot overflow `i32`.
2. Boolean clashes (`Conflict` and `ConflictRule`). A rule such as "if any of these traits clash, exclude the item or subtract one flat penalty" is not a sum of per-lane products. Each item stores `(has: u64, rejects: u64)`. A query computes `clash = (item.has & query.rejects) | (query.has & item.rejects)` and applies two masks: `exclude_mask` drops the item, and `penalty_mask` subtracts `penalty` once.
3. Two-sided eligibility (`Gate`, `Span`, `Geo`).
   - Gates (`0..=4`) are `(groups: u32, accepts: u32)` masks checked in both directions. Every gate must pass, so independent categories such as market side, gender preference and language each get a gate.
   - Spans (`0..=16`) are closed integer intervals `[lo, hi]`, with `lo <= hi` enforced by the `Span` type. Scalars (`[v, v]`), one-sided bounds (`[MIN, hi]`), two-sided point-in-range pairs and window overlaps all reduce to `a.lo <= b.hi && b.lo <= a.hi`. A missing value is `Option<Span>::None`, so no `i32` value is reserved as a sentinel in the API.
   - Geographic radius (`geo: bool`) stores an optional `(lat, lng, max_radius_m)` in units of `1e-5` degrees. Distance is checked against both the query's `radius_m` and the item's `max_radius_m`, with an integer bounding box ahead of one haversine calculation. An item without a location fails a radius filter unless the query sets `missing_geo_passes`. A query with a radius but no location matches no item, because every distance is unknown; `missing_geo_passes` covers items only.

## Module layout

Modules form a directed acyclic graph, with byte formats at the outer edge.

```
Layer 3 (boundary)    ffi.rs ───► wire.rs
                         │           │
                         ▼           ▼
Layer 2 (engine)      engine.rs ──► shard.rs
                         │           │
                         ▼           ▼
Layer 1 (primitives)  dot.rs     filter.rs     topk.rs
                         │           │           │
                         ▼           ▼           ▼
Layer 0 (foundation)  schema.rs   hash.rs   handles.rs   error.rs
```

- Layer 0. `error` defines the error codes. `hash` keys `core::hash::SipHasher` (SipHash-2-4) per table. `handles` allocates positive `u32` handles for engines, shards and exclusion sets. `schema` holds the validated domain types (`Schema`, `Gate`, `Span`, `Geo`, `Conflict`, `ConflictRule`, `Record`). `Schema`, `Span`, `Geo` and `ConflictRule` can only be built through validating constructors.
- Layer 1. `dot` holds the inner-product kernels (`wasm32` `simd128`, `x86_64` SSE2 and a scalar fallback) over 32-byte aligned `Block`s. `filter` compiles the hard filters; `CompiledFilters::passes` (search) and `CompiledFilters::report` (`explain`) apply the same checks, and a unit test keeps them in agreement. `topk` is a bounded heap with deterministic ties.
- Layer 2. `shard` owns storage. `Columns`, private to `shard.rs`, holds one `Strided` column per field (`blocks`, `conflicts`, `gates`, `spans`, `geos`, `ids`), each with a fixed number of entries per item. Every `Columns` method destructures the struct, so adding a column does not compile until each method handles it, and `Columns::write` is the one place that maps a record onto columns. Every batch mutation (`load`, `extend`, `upsert`, typed or wire) reads its input through the `RecordSource` trait and inserts through one function, then checks that all columns hold one row per item. `engine` registers shards and exclusion sets, runs searches and builds explanations.
- Layer 3. `wire` is the only module that reads or writes bytes (`CMR2` record batches, `CMQ2` queries, hits, statistics, explanations). `ffi` exposes a handle-based C ABI, compiled on every target so native tests and fuzzers exercise the same entry points as WebAssembly callers.

## Query pipeline

1. A `QueryView` is a borrowed query. `Query::view` builds one from a typed query (sorting inline exclusions), and `wire::decode_query_view` builds one from `CMQ2` bytes into stack storage. There is one `CMQ2` decoder; `wire::decode_query` copies its view into an owned `Query`.
2. `PreparedQuery::new` validates the view once (`QueryView::validate`), then compiles the vector weights and hard filters.
3. `Engine::execute` scans each shard with either `DotFirst` (score, then filter items above the running floor) or `FilterFirst` (filter, then score). `ScanOrder::Auto` probes 32 strided items to choose. The scan is the only place that picks a fixed-width dot product (1, 2, 4 or 8 blocks). `Engine::explain_prepared` evaluates one item with the same filter and conflict checks and records each result.

## Adding a rule or field

A new primitive appears at these boundaries, each in plain code:

1. The domain type in `schema.rs` (and `Record` / `RecordRef` for item fields).
2. A column in `Columns` and its line in `Columns::write` (the compiler flags the other methods).
3. The query side in `filter.rs`, in both `passes` and `report`.
4. The byte layout in `wire.rs` (`RecordScratch::read`, `encode_record_body`, the `CMQ2` header).
5. `js/compatmips.mjs` and `js/compatmips.d.ts`, including the allowed-key sets.
6. The reference implementations in `tests/common/mod.rs` and `js/test.mjs`, and the fixture (`COMPATMIPS_BLESS=1 cargo test --test golden`).

The differential and property tests compare the engine with the reference implementations, and the golden fixture catches any byte-layout difference between Rust and JavaScript.

## Memory, reloads and concurrency

- Struct-of-arrays locality. During `DotFirst` scans, only the `blocks` column is read for items whose inner product falls below the running score floor. Unused schema features allocate zero bytes.
- Reload strategies:
  - `Shard::load` builds a replacement column set and swaps it in (about twice the shard's memory during the call, plus the input buffer).
  - `Shard::clear`, `Shard::reserve` and `Shard::extend` (`loadChunked` in JavaScript) stream chunks in place (about one shard's memory; the shard is emptied if a chunk fails).
  - `Engine::swap_shard(live, staging)` swaps in a staging shard filled by chunked `extend` (about twice the shard's memory, without a full-shard wire buffer, and `live` is untouched on error). Both shards must share a schema.
- WebAssembly linear memory. Pages added by `memory.grow` are never returned to the host. `releaseBuffers()` frees Rust heap capacity inside linear memory for reuse, not host memory.
- Panics. Release builds abort on panic, which traps a WebAssembly instance and can leave its state mid-update. The JavaScript SDK then marks the instance trapped and refuses further calls, so the caller creates a new one. Indexing in the engine panics, rather than falling back, when an internal invariant is broken.
- Synchronization. `Engine` does no internal locking. Searches take `&Engine` and mutations take `&mut Engine`; multi-threaded native services can wrap `Engine` in `std::sync::RwLock`. FFI state is thread-local.

## Versioning

Three version numbers move independently:

1. The crate and npm package version (`Cargo.toml`, `package.json`) follows Cargo semantic versioning (`0.2.x` for compatible fixes, `0.3.0` or `1.0.0` for breaking Rust or JavaScript API changes).
2. The wire magics (`CMR2`, `CMQ2` in `src/wire.rs`) change only when the binary layout of record batches or queries changes incompatibly. Every payload starts with its 4-byte magic and an 8-byte schema descriptor.
3. The FFI `ABI_VERSION` (`src/ffi.rs`, `js/compatmips.mjs`) changes when exported `cm_*` signatures or buffer conventions change. `CompatMips.create` checks `cm_abi_version() === ABI_VERSION` when it instantiates the module.
