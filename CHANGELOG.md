# Changelog

All notable changes to `compatmips` are documented in this file.

## [0.2.0] - 2026-11-29

### Changed

- The licence changed from GPL-3.0-only to Apache-2.0.

### Breaking changes

- A runtime `Schema` replaces the compile-time `dims*` features. Vector width (`32..=256` in steps of 32), set-gate count (`0..=4`), span slot count (`0..=16`) and geographic support are configured per shard. The Cargo features `dims32`, `dims64` and `dims256` are removed.
- `Schema` and `ConflictRule` keep their fields private and are built only through validating constructors (`Schema::new`, `ConflictRule::new`, `ConflictRule::exclude`, `ConflictRule::penalize`), so an invalid value cannot exist. Fields are read through accessors such as `schema.dims()` and `rule.penalty()`. `ConflictRule::penalty(has, rejects, penalty)` is renamed `ConflictRule::penalize`, and `Schema::validate` and `ConflictRule::validate` are removed.
- The Rust API is typed: `Engine::search(&Query)`, `Engine::search_with_stats(&Query)`, `Engine::explain(&Query, shard, &id)` and `Shard::{load, extend, upsert, remove, get}` take Rust values. Binary serialization lives in `compatmips::wire` (`CMR2` record batches and `CMQ2` queries).
- `Shard::new` and `Shard::with_seed` return a `Shard` rather than a `Result`, `Engine::create_shard` fails only with `TooManyShards`, and `wire::encode_schema` returns nothing.
- `Schema::record_wire_len` moved to `wire::record_len`.
- `Engine::swap_shard` requires both shards to have the same schema and returns `SchemaMismatch` otherwise, so a live handle never changes shape.
- The FFI is handle based (`ABI_VERSION = 2`): `CompatMips.create` holds an explicit engine handle (`cm_engine_create` / `cm_engine_drop`) seeded with a 128-bit key.
- The JavaScript SDK rejects every unknown key on schemas, records, gates, spans, locations, conflict rules, queries and options, and requires real booleans for `geo`, `missingPasses` and `missingGeoPasses`. A misspelled filter such as `radiusKm` now throws instead of being ignored. The aliases `ranges`, `unknownPasses`, `locationUnknownPasses`, query `geo` and record `location` are removed, and giving both spellings of one value (`lo` and `min`, `gates` and the `groups` shorthand) throws.
- `countWasmSimdDotOps` moved from `js/compatmips.mjs` to `js/wasm-inspect.mjs`, which is not part of the runtime package.
- Internal modules (`dot`, `filter`, `handles`, `hash`, `topk`, `shard`, `engine`) are private; public types are re-exported from the crate root.

### Added

- Two-sided constraint primitives:
  - Up to four conjunctive `Gate`s, so independent group conditions (such as role, gender preference and language) must all hold.
  - Up to sixteen closed-interval `Span`s, with `lo <= hi` enforced by construction and a missing value represented as `None`, covering scalar ranges, one-sided bounds, two-way point-in-range pairs and window overlaps.
  - Two-way geographic distance (`Geo.max_radius_m`), enforcing both the viewer's search radius and the item's travel or service radius.
  - A split `ConflictRule` with separate exclusion and penalty masks.
- `ConflictRule::evaluate` and `ConflictOutcome`, the conflict result that search and `explain` share.
- `ShardMode::Priority` (fill from each shard in turn) and `ShardMode::Global` (a true top-`k` merge), both with first-shard-wins de-duplication.
- Engine-managed exclusion sets alongside inline exclusions, and reusable `encodeExclusions` buffers in JavaScript.
- `Engine::swap_shard` (`swapShard` in JavaScript) for replacing a live shard after streaming into a staging shard.
- `Shard::get`, `Engine::search_with_stats` and `Engine::explain`.
- An `x86_64` SSE2 kernel, TypeScript declarations (`js/compatmips.d.ts`) and multi-domain examples (`examples/domains.mjs`).
- `ErrorCode` in the JavaScript SDK, with a `Trapped` code: after a WebAssembly trap (a Rust panic), the instance refuses further calls and reports `trapped`, because its state may be mid-update.
- A cross-language wire fixture (`tests/fixtures/wire-golden.json`): `tests/golden.rs` and `js/test.mjs` encode the same inputs and must produce its exact bytes.
- Documentation of the rule that a radius without a viewer location matches no item.

### Internal

- Each wire format has one decoder. `CMQ2` queries are parsed once into a borrowed `QueryView`, which both `wire::decode_query` and the WebAssembly search path use; the 14-argument query builder is gone, and a query is validated once. Record bodies are decoded by one scratch-buffer reader.
- Every batch mutation (typed or wire) goes through one insertion path. `upsert` validates in a first pass and applies in a second without cloning records.
- Shard columns share one `Strided` column type, every `Columns` method destructures the struct so a new column cannot be missed, and one function maps a record onto columns. Column lengths are checked after every batch mutation in release builds too.
- `explain` and the scan use the same filter and conflict checks.
- Engines, shards and exclusion sets share one handle allocator.
- Hash tables use `core::hash::SipHasher` (SipHash-2-4) with per-table keys instead of a separate implementation, still checked against the published test vectors.
- The engine's scan is the only place that picks a fixed-width dot product.
- Fallbacks such as `.get(..n).unwrap_or(&[])` were replaced by indexing that panics if its invariant is broken.

### Fixed

- The JavaScript SDK no longer wraps or coerces out-of-range numbers, wrong vector lengths, inverted spans, unknown conflict modes or non-16-byte ids.
- `examples/fit-and-search.mjs` no longer overflows the call stack on large profile counts.

## [0.1.0] - Initial release

- An exact K-MIPS engine with a fixed 128-lane default (compile-time `dims32` / `dims64` / `dims256` features), one group mask, four `i32` attributes, a haversine radius filter and WebAssembly `simd128` support.
