//! # compatmips: an exact K-MIPS reciprocal retrieval engine
//!
//! `compatmips` retrieves the top-`k` highest-scoring items for a query by exact
//! inner product (`dot(item, query)`), subject to two-sided eligibility rules
//! and a non-linear boolean conflict rule.
//!
//! Every rule belongs to one of three operations:
//! 1. Smooth compatibility (`dims`): `32..=256` `i8 × i16` vector lanes
//!    computed in 32-lane SIMD blocks (`wasm32` `simd128` and `x86_64` `sse2`).
//! 2. Boolean trait conflicts ([`Conflict`], [`ConflictRule`]): 64-bit
//!    `(has, rejects)` masks with independent exclusion and penalty masks.
//! 3. Two-sided hard eligibility ([`Gate`], [`Span`], [`Geo`]): conjunctive
//!    categorical set gates, closed-interval / scalar span overlap, and
//!    two-sided great-circle distance.
//!
//! ```
//! use compatmips::{Engine, Gate, Query, Record, Schema, Span, SpanFilter};
//!
//! let schema = Schema::new(32, 1, 2, false).unwrap();
//! let mut engine = Engine::with_seed(42);
//! let shard = engine.create_shard(schema).unwrap();
//!
//! let mut alice = Record::for_schema(schema, [1; 16], vec![10; 32]);
//! alice.gates[0] = Gate { groups: 0b01, accepts: 0b10 };
//! alice.spans[0] = Some(Span::exact(1_200));          // rent
//! alice.spans[1] = Some(Span::new(25, 35).unwrap());  // accepted age range
//!
//! engine.shard_mut(shard).unwrap().load(&[alice]).unwrap();
//!
//! let mut q = Query::new(schema, 10, vec![2; 32], vec![shard]);
//! q.gates[0] = Gate { groups: 0b10, accepts: 0b01 };
//! q.spans[0] = SpanFilter::required(Span::at_most(1_500)); // budget <= 1500
//! q.spans[1] = SpanFilter::required(Span::exact(28));      // viewer age = 28
//!
//! let hits = engine.search(&q).unwrap();
//! assert_eq!(hits.len(), 1);
//! assert_eq!(hits[0].score, 640);
//! ```

mod dot;
mod engine;
mod error;
mod filter;
mod handles;
mod hash;
mod schema;
mod shard;
mod topk;

pub mod wire;

#[doc(hidden)]
pub mod ffi;

pub use dot::dot_reference;
pub use engine::{
    Engine, Explanation, MAX_EXCLUSION_SETS, MAX_EXCLUSIONS, MAX_K, MAX_LIVE_SHARDS,
    MAX_SHARDS_PER_QUERY, Query, ScanOrder, SearchStats, ShardMode,
};
pub use error::Error;
pub use filter::haversine_km;
pub use schema::{
    BLOCK_LANES, Conflict, ConflictOutcome, ConflictRule, DEFAULT_DIMS, DEFAULT_GATES,
    DEFAULT_SPANS, Gate, Geo, ID_LEN, Id, MAX_DIMS, MAX_GATES, MAX_LAT, MAX_LNG, MAX_SPANS,
    MIN_DIMS, Record, RecordRef, Schema, Span, SpanFilter, coordinates_valid,
};
pub use shard::{MAX_RECORDS, Shard};
pub use topk::Hit;
