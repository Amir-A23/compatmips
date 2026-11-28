//! # compatmips: a K-MIPS reciprocal recommender calculation engine
//!
//! Given a viewer and a pool of items that can each be matched with the viewer
//! (people on a two-sided platform, jobs and candidates, mentors and
//! mentees), compatmips returns the best `k` items by inner product
//! (`dot(query, item)`), after two-sided hard filters and a two-sided
//! conflict rule. It is exact: every item in the searched shards is scored.
//!
//! It holds no matching rules. You build each item's int8 candidate vector
//! and the viewer's int16 query vector (see `docs/technique.md` for how to turn
//! a pairwise compatibility formula into such a pair). The engine only:
//!
//! 1. computes `dot(item, query)` over `DIMS` lanes (SIMD in WebAssembly);
//! 2. applies the conflict rule: a trait one side refuses that the other has
//!    lowers the score by a penalty, or drops the item;
//! 3. applies the reciprocal hard filters: groups each side accepts, ranges on
//!    four numeric attributes, distance;
//! 4. keeps a top-`k` per shard, filling from the first shard listed.
//!
//! Inputs are untrusted bytes: every length, range and reserved field is
//! checked, nothing panics on bad input, and `unsafe` is limited to the SIMD
//! loads in [`dot`] and the `no_mangle` exports in `ffi`.
//!
//! ```
//! use compatmips::record::{DIMS, RecordSpec};
//! use compatmips::{Engine, RequestSpec};
//!
//! let mut engine = Engine::new();
//! let shard = engine.create_shard().unwrap();
//! let mut dims = [0i8; DIMS];
//! dims[0] = 100;
//! let records: Vec<u8> = [RecordSpec::new([1; 16], dims), RecordSpec::new([2; 16], [0; DIMS])]
//!     .iter()
//!     .flat_map(|r| r.encode())
//!     .collect();
//! engine.shard_mut(shard).unwrap().load(&records).unwrap();
//!
//! let mut query = [0i16; DIMS];
//! query[0] = 2;
//! let hits = engine.search(&RequestSpec::new(1, query, vec![shard]).encode().unwrap()).unwrap();
//! assert_eq!(hits[0].id, [1; 16]);
//! assert_eq!(hits[0].score, 200);
//! ```

pub mod dot;
pub mod engine;
mod error;
pub mod filter;
pub mod query;
pub mod record;
pub mod shard;
pub mod topk;
mod wire;

#[cfg(target_arch = "wasm32")]
#[doc(hidden)]
pub mod ffi;

pub use engine::Engine;
pub use error::Error;
pub use query::{Request, RequestSpec};
pub use record::{Id, RecordSpec};
pub use topk::Hit;
