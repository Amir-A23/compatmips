//! Multi-shard registry, exclusion sets, search execution, and candidate explanation.
//!
//! A search runs in three stages:
//! 1. [`QueryView`]: a borrowed query, built by [`Query::view`] or by the
//!    `CMQ2` decoder in `wire.rs`, so there is one representation for both.
//! 2. [`PreparedQuery::new`]: validates the view once, then compiles the
//!    vector weights and hard filters.
//! 3. [`Engine::execute`] / [`Engine::explain_prepared`]: scan shards, or
//!    diagnose one item, with the same per-item filter and conflict checks.

use std::borrow::Cow;

use crate::Error;
use crate::dot::{Weights, dot, dot_fixed};
use crate::filter::{CompiledFilters, DistanceRule};
use crate::handles::HandleMap;
use crate::hash::{IdKey, IdSet, SeededBuildHasher};
use crate::schema::{ConflictRule, Gate, Id, Record, Schema, SpanFilter, coordinates_valid};
use crate::shard::{Row, Shard};
use crate::topk::{Hit, TopK};

/// Maximum live shards in one [`Engine`].
pub const MAX_LIVE_SHARDS: usize = 4_096;
/// Maximum live exclusion sets in one [`Engine`].
pub const MAX_EXCLUSION_SETS: usize = 4_096;
/// Maximum shards referenced in one [`Query`].
pub const MAX_SHARDS_PER_QUERY: usize = 64;
/// Largest `k` accepted in a [`Query`].
pub const MAX_K: u16 = 1_000;
/// Maximum excluded ids in an inline list or an [`Engine`] exclusion set.
pub const MAX_EXCLUSIONS: usize = 2_000_000;

/// Number of strided probe items inspected by [`ScanOrder::Auto`].
const AUTO_PROBE_SAMPLES: usize = 32;
/// Minimum shard length before [`ScanOrder::Auto`] probes filter selectivity.
const AUTO_PROBE_MIN_LEN: usize = 512;
/// Most passing probe items (out of 32) for which `Auto` picks `FilterFirst`
/// when passing items need trigonometry (about 6%). On randomized benchmarks,
/// haversine on a passing item costs about three 128-lane SIMD dot products.
const AUTO_TRIG_MAX_PASS: usize = 2;
/// Most passing probe items (out of 32) for which `Auto` picks `FilterFirst`
/// on integer-only filters (about 9%). On randomized benchmarks, above about
/// 10% branch mispredictions and the extra column reads cost more than `DotFirst`.
const AUTO_INT_MAX_PASS: usize = 3;

/// How multi-shard searches combine results across the listed shards.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ShardMode {
    /// Waterfall tiering: fill up to `k` hits from the first shard before consulting the next.
    /// Hits from an earlier shard are never displaced by a higher score in a later shard.
    #[default]
    Priority,
    /// Global merge: return the true top-`k` hits by `(score DESC, id ASC)` across all shards.
    Global,
}

/// Evaluation order of vector inner products versus hard eligibility filters.
///
/// Results are identical under every `ScanOrder`; this only controls which
/// check runs first in the inner loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ScanOrder {
    /// Estimate filter pass rate on 32 evenly strided items and pick the faster path.
    #[default]
    Auto,
    /// Compute `dot` first and skip filters for items below the `TopK` score floor.
    DotFirst,
    /// Evaluate hard eligibility filters first and skip `dot` for rejected items.
    FilterFirst,
}

/// A typed search query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Query {
    /// Expected schema of every searched shard.
    pub schema: Schema,
    /// Maximum hits to return (`1..=1000`).
    pub k: u16,
    /// Query vector (`schema.dims()` int16 lanes).
    pub query: Vec<i16>,
    /// Shard handles to search (`1..=64`, non-zero, distinct).
    pub shards: Vec<u32>,
    /// Tiered waterfall (`Priority`) or merged (`Global`) multi-shard semantics.
    pub shard_mode: ShardMode,
    /// Inner-loop evaluation order.
    pub scan_order: ScanOrder,
    /// Query-side categorical gates (`schema.gates()` entries).
    pub gates: Vec<Gate>,
    /// Query-side interval/scalar filters (`schema.spans()` entries).
    pub spans: Vec<SpanFilter>,
    /// Non-linear boolean trait conflict rule.
    pub conflict: ConflictRule,
    /// Querying party's coordinates in `1e-5` degrees (`None` required when `!schema.geo()`).
    pub location: Option<(i32, i32)>,
    /// Maximum search radius in metres (`0` = no viewer-side radius limit).
    ///
    /// A radius with no `location` matches no item. Every distance is then
    /// unknown, and an unknown distance fails a radius filter, just as an item
    /// without a location does when `missing_geo_passes` is `false`.
    pub radius_m: u32,
    /// Whether items with no location pass when `radius_m > 0`. It applies to
    /// items only: a query without a `location` still matches nothing.
    pub missing_geo_passes: bool,
    /// Optional engine-held exclusion set handle (`None` = none).
    pub exclude_set: Option<u32>,
    /// Inline excluded item ids (any order; sorted and de-duplicated on execution).
    pub exclude_ids: Vec<Id>,
}

impl Query {
    /// Construct an open query with no filters or conflicts over `shards`.
    pub fn new(schema: Schema, k: u16, query: Vec<i16>, shards: Vec<u32>) -> Self {
        Self {
            schema,
            k,
            query,
            shards,
            shard_mode: ShardMode::Priority,
            scan_order: ScanOrder::Auto,
            gates: vec![Gate::OPEN; usize::from(schema.gates())],
            spans: vec![SpanFilter::OPEN; usize::from(schema.spans())],
            conflict: ConflictRule::OFF,
            location: None,
            radius_m: 0,
            missing_geo_passes: false,
            exclude_set: None,
            exclude_ids: Vec::new(),
        }
    }

    /// Borrow as a [`QueryView`], sorting and de-duplicating `exclude_ids` if needed.
    pub(crate) fn view(&self) -> QueryView<'_> {
        let exclude_ids = if strictly_ascending(&self.exclude_ids) {
            Cow::Borrowed(self.exclude_ids.as_slice())
        } else {
            let mut sorted = self.exclude_ids.clone();
            sorted.sort_unstable();
            sorted.dedup();
            Cow::Owned(sorted)
        };
        QueryView {
            schema: self.schema,
            k: self.k,
            query: &self.query,
            shards: &self.shards,
            shard_mode: self.shard_mode,
            scan_order: self.scan_order,
            gates: &self.gates,
            spans: &self.spans,
            conflict: self.conflict,
            location: self.location,
            radius_m: self.radius_m,
            missing_geo_passes: self.missing_geo_passes,
            exclude_set: self.exclude_set,
            exclude_ids,
        }
    }
}

/// Per-stage item counters returned by [`Engine::search_with_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchStats {
    /// Total items visited across all scanned shards.
    pub scanned: usize,
    /// Items for which `dot(item, query)` was computed.
    pub scored: usize,
    /// Items confirmed to pass all hard eligibility filters (gates, spans, geo).
    pub passed_filters: usize,
    /// Scored items rejected by the running `TopK` score/tie floor.
    pub below_threshold: usize,
    /// Items dropped by the conflict rule's `exclude_mask`.
    pub conflict_excluded: usize,
    /// Evaluated items whose score was reduced by the conflict rule's `penalty_mask`.
    pub conflict_penalized: usize,
    /// Eligible candidates skipped due to `exclude_ids`, `exclude_set`, or an earlier shard.
    pub excluded: usize,
    /// Final number of hits returned.
    pub returned: usize,
}

/// Detailed diagnostic report for a single item against a [`Query`], produced by [`Engine::explain`].
#[derive(Clone, Debug, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "diagnostic struct intentionally reports independent pass/fail flags per evaluation stage"
)]
pub struct Explanation {
    /// Unadjusted inner product `dot(item, query)`.
    pub raw_score: i32,
    /// Score after applying the conflict rule, or `None` if dropped by `exclude_mask`.
    pub final_score: Option<i32>,
    /// Clashing bits `(item.has & query.rejects) | (query.has & item.rejects)`.
    pub conflict_bits: u64,
    /// Whether `conflict_bits & exclude_mask != 0`.
    pub conflict_excluded: bool,
    /// Penalty subtracted (`0` if `conflict_bits & penalty_mask == 0` or excluded).
    pub conflict_penalty: i32,
    /// Pass/fail result for each gate in `0..schema.gates()`.
    pub gates_passed: Vec<bool>,
    /// Pass/fail result for each span in `0..schema.spans()`.
    pub spans_passed: Vec<bool>,
    /// Whether the geographic distance rule passed.
    pub distance_passed: bool,
    /// Great-circle distance in km when both query and item have coordinates.
    pub distance_km: Option<f64>,
    /// Whether `id` is in `exclude_ids` or `exclude_set`.
    pub excluded: bool,
    /// Whether an earlier shard in `query.shards` already holds `id`.
    pub shadowed_by_earlier_shard: bool,
    /// True iff the item is eligible to enter the top-`k` ranking.
    pub eligible: bool,
}

/// A borrowed query, produced by [`Query::view`] and by the `CMQ2` decoder.
///
/// Building one checks only structure; [`QueryView::validate`] checks the
/// rest, and [`PreparedQuery::new`] calls it.
#[derive(Clone, Debug)]
pub(crate) struct QueryView<'a> {
    pub(crate) schema: Schema,
    pub(crate) k: u16,
    pub(crate) query: &'a [i16],
    pub(crate) shards: &'a [u32],
    pub(crate) shard_mode: ShardMode,
    pub(crate) scan_order: ScanOrder,
    pub(crate) gates: &'a [Gate],
    pub(crate) spans: &'a [SpanFilter],
    pub(crate) conflict: ConflictRule,
    pub(crate) location: Option<(i32, i32)>,
    pub(crate) radius_m: u32,
    pub(crate) missing_geo_passes: bool,
    pub(crate) exclude_set: Option<u32>,
    /// Must be strictly ascending (sorted, no duplicates).
    pub(crate) exclude_ids: Cow<'a, [Id]>,
}

impl QueryView<'_> {
    /// Check every field against its bounds and the schema.
    ///
    /// # Errors
    /// [`Error::BadQuery`], [`Error::SchemaMismatch`], [`Error::TooManyExclusions`],
    /// or [`Error::UnsortedExclusions`].
    pub(crate) fn validate(&self) -> Result<(), Error> {
        if self.k == 0 || self.k > MAX_K {
            return Err(Error::BadQuery);
        }
        if self.shards.is_empty() || self.shards.len() > MAX_SHARDS_PER_QUERY {
            return Err(Error::BadQuery);
        }
        for (i, &h) in self.shards.iter().enumerate() {
            if h == 0 || self.shards.iter().take(i).any(|&prev| prev == h) {
                return Err(Error::BadQuery);
            }
        }
        if self.query.len() != usize::from(self.schema.dims())
            || self.gates.len() != usize::from(self.schema.gates())
            || self.spans.len() != usize::from(self.schema.spans())
        {
            return Err(Error::SchemaMismatch);
        }
        if !self.schema.geo()
            && (self.location.is_some() || self.radius_m != 0 || self.missing_geo_passes)
        {
            return Err(Error::BadQuery);
        }
        if let Some((lat, lng)) = self.location
            && !coordinates_valid(lat, lng)
        {
            return Err(Error::BadQuery);
        }
        if self.exclude_ids.len() > MAX_EXCLUSIONS {
            return Err(Error::TooManyExclusions);
        }
        if !strictly_ascending(&self.exclude_ids) {
            return Err(Error::UnsortedExclusions);
        }
        Ok(())
    }

    /// Copy into an owned [`Query`].
    pub(crate) fn to_query(&self) -> Query {
        Query {
            schema: self.schema,
            k: self.k,
            query: self.query.to_vec(),
            shards: self.shards.to_vec(),
            shard_mode: self.shard_mode,
            scan_order: self.scan_order,
            gates: self.gates.to_vec(),
            spans: self.spans.to_vec(),
            conflict: self.conflict,
            location: self.location,
            radius_m: self.radius_m,
            missing_geo_passes: self.missing_geo_passes,
            exclude_set: self.exclude_set,
            exclude_ids: self.exclude_ids.to_vec(),
        }
    }
}

fn strictly_ascending(ids: &[Id]) -> bool {
    ids.windows(2).all(|w| matches!(w, [a, b] if a < b))
}

/// A validated query with its vector weights and hard filters compiled.
pub(crate) struct PreparedQuery<'a> {
    view: QueryView<'a>,
    k: usize,
    weights: Weights,
    filters: CompiledFilters,
}

impl<'a> PreparedQuery<'a> {
    /// Validate `view` and compile it.
    ///
    /// # Errors
    /// Any error from [`QueryView::validate`].
    pub(crate) fn new(view: QueryView<'a>) -> Result<Self, Error> {
        view.validate()?;
        let filters = CompiledFilters::new(
            view.schema,
            view.gates,
            view.spans,
            view.location,
            view.radius_m,
            view.missing_geo_passes,
        );
        Ok(Self {
            k: usize::from(view.k),
            weights: Weights::new(view.query),
            filters,
            view,
        })
    }

    #[inline]
    fn is_excluded(&self, id: &Id, set: Option<&IdSet>) -> bool {
        self.view.exclude_ids.binary_search(id).is_ok()
            || set.is_some_and(|s| s.contains(&IdKey(*id)))
    }
}

/// Multi-shard reciprocal search engine.
pub struct Engine {
    shards: HandleMap<Shard>,
    exclusions: HandleMap<IdSet>,
    seed: u128,
}

impl core::fmt::Debug for Engine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Engine")
            .field("shards", &self.shards.len())
            .field("exclusion_sets", &self.exclusions.len())
            .finish_non_exhaustive()
    }
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    /// Create an engine seeded from OS entropy (`RandomState`).
    ///
    /// Disabled on bare `wasm32-unknown-unknown`, where `RandomState` has no OS
    /// entropy; use [`Engine::with_seed`] there.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub fn new() -> Self {
        Self::with_seed(crate::hash::host_seed())
    }

    /// Create an engine with an explicit 128-bit SipHash-2-4 seed.
    pub fn with_seed(seed: u128) -> Self {
        Self {
            shards: HandleMap::new(MAX_LIVE_SHARDS, Error::TooManyShards),
            exclusions: HandleMap::new(MAX_EXCLUSION_SETS, Error::TooManyExclusionSets),
            seed,
        }
    }

    /// Create an empty shard with `schema` and return its positive handle.
    ///
    /// # Errors
    /// [`Error::TooManyShards`].
    pub fn create_shard(&mut self, schema: Schema) -> Result<u32, Error> {
        let seed = self.seed;
        // A distinct sub-seed per handle keeps shards from sharing bucket layouts.
        self.shards.insert_with(|h| {
            let shard_seed = seed ^ u128::from(h).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            Ok(Shard::with_seed(schema, shard_seed))
        })
    }

    /// Drop a shard and free its memory.
    ///
    /// # Errors
    /// [`Error::UnknownShard`].
    pub fn drop_shard(&mut self, handle: u32) -> Result<(), Error> {
        self.shards
            .remove(handle)
            .map(drop)
            .ok_or(Error::UnknownShard)
    }

    /// Replace `target`'s contents with `replacement` and drop the
    /// `replacement` handle. Both shards must exist, be distinct, and share a
    /// schema, so a live handle never changes shape under its callers.
    ///
    /// This enables low-memory reloads: stream chunks into a staging shard,
    /// then swap it into the live handle once complete.
    ///
    /// # Errors
    /// [`Error::UnknownShard`] if either handle is missing or `target == replacement`;
    /// [`Error::SchemaMismatch`] if the two schemas differ.
    pub fn swap_shard(&mut self, target: u32, replacement: u32) -> Result<(), Error> {
        if target == replacement {
            return Err(Error::UnknownShard);
        }
        if self.shard(target)?.schema() != self.shard(replacement)?.schema() {
            return Err(Error::SchemaMismatch);
        }
        let next = self.shards.remove(replacement).ok_or(Error::UnknownShard)?;
        *self.shards.get_mut(target).ok_or(Error::UnknownShard)? = next;
        Ok(())
    }

    /// Borrow a shard read-only.
    ///
    /// # Errors
    /// [`Error::UnknownShard`].
    pub fn shard(&self, handle: u32) -> Result<&Shard, Error> {
        self.shards.get(handle).ok_or(Error::UnknownShard)
    }

    /// Borrow a shard mutably.
    ///
    /// # Errors
    /// [`Error::UnknownShard`].
    pub fn shard_mut(&mut self, handle: u32) -> Result<&mut Shard, Error> {
        self.shards.get_mut(handle).ok_or(Error::UnknownShard)
    }

    /// Fetch a stored record from `shard_handle` by `id`.
    ///
    /// # Errors
    /// [`Error::UnknownShard`].
    pub fn get_record(&self, shard_handle: u32, id: &Id) -> Result<Option<Record>, Error> {
        Ok(self.shard(shard_handle)?.get(id))
    }

    /// Create an empty engine-managed exclusion set and return its positive handle.
    ///
    /// # Errors
    /// [`Error::TooManyExclusionSets`].
    pub fn create_exclusions(&mut self) -> Result<u32, Error> {
        let seed = self.seed;
        self.exclusions.insert_with(|h| {
            let set_seed = seed ^ u128::from(h).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            Ok(IdSet::with_hasher(SeededBuildHasher::new(set_seed)))
        })
    }

    /// Drop an exclusion set and free its memory.
    ///
    /// # Errors
    /// [`Error::UnknownExclusionSet`].
    pub fn drop_exclusions(&mut self, handle: u32) -> Result<(), Error> {
        self.exclusions
            .remove(handle)
            .map(drop)
            .ok_or(Error::UnknownExclusionSet)
    }

    /// Number of ids currently in an exclusion set.
    ///
    /// # Errors
    /// [`Error::UnknownExclusionSet`].
    pub fn exclusions_len(&self, handle: u32) -> Result<usize, Error> {
        self.exclusions
            .get(handle)
            .map(IdSet::len)
            .ok_or(Error::UnknownExclusionSet)
    }

    /// Add `ids` to an exclusion set (all-or-nothing if [`MAX_EXCLUSIONS`] would be exceeded).
    /// Returns the new size of the set.
    ///
    /// # Errors
    /// [`Error::UnknownExclusionSet`] or [`Error::TooManyExclusions`].
    pub fn exclusions_add(&mut self, handle: u32, ids: &[Id]) -> Result<usize, Error> {
        let set = self
            .exclusions
            .get_mut(handle)
            .ok_or(Error::UnknownExclusionSet)?;
        let new_unique = ids.iter().filter(|&&id| !set.contains(&IdKey(id))).count();
        // `new_unique` over-counts when `ids` repeats an id, so check the exact
        // size on a copy before refusing near the cap.
        if set.len().saturating_add(new_unique) > MAX_EXCLUSIONS {
            let mut exact = set.clone();
            exact.extend(ids.iter().map(|&id| IdKey(id)));
            if exact.len() > MAX_EXCLUSIONS {
                return Err(Error::TooManyExclusions);
            }
            *set = exact;
            return Ok(set.len());
        }
        set.reserve(new_unique);
        set.extend(ids.iter().map(|&id| IdKey(id)));
        Ok(set.len())
    }

    /// Remove `ids` from an exclusion set. Returns how many were removed.
    ///
    /// # Errors
    /// [`Error::UnknownExclusionSet`].
    pub fn exclusions_remove(&mut self, handle: u32, ids: &[Id]) -> Result<usize, Error> {
        let set = self
            .exclusions
            .get_mut(handle)
            .ok_or(Error::UnknownExclusionSet)?;
        Ok(ids.iter().filter(|&&id| set.remove(&IdKey(id))).count())
    }

    /// Empty an exclusion set while keeping its handle alive.
    ///
    /// # Errors
    /// [`Error::UnknownExclusionSet`].
    pub fn exclusions_clear(&mut self, handle: u32) -> Result<(), Error> {
        self.exclusions
            .get_mut(handle)
            .ok_or(Error::UnknownExclusionSet)?
            .clear();
        Ok(())
    }

    /// Execute a typed [`Query`] and return up to `k` hits ordered best-first.
    ///
    /// If the same item id is transiently present in multiple queried shards,
    /// its first occurrence in `query.shards` is authoritative and later copies
    /// are skipped in both [`ShardMode::Priority`] and [`ShardMode::Global`].
    ///
    /// # Errors
    /// [`Error::SchemaMismatch`], [`Error::BadQuery`], [`Error::UnknownShard`],
    /// [`Error::UnknownExclusionSet`], or [`Error::TooManyExclusions`].
    pub fn search(&self, query: &Query) -> Result<Vec<Hit>, Error> {
        let pq = PreparedQuery::new(query.view())?;
        let (hits, _) = self.execute::<false>(&pq)?;
        Ok(hits)
    }

    /// Execute a typed [`Query`] and also collect [`SearchStats`].
    ///
    /// # Errors
    /// Same as [`Engine::search`].
    pub fn search_with_stats(&self, query: &Query) -> Result<(Vec<Hit>, SearchStats), Error> {
        self.execute::<true>(&PreparedQuery::new(query.view())?)
    }

    /// Diagnose why a single item in `shard_handle` matched or missed `query`.
    ///
    /// Returns `Ok(None)` if `id` is not present in `shard_handle`.
    ///
    /// # Errors
    /// Any query validation error, [`Error::UnknownShard`], [`Error::SchemaMismatch`],
    /// or [`Error::UnknownExclusionSet`].
    pub fn explain(
        &self,
        query: &Query,
        shard_handle: u32,
        id: &Id,
    ) -> Result<Option<Explanation>, Error> {
        self.explain_prepared(&PreparedQuery::new(query.view())?, shard_handle, id)
    }

    pub(crate) fn execute<const STATS: bool>(
        &self,
        pq: &PreparedQuery<'_>,
    ) -> Result<(Vec<Hit>, SearchStats), Error> {
        let shards = self.resolve_shards(pq)?;
        let excl_set = self.resolve_exclusions(pq.view.exclude_set)?;
        let mut stats = SearchStats::default();

        if matches!(pq.filters.distance, DistanceRule::Nobody) {
            if STATS {
                stats.scanned = shards.iter().map(|s| s.len()).sum();
            }
            return Ok((Vec::new(), stats));
        }

        let scan_for = |idx: usize| Scan {
            pq,
            excl_set,
            prior: shards.split_at(idx).0,
        };
        let hits = match pq.view.shard_mode {
            ShardMode::Priority => {
                let mut out = Vec::with_capacity(pq.k);
                for (idx, shard) in shards.iter().enumerate() {
                    let remaining = pq.k.saturating_sub(out.len());
                    if remaining == 0 {
                        break;
                    }
                    let mut top = TopK::new(remaining);
                    scan_shard::<STATS>(scan_for(idx), shard, &mut top, &mut stats);
                    out.extend(top.into_sorted());
                }
                out
            }
            ShardMode::Global => {
                let mut top = TopK::new(pq.k);
                for (idx, shard) in shards.iter().enumerate() {
                    scan_shard::<STATS>(scan_for(idx), shard, &mut top, &mut stats);
                }
                top.into_sorted()
            }
        };

        if STATS {
            stats.returned = hits.len();
        }
        Ok((hits, stats))
    }

    pub(crate) fn explain_prepared(
        &self,
        pq: &PreparedQuery<'_>,
        shard_handle: u32,
        id: &Id,
    ) -> Result<Option<Explanation>, Error> {
        let shards = self.resolve_shards(pq)?;
        let excl_set = self.resolve_exclusions(pq.view.exclude_set)?;
        let target = self.shard(shard_handle)?;
        if target.schema() != pq.view.schema {
            return Err(Error::SchemaMismatch);
        }
        let Some(i) = target.position(id) else {
            return Ok(None);
        };
        let row = target.row(i);

        // The same checks the scan applies, recorded one by one.
        let raw_score = dot(row.blocks(), &pq.weights);
        let conflict = pq.view.conflict.evaluate(row.conflict());
        let geo = row.geo();
        let filters = pq.filters.report(row.gates(), |slot| row.span(slot), geo);
        let excluded = pq.is_excluded(id, excl_set);
        let shadowed_by_earlier_shard = pq
            .view
            .shards
            .iter()
            .position(|&h| h == shard_handle)
            .is_some_and(|pos| shadowed(shards.split_at(pos).0, id));
        let eligible =
            !conflict.excluded && filters.all_passed() && !excluded && !shadowed_by_earlier_shard;

        Ok(Some(Explanation {
            raw_score,
            final_score: conflict.score(raw_score),
            conflict_bits: conflict.bits,
            conflict_excluded: conflict.excluded,
            conflict_penalty: conflict.penalty,
            gates_passed: filters.gates,
            spans_passed: filters.spans,
            distance_passed: filters.distance,
            distance_km: pq.filters.distance.distance_km(geo),
            excluded,
            shadowed_by_earlier_shard,
            eligible,
        }))
    }

    fn resolve_shards(&self, pq: &PreparedQuery<'_>) -> Result<Vec<&Shard>, Error> {
        pq.view
            .shards
            .iter()
            .map(|&h| {
                let shard = self.shard(h)?;
                if shard.schema() == pq.view.schema {
                    Ok(shard)
                } else {
                    Err(Error::SchemaMismatch)
                }
            })
            .collect()
    }

    fn resolve_exclusions(&self, handle: Option<u32>) -> Result<Option<&IdSet>, Error> {
        handle
            .map(|h| self.exclusions.get(h).ok_or(Error::UnknownExclusionSet))
            .transpose()
    }
}

/// Read-only state shared by every item visited in one shard scan.
#[derive(Clone, Copy)]
struct Scan<'s, 'q> {
    pq: &'s PreparedQuery<'q>,
    excl_set: Option<&'s IdSet>,
    /// Shards listed before this one in the query; an id they hold is skipped.
    prior: &'s [&'s Shard],
}

/// Whether an earlier shard holds `id` (the first copy of an id wins).
fn shadowed(prior: &[&Shard], id: &Id) -> bool {
    prior.iter().any(|s| s.contains(id))
}

#[inline]
fn passes_filters(filters: &CompiledFilters, row: Row<'_>) -> bool {
    filters.passes(row.gates(), |slot| row.span(slot), || row.geo())
}

fn choose_filter_first(shard: &Shard, filters: &CompiledFilters, order: ScanOrder) -> bool {
    match order {
        ScanOrder::DotFirst => false,
        ScanOrder::FilterFirst => true,
        ScanOrder::Auto => {
            let len = shard.len();
            if len < AUTO_PROBE_MIN_LEN || !filters.worth_probing() {
                return false;
            }
            let step = len / AUTO_PROBE_SAMPLES;
            let passed = (0..AUTO_PROBE_SAMPLES)
                .filter(|&s| passes_filters(filters, shard.row(s * step)))
                .count();
            let max_pass = if filters.distance.uses_trig() {
                AUTO_TRIG_MAX_PASS
            } else {
                AUTO_INT_MAX_PASS
            };
            passed <= max_pass
        }
    }
}

fn scan_shard<const STATS: bool>(
    scan: Scan<'_, '_>,
    shard: &Shard,
    top: &mut TopK,
    stats: &mut SearchStats,
) {
    if STATS {
        stats.scanned += shard.len();
    }
    if shard.is_empty() {
        return;
    }
    if choose_filter_first(shard, &scan.pq.filters, scan.pq.view.scan_order) {
        scan_filter_first::<STATS>(scan, shard, top, stats);
    } else {
        // The one place that picks a fixed-width dot product.
        match shard.schema().blocks() {
            1 => scan_dot_fixed::<STATS, 1>(scan, shard, top, stats),
            2 => scan_dot_fixed::<STATS, 2>(scan, shard, top, stats),
            4 => scan_dot_fixed::<STATS, 4>(scan, shard, top, stats),
            8 => scan_dot_fixed::<STATS, 8>(scan, shard, top, stats),
            _ => scan_dot_rows::<STATS>(scan, shard, top, stats),
        }
    }
}

fn scan_filter_first<const STATS: bool>(
    scan: Scan<'_, '_>,
    shard: &Shard,
    top: &mut TopK,
    stats: &mut SearchStats,
) {
    let mut threshold = top.threshold();
    let conflict = scan.pq.view.conflict;
    for i in 0..shard.len() {
        let row = shard.row(i);
        if !passes_filters(&scan.pq.filters, row) {
            continue;
        }
        if STATS {
            stats.passed_filters += 1;
        }
        if conflict.has_hard_exclude() && conflict.is_excluded(row.conflict()) {
            if STATS {
                stats.conflict_excluded += 1;
            }
            continue;
        }
        let raw = dot(row.blocks(), &scan.pq.weights);
        if STATS {
            stats.scored += 1;
        }
        admit::<STATS>(scan, row, raw, false, top, &mut threshold, stats);
    }
}

fn scan_dot_fixed<const STATS: bool, const N: usize>(
    scan: Scan<'_, '_>,
    shard: &Shard,
    top: &mut TopK,
    stats: &mut SearchStats,
) {
    let mut threshold = top.threshold();
    let (rows, _) = shard.all_blocks().as_chunks::<N>();
    for (i, blocks) in rows.iter().enumerate() {
        let raw = dot_fixed(blocks, &scan.pq.weights);
        consider::<STATS>(scan, shard, i, raw, top, &mut threshold, stats);
    }
}

fn scan_dot_rows<const STATS: bool>(
    scan: Scan<'_, '_>,
    shard: &Shard,
    top: &mut TopK,
    stats: &mut SearchStats,
) {
    let mut threshold = top.threshold();
    let rows = shard.all_blocks().chunks_exact(shard.schema().blocks());
    for (i, blocks) in rows.enumerate() {
        let raw = dot(blocks, &scan.pq.weights);
        consider::<STATS>(scan, shard, i, raw, top, &mut threshold, stats);
    }
}

/// `DotFirst` step: drop an item below the score floor before reading any
/// other column, otherwise hand it to [`admit`].
#[inline]
fn consider<const STATS: bool>(
    scan: Scan<'_, '_>,
    shard: &Shard,
    i: usize,
    raw: i32,
    top: &mut TopK,
    threshold: &mut i32,
    stats: &mut SearchStats,
) {
    if STATS {
        stats.scored += 1;
    }
    if raw < *threshold {
        if STATS {
            stats.below_threshold += 1;
        }
        return;
    }
    admit::<STATS>(scan, shard.row(i), raw, true, top, threshold, stats);
}

/// Apply the score floor, the conflict rule, the hard filters (when the scan
/// has not already), exclusions and shadowing, then offer the hit.
#[inline]
fn admit<const STATS: bool>(
    scan: Scan<'_, '_>,
    row: Row<'_>,
    raw: i32,
    check_filters: bool,
    top: &mut TopK,
    threshold: &mut i32,
    stats: &mut SearchStats,
) {
    let id = row.id();
    if raw < *threshold || (raw == *threshold && !top.would_keep(raw, id)) {
        if STATS {
            stats.below_threshold += 1;
        }
        return;
    }
    let Some(score) = scan.pq.view.conflict.apply(row.conflict(), raw) else {
        if STATS {
            stats.conflict_excluded += 1;
        }
        return;
    };
    if score != raw {
        if STATS {
            stats.conflict_penalized += 1;
        }
        if !top.would_keep(score, id) {
            if STATS {
                stats.below_threshold += 1;
            }
            return;
        }
    }
    if check_filters {
        if !passes_filters(&scan.pq.filters, row) {
            return;
        }
        if STATS {
            stats.passed_filters += 1;
        }
    }
    if scan.pq.is_excluded(id, scan.excl_set) || shadowed(scan.prior, id) {
        if STATS {
            stats.excluded += 1;
        }
        return;
    }
    let (_, next_threshold) = top.offer(Hit { score, id: *id });
    *threshold = next_threshold;
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "concise unit assertions"
)]
mod tests {
    use super::*;
    use crate::schema::{Geo, Span};

    fn id(n: u8) -> Id {
        let mut b = [0u8; 16];
        b[15] = n;
        b
    }

    fn rec(schema: Schema, n: u8, d0: i8) -> Record {
        let mut dims = vec![0i8; usize::from(schema.dims())];
        dims[0] = d0;
        Record::for_schema(schema, id(n), dims)
    }

    fn unit_query(schema: Schema, k: u16, shards: Vec<u32>) -> Query {
        let mut qvec = vec![0i16; usize::from(schema.dims())];
        qvec[0] = 1;
        Query::new(schema, k, qvec, shards)
    }

    #[test]
    fn priority_vs_global_sharding_and_dedup() {
        let schema = Schema::DEFAULT;
        let mut e = Engine::with_seed(1);
        let s1 = e.create_shard(schema).unwrap();
        let s2 = e.create_shard(schema).unwrap();

        // Item 1 in both shards (authoritative score 20 in s1, stale score 100 in s2).
        // Item 2 in s1 (score 10). Item 3 in s2 (score 90).
        e.shard_mut(s1)
            .unwrap()
            .load(&[rec(schema, 1, 20), rec(schema, 2, 10)])
            .unwrap();
        e.shard_mut(s2)
            .unwrap()
            .load(&[rec(schema, 1, 100), rec(schema, 3, 90)])
            .unwrap();

        let mut q = unit_query(schema, 2, vec![s1, s2]);

        // Priority fills both slots from s1: [1 (20), 2 (10)].
        q.shard_mode = ShardMode::Priority;
        assert_eq!(
            e.search(&q).unwrap(),
            vec![
                Hit {
                    score: 20,
                    id: id(1)
                },
                Hit {
                    score: 10,
                    id: id(2)
                }
            ]
        );

        // Global merges across shards while keeping s1 authoritative for item 1: [3 (90), 1 (20)].
        q.shard_mode = ShardMode::Global;
        assert_eq!(
            e.search(&q).unwrap(),
            vec![
                Hit {
                    score: 90,
                    id: id(3)
                },
                Hit {
                    score: 20,
                    id: id(1)
                }
            ]
        );
    }

    #[test]
    fn swap_shard_exclusions_and_explain() {
        let schema = Schema::new(32, 2, 2, true).unwrap();
        let mut e = Engine::with_seed(7);
        let live = e.create_shard(schema).unwrap();
        let staging = e.create_shard(schema).unwrap();

        let mut r = rec(schema, 1, 50);
        r.conflict.has = 0b01; // bit 0 is a soft clash for the query below
        r.gates = vec![
            Gate {
                groups: 0b01,
                accepts: 0b10,
            },
            Gate {
                groups: 0b100,
                accepts: 0b100,
            },
        ];
        r.spans = vec![Some(Span::exact(1_200)), Some(Span::new(25, 35).unwrap())];
        r.geo = Geo::new(315_000, 10_169_000, 10_000);

        e.shard_mut(staging).unwrap().load(&[r]).unwrap();
        e.swap_shard(live, staging).unwrap();
        assert_eq!(e.shard(staging).unwrap_err(), Error::UnknownShard);
        assert_eq!(e.shard(live).unwrap().len(), 1);

        let ex = e.create_exclusions().unwrap();
        assert_eq!(e.exclusions_add(ex, &[id(9)]), Ok(1));

        let mut qvec = vec![0i16; 32];
        qvec[0] = 2;
        let mut q = Query::new(schema, 5, qvec, vec![live]);
        q.gates = vec![
            Gate {
                groups: 0b10,
                accepts: 0b01,
            },
            Gate {
                groups: 0b100,
                accepts: 0b100,
            },
        ];
        q.spans = vec![
            SpanFilter::required(Span::at_most(1_500)),
            SpanFilter::required(Span::exact(28)),
        ];
        q.location = Some((315_500, 10_169_000));
        q.radius_m = 5_000;
        q.exclude_set = Some(ex);
        q.conflict = ConflictRule::new(0, 0b01, 0b10, 0b01, 30).unwrap();

        let (hits, stats) = e.search_with_stats(&q).unwrap();
        assert_eq!(
            hits,
            vec![Hit {
                score: 70,
                id: id(1)
            }]
        );
        assert_eq!(stats.scanned, 1);
        assert_eq!(stats.conflict_penalized, 1);
        assert_eq!(stats.returned, 1);

        let rep = e.explain(&q, live, &id(1)).unwrap().unwrap();
        assert!(rep.eligible);
        assert_eq!(rep.raw_score, 100);
        assert_eq!(rep.final_score, Some(70));
        assert!(rep.distance_km.unwrap() < 1.0);
    }

    #[test]
    fn swap_shard_rejects_a_different_schema() {
        let mut e = Engine::with_seed(3);
        let live = e.create_shard(Schema::DEFAULT).unwrap();
        let other = e
            .create_shard(Schema::new(64, 1, 4, true).unwrap())
            .unwrap();
        assert_eq!(e.swap_shard(live, other), Err(Error::SchemaMismatch));
        assert_eq!(e.swap_shard(live, live), Err(Error::UnknownShard));
        assert_eq!(e.swap_shard(live, 999), Err(Error::UnknownShard));
        // Both shards are untouched.
        assert_eq!(e.shard(live).unwrap().schema(), Schema::DEFAULT);
        assert!(e.shard(other).is_ok());
    }

    #[test]
    fn radius_without_viewer_location_matches_nobody() {
        let schema = Schema::new(32, 0, 0, true).unwrap();
        let mut e = Engine::with_seed(4);
        let s = e.create_shard(schema).unwrap();
        let mut near = rec(schema, 1, 10);
        near.geo = Geo::point(315_000, 10_169_000);
        let unknown = rec(schema, 2, 20);
        e.shard_mut(s).unwrap().load(&[near, unknown]).unwrap();

        let mut q = unit_query(schema, 10, vec![s]);
        q.radius_m = 5_000;
        q.missing_geo_passes = true; // covers items without a location, not the viewer
        let (hits, stats) = e.search_with_stats(&q).unwrap();
        assert_eq!(hits, Vec::new());
        assert_eq!(stats.scanned, 2);
        assert!(!e.explain(&q, s, &id(2)).unwrap().unwrap().eligible);

        // With a location, the item without one passes through `missing_geo_passes`.
        q.location = Some((315_000, 10_169_000));
        assert_eq!(e.search(&q).unwrap().len(), 2);
    }
}
