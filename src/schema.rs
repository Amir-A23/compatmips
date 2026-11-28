//! Domain schema and symmetric two-sided matching types.
//!
//! Every rule in `compatmips` falls into one of three categories:
//! - Vector (`dims`): smooth, additive compatibility and friction terms.
//! - Conflict (`has` / `rejects`): non-linear boolean trait clashes that either
//!   exclude an item (`exclude_mask`) or apply a flat demotion (`penalty_mask`).
//! - Eligibility (gates, spans, geo): exact conjunctive constraints evaluated in
//!   both directions.
//!
//! [`Schema`], [`Span`], [`Geo`] and [`ConflictRule`] keep their fields private
//! and can only be built through validating constructors, so an invalid value
//! of these types cannot exist.

use crate::Error;

/// Byte length of an item identifier.
pub const ID_LEN: usize = 16;
/// Lanes per SIMD block.
pub const BLOCK_LANES: usize = 32;
/// Smallest supported vector width.
pub const MIN_DIMS: u16 = 32;
/// Largest supported vector width (`256 * 128 * 32768 = 2^30 < i32::MAX`).
pub const MAX_DIMS: u16 = 256;
/// Default vector width.
pub const DEFAULT_DIMS: u16 = 128;
/// Most conjunctive set gates in a schema.
pub const MAX_GATES: u8 = 4;
/// Default number of set gates.
pub const DEFAULT_GATES: u8 = 1;
/// Most interval/scalar span slots in a schema.
pub const MAX_SPANS: u8 = 16;
/// Default number of span slots.
pub const DEFAULT_SPANS: u8 = 4;
/// Largest `|latitude|` accepted, in units of `1e-5` degrees (`90.00000°`).
pub const MAX_LAT: i32 = 9_000_000;
/// Largest `|longitude|` accepted, in units of `1e-5` degrees (`180.00000°`).
pub const MAX_LNG: i32 = 18_000_000;

/// An item identifier (for example a 16-byte UUID), compared in unsigned byte order.
pub type Id = [u8; ID_LEN];

/// Layout and rule capacity of a shard.
///
/// Unused columns (`gates == 0`, `spans == 0`, or `geo == false`) allocate zero
/// bytes in memory and occupy zero bytes per record on the wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Schema {
    dims: u16,
    gates: u8,
    spans: u8,
    geo: bool,
}

impl Schema {
    /// Standard schema: 128 vector lanes, 1 set gate, 4 span slots, location enabled.
    pub const DEFAULT: Self = Self {
        dims: DEFAULT_DIMS,
        gates: DEFAULT_GATES,
        spans: DEFAULT_SPANS,
        geo: true,
    };

    /// Validate and construct a schema.
    ///
    /// # Errors
    /// [`Error::BadSchema`] unless `dims` is a multiple of 32 in `32..=256`,
    /// `gates <= 4` and `spans <= 16`.
    pub const fn new(dims: u16, gates: u8, spans: u8, geo: bool) -> Result<Self, Error> {
        if dims < MIN_DIMS
            || dims > MAX_DIMS
            || !dims.is_multiple_of(32)
            || gates > MAX_GATES
            || spans > MAX_SPANS
        {
            return Err(Error::BadSchema);
        }
        Ok(Self {
            dims,
            gates,
            spans,
            geo,
        })
    }

    /// Vector width in lanes: a multiple of 32 in `32..=256`.
    #[inline]
    pub const fn dims(self) -> u16 {
        self.dims
    }

    /// Number of conjunctive two-sided set gates (`0..=4`).
    #[inline]
    pub const fn gates(self) -> u8 {
        self.gates
    }

    /// Number of closed-interval / scalar span slots (`0..=16`).
    #[inline]
    pub const fn spans(self) -> u8 {
        self.spans
    }

    /// Whether records carry optional coordinates and an item travel/service radius.
    #[inline]
    pub const fn geo(self) -> bool {
        self.geo
    }

    /// Number of 32-lane blocks per vector.
    #[inline]
    pub const fn blocks(self) -> usize {
        (self.dims as usize) / BLOCK_LANES
    }
}

impl Default for Schema {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One two-sided categorical membership and acceptance gate.
///
/// Two parties match on a gate when `a.groups & b.accepts != 0` and
/// `b.groups & a.accepts != 0`. When a schema defines several gates, every
/// gate must match (for example role and spoken language).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Gate {
    /// Categories this party belongs to.
    pub groups: u32,
    /// Categories this party accepts in a counterpart.
    pub accepts: u32,
}

impl Gate {
    /// Belongs to all groups and accepts all groups.
    pub const OPEN: Self = Self {
        groups: u32::MAX,
        accepts: u32::MAX,
    };

    /// Whether this gate cannot reject a counterpart whose own `groups != 0` and `accepts != 0`.
    #[inline]
    pub const fn is_open(self) -> bool {
        self.groups == u32::MAX && self.accepts == u32::MAX
    }

    /// Reciprocal check: each side belongs to at least one group the other accepts.
    #[inline]
    pub const fn matches(self, other: Self) -> bool {
        (self.groups & other.accepts != 0) && (other.groups & self.accepts != 0)
    }
}

impl Default for Gate {
    fn default() -> Self {
        Self::OPEN
    }
}

/// A non-empty closed integer interval `[lo, hi]` with `lo <= hi` enforced by construction.
///
/// Unifies scalar attributes (`Span::exact(v)`), one-sided bounds (`Span::at_most(v)`),
/// and range/date windows (`Span::new(lo, hi)`) under one symmetric overlap check:
/// `a.lo <= b.hi && b.lo <= a.hi`.
///
/// Missing values are represented as `Option<Span>::None`, so no `i32` value is
/// reserved as an in-band sentinel and an empty interval can never be evaluated
/// by [`Span::overlaps`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Span {
    lo: i32,
    hi: i32,
}

impl Span {
    /// Full `i32` domain `[i32::MIN, i32::MAX]`.
    pub const ALL: Self = Self {
        lo: i32::MIN,
        hi: i32::MAX,
    };

    /// Construct `[lo, hi]`, returning `None` if `lo > hi`.
    #[inline]
    pub const fn new(lo: i32, hi: i32) -> Option<Self> {
        if lo <= hi {
            Some(Self { lo, hi })
        } else {
            None
        }
    }

    /// Point interval `[value, value]` representing a single scalar.
    #[inline]
    pub const fn exact(value: i32) -> Self {
        Self {
            lo: value,
            hi: value,
        }
    }

    /// Lower-bounded interval `[lo, i32::MAX]`.
    #[inline]
    pub const fn at_least(lo: i32) -> Self {
        Self { lo, hi: i32::MAX }
    }

    /// Upper-bounded interval `[i32::MIN, hi]`.
    #[inline]
    pub const fn at_most(hi: i32) -> Self {
        Self { lo: i32::MIN, hi }
    }

    /// Inclusive lower bound.
    #[inline]
    pub const fn lo(self) -> i32 {
        self.lo
    }

    /// Inclusive upper bound.
    #[inline]
    pub const fn hi(self) -> i32 {
        self.hi
    }

    /// Whether this interval covers all `i32` values.
    #[inline]
    pub const fn is_all(self) -> bool {
        self.lo == i32::MIN && self.hi == i32::MAX
    }

    /// Whether `self` and `other` share at least one integer.
    #[inline]
    pub const fn overlaps(self, other: Self) -> bool {
        self.lo <= other.hi && other.lo <= self.hi
    }
}

/// Query-side constraint on one span slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpanFilter {
    /// Required overlap interval, or `None` if unconstrained.
    pub span: Option<Span>,
    /// Whether an item whose span slot is `None` passes when `span` is `Some`.
    pub missing_passes: bool,
}

impl SpanFilter {
    /// Unconstrained slot.
    pub const OPEN: Self = Self {
        span: None,
        missing_passes: true,
    };

    /// Require items to have a value overlapping `span` (`None` on item is rejected).
    #[inline]
    pub const fn required(span: Span) -> Self {
        Self {
            span: Some(span),
            missing_passes: false,
        }
    }

    /// Require present item values to overlap `span`, while letting `None` pass.
    #[inline]
    pub const fn optional(span: Span) -> Self {
        Self {
            span: Some(span),
            missing_passes: true,
        }
    }

    /// Whether this filter lets every possible `Option<Span>` through.
    #[inline]
    pub const fn is_open(self) -> bool {
        match self.span {
            None => true,
            Some(s) => s.is_all() && self.missing_passes,
        }
    }

    /// Evaluate against an item's span slot.
    #[inline]
    pub const fn allows(self, item: Option<Span>) -> bool {
        match (self.span, item) {
            (None, _) => true,
            (Some(_), None) => self.missing_passes,
            (Some(q), Some(it)) => it.overlaps(q),
        }
    }
}

impl Default for SpanFilter {
    fn default() -> Self {
        Self::OPEN
    }
}

/// Whether `(lat, lng)` in `1e-5` degrees lies on Earth (`[-90°, +90°] × [-180°, +180°]`).
#[inline]
pub const fn coordinates_valid(lat: i32, lng: i32) -> bool {
    lat.unsigned_abs() <= MAX_LAT.unsigned_abs() && lng.unsigned_abs() <= MAX_LNG.unsigned_abs()
}

/// Validated geographic coordinates (`1e-5` degrees) plus an optional item radius limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Geo {
    lat: i32,
    lng: i32,
    /// Maximum distance in metres that this item accepts (`0` = no limit from the item's side).
    pub max_radius_m: u32,
}

impl Geo {
    /// Construct a validated location with an optional item-side radius (`0` = unlimited).
    #[inline]
    pub const fn new(lat: i32, lng: i32, max_radius_m: u32) -> Option<Self> {
        if coordinates_valid(lat, lng) {
            Some(Self {
                lat,
                lng,
                max_radius_m,
            })
        } else {
            None
        }
    }

    /// Construct a validated point with no item-side radius limit.
    #[inline]
    pub const fn point(lat: i32, lng: i32) -> Option<Self> {
        Self::new(lat, lng, 0)
    }

    /// Latitude in `1e-5` degrees.
    #[inline]
    pub const fn lat(self) -> i32 {
        self.lat
    }

    /// Longitude in `1e-5` degrees.
    #[inline]
    pub const fn lng(self) -> i32 {
        self.lng
    }
}

/// Item-side trait bitmasks for non-linear conflict rules.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Conflict {
    /// Traits this item possesses.
    pub has: u64,
    /// Traits this item refuses in a counterpart.
    pub rejects: u64,
}

/// Query-side conflict rule over 64 boolean traits.
///
/// Let `clash = (item.has & query.rejects) | (query.has & item.rejects)`.
/// - If `clash & exclude_mask != 0`, the item is excluded.
/// - Otherwise, if `clash & penalty_mask != 0`, `penalty` is subtracted once
///   from the score (saturating at `i32::MIN`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConflictRule {
    has: u64,
    rejects: u64,
    exclude_mask: u64,
    penalty_mask: u64,
    penalty: i32,
}

/// How a [`ConflictRule`] treats one item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConflictOutcome {
    /// Clashing bits `(item.has & query.rejects) | (query.has & item.rejects)`.
    pub bits: u64,
    /// Whether `bits & exclude_mask != 0`.
    pub excluded: bool,
    /// Penalty subtracted from the score (`0` when excluded or not penalized).
    pub penalty: i32,
}

impl ConflictOutcome {
    /// Final score for `raw`, or `None` if the item is excluded.
    #[inline]
    pub const fn score(self, raw: i32) -> Option<i32> {
        if self.excluded {
            None
        } else {
            Some(raw.saturating_sub(self.penalty))
        }
    }
}

impl ConflictRule {
    /// Ignore all conflicts.
    pub const OFF: Self = Self {
        has: 0,
        rejects: 0,
        exclude_mask: 0,
        penalty_mask: 0,
        penalty: 0,
    };

    /// Construct a rule with separate hard (`exclude_mask`) and soft (`penalty_mask`) bits.
    ///
    /// # Errors
    /// [`Error::BadQuery`] if `penalty` is negative, or non-zero while `penalty_mask == 0`.
    pub const fn new(
        has: u64,
        rejects: u64,
        exclude_mask: u64,
        penalty_mask: u64,
        penalty: i32,
    ) -> Result<Self, Error> {
        if penalty < 0 || (penalty_mask == 0 && penalty != 0) {
            return Err(Error::BadQuery);
        }
        Ok(Self {
            has,
            rejects,
            exclude_mask,
            penalty_mask,
            penalty,
        })
    }

    /// Exclude any item with any clashing bit.
    pub const fn exclude(has: u64, rejects: u64) -> Self {
        Self {
            has,
            rejects,
            exclude_mask: u64::MAX,
            penalty_mask: 0,
            penalty: 0,
        }
    }

    /// Apply a flat `penalty` (`>= 0`) whenever any bit clashes.
    ///
    /// # Errors
    /// [`Error::BadQuery`] if `penalty < 0`.
    pub const fn penalize(has: u64, rejects: u64, penalty: i32) -> Result<Self, Error> {
        Self::new(
            has,
            rejects,
            0,
            if penalty == 0 { 0 } else { u64::MAX },
            penalty,
        )
    }

    /// Traits the querying party possesses.
    #[inline]
    pub const fn has(&self) -> u64 {
        self.has
    }

    /// Traits the querying party refuses in a counterpart.
    #[inline]
    pub const fn rejects(&self) -> u64 {
        self.rejects
    }

    /// Clash bits that drop the item outright.
    #[inline]
    pub const fn exclude_mask(&self) -> u64 {
        self.exclude_mask
    }

    /// Clash bits that trigger the flat score penalty.
    #[inline]
    pub const fn penalty_mask(&self) -> u64 {
        self.penalty_mask
    }

    /// Score penalty (`>= 0`) subtracted when `clash & penalty_mask != 0`.
    #[inline]
    pub const fn penalty(&self) -> i32 {
        self.penalty
    }

    /// Compute the clashing bitmask against an item.
    #[inline]
    pub const fn clash_bits(&self, item: Conflict) -> u64 {
        (item.has & self.rejects) | (item.rejects & self.has)
    }

    /// Whether the item has a hard-excluding conflict.
    #[inline]
    pub const fn is_excluded(&self, item: Conflict) -> bool {
        (self.clash_bits(item) & self.exclude_mask) != 0
    }

    /// Whether hard conflict exclusion can ever fire for this query.
    #[inline]
    pub const fn has_hard_exclude(&self) -> bool {
        self.exclude_mask != 0 && (self.has | self.rejects) != 0
    }

    /// Evaluate both masks against an item. Search and `explain` both use this.
    #[inline]
    pub const fn evaluate(&self, item: Conflict) -> ConflictOutcome {
        let bits = self.clash_bits(item);
        let excluded = (bits & self.exclude_mask) != 0;
        let penalized = !excluded && (bits & self.penalty_mask) != 0;
        ConflictOutcome {
            bits,
            excluded,
            penalty: if penalized { self.penalty } else { 0 },
        }
    }

    /// Apply both masks to `raw_score`, returning `None` if excluded.
    #[inline]
    pub const fn apply(&self, item: Conflict, raw_score: i32) -> Option<i32> {
        self.evaluate(item).score(raw_score)
    }
}

impl Default for ConflictRule {
    fn default() -> Self {
        Self::OFF
    }
}

/// An owned item record matching a [`Schema`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    /// Item identifier.
    pub id: Id,
    /// Candidate vector (`schema.dims()` int8 lanes).
    pub dims: Vec<i8>,
    /// Trait conflict masks.
    pub conflict: Conflict,
    /// Categorical set gates (`schema.gates()` entries).
    pub gates: Vec<Gate>,
    /// Closed-interval / scalar span slots (`schema.spans()` entries).
    pub spans: Vec<Option<Span>>,
    /// Geographic coordinates and optional item radius (`None` required when `!schema.geo()`).
    pub geo: Option<Geo>,
}

impl Record {
    /// Create a record for `schema` initialized with open gates, unset spans,
    /// empty conflict masks, and no location.
    pub fn for_schema(schema: Schema, id: Id, dims: Vec<i8>) -> Self {
        Self {
            id,
            dims,
            conflict: Conflict::default(),
            gates: vec![Gate::OPEN; usize::from(schema.gates())],
            spans: vec![None; usize::from(schema.spans())],
            geo: None,
        }
    }

    /// Borrow this record's fields as a [`RecordRef`].
    pub fn as_ref(&self) -> RecordRef<'_> {
        RecordRef {
            id: self.id,
            dims: &self.dims,
            conflict: self.conflict,
            gates: &self.gates,
            spans: &self.spans,
            geo: self.geo,
        }
    }
}

/// Borrowed view of a single item's fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordRef<'a> {
    /// Item identifier.
    pub id: Id,
    /// Candidate vector (`schema.dims()` lanes).
    pub dims: &'a [i8],
    /// Trait conflict masks.
    pub conflict: Conflict,
    /// Categorical set gates.
    pub gates: &'a [Gate],
    /// Interval/scalar spans.
    pub spans: &'a [Option<Span>],
    /// Optional location.
    pub geo: Option<Geo>,
}

impl RecordRef<'_> {
    /// Validate that field lengths and presence match `schema`.
    ///
    /// # Errors
    /// [`Error::SchemaMismatch`] if slice lengths or `geo` presence conflict with `schema`.
    pub const fn validate_for(self, schema: Schema) -> Result<(), Error> {
        if self.dims.len() != schema.dims as usize
            || self.gates.len() != schema.gates as usize
            || self.spans.len() != schema.spans as usize
            || (!schema.geo && self.geo.is_some())
        {
            return Err(Error::SchemaMismatch);
        }
        Ok(())
    }

    /// Convert to an owned [`Record`].
    pub fn to_owned_record(self) -> Record {
        Record {
            id: self.id,
            dims: self.dims.to_vec(),
            conflict: self.conflict,
            gates: self.gates.to_vec(),
            spans: self.spans.to_vec(),
            geo: self.geo,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_forbids_empty_intervals_and_handles_extremes() {
        assert_eq!(Span::new(5, 4), None);
        assert_eq!(Span::new(1, 0), None);
        assert_eq!(Span::new(i32::MAX, i32::MIN), None);

        let min_pt = Span::exact(i32::MIN);
        let max_pt = Span::exact(i32::MAX);
        assert!(min_pt.overlaps(Span::ALL));
        assert!(max_pt.overlaps(Span::ALL));
        assert!(!min_pt.overlaps(max_pt));

        let req = SpanFilter::required(Span::ALL);
        assert!(
            !req.allows(None),
            "missing value rejected even when span is ALL"
        );
        assert!(req.allows(Some(min_pt)));
    }

    #[test]
    fn schema_validation() {
        assert_eq!(Schema::new(128, 1, 4, true), Ok(Schema::DEFAULT));
        assert_eq!(Schema::new(0, 1, 4, true), Err(Error::BadSchema));
        assert_eq!(Schema::new(48, 1, 4, true), Err(Error::BadSchema));
        assert_eq!(Schema::new(512, 1, 4, true), Err(Error::BadSchema));
        assert_eq!(Schema::new(128, 5, 4, true), Err(Error::BadSchema));
        assert_eq!(Schema::new(128, 1, 17, true), Err(Error::BadSchema));
    }

    #[test]
    fn conflict_rule_validation_and_outcome() {
        assert_eq!(ConflictRule::new(0, 0, 0, 0, 5), Err(Error::BadQuery));
        assert_eq!(ConflictRule::new(0, 0, 0, 1, -1), Err(Error::BadQuery));
        assert_eq!(ConflictRule::penalize(0, 0, -1), Err(Error::BadQuery));
        assert_eq!(
            ConflictRule::penalize(1, 2, 0),
            Ok(ConflictRule::new(1, 2, 0, 0, 0).unwrap_or(ConflictRule::OFF))
        );

        let rule = ConflictRule::new(0, 0b11, 0b10, 0b01, 30).unwrap_or(ConflictRule::OFF);
        let soft = rule.evaluate(Conflict {
            has: 0b01,
            rejects: 0,
        });
        assert_eq!((soft.bits, soft.excluded, soft.penalty), (0b01, false, 30));
        assert_eq!(soft.score(100), Some(70));
        let hard = rule.evaluate(Conflict {
            has: 0b11,
            rejects: 0,
        });
        assert_eq!(
            (hard.excluded, hard.penalty, hard.score(100)),
            (true, 0, None)
        );
    }
}
