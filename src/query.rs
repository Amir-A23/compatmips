//! The search request: wire format, strict parsing and an encoder.
//!
//! Layout, little-endian, with `b = 12 + 2 × DIMS`:
//!
//! | offset | bytes | field |
//! |---|---|---|
//! | 0 | 4 | magic `CMQ1` |
//! | 4 | 2 | `k`, 1..=[`MAX_K`] |
//! | 6 | 2 | shard count, 1..=[`MAX_SHARDS_PER_REQUEST`] |
//! | 8 | 4 | exclusion count, 0..=[`MAX_EXCLUSIONS`] |
//! | 12 | `2 × DIMS` | query vector, int16 |
//! | `b` | 4 | viewer's groups |
//! | `b+4` | 4 | groups the viewer accepts |
//! | `b+8` | 8 | traits the viewer has |
//! | `b+16` | 8 | traits the viewer refuses |
//! | `b+24` | 1 | conflict mode: 0 off · 1 penalty · 2 exclude |
//! | `b+25` | 1 | flags: bits 0–3 attribute `i` unknown passes · bit 4 no location passes a radius |
//! | `b+26` | 2 | reserved, must be 0 |
//! | `b+28` | 4 | conflict penalty, ≥ 0 (must be 0 unless the mode is penalty) |
//! | `b+32` | 32 | four ranges: `min` i32, `max` i32 (`i32::MIN`, `i32::MAX` = open) |
//! | `b+64` | 4 | viewer latitude, 1e-5 degrees (`i32::MIN` = no location) |
//! | `b+68` | 4 | viewer longitude, 1e-5 degrees |
//! | `b+72` | 4 | radius in metres (0 = no distance filter) |
//! | `b+76` | 4 | reserved, must be 0 |
//! | `b+80` | 4 × shards | shard handles, priority order, distinct, non-zero |
//! | … | 16 × exclusions | item ids to skip, sorted ascending, unique |

use crate::Error;
use crate::dot::Weights;
use crate::filter::{ConflictMode, ConflictRule, Distance, Filters, Radius, Range};
use crate::record::{ATTRS, DIMS, ID_LEN, Id, UNKNOWN, location_ok};
use crate::wire::Cursor;

/// Request magic and version.
pub const REQUEST_MAGIC: [u8; 4] = *b"CMQ1";
/// Fixed header size before the shard handles.
pub const HEADER_LEN: usize = 12 + 2 * DIMS + 80;
/// Largest `k`.
pub const MAX_K: usize = 1_000;
/// Most shards one search may cover.
pub const MAX_SHARDS_PER_REQUEST: usize = 64;
/// Most excluded ids (e.g. items the viewer already acted on, or blocked).
pub const MAX_EXCLUSIONS: usize = 2_000_000;

/// Flag bit: items with no location pass a distance filter.
const LOCATION_UNKNOWN_PASSES: u8 = 1 << 4;
const FLAGS_ALL: u8 = 0x0F | LOCATION_UNKNOWN_PASSES;

/// A parsed search request. Shard handles and exclusions borrow the request
/// bytes (zero-copy), so a `Request` can't outlive its buffer.
#[derive(Clone, Debug)]
pub struct Request<'a> {
    /// How many hits to return.
    pub k: usize,
    /// Prepared query vector.
    pub weights: Weights,
    /// Hard filters.
    pub filters: Filters,
    /// Conflict rule.
    pub conflict: ConflictRule,
    shards: &'a [[u8; 4]],
    exclude: &'a [Id],
}

impl<'a> Request<'a> {
    /// Parse and validate a request.
    ///
    /// # Errors
    /// [`Error::BadLength`] for a truncated or over-long buffer,
    /// [`Error::BadK`], [`Error::TooManyExclusions`],
    /// [`Error::UnsortedExclusions`], or [`Error::BadRequest`] for anything
    /// else out of range.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        let mut cur = Cursor::new(bytes);
        if *cur.take::<4>()? != REQUEST_MAGIC {
            return Err(Error::BadRequest);
        }
        let k = usize::from(cur.u16()?);
        if k == 0 || k > MAX_K {
            return Err(Error::BadK);
        }
        let shard_count = usize::from(cur.u16()?);
        if shard_count == 0 || shard_count > MAX_SHARDS_PER_REQUEST {
            return Err(Error::BadRequest);
        }
        let exclude_count = usize::try_from(cur.u32()?).map_err(|_| Error::TooManyExclusions)?;
        if exclude_count > MAX_EXCLUSIONS {
            return Err(Error::TooManyExclusions);
        }

        let mut query = [0i16; DIMS];
        for (dst, src) in query
            .iter_mut()
            .zip(cur.take::<{ DIMS * 2 }>()?.as_chunks::<2>().0)
        {
            *dst = i16::from_le_bytes(*src);
        }

        let groups = cur.u32()?;
        let accepts = cur.u32()?;
        let has = cur.u64()?;
        let rejects = cur.u64()?;
        let mode = cur.u8()?;
        let flags = cur.u8()?;
        let reserved_a = cur.u16()?;
        let penalty = cur.i32()?;
        let mut ranges = [Range::OPEN; ATTRS];
        for (i, r) in ranges.iter_mut().enumerate() {
            let min = cur.i32()?;
            let max = cur.i32()?;
            if min > max {
                return Err(Error::BadRequest);
            }
            *r = Range {
                min,
                max,
                unknown_passes: flags & (1 << i) != 0,
            };
        }
        let lat = cur.i32()?;
        let lng = cur.i32()?;
        let radius_m = cur.u32()?;
        let reserved_b = cur.u32()?;

        let mode = match (mode, penalty) {
            (0, 0) => ConflictMode::Off,
            (1, p) if p >= 0 => ConflictMode::Penalty(p),
            (2, 0) => ConflictMode::Exclude,
            _ => return Err(Error::BadRequest),
        };
        if flags & !FLAGS_ALL != 0 || reserved_a != 0 || reserved_b != 0 || !location_ok(lat, lng) {
            return Err(Error::BadRequest);
        }

        let shard_bytes = cur.take_slice(shard_count.checked_mul(4).ok_or(Error::BadRequest)?)?;
        let shards = shard_bytes.as_chunks::<4>().0;
        for (i, h) in shards.iter().enumerate() {
            let dup = shards.get(..i).is_some_and(|before| before.contains(h));
            if *h == [0; 4] || dup {
                return Err(Error::BadRequest);
            }
        }

        let exclude_bytes = cur.take_slice(
            exclude_count
                .checked_mul(ID_LEN)
                .ok_or(Error::TooManyExclusions)?,
        )?;
        let exclude = exclude_bytes.as_chunks::<ID_LEN>().0;
        if exclude.windows(2).any(|w| matches!(w, [a, b] if a >= b)) {
            return Err(Error::UnsortedExclusions);
        }
        cur.finish()?;

        let distance = match (radius_m, lat == UNKNOWN) {
            (0, _) => Distance::Any,
            (_, true) => Distance::Nobody,
            (m, false) => Distance::Within(Radius::new(lat, lng, m)),
        };
        Ok(Self {
            k,
            weights: Weights::new(&query),
            filters: Filters {
                groups,
                accepts,
                ranges,
                distance,
                location_unknown_passes: flags & LOCATION_UNKNOWN_PASSES != 0,
            },
            conflict: ConflictRule { has, rejects, mode },
            shards,
            exclude,
        })
    }

    /// Shard handles in priority order.
    pub fn shards(&self) -> impl ExactSizeIterator<Item = u32> + 'a {
        self.shards.iter().map(|h| u32::from_le_bytes(*h))
    }

    /// Whether this item is excluded.
    #[inline]
    pub fn is_excluded(&self, id: &Id) -> bool {
        self.exclude.binary_search(id).is_ok()
    }
}

/// A search request to encode (for native callers, tests and benchmarks;
/// `js/compatmips.mjs` builds the same bytes in JavaScript).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestSpec {
    /// Hits wanted.
    pub k: u16,
    /// Query vector.
    pub query: [i16; DIMS],
    /// The viewer's groups.
    pub groups: u32,
    /// Groups the viewer accepts.
    pub accepts: u32,
    /// Traits the viewer has.
    pub has: u64,
    /// Traits the viewer refuses.
    pub rejects: u64,
    /// What a conflict does.
    pub conflict: ConflictMode,
    /// One range per attribute.
    pub ranges: [Range; ATTRS],
    /// The viewer's location in 1e-5 degrees, if any.
    pub location: Option<(i32, i32)>,
    /// Radius in metres (0 = no distance filter).
    pub radius_m: u32,
    /// Whether items with no location pass a distance filter.
    pub location_unknown_passes: bool,
    /// Shard handles, priority order.
    pub shards: Vec<u32>,
    /// Excluded ids (any order; sorted and de-duplicated on encode).
    pub exclude: Vec<Id>,
}

impl RequestSpec {
    /// A request with no filters and no conflict rule.
    pub fn new(k: u16, query: [i16; DIMS], shards: Vec<u32>) -> Self {
        Self {
            k,
            query,
            groups: u32::MAX,
            accepts: u32::MAX,
            has: 0,
            rejects: 0,
            conflict: ConflictMode::Off,
            ranges: [Range::OPEN; ATTRS],
            location: None,
            radius_m: 0,
            location_unknown_passes: false,
            shards,
            exclude: Vec::new(),
        }
    }

    /// The wire form.
    ///
    /// # Errors
    /// [`Error::BadRequest`] or [`Error::TooManyExclusions`] if the lists
    /// don't fit the format's counters.
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        let mut exclude = self.exclude.clone();
        exclude.sort_unstable();
        exclude.dedup();
        let shard_count = u16::try_from(self.shards.len()).map_err(|_| Error::BadRequest)?;
        let exclude_count = u32::try_from(exclude.len()).map_err(|_| Error::TooManyExclusions)?;
        let (lat, lng) = self.location.unwrap_or((UNKNOWN, UNKNOWN));
        let (mode, penalty) = match self.conflict {
            ConflictMode::Off => (0u8, 0i32),
            ConflictMode::Penalty(p) => (1, p),
            ConflictMode::Exclude => (2, 0),
        };
        let mut flags = 0u8;
        for (i, r) in self.ranges.iter().enumerate() {
            if r.unknown_passes {
                flags |= 1 << i;
            }
        }
        if self.location_unknown_passes {
            flags |= LOCATION_UNKNOWN_PASSES;
        }

        let mut out =
            Vec::with_capacity(HEADER_LEN + self.shards.len() * 4 + exclude.len() * ID_LEN);
        out.extend_from_slice(&REQUEST_MAGIC);
        out.extend_from_slice(&self.k.to_le_bytes());
        out.extend_from_slice(&shard_count.to_le_bytes());
        out.extend_from_slice(&exclude_count.to_le_bytes());
        for q in self.query {
            out.extend_from_slice(&q.to_le_bytes());
        }
        out.extend_from_slice(&self.groups.to_le_bytes());
        out.extend_from_slice(&self.accepts.to_le_bytes());
        out.extend_from_slice(&self.has.to_le_bytes());
        out.extend_from_slice(&self.rejects.to_le_bytes());
        out.extend_from_slice(&[mode, flags, 0, 0]);
        out.extend_from_slice(&penalty.to_le_bytes());
        for r in &self.ranges {
            out.extend_from_slice(&r.min.to_le_bytes());
            out.extend_from_slice(&r.max.to_le_bytes());
        }
        out.extend_from_slice(&lat.to_le_bytes());
        out.extend_from_slice(&lng.to_le_bytes());
        out.extend_from_slice(&self.radius_m.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        debug_assert_eq!(out.len(), HEADER_LEN);
        for h in &self.shards {
            out.extend_from_slice(&h.to_le_bytes());
        }
        for id in &exclude {
            out.extend_from_slice(id);
        }
        Ok(out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    fn spec() -> RequestSpec {
        let mut s = RequestSpec::new(100, [3; DIMS], vec![1, 2]);
        s.groups = 0b01;
        s.accepts = 0b10;
        s.conflict = ConflictMode::Penalty(500);
        s.ranges[2] = Range {
            min: -5,
            max: 5,
            unknown_passes: true,
        };
        s.location = Some((315_000, 10_169_000));
        s.radius_m = 5_000;
        s.exclude = vec![[9; 16], [1; 16], [9; 16]];
        s
    }

    #[test]
    fn round_trips() {
        let bytes = spec().encode().unwrap();
        let r = Request::parse(&bytes).unwrap();
        assert_eq!(r.k, 100);
        assert_eq!(r.shards().collect::<Vec<_>>(), vec![1, 2]);
        assert!(r.is_excluded(&[1; 16]) && r.is_excluded(&[9; 16]) && !r.is_excluded(&[5; 16]));
        assert_eq!((r.filters.groups, r.filters.accepts), (0b01, 0b10));
        assert_eq!(
            r.filters.ranges[2],
            Range {
                min: -5,
                max: 5,
                unknown_passes: true
            }
        );
        assert_eq!(r.filters.ranges[0], Range::OPEN);
        assert_eq!(r.conflict.mode, ConflictMode::Penalty(500));
        assert!(matches!(r.filters.distance, Distance::Within(_)));
    }

    #[test]
    fn radius_without_viewer_location_matches_nobody() {
        let mut s = spec();
        s.location = None;
        let bytes = s.encode().unwrap();
        assert_eq!(
            Request::parse(&bytes).unwrap().filters.distance,
            Distance::Nobody
        );
    }

    #[test]
    fn rejects_malformed_requests() {
        let good = spec().encode().unwrap();
        let b = 12 + 2 * DIMS; // first field after the query vector
        let patch = |offset: usize, value: u8| {
            let mut b = good.clone();
            b[offset] = value;
            Request::parse(&b).err()
        };
        assert_eq!(patch(0, b'X'), Some(Error::BadRequest), "magic");
        assert_eq!(patch(4, 0), Some(Error::BadK), "k = 0");
        assert_eq!(patch(b + 24, 3), Some(Error::BadRequest), "conflict mode");
        assert_eq!(
            patch(b + 24, 0),
            Some(Error::BadRequest),
            "penalty with mode off"
        );
        assert_eq!(patch(b + 25, 0x20), Some(Error::BadRequest), "unknown flag");
        assert_eq!(patch(b + 26, 1), Some(Error::BadRequest), "reserved");
        assert_eq!(
            patch(b + 31, 0x80),
            Some(Error::BadRequest),
            "negative penalty"
        );
        assert_eq!(patch(b + 79, 1), Some(Error::BadRequest), "reserved");
        assert_eq!(
            patch(b + 67, 0x7F),
            Some(Error::BadRequest),
            "latitude out of range"
        );
        assert_eq!(
            patch(HEADER_LEN, 2),
            Some(Error::BadRequest),
            "duplicate shard handle"
        );

        let mut inverted = spec();
        inverted.ranges[0] = Range {
            min: 5,
            max: 4,
            unknown_passes: false,
        };
        assert_eq!(
            Request::parse(&inverted.encode().unwrap()).err(),
            Some(Error::BadRequest)
        );

        let mut long = good.clone();
        long.push(0);
        assert_eq!(
            Request::parse(&long).err(),
            Some(Error::BadLength),
            "trailing byte"
        );
        assert_eq!(
            Request::parse(&good[..good.len() - 1]).err(),
            Some(Error::BadLength),
            "truncated"
        );

        let mut too_big_k = spec();
        too_big_k.k = 1_001;
        assert_eq!(
            Request::parse(&too_big_k.encode().unwrap()).err(),
            Some(Error::BadK)
        );
    }

    #[test]
    fn rejects_unsorted_exclusions_and_zero_handles() {
        let mut bytes = spec().encode().unwrap();
        let start = HEADER_LEN + 8;
        let (a, b) = bytes[start..start + 32].split_at_mut(16);
        a.swap_with_slice(b);
        assert_eq!(
            Request::parse(&bytes).err(),
            Some(Error::UnsortedExclusions)
        );

        let mut zero = spec();
        zero.shards = vec![0];
        assert_eq!(
            Request::parse(&zero.encode().unwrap()).err(),
            Some(Error::BadRequest)
        );
    }
}
