//! The item record and how it is split in memory.
//!
//! An item is anything that can be recommended to someone who can, in turn,
//! be recommended to it: a person on a two-sided platform, a job and a
//! candidate, a mentor and a mentee. Every item has a candidate vector, two
//! eligibility masks, two conflict masks, four numeric attributes and an
//! optional location.
//!
//! A record is `16 + DIMS + 48` bytes (176 with the default 128 lanes).
//! Wire layout, little-endian:
//!
//! | offset | bytes | field |
//! |---|---|---|
//! | 0 | 16 | item id (any 16 bytes, e.g. a UUID) |
//! | 16 | `DIMS` | candidate vector, int8 |
//! | `m` | 4 | `groups`: categories this item belongs to (bitmask) |
//! | `m+4` | 4 | `accepts`: categories this item accepts in a counterpart |
//! | `m+8` | 8 | `has`: traits this item has (bitmask) |
//! | `m+16` | 8 | `rejects`: traits this item refuses in a counterpart |
//! | `m+24` | 16 | `attrs`: four numeric attributes, i32 ([`UNKNOWN`] = not set) |
//! | `m+40` | 4 | latitude, 1e-5 degrees ([`UNKNOWN`] = no location) |
//! | `m+44` | 4 | longitude, 1e-5 degrees ([`UNKNOWN`] = no location) |
//!
//! where `m = 16 + DIMS`.
//!
//! In memory each record becomes an [`Id`], a [`Row`] (the vector), a
//! [`Conflict`] entry and a [`Meta`]. Only the row is read for most items;
//! the rest is touched only by items good enough to make the cut.

use crate::Error;
use crate::wire::Cursor;

/// Lanes per vector: 128 by default, or 32, 64 or 256 with the `dims32`,
/// `dims64` or `dims256` feature.
pub const DIMS: usize = if cfg!(feature = "dims256") {
    256
} else if cfg!(feature = "dims64") {
    64
} else if cfg!(feature = "dims32") {
    32
} else {
    128
};

const _: () = assert!(
    (cfg!(feature = "dims32") as u8)
        + (cfg!(feature = "dims64") as u8)
        + (cfg!(feature = "dims256") as u8)
        <= 1,
    "enable at most one of dims32, dims64, dims256"
);
// The SIMD dot product works on 32 lanes at a time, and the int32 sum can't
// overflow up to 256 lanes (see `dot`).
const _: () = assert!(DIMS.is_multiple_of(32) && DIMS >= 32 && DIMS <= 256);

/// Size of an item id.
pub const ID_LEN: usize = 16;
/// Bytes after the vector.
pub const FIELDS_LEN: usize = 48;
/// Size of one serialized record.
pub const RECORD_LEN: usize = ID_LEN + DIMS + FIELDS_LEN;
/// Numeric attributes per item.
pub const ATTRS: usize = 4;
/// "Not set", for an attribute or a coordinate.
pub const UNKNOWN: i32 = i32::MIN;
/// Largest |latitude| accepted, in 1e-5 degrees.
pub const MAX_LAT: i32 = 9_000_000;
/// Largest |longitude| accepted, in 1e-5 degrees.
pub const MAX_LNG: i32 = 18_000_000;

/// An item id: 16 bytes, compared in byte order.
pub type Id = [u8; ID_LEN];

/// The candidate vector, the only thing the scan reads for most items.
/// Aligned to 32 bytes so each 32-lane block is one aligned pair of loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(32))]
pub struct Row {
    /// Candidate vector lanes.
    pub dims: [i8; DIMS],
}

const _: () = assert!(size_of::<Row>() == DIMS);

/// Conflict masks, in their own column so items rejected by the score
/// threshold never read them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Conflict {
    /// Traits this item has.
    pub has: u64,
    /// Traits this item refuses in a counterpart.
    pub rejects: u64,
}

/// Fields for the hard filters, read only for items good enough to keep (or
/// first, when a request has selective filters).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Meta {
    /// Categories this item belongs to.
    pub groups: u32,
    /// Categories this item accepts in a counterpart.
    pub accepts: u32,
    /// Numeric attributes ([`UNKNOWN`] = not set).
    pub attrs: [i32; ATTRS],
    /// Latitude, 1e-5 degrees ([`UNKNOWN`] = no location).
    pub lat: i32,
    /// Longitude, 1e-5 degrees.
    pub lng: i32,
}

impl Meta {
    /// Whether the item has a location.
    pub const fn has_location(&self) -> bool {
        self.lat != UNKNOWN
    }
}

/// A validated record, split for storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parsed {
    /// Item id.
    pub id: Id,
    /// Vector row.
    pub row: Row,
    /// Conflict masks.
    pub conflict: Conflict,
    /// Filter fields.
    pub meta: Meta,
}

/// Whether a coordinate pair is valid: both unknown, or both in range.
pub(crate) const fn location_ok(lat: i32, lng: i32) -> bool {
    if lat == UNKNOWN || lng == UNKNOWN {
        lat == lng
    } else {
        lat.unsigned_abs() <= MAX_LAT.unsigned_abs() && lng.unsigned_abs() <= MAX_LNG.unsigned_abs()
    }
}

/// Validate and split one serialized record.
///
/// # Errors
/// [`Error::BadRecord`] for an out-of-range location, or one coordinate set
/// without the other.
pub fn parse(rec: &[u8; RECORD_LEN]) -> Result<Parsed, Error> {
    let mut c = Cursor::new(rec);
    let id = *c.take::<ID_LEN>()?;
    let dims = c.take::<DIMS>()?.map(u8::cast_signed);
    let groups = c.u32()?;
    let accepts = c.u32()?;
    let has = c.u64()?;
    let rejects = c.u64()?;
    let mut attrs = [0i32; ATTRS];
    for a in &mut attrs {
        *a = c.i32()?;
    }
    let lat = c.i32()?;
    let lng = c.i32()?;
    c.finish()?;

    if !location_ok(lat, lng) {
        return Err(Error::BadRecord);
    }
    Ok(Parsed {
        id,
        row: Row { dims },
        conflict: Conflict { has, rejects },
        meta: Meta {
            groups,
            accepts,
            attrs,
            lat,
            lng,
        },
    })
}

/// A record to serialize: the inverse of [`parse`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordSpec {
    /// Item id.
    pub id: Id,
    /// Candidate vector.
    pub dims: [i8; DIMS],
    /// Categories this item belongs to.
    pub groups: u32,
    /// Categories this item accepts in a counterpart.
    pub accepts: u32,
    /// Traits this item has.
    pub has: u64,
    /// Traits this item refuses in a counterpart.
    pub rejects: u64,
    /// Numeric attributes ([`UNKNOWN`] = not set).
    pub attrs: [i32; ATTRS],
    /// Location in 1e-5 degrees, if any.
    pub location: Option<(i32, i32)>,
}

impl RecordSpec {
    /// An item in every group, accepting every group, with no traits,
    /// unknown attributes and no location.
    pub const fn new(id: Id, dims: [i8; DIMS]) -> Self {
        Self {
            id,
            dims,
            groups: u32::MAX,
            accepts: u32::MAX,
            has: 0,
            rejects: 0,
            attrs: [UNKNOWN; ATTRS],
            location: None,
        }
    }

    /// The wire form.
    pub fn encode(&self) -> [u8; RECORD_LEN] {
        let mut out = [0u8; RECORD_LEN];
        let (lat, lng) = self.location.unwrap_or((UNKNOWN, UNKNOWN));
        let attrs: Vec<u8> = self.attrs.iter().flat_map(|a| a.to_le_bytes()).collect();
        let parts: [&[u8]; 9] = [
            &self.id,
            &self.dims.map(i8::cast_unsigned),
            &self.groups.to_le_bytes(),
            &self.accepts.to_le_bytes(),
            &self.has.to_le_bytes(),
            &self.rejects.to_le_bytes(),
            &attrs,
            &lat.to_le_bytes(),
            &lng.to_le_bytes(),
        ];
        let mut at = 0;
        for part in parts {
            for (dst, src) in out.iter_mut().skip(at).zip(part) {
                *dst = *src;
            }
            at += part.len();
        }
        debug_assert_eq!(at, RECORD_LEN);
        out
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    fn spec() -> RecordSpec {
        RecordSpec {
            groups: 0b01,
            accepts: 0b10,
            has: 1 << 40,
            rejects: 0b101,
            attrs: [900, UNKNOWN, -3, 2_500],
            location: Some((315_000, 10_169_000)),
            ..RecordSpec::new(
                [7; ID_LEN],
                core::array::from_fn(|i| i8::try_from(i % 100).unwrap() - 50),
            )
        }
    }

    #[test]
    fn round_trips() {
        let s = spec();
        let p = parse(&s.encode()).unwrap();
        assert_eq!(p.id, s.id);
        assert_eq!(p.row.dims, s.dims);
        assert_eq!(
            p.conflict,
            Conflict {
                has: 1 << 40,
                rejects: 0b101
            }
        );
        assert_eq!((p.meta.groups, p.meta.accepts), (0b01, 0b10));
        assert_eq!(p.meta.attrs, [900, UNKNOWN, -3, 2_500]);
        assert_eq!((p.meta.lat, p.meta.lng), (315_000, 10_169_000));
        assert!(p.meta.has_location());
    }

    #[test]
    fn rejects_bad_locations() {
        let mut s = spec();
        s.location = Some((MAX_LAT + 1, 0));
        assert_eq!(parse(&s.encode()), Err(Error::BadRecord));
        s.location = Some((0, -MAX_LNG - 1));
        assert_eq!(parse(&s.encode()), Err(Error::BadRecord));
        s.location = Some((UNKNOWN, 5));
        assert_eq!(parse(&s.encode()), Err(Error::BadRecord), "half a location");
        s.location = None;
        assert!(!parse(&s.encode()).unwrap().meta.has_location());
    }
}
