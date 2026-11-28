//! Hard filters and the conflict rule.
//!
//! Everything here is reciprocal: an item is shown to the viewer only if
//! each side is acceptable to the other.
//!
//! - Groups: the item must be in a group the viewer accepts, and the
//!   viewer must be in a group the item accepts. (`u32::MAX` accepts
//!   everyone; to make a gate one-sided, give the viewer every group.)
//! - Ranges: each of the four numeric attributes may have a `[min, max]`.
//!   Because the viewer writes the ranges, a range on the *item's* stored
//!   value can express either direction: "rent at most my budget" (a max on
//!   the item's rent) or "their budget at least my rent" (a min on the
//!   item's budget).
//! - Distance: within a radius of the viewer, on a sphere.
//! - Conflicts: a trait one side refuses that the other side has. The
//!   rule can lower the score by a fixed penalty or drop the item.

use crate::record::{ATTRS, Conflict, MAX_LAT, MAX_LNG, Meta, UNKNOWN};

/// Mean Earth radius in km (the haversine sphere).
const EARTH_KM: f64 = 6_371.008_8;
/// Distance slack, so rounding can only ever let an item through.
const DISTANCE_SLACK_KM: f64 = 0.001;
/// Km per degree of latitude, rounded down so boxes err wide.
const KM_PER_DEG_LAT_MIN: f64 = 110.5;
/// Km per degree of longitude at the equator, rounded down so boxes err wide.
const KM_PER_DEG_LNG_EQ: f64 = 111.0;
/// Units per degree in stored coordinates.
const UNITS_PER_DEG: f64 = 100_000.0;

/// The viewer's distance filter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Distance {
    /// No distance filter.
    Any,
    /// Within a radius of the viewer.
    Within(Radius),
    /// A radius is set but the viewer has no location, so nothing passes.
    Nobody,
}

/// A distance filter centred on the viewer.
///
/// A conservative integer bounding box rejects most far-away items before any
/// trigonometry. It only rejects points that are certainly outside, so the
/// haversine test decides every borderline case.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Radius {
    lat: f64,
    lng: f64,
    cos_lat: f64,
    max_km: f64,
    lat_box: (i64, i64),
    /// `None` when the box would reach a pole or cross the antimeridian.
    lng_box: Option<(i64, i64)>,
}

impl Radius {
    /// Centre (1e-5 degrees, as stored) and limit in metres.
    pub fn new(lat: i32, lng: i32, radius_m: u32) -> Self {
        let max_km = f64::from(radius_m) / 1_000.0 + DISTANCE_SLACK_KM;
        let lat_deg = f64::from(lat) / UNITS_PER_DEG;
        let dlat_deg = max_km / KM_PER_DEG_LAT_MIN;
        let lat_box = (
            units_floor(lat_deg - dlat_deg).max(-i64::from(MAX_LAT)),
            units_ceil(lat_deg + dlat_deg).min(i64::from(MAX_LAT)),
        );
        // Longitude degrees shrink towards the poles: size the box for its
        // most poleward latitude.
        let far_lat = lat_deg.abs() + dlat_deg;
        let lng_box = if far_lat < 89.0 {
            let dlng_deg = max_km / (KM_PER_DEG_LNG_EQ * far_lat.to_radians().cos());
            let lng_deg = f64::from(lng) / UNITS_PER_DEG;
            let (lo, hi) = (
                units_floor(lng_deg - dlng_deg),
                units_ceil(lng_deg + dlng_deg),
            );
            (lo >= -i64::from(MAX_LNG) && hi <= i64::from(MAX_LNG)).then_some((lo, hi))
        } else {
            None
        };
        let lat_rad = rad(lat);
        Self {
            lat: lat_rad,
            lng: rad(lng),
            cos_lat: lat_rad.cos(),
            max_km,
            lat_box,
            lng_box,
        }
    }

    /// Whether a point (1e-5 degrees) is within range: box first, then haversine.
    #[inline]
    pub fn contains(&self, lat: i32, lng: i32) -> bool {
        let (lat_i, lng_i) = (i64::from(lat), i64::from(lng));
        if lat_i < self.lat_box.0 || lat_i > self.lat_box.1 {
            return false;
        }
        if let Some((lo, hi)) = self.lng_box
            && (lng_i < lo || lng_i > hi)
        {
            return false;
        }
        self.km_to(lat, lng) <= self.max_km
    }

    /// Great-circle distance in km from the centre.
    pub fn km_to(&self, lat: i32, lng: i32) -> f64 {
        let lat2 = rad(lat);
        let half_dlat = (lat2 - self.lat) * 0.5;
        let half_dlng = (rad(lng) - self.lng) * 0.5;
        let a = half_dlat.sin().powi(2) + self.cos_lat * lat2.cos() * half_dlng.sin().powi(2);
        2.0 * EARTH_KM * a.clamp(0.0, 1.0).sqrt().asin()
    }
}

/// Degrees → stored units, rounded down, with one unit of margin.
#[allow(clippy::cast_possible_truncation)] // |deg| is a few hundred at most
fn units_floor(deg: f64) -> i64 {
    (deg * UNITS_PER_DEG).floor() as i64 - 1
}

/// Degrees → stored units, rounded up, with one unit of margin.
#[allow(clippy::cast_possible_truncation)]
fn units_ceil(deg: f64) -> i64 {
    (deg * UNITS_PER_DEG).ceil() as i64 + 1
}

fn rad(units: i32) -> f64 {
    (f64::from(units) / UNITS_PER_DEG).to_radians()
}

/// An inclusive range on one attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    /// Smallest value allowed.
    pub min: i32,
    /// Largest value allowed.
    pub max: i32,
    /// Whether an item with this attribute unknown passes.
    pub unknown_passes: bool,
}

impl Range {
    /// No constraint.
    pub const OPEN: Self = Self {
        min: i32::MIN,
        max: i32::MAX,
        unknown_passes: true,
    };

    /// Whether this range constrains anything.
    pub const fn is_open(&self) -> bool {
        self.min == i32::MIN && self.max == i32::MAX && self.unknown_passes
    }

    /// Whether a stored value passes.
    #[inline]
    pub const fn allows(&self, v: i32) -> bool {
        if v == UNKNOWN {
            self.unknown_passes
        } else {
            self.min <= v && v <= self.max
        }
    }
}

/// The request's hard filters, with the viewer fields they need.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Filters {
    /// The viewer's groups.
    pub groups: u32,
    /// Groups the viewer accepts.
    pub accepts: u32,
    /// One range per attribute.
    pub ranges: [Range; ATTRS],
    /// Distance from the viewer.
    pub distance: Distance,
    /// Whether items with no location pass a distance filter.
    pub location_unknown_passes: bool,
}

impl Filters {
    /// Filters that let everything through.
    pub const OPEN: Self = Self {
        groups: u32::MAX,
        accepts: u32::MAX,
        ranges: [Range::OPEN; ATTRS],
        distance: Distance::Any,
        location_unknown_passes: false,
    };

    /// Whether the request has filters selective enough that checking the
    /// filter fields before the dot product saves work.
    #[inline]
    pub fn has_selective_filter(&self) -> bool {
        !matches!(self.distance, Distance::Any) || self.ranges.iter().any(|r| !r.is_open())
    }

    /// Whether an item passes every hard filter.
    #[inline]
    pub fn passes(&self, m: &Meta) -> bool {
        self.groups_ok(m) && self.ranges_ok(m) && self.distance_ok(m)
    }

    /// Both ways: the viewer accepts the item's group, and the item accepts
    /// the viewer's.
    #[inline]
    fn groups_ok(&self, m: &Meta) -> bool {
        m.groups & self.accepts != 0 && self.groups & m.accepts != 0
    }

    fn ranges_ok(&self, m: &Meta) -> bool {
        self.ranges.iter().zip(&m.attrs).all(|(r, &v)| r.allows(v))
    }

    fn distance_ok(&self, m: &Meta) -> bool {
        match self.distance {
            Distance::Any => true,
            Distance::Nobody => false,
            Distance::Within(r) => {
                if m.has_location() {
                    r.contains(m.lat, m.lng)
                } else {
                    self.location_unknown_passes
                }
            }
        }
    }
}

/// What the conflict rule does to a conflicting item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConflictMode {
    /// Conflicts are ignored.
    Off,
    /// Subtract this (≥ 0) from the score.
    Penalty(i32),
    /// Drop the item.
    Exclude,
}

/// The viewer's side of the conflict rule.
///
/// A conflict is a trait the viewer refuses that the item has, or a trait the
/// item refuses that the viewer has. Checking it is two ANDs and an OR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConflictRule {
    /// Traits the viewer has.
    pub has: u64,
    /// Traits the viewer refuses.
    pub rejects: u64,
    /// What a conflict does.
    pub mode: ConflictMode,
}

impl ConflictRule {
    /// No conflict rule.
    pub const OFF: Self = Self {
        has: 0,
        rejects: 0,
        mode: ConflictMode::Off,
    };

    /// Whether the item and the viewer conflict.
    #[inline]
    pub const fn conflicts(&self, c: Conflict) -> bool {
        (c.has & self.rejects) | (c.rejects & self.has) != 0
    }

    /// The item's score after the rule, or `None` if it's dropped.
    #[inline]
    pub fn apply(&self, c: Conflict, score: i32) -> Option<i32> {
        match self.mode {
            ConflictMode::Off => Some(score),
            ConflictMode::Penalty(p) => {
                // Branch-free: conflicts are unpredictable from item to item.
                Some(score.saturating_sub(p * i32::from(self.conflicts(c))))
            }
            ConflictMode::Exclude => (!self.conflicts(c)).then_some(score),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta() -> Meta {
        Meta {
            groups: 0b01,
            accepts: 0b10,
            attrs: [1_000, UNKNOWN, 5, 0],
            lat: 315_000,
            lng: 10_169_000,
        }
    }

    #[test]
    fn groups_are_checked_both_ways() {
        let mut f = Filters::OPEN;
        f.groups = 0b10;
        f.accepts = 0b01;
        assert!(f.passes(&meta()));
        f.accepts = 0b10; // the viewer doesn't accept the item's group
        assert!(!f.passes(&meta()));
        f.accepts = 0b01;
        f.groups = 0b01; // the item doesn't accept the viewer's group
        assert!(!f.passes(&meta()));
    }

    #[test]
    fn ranges_and_unknown_values() {
        let mut f = Filters::OPEN;
        f.ranges[0] = Range {
            min: 0,
            max: 1_000,
            unknown_passes: false,
        };
        assert!(f.passes(&meta()));
        f.ranges[0].max = 999;
        assert!(!f.passes(&meta()));
        f.ranges[0] = Range::OPEN;
        f.ranges[1] = Range {
            min: 0,
            max: 10,
            unknown_passes: false,
        };
        assert!(!f.passes(&meta()), "unknown fails unless allowed");
        f.ranges[1].unknown_passes = true;
        assert!(f.passes(&meta()));
        assert!(f.has_selective_filter());
    }

    #[test]
    fn distance_with_box_and_haversine() {
        // 0.01 degrees of latitude is about 1.11 km.
        let r = Radius::new(315_000, 10_169_000, 1_200);
        assert!(r.contains(316_000, 10_169_000));
        assert!(!r.contains(317_000, 10_169_000));
        assert!((r.km_to(316_000, 10_169_000) - 1.112).abs() < 0.01);

        let mut f = Filters::OPEN;
        f.distance = Distance::Within(r);
        let mut far = meta();
        far.lat = UNKNOWN;
        far.lng = UNKNOWN;
        assert!(!f.passes(&far));
        f.location_unknown_passes = true;
        assert!(f.passes(&far));
        f.distance = Distance::Nobody;
        assert!(!f.passes(&meta()));
    }

    #[test]
    fn distance_near_poles_and_antimeridian() {
        let r = Radius::new(8_990_000, 17_999_000, 50_000);
        assert!(
            r.contains(8_995_000, -17_999_000),
            "across the antimeridian near the pole"
        );
        let r = Radius::new(0, 17_999_900, 1_000);
        assert!(
            r.contains(0, -17_999_900),
            "0.0002 degrees (about 22 m) across the antimeridian"
        );
    }

    #[test]
    fn conflict_rule() {
        let item = Conflict {
            has: 0b100,
            rejects: 0b001,
        };
        let penalty = ConflictRule {
            has: 0,
            rejects: 0b100,
            mode: ConflictMode::Penalty(40),
        };
        assert_eq!(
            penalty.apply(item, 100),
            Some(60),
            "viewer refuses what the item has"
        );
        let other_way = ConflictRule {
            has: 0b001,
            rejects: 0,
            mode: ConflictMode::Exclude,
        };
        assert_eq!(
            other_way.apply(item, 100),
            None,
            "item refuses what the viewer has"
        );
        let clear = ConflictRule {
            has: 0b010,
            rejects: 0b010,
            mode: ConflictMode::Exclude,
        };
        assert_eq!(clear.apply(item, 100), Some(100));
        assert_eq!(ConflictRule::OFF.apply(item, i32::MIN), Some(i32::MIN));
        let big = ConflictRule {
            has: 0,
            rejects: 0b100,
            mode: ConflictMode::Penalty(i32::MAX),
        };
        assert_eq!(big.apply(item, i32::MIN + 5), Some(i32::MIN), "saturates");
    }
}
