//! Compiled query-side eligibility filters and two-way geographic radius checks.

use crate::schema::{Gate, Geo, MAX_GATES, MAX_LAT, MAX_LNG, MAX_SPANS, Schema, Span, SpanFilter};

/// Mean Earth radius in km (haversine sphere).
const EARTH_KM: f64 = 6_371.008_8;
/// Slack in km (1 metre) so floating-point rounding errs slightly inclusive.
pub(crate) const DISTANCE_SLACK_KM: f64 = 0.001;
/// Conservative km per degree of latitude (rounded down so bounding boxes err wide).
const KM_PER_DEG_LAT_MIN: f64 = 110.5;
/// Conservative km per degree of longitude at the equator.
const KM_PER_DEG_LNG_EQ: f64 = 111.0;
/// Stored coordinate units per degree (`1e-5` degrees).
const UNITS_PER_DEG: f64 = 100_000.0;

/// Great-circle distance in km between two `(lat, lng)` points in `1e-5` degrees.
#[inline]
pub fn haversine_km(lat1: i32, lng1: i32, lat2: i32, lng2: i32) -> f64 {
    let r_lat1 = rad(lat1);
    great_circle_km(r_lat1, rad(lng1), r_lat1.cos(), lat2, lng2)
}

/// Haversine distance from a point given in radians (with its latitude's
/// cosine precomputed) to a point in `1e-5` degrees.
#[inline]
fn great_circle_km(lat1_rad: f64, lng1_rad: f64, cos_lat1: f64, lat2: i32, lng2: i32) -> f64 {
    let lat2_rad = rad(lat2);
    let half_dlat = (lat2_rad - lat1_rad) * 0.5;
    let half_dlng = (rad(lng2) - lng1_rad) * 0.5;
    let a = half_dlat.sin().powi(2) + cos_lat1 * lat2_rad.cos() * half_dlng.sin().powi(2);
    2.0 * EARTH_KM * a.clamp(0.0, 1.0).sqrt().asin()
}

/// Precomputed integer bounding box + viewer trig constants for distance filtering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ViewerOrigin {
    lat_rad: f64,
    lng_rad: f64,
    cos_lat: f64,
    /// Present when the viewer sets `radius_m > 0`.
    viewer_limit: Option<ViewerBox>,
    missing_geo_passes: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ViewerBox {
    max_km: f64,
    lat_box: (i64, i64),
    lng_box: Option<(i64, i64)>,
}

impl ViewerOrigin {
    pub(crate) fn new(lat: i32, lng: i32, radius_m: u32, missing_geo_passes: bool) -> Self {
        let viewer_limit = (radius_m > 0).then(|| {
            let max_km = f64::from(radius_m) / 1_000.0 + DISTANCE_SLACK_KM;
            let lat_deg = f64::from(lat) / UNITS_PER_DEG;
            let dlat_deg = max_km / KM_PER_DEG_LAT_MIN;
            let lat_box = (
                units_floor(lat_deg - dlat_deg).max(-i64::from(MAX_LAT)),
                units_ceil(lat_deg + dlat_deg).min(i64::from(MAX_LAT)),
            );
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
            ViewerBox {
                max_km,
                lat_box,
                lng_box,
            }
        });
        let lat_rad = rad(lat);
        Self {
            lat_rad,
            lng_rad: rad(lng),
            cos_lat: lat_rad.cos(),
            viewer_limit,
            missing_geo_passes,
        }
    }

    #[inline]
    pub(crate) fn km_to(&self, lat: i32, lng: i32) -> f64 {
        great_circle_km(self.lat_rad, self.lng_rad, self.cos_lat, lat, lng)
    }

    #[inline]
    fn allows(&self, item: Option<Geo>) -> bool {
        let Some(g) = item else {
            return self.viewer_limit.is_none() || self.missing_geo_passes;
        };
        let item_has_limit = g.max_radius_m > 0;
        match (self.viewer_limit, item_has_limit) {
            (None, false) => true,
            (Some(vbox), false) => self.within_box_and_km(&vbox, g.lat(), g.lng(), vbox.max_km),
            (None, true) => {
                let item_max_km = f64::from(g.max_radius_m) / 1_000.0 + DISTANCE_SLACK_KM;
                self.km_to(g.lat(), g.lng()) <= item_max_km
            }
            (Some(vbox), true) => {
                let item_max_km = f64::from(g.max_radius_m) / 1_000.0 + DISTANCE_SLACK_KM;
                let max_km = vbox.max_km.min(item_max_km);
                self.within_box_and_km(&vbox, g.lat(), g.lng(), max_km)
            }
        }
    }

    #[inline]
    fn within_box_and_km(&self, vbox: &ViewerBox, lat: i32, lng: i32, max_km: f64) -> bool {
        let (lat_i, lng_i) = (i64::from(lat), i64::from(lng));
        if lat_i < vbox.lat_box.0 || lat_i > vbox.lat_box.1 {
            return false;
        }
        if let Some((lo, hi)) = vbox.lng_box
            && (lng_i < lo || lng_i > hi)
        {
            return false;
        }
        self.km_to(lat, lng) <= max_km
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "|deg * 1e5| <= ~3.6e7 fits easily in i64"
)]
fn units_floor(deg: f64) -> i64 {
    (deg * UNITS_PER_DEG).floor() as i64 - 1
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "|deg * 1e5| <= ~3.6e7 fits easily in i64"
)]
fn units_ceil(deg: f64) -> i64 {
    (deg * UNITS_PER_DEG).ceil() as i64 + 1
}

fn rad(units: i32) -> f64 {
    (f64::from(units) / UNITS_PER_DEG).to_radians()
}

/// Compiled distance rule for a single query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum DistanceRule {
    /// Schema has `geo == false`.
    Disabled,
    /// Viewer has no location and `radius_m == 0`; only items with `max_radius_m == 0` pass.
    NoViewerOrigin,
    /// Viewer requested `radius_m > 0` without providing a location; nothing passes.
    Nobody,
    /// Viewer provided a location (with optional `radius_m`).
    Origin(ViewerOrigin),
}

impl DistanceRule {
    pub(crate) fn compile(
        schema: Schema,
        location: Option<(i32, i32)>,
        radius_m: u32,
        missing_geo_passes: bool,
    ) -> Self {
        if !schema.geo() {
            return Self::Disabled;
        }
        match (location, radius_m) {
            (None, 0) => Self::NoViewerOrigin,
            (None, _) => Self::Nobody,
            (Some((lat, lng)), r) => {
                Self::Origin(ViewerOrigin::new(lat, lng, r, missing_geo_passes))
            }
        }
    }

    #[inline]
    pub(crate) fn allows(&self, item: Option<Geo>) -> bool {
        match self {
            Self::Disabled => true,
            Self::Nobody => false,
            Self::NoViewerOrigin => item.is_none_or(|g| g.max_radius_m == 0),
            Self::Origin(origin) => origin.allows(item),
        }
    }

    #[inline]
    pub(crate) fn distance_km(&self, item: Option<Geo>) -> Option<f64> {
        match (self, item) {
            (Self::Origin(origin), Some(g)) => Some(origin.km_to(g.lat(), g.lng())),
            _ => None,
        }
    }

    /// Whether passing items may incur haversine trigonometry.
    #[inline]
    pub(crate) const fn uses_trig(&self) -> bool {
        matches!(
            self,
            Self::Origin(ViewerOrigin {
                viewer_limit: Some(_),
                ..
            })
        )
    }
}

/// Per-check results for one item, produced by [`CompiledFilters::report`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FilterReport {
    /// One entry per gate in `0..schema.gates()`.
    pub(crate) gates: Vec<bool>,
    /// One entry per span slot in `0..schema.spans()`.
    pub(crate) spans: Vec<bool>,
    /// Whether the geographic distance rule passed.
    pub(crate) distance: bool,
}

impl FilterReport {
    /// Whether every check passed (what [`CompiledFilters::passes`] returns).
    pub(crate) fn all_passed(&self) -> bool {
        self.distance && self.gates.iter().all(|&ok| ok) && self.spans.iter().all(|&ok| ok)
    }
}

/// Stack-allocated compiled hard filters for fast inner-loop evaluation.
///
/// [`CompiledFilters::passes`] (search) and [`CompiledFilters::report`]
/// (`explain`) apply the same three checks: gates, span slots, then distance.
/// A new kind of filter must be added to both; the
/// `passes_agrees_with_report` test checks they stay in step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CompiledFilters {
    gates: [Gate; MAX_GATES as usize],
    gate_count: usize,
    any_gate_constrained: bool,
    spans: [SpanFilter; MAX_SPANS as usize],
    span_count: usize,
    any_span_constrained: bool,
    pub(crate) distance: DistanceRule,
}

#[expect(
    clippy::indexing_slicing,
    reason = "gate_count <= MAX_GATES and span_count <= MAX_SPANS are asserted in new"
)]
impl CompiledFilters {
    pub(crate) fn new(
        schema: Schema,
        gates: &[Gate],
        spans: &[SpanFilter],
        location: Option<(i32, i32)>,
        radius_m: u32,
        missing_geo_passes: bool,
    ) -> Self {
        assert!(
            gates.len() <= usize::from(MAX_GATES) && spans.len() <= usize::from(MAX_SPANS),
            "validated gate and span counts"
        );
        let mut gate_arr = [Gate::OPEN; MAX_GATES as usize];
        gate_arr[..gates.len()].copy_from_slice(gates);
        let mut span_arr = [SpanFilter::OPEN; MAX_SPANS as usize];
        span_arr[..spans.len()].copy_from_slice(spans);
        Self {
            gates: gate_arr,
            gate_count: gates.len(),
            // Even `Gate::OPEN` rejects an item with `groups == 0` or `accepts == 0`,
            // so gates are always evaluated; this flag only guides `ScanOrder::Auto`.
            any_gate_constrained: gates.iter().any(|g| !g.is_open()),
            spans: span_arr,
            span_count: spans.len(),
            any_span_constrained: spans.iter().any(|s| !s.is_open()),
            distance: DistanceRule::compile(schema, location, radius_m, missing_geo_passes),
        }
    }

    /// Whether any filter could plausibly reject enough items to justify probing.
    #[inline]
    pub(crate) const fn worth_probing(&self) -> bool {
        self.any_gate_constrained
            || self.any_span_constrained
            || !matches!(self.distance, DistanceRule::Disabled)
    }

    /// Whether an item passes every hard filter. `span(slot)` reads the item's
    /// span slots and `geo()` its location, each only if needed.
    #[inline]
    pub(crate) fn passes(
        &self,
        item_gates: &[Gate],
        span: impl Fn(usize) -> Option<Span>,
        geo: impl FnOnce() -> Option<Geo>,
    ) -> bool {
        self.gates[..self.gate_count]
            .iter()
            .zip(item_gates)
            .all(|(&q, &it)| q.matches(it))
            && (!self.any_span_constrained
                || self.spans[..self.span_count]
                    .iter()
                    .enumerate()
                    .all(|(slot, q)| q.allows(span(slot))))
            && self.distance.allows(geo())
    }

    /// The result of every check for one item, for `explain`.
    pub(crate) fn report(
        &self,
        item_gates: &[Gate],
        span: impl Fn(usize) -> Option<Span>,
        geo: Option<Geo>,
    ) -> FilterReport {
        FilterReport {
            gates: self.gates[..self.gate_count]
                .iter()
                .zip(item_gates)
                .map(|(&q, &it)| q.matches(it))
                .collect(),
            spans: self.spans[..self.span_count]
                .iter()
                .enumerate()
                .map(|(slot, q)| q.allows(span(slot)))
                .collect(),
            distance: self.distance.allows(geo),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_way_distance_enforces_both_radii() {
        let schema = Schema::DEFAULT;
        // ~1.11 km apart along latitude.
        let origin = (315_000, 10_169_000);
        let item_near_strict = Geo::new(316_000, 10_169_000, 500); // 500 m item cap: too far
        let item_near_wide = Geo::new(316_000, 10_169_000, 2_000); // 2 km item cap: within range
        let item_near_open = Geo::point(316_000, 10_169_000);

        // Viewer allows 5 km, but item_near_strict only travels 500 m.
        let rule = DistanceRule::compile(schema, Some(origin), 5_000, false);
        assert!(!rule.allows(item_near_strict));
        assert!(rule.allows(item_near_wide));
        assert!(rule.allows(item_near_open));

        // The viewer sets no radius (0), so the item's own max_radius_m still applies.
        let viewer_open = DistanceRule::compile(schema, Some(origin), 0, false);
        assert!(!viewer_open.allows(item_near_strict));
        assert!(viewer_open.allows(item_near_wide));
        assert!(viewer_open.allows(None));

        // Viewer provides no location at all: items requiring a radius cannot match.
        let no_loc = DistanceRule::compile(schema, None, 0, false);
        assert!(!no_loc.allows(item_near_wide));
        assert!(no_loc.allows(item_near_open));
        assert!(no_loc.allows(None));
    }

    #[test]
    fn passes_agrees_with_report() {
        let schema = Schema::new(32, 2, 3, true).unwrap_or(Schema::DEFAULT);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut pick = |n: u64| next() % n;
        let gate = |bits: u64| Gate {
            groups: u32::try_from(bits & 0b111).unwrap_or(1),
            accepts: u32::try_from((bits >> 3) & 0b111).unwrap_or(1),
        };
        for _ in 0..2_000 {
            let q_gates = [gate(pick(64)), gate(pick(64))];
            let mut q_spans = [SpanFilter::OPEN; 3];
            for sf in &mut q_spans {
                if pick(2) == 0 {
                    let lo = i32::try_from(pick(10)).unwrap_or(0);
                    *sf = SpanFilter {
                        span: Span::new(lo, lo + 3),
                        missing_passes: pick(2) == 0,
                    };
                }
            }
            let location = (pick(4) != 0).then_some((315_000, 10_169_000));
            let radius_m = u32::try_from(pick(3) * 1_000).unwrap_or(0);
            let filters =
                CompiledFilters::new(schema, &q_gates, &q_spans, location, radius_m, pick(2) == 0);

            let item_gates = [gate(pick(64)), gate(pick(64))];
            let item_spans: Vec<Option<Span>> = (0..3)
                .map(|_| (pick(4) != 0).then(|| Span::exact(i32::try_from(pick(14)).unwrap_or(0))))
                .collect();
            let geo = (pick(3) != 0)
                .then(|| {
                    let dlat = i32::try_from(pick(2_000)).unwrap_or(0);
                    Geo::new(
                        315_000 + dlat,
                        10_169_000,
                        u32::try_from(pick(2) * 900).unwrap_or(0),
                    )
                })
                .flatten();
            let span = |slot: usize| item_spans.get(slot).copied().flatten();
            assert_eq!(
                filters.passes(&item_gates, span, || geo),
                filters.report(&item_gates, span, geo).all_passed()
            );
        }
    }

    #[test]
    fn antimeridian_and_polar_boxes_do_not_false_reject() {
        let schema = Schema::DEFAULT;
        let polar = DistanceRule::compile(schema, Some((8_990_000, 17_999_000)), 50_000, false);
        assert!(polar.allows(Geo::point(8_995_000, -17_999_000)));

        let anti = DistanceRule::compile(schema, Some((0, 17_999_900)), 1_000, false);
        assert!(anti.allows(Geo::point(0, -17_999_900)));
    }
}
