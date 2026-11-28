# Technique: Pairwise Compatibility Scores as K-MIPS

This guide explains how to turn a domain-specific reciprocal compatibility score ("how well would these two people live together, work together, or mentor each other?") into inputs for `compatmips`.

[examples/fit-and-search.mjs](../examples/fit-and-search.mjs) runs every step below end to end on synthetic profiles, and [examples/domains.mjs](../examples/domains.mjs) shows concrete schemas for housemates, jobs, and mentoring.

## 1. The Retrieval Problem

A reciprocal recommender ranks people (or roles) for a viewing party `a`. Among candidates `b` where both sides satisfy each other's hard requirements, we want the `k` items with the highest compatibility score `S(a, b)`.

Evaluating a rich `S(a, b)` with lookups, branches, and non-linear curves across hundreds of thousands of candidates on every request is too slow. Standard approximate vector indexes also fit poorly:

* Similarity search finds lookalikes, not complements. Two tidy housemates get along, as do an early riser and a night owl who never compete for the kitchen, or a hiring manager and a candidate.
* Graph ANN indexes degrade under heavy two-sided filtering. When reciprocal rules filter out 90% of neighbors, graph traversal loses recall unpredictably.

The approach used here keeps your exact scoring logic intact:

1. Approximate the smooth part of `S(a, b)` with a bilinear/quadratic surrogate that a dot product computes exactly.
2. Enforce hard eligibility rules and boolean deal-breakers exactly during a single SIMD scan.
3. Rescore the returned top-`k` shortlist (`k = 100..200`) with your full `S(a, b)`.

## 2. Expanding Compatibility Terms Into a Dot Product

Write the smooth surrogate as a sum of common compatibility terms:

```
S(a, b) = - sum_m w_m (x_a,m - x_b,m)^2                 trait differences
          - sum_c f_c (h_a,c * s_b,c + h_b,c * s_a,c)   two-way friction (habit * sensitivity)
          - g ((e_a - e_b)^2 + (n_a - n_b)^2)           squared local distance
          + sum_j p_j (u_a,j * u_b,j)                   shared binary preferences
```

Expand each squared difference `(x_a - x_b)^2 = x_a^2 - 2 x_a x_b + x_b^2`:

* `x_a^2` depends only on the viewer `a`. Being constant across all candidates `b`, it does not change `a`'s ranking and can be dropped.
* `x_b^2` depends only on the candidate `b`. Sum *all* candidate-only terms ahead of time into a single scalar bias lane `A_b`, paired with `-1` in the query vector.
* `-2 w_m x_a x_b` is a single product of one viewer number and one candidate number.

Thus `S(a, b) = dot(q_a, c_b) + K(a)` with no approximation to the surrogate:

| Term kind | Candidate lane(s) `c_b` | Query lane(s) `q_a` | Vector lanes used |
|---|---|---|---|
| Symmetric trait difference | `x_b,m` | `2 w_m x_a,m` | `1` lane per trait |
| Shared binary need | `u_b,j` | `p_j u_a,j` | `1` lane per need |
| One-sided XOR mismatch `(u_a xor u_b)` | `u_b,j` (plus `+u_b,j` into `A_b`) | `-2 w u_a,j` | `1` lane per feature |
| Asymmetric habit × sensitivity | `[s_b,c, h_b,c]` | `[-f_c h_a,c, -f_c s_a,c]` | `2` lanes per category |
| Local planar distance | `[e_b, n_b]` (plus `g(e_b^2 + n_b^2)` into `A_b`) | `[2 g e_a, 2 g n_a]` | `2` lanes total |
| Candidate-only quadratic bias | `A_b = sum w_m x_b,m^2 + ...` | `-1` | `1` lane total (shared) |

### Budgeting Vector Lanes

Keep the distinction between graded traits and boolean deal-breakers clear when sizing the schema's `dims` (`32..=256` in multiples of 32):

* Graded asymmetric traits ("how much I do X" × "how much X bothers you") cost 2 vector lanes per category. Sixty-four such graded categories would consume 128 lanes by themselves.
* Symmetric traits and shared needs cost 1 vector lane each, plus 1 shared bias lane `A_b` for the entire vector.
* Boolean deal-breakers or flat-penalty clashes ("if either side smokes and the other refuses smokers, drop or demote by a fixed step") cost 0 vector lanes; put them in the 64-bit `Conflict` mask instead.

## 3. Fitting Surrogate Weights

When your real score uses non-quadratic shapes (`|x_a - x_b|^1.4`, `max(...)`, distance plateaus, or lookup tables), fit the surrogate weights empirically:

1. Sample 20,000–50,000 eligible, non-conflicting pairs `(a, b)` from your population.
2. Evaluate the surrogate basis terms and the true score `y = S(a, b)` on each pair.
3. Solve ridge regression `theta = (X^T X + lambda I)^(-1) X^T y` and clamp weights to `>= 0` so differences never invert sign.
4. Exclude pairs eliminated by hard eligibility rules or capped by deal-breakers so regression capacity focuses on competing candidates.
5. Verify algebraically before quantization that `dot(q_a, c_b) - surrogate(a, b)` is constant across `b` for any fixed `a`.

If cross-feature interactions matter (for example `tidiness * guest_frequency`), fit a bilinear matrix `W` and emit `q_a = W x_a` directly.

## 4. Modeling Hard Rules and Deal-Breakers

Operations that a dot product cannot represent (conjunctions, interval bounds, great-circle cutoffs and boolean `OR` caps) go into the schema's non-vector fields:

### Set Gates (`0..=4` Conjunctive Gates)
Each `Gate` stores `(groups: u32, accepts: u32)` and checks `item.groups & viewer.accepts != 0 && viewer.groups & item.accepts != 0`. Because every configured gate must pass, put independent categorical axes in separate gates:
* Gate 0: market side (`Candidate` vs. `Job`, or `Mentor` vs. `Mentee`).
* Gate 1: spoken language (`EN | FR | ES`, where one shared language suffices within Gate 1).
* Gate 2: visa / work-authorization compatibility.

### Closed-Interval Spans (`0..=16` Slots)
Every span slot checks closed-interval overlap `item.lo <= query.hi && query.lo <= item.hi`. Note the difference between 1-slot and 2-slot patterns:

1. Symmetric band overlap (1 span slot):
   Both parties express an acceptable interval and any overlap qualifies.
   * Compensation: Job offers `[145_000, 175_000]`; candidate asks `[160_000, 190_000]` -> overlaps on `[160_000, 175_000]` (1 slot).
   * Availability / lease dates: Room available `[day 150, day 190]`; tenant moving `[day 160, day 180]` (1 slot).
2. Asymmetric point-in-range in both directions (2 span slots):
   Each party has a fixed scalar value *and* an acceptable range for the counterpart's value (for example age `28`, accepting `[25, 35]`).
   * Slot A (candidate's value in viewer's range): Candidate stores `Span::exact(cand_age)` (`[30, 30]`); viewer queries `Span::new(viewer_min, viewer_max)` (`[25, 35]`).
   * Slot B (viewer's value in candidate's range): Candidate stores `Span::new(cand_min, cand_max)` (`[24, 32]`); viewer queries `Span::exact(viewer_age)` (`[28, 28]`).
   With `MAX_SPANS = 16`, a single schema can hold up to 8 full two-way point-in-range preferences (or any mix of 1-slot bands, 1-way bounds, and 2-slot pairs).

### Split Conflict Masks (`Conflict` and `ConflictRule`)
Store boolean traits in `has: u64` and `rejects: u64`. At query time, partition bits between:
* `exclude_mask`: deal-breakers that drop conflicting candidates outright.
* `penalty_mask` + `penalty`: soft clashes that subtract a fixed `penalty` (for example `1_000_000_000` to rank clashing items below all clean items while keeping them available when clean candidates are scarce, reproducing a score cap such as `min(S, 45)`).

### Two-Way Geographic Radius (`Geo`)
When `schema.geo()` is `true`, items store `(lat, lng, max_radius_m)` in `1e-5` degrees and meters. Setting `max_radius_m > 0` on an item enforces the item's own service or commute limit alongside the viewer's `radius_m`. Create the schema with `geo = false` for non-spatial domains to omit those 12 bytes per record.

## 5. Per-Lane Quantization

`compatmips` multiplies `int8` candidate lanes (`[-128, 127]`) by `int16` query lanes (`[-32768, 32767]`):

1. Candidate per-lane scale: For each lane `j`, compute `max_j = max_b |c_b,j|` across the corpus (clamped to at least `1e-9`) and quantize `round(127 * c_b,j / max_j)`. Giving the quadratic bias lane `A_b` its own `max_j` preserves precision despite its larger numeric range.
2. Inverse query pre-scale: Multiply each query lane `q_a,j` by `max_j / 127` so `q_a,j * c_b,j` remains invariant up to rounding.
3. Whole-query normalization: Scale the entire pre-scaled query vector so `max_j |q_a,j| = 32_000` and round to `int16`. Scaling all lanes of `q_a` by a positive constant preserves candidate ordering.

## 6. Evaluating Recall and Sizing `k`

Always size `k` by measuring Recall@N against brute-force ground truth on a validation sample:

1. Compute the true top `N` (for example `N = 20`) eligible candidates under your exact `S(a, b)`.
2. Run `compatmips` at `k = 50, 100, 200, ...`, rescore those `k` hits with `S(a, b)`, and measure both shortlist recall and exact top-`N` agreement.

On the 20,000-profile synthetic benchmark in [examples/fit-and-search.mjs](../examples/fit-and-search.mjs) (17 active lanes in a 32-lane schema, surrogate `R^2 = 0.929`), `k = 100` recovers ~99.0% of the true top 20 and `k = 200` recovers ~99.9%.
