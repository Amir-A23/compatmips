# The technique: compatibility scores as K-MIPS

This note explains how to take a pairwise compatibility score, the kind a
reciprocal recommender uses ("how well would these two people live together,
work together, get on?"), and serve it with an exact top-k inner-product search.
compatmips is the search. This is how to build its inputs.

`examples/fit-and-search.mjs` runs every step below on synthetic data.

## 1. The problem

A reciprocal recommender ranks people for people. For a viewer `a`, it wants
the `k` items `b` with the highest `S(a, b)`, among those where each side is
acceptable to the other.

The obvious way is to compute `S(a, b)` for every `b`. That's fine for
thousands of items, but a realistic `S` is a query with joins, lookups and
branches. At a hundred thousand items per viewer per page load it's too slow.

The usual fixes don't fit well:

- Clustering finds items that are *alike*. Compatible isn't the same as
  alike: two tidy people get on, but so do an early riser and a night owl who
  never clash over the bathroom.
- Learned embeddings need interaction data you may not have yet, and they
  learn attraction rather than the rules you actually want to apply.

The idea here: keep your own score, approximate it with something a dot
product computes exactly, scan everything with SIMD, then rescore a small
shortlist with the real score.

## 2. A surrogate the dot product can compute

Write the score as a sum of a few kinds of term. Each is common in
compatibility scoring, and each expands into products of one number from `a`
and one number from `b`.

```
S(a,b) = − Σ_k m_k (x_a,k − x_b,k)²              differences in traits
         − Σ_c f_c (h_a,c · s_b,c + h_b,c · s_a,c)  friction, both ways: my habit × your sensitivity
         − g ((e_a − e_b)² + (n_a − n_b)²)          squared distance
         + p · u_a · u_b                            shared needs (both want X)
```

- `x`: traits on a common scale (tidiness, noise, schedule).
- `h`, `s`: per category, how much someone *does* something and how much it
  *bothers* them.
- `e`, `n`: position (km east and north of a local origin, scaled).
- `u`: 0/1 needs.
- `m, f, g, p ≥ 0`: weights.

This is symmetric: `S(a,b) = S(b,a)`. That matters for a reciprocal
recommender, because both people see the same number.

### The expansion

Each squared difference splits into three parts:

```
(x_a − x_b)² = x_a² − 2 x_a x_b + x_b²
```

- `x_a²` depends only on the viewer. It's the same for every candidate, so it
  can't change the viewer's ranking, and we drop it.
- `x_b²` depends only on the candidate. All such terms are summed ahead of
  time into one bias number per candidate, `A_b`.
- `x_a x_b` is a product of one viewer number and one candidate number, which
  is exactly what a dot product computes.

So:

```
S(a,b) = q_a · c_b + K(a)          K(a) depends on a only
```

with

| candidate `c_b` | query `q_a` | from |
|---|---|---|
| `x_b,k` | `2 m_k x_a,k` | trait differences |
| `s_b,c` | `−f_c h_a,c` | my habit × your sensitivity |
| `h_b,c` | `−f_c s_a,c` | your habit × my sensitivity |
| `e_b`, `n_b` | `2g e_a`, `2g n_a` | distance |
| `u_b` | `p u_a` | shared needs |
| `A_b = Σ m_k x_b,k² + g (e_b² + n_b²)` | `−1` | the candidate-only terms |

Ranking by `q_a · c_b` is therefore exactly ranking by `S(a,b)`. Nothing is
approximated yet.

A one-sided need ("I need X, you don't") also fits: `(u_a xor u_b) = u_a + u_b − 2 u_a u_b`
is a viewer term, a candidate term (into `A_b`) and a product.

What doesn't fit: `min`, `max`, `abs`, thresholds, caps ("at most 45 if
there's a deal breaker"), and anything that multiplies three or more
quantities. Those are handled in two ways: hard rules go into compatmips's filters
and conflict masks (section 4), and the rest is left to the exact rescore
(section 5).

## 3. Fitting the weights

Your real score is usually not exactly this surrogate. It may use absolute
differences, a `max`, plateaus, caps, or a hand-tuned lookup. Fit the
surrogate's weights to it:

1. Sample pairs `(a, b)`: tens of thousands, from the population you'll serve.
2. For each pair, compute the feature terms (`−(x_a,k − x_b,k)²`, `−(h_a s_b + h_b s_a)`, …)
   and the real score `y`.
3. Solve ridge regression: `θ = (XᵀX + λI)⁻¹ Xᵀy`. With a few dozen features
   this is a small linear system; the example solves it in plain JavaScript.
4. Clamp the weights to `≥ 0`, so each term keeps its meaning (a trait
   difference should never *raise* the score).
5. Report R² and, better, the recall you care about (section 6). R² on
   pairs is a proxy; recall of the top `k` is the goal.

Leave out pairs your hard rules already handle (e.g. pairs with a deal
breaker), so the fit spends its capacity on the pairs that compete.

More lanes, better fit. The plain surrogate above has one weight per term.
Some cases need more:

- Interactions between features (tidiness × guests, say): add `x_a,i x_b,j`
  products, a *bilinear* map `q_a = W x_a` with a fitted matrix `W`.
- Per-item detail (individual answers, not category averages): more lanes.

compatmips takes 32, 64, 128 or 256 lanes; the cost per item grows roughly in step.

## 4. What goes in the engine besides the vector

Hard rules shouldn't be approximated. compatmips checks them exactly, per item, and
both ways, which is what makes it a *reciprocal* recommender:

| Rule | How it's stored | Check |
|---|---|---|
| Who may see whom (role, gender preference, market side) | `groups` (what I am) and `accepts` (what I'll take), 32 bits each | `item.groups & viewer.accepts ≠ 0` and `viewer.groups & item.accepts ≠ 0` |
| Deal breakers ("I won't live with a smoker") | `has` and `rejects`, 64 bits each | conflict if `item.has & viewer.rejects` or `item.rejects & viewer.has`; then subtract a penalty, or drop the item |
| Budgets, dates, ages, sizes | four `i32` attributes per item, ranges in the request | e.g. a max on the item's rent *and* a min on the item's budget, so it works for both sides |
| Distance | location in 1e-5 degrees, radius in the request | bounding box, then haversine |

A penalty large enough to push conflicting items below every clean one
reproduces a cap like "at most 45" for ranking purposes. The exact rescore
then applies the real cap.

## 5. Quantisation

The engine multiplies int8 candidate lanes by int16 query lanes. To get there:

1. Per-lane scale on the candidate side. For each lane `j`, find the largest
   `|c_j|` over all candidates, and store `round(127 · c_j / max_j)`.
2. The inverse on the query side. Multiply `q_j` by `max_j / 127`, so
   `q_j c_j` is unchanged apart from rounding.
3. One scale for the whole query. Scale `q` so its largest `|value|` is 32,000,
   and round. A positive scale on the query multiplies every score by the same
   factor, so the ranking doesn't change.

Recompute the per-lane maxima when you rebuild the vectors. The bias lane
`A_b` usually has the largest range, so it benefits most from its own scale.

The int32 sum can't overflow: |c| ≤ 128 and |q| ≤ 32,768 give products under
2²², and 256 of them stay under 2³⁰.

## 6. Retrieve, then rescore

The engine's top `k` is a shortlist. Rescore it with the real score and
show the best of those. Size `k` by measuring:

- Recall@N: for a sample of viewers, compute the true top `N` by brute
  force with the real score, and check what share of it the shortlist contains.
  Pick the smallest `k` that meets your bar.
- Count ties carefully: if several items tie at the `N`th score, any of them
  counts.

On the synthetic data in the example (20,000 people, 17 of 128 lanes used,
R² = 0.927):

| Shortlist | True top 20 found |
|---|---|
| k = 100 | 96.9% |
| k = 200 | 99.5% |

After the exact rescore, 90.5% of viewers got exactly the true top 20 in the
right order: a single missed item changes the list, so this is a much stricter
measure than recall.

## 7. Why exact search

At up to a few million items per shard, scanning everything costs a few
milliseconds per search on one core (about 5 ns per item at 128 lanes in
WebAssembly). That's usually small next to the network round trip and the
rescore. Exact search means the only approximation is the surrogate, which you
can measure and improve. An approximate index adds a second error source that
interacts badly with hard filters: graph indexes lose recall when many
neighbours are filtered out.

When a shard grows past several million items, there are options that keep
the same inputs:

- Bound and stop early: `q·c ≤ ‖q‖·‖c‖`, so with items sorted by `‖c‖` the
  scan can stop once that bound drops below the current `k`th score. This is
  exact.
- 4-bit codes and a rescan: less memory to read per item, then rescore the
  best few thousand at full precision.
- Partitioning (IVF or ScaNN): scan only the partitions whose centres score
  highest for the query. This is approximate, so raise `k` to compensate.

## 8. Checklist

1. Write your score as squared differences, both-way products and shared
   needs. Push everything else into hard rules or the rescore.
2. Fit the weights on sampled pairs (ridge, weights ≥ 0).
3. Build `c_b` (with the bias `A_b`) and `q_a`, and check that
   `q_a·c_b − S(a,b)` is constant in `b`.
4. Quantise per lane.
5. Encode the hard rules as groups, conflict masks, ranges and a location.
6. Measure recall@N against brute force, and pick `k`.
7. Rescore the shortlist with the real score.
