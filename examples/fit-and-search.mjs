// End to end on synthetic data: a pairwise compatibility formula →
// a fitted surrogate → query and candidate vectors → compatmips → exact rerank.
// It measures how much of the true top 20 the engine's shortlist finds.
//
// Run (after building the .wasm):  node examples/fit-and-search.mjs [people=20000]
//
// See docs/technique.md for the maths. Everything here is made up: the
// traits, the "true" formula and the people.

import { readFile } from "node:fs/promises";
import { CompatMips, encodeRecords } from "../js/compatmips.mjs";

const N = Number(process.argv[2] ?? 20_000);
const VIEWERS = 200;
const TOP = 20;

// ---------------------------------------------------------------- people
let seed = 0x9e3779b97f4a7c15n;
function rand() {
  seed ^= (seed << 13n) & 0xffffffffffffffffn;
  seed ^= seed >> 7n;
  seed ^= (seed << 17n) & 0xffffffffffffffffn;
  return Number(seed & 0xffffffn) / 0x1000000;
}
const clamp01 = (x) => Math.min(1, Math.max(0, x));

const TRAITS = 6; // e.g. tidiness, noise, guests, schedule, sharing, social energy (0..1)
const CATS = 4; //   sensitivity s (how much a habit bothers you) and habit h (how much you do it), per category
const CONFLICT_BITS = 8; // things someone has, or won't accept in a counterpart

function person(i) {
  const t = Array.from({ length: TRAITS }, () => clamp01(0.5 + (rand() - 0.5) * 1.2));
  const s = Array.from({ length: CATS }, () => rand());
  const h = Array.from({ length: CATS }, (_, c) => clamp01(rand() * (1.2 - s[c]))); // sensitive people do less of it
  const e = (rand() - 0.5) * 2; // position in the area, -1..1 (≈ ±30 km)
  const n = (rand() - 0.5) * 2;
  let has = 0n;
  let rejects = 0n;
  for (let b = 0; b < CONFLICT_BITS; b++) {
    if (rand() < 0.08) has |= 1n << BigInt(b);
    if (rand() < 0.05) rejects |= 1n << BigInt(b);
  }
  const group = rand() < 0.5 ? 1 : 2;
  const accepts = rand() < 0.7 ? 3 : group; // most accept both groups, some only their own
  return { i, t, s, h, e, n, has, rejects, group, accepts };
}
const people = Array.from({ length: N }, (_, i) => person(i));

// ---------------------------------------------------------------- the "true" score
// Deliberately not a quadratic: absolute differences, a max() for friction,
// a distance term with a plateau, and a hard cap at 45 for a conflict.
function trueScore(a, b) {
  let s = 100;
  for (let k = 0; k < TRAITS; k++) s -= [14, 10, 8, 9, 6, 5][k] * Math.abs(a.t[k] - b.t[k]) ** 1.4;
  for (let c = 0; c < CATS; c++) s -= 18 * Math.max(a.h[c] * b.s[c], b.h[c] * a.s[c]);
  const d = Math.hypot(a.e - b.e, a.n - b.n);
  s -= 12 * Math.min(1, d / 1.5) ** 2;
  if ((a.has & b.rejects) !== 0n || (b.has & a.rejects) !== 0n) s = Math.min(s, 45);
  return s;
}
const eligible = (a, b) => a !== b && (b.group & a.accepts) !== 0 && (a.group & b.accepts) !== 0;

// ---------------------------------------------------------------- 1. fit the surrogate
// S(a,b) = c0 − Σ m_k (t_a,k − t_b,k)² − Σ f_c (h_a,c s_b,c + h_b,c s_a,c) − g ((e_a−e_b)² + (n_a−n_b)²)
// Fit m, f, g (and c0) by ridge regression on random non-conflicting pairs.
const FEATURES = TRAITS + CATS + 1;
function features(a, b) {
  const x = [];
  for (let k = 0; k < TRAITS; k++) x.push(-((a.t[k] - b.t[k]) ** 2));
  for (let c = 0; c < CATS; c++) x.push(-(a.h[c] * b.s[c] + b.h[c] * a.s[c]));
  x.push(-((a.e - b.e) ** 2 + (a.n - b.n) ** 2));
  x.push(1); // intercept
  return x;
}
function ridge(X, y, lambda) {
  const p = X[0].length;
  const A = Array.from({ length: p }, () => new Array(p).fill(0));
  const v = new Array(p).fill(0);
  for (let r = 0; r < X.length; r++) {
    for (let i = 0; i < p; i++) {
      v[i] += X[r][i] * y[r];
      for (let j = 0; j < p; j++) A[i][j] += X[r][i] * X[r][j];
    }
  }
  for (let i = 0; i < p - 1; i++) A[i][i] += lambda; // don't shrink the intercept
  // Gaussian elimination with partial pivoting.
  for (let col = 0; col < p; col++) {
    let piv = col;
    for (let r = col + 1; r < p; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
    [A[col], A[piv]] = [A[piv], A[col]];
    [v[col], v[piv]] = [v[piv], v[col]];
    for (let r = 0; r < p; r++) {
      if (r === col) continue;
      const f = A[r][col] / A[col][col];
      for (let c2 = col; c2 < p; c2++) A[r][c2] -= f * A[col][c2];
      v[r] -= f * v[col];
    }
  }
  return v.map((vi, i) => vi / A[i][i]);
}

const X = [];
const y = [];
while (X.length < 30_000) {
  const a = people[Math.floor(rand() * N)];
  const b = people[Math.floor(rand() * N)];
  if (a === b || (a.has & b.rejects) !== 0n || (b.has & a.rejects) !== 0n) continue;
  X.push(features(a, b));
  y.push(trueScore(a, b));
}
const theta = ridge(X, y, 1).map((w, i) => (i < FEATURES ? Math.max(0, w) : w)); // keep m, f, g ≥ 0
const m = theta.slice(0, TRAITS);
const f = theta.slice(TRAITS, TRAITS + CATS);
const g = theta[TRAITS + CATS];
const pred = X.map((x) => x.reduce((acc, xi, i) => acc + xi * theta[i], 0));
const mean = y.reduce((a, b) => a + b, 0) / y.length;
const r2 = 1 - pred.reduce((acc, p, i) => acc + (y[i] - p) ** 2, 0) / y.reduce((acc, v) => acc + (v - mean) ** 2, 0);

// ---------------------------------------------------------------- 2. vectors
// Expanding the squares, S(a,b) = q_a · c_b + (terms in a only), with
//   c_b = [ t_b (6), s_b (4), h_b (4), e_b, n_b, A_b ]
//   q_a = [ 2 m t_a, −f h_a, −f s_a, 2 g e_a, 2 g n_a, −1 ]
//   A_b = Σ m_k t_b,k² + g (e_b² + n_b²)        (the candidate-only "bias")
const LANES = TRAITS + CATS * 2 + 3;
const cand = (b) => [...b.t, ...b.s, ...b.h, b.e, b.n, b.t.reduce((acc, tk, k) => acc + m[k] * tk * tk, 0) + g * (b.e ** 2 + b.n ** 2)];
const query = (a) => [...a.t.map((tk, k) => 2 * m[k] * tk), ...a.h.map((hc, c) => -f[c] * hc), ...a.s.map((sc, c) => -f[c] * sc), 2 * g * a.e, 2 * g * a.n, -1];

// Check the algebra before quantising: for any viewer a, q_a · c_b − S(a,b)
// must be the same for every b (it depends on a only).
{
  const dot = (q, c) => q.reduce((acc, qj, j) => acc + qj * c[j], 0);
  const surrogate = (a, b) => features(a, b).reduce((acc, x, i) => acc + x * theta[i], 0);
  const a = people[0];
  const gaps = people.slice(1, 50).map((b) => dot(query(a), cand(b)) - surrogate(a, b));
  if (Math.max(...gaps) - Math.min(...gaps) > 1e-9) throw new Error("the expansion doesn't match the surrogate");
}

// Quantise. Each candidate lane j gets its own scale (largest |value| → 127),
// and the query lane is multiplied by the inverse, so q_j c_j is unchanged up
// to rounding. Then the whole query is scaled so its largest |value| is
// 32,000: a positive scale on the query doesn't change the ranking.
const C = people.map(cand);
const laneMax = Array.from({ length: LANES }, (_, j) => Math.max(1e-9, ...C.map((c) => Math.abs(c[j]))));
const toI8 = (c) => c.map((v, j) => Math.round((v / laneMax[j]) * 127));
function toI16(q) {
  const scaled = q.map((v, j) => (v * laneMax[j]) / 127);
  const big = Math.max(...scaled.map(Math.abs));
  return scaled.map((v) => Math.round((v / big) * 32_000));
}

// ---------------------------------------------------------------- 3. engine
const engine = await CompatMips.create(await readFile(new URL("../target/wasm32-unknown-unknown/release/compatmips.wasm", import.meta.url)));
const pad = (v) => [...v, ...new Array(engine.dims - v.length).fill(0)];
const idOf = (i) => {
  const id = new Uint8Array(16);
  new DataView(id.buffer).setUint32(12, i);
  return id;
};
const shard = engine.createShard();
engine.load(
  shard,
  encodeRecords(
    people.map((p, i) => ({ id: idOf(i), dims: pad(toI8(C[i])), groups: p.group, accepts: p.accepts, has: p.has, rejects: p.rejects })),
    engine.dims,
  ),
);
const indexOf = (uuid) => parseInt(uuid.replaceAll("-", "").slice(24), 16);

// ---------------------------------------------------------------- 4. measure
const recall = { 100: 0, 200: 0 };
let exactAfterRerank = 0;
let searchMs = 0;
for (let v = 0; v < VIEWERS; v++) {
  const a = people[Math.floor(rand() * N)];
  const truth = people
    .filter((b) => eligible(a, b))
    .map((b) => ({ i: b.i, s: trueScore(a, b) }))
    .sort((x, z) => z.s - x.s)
    .slice(0, TOP)
    .map((h) => h.i);
  const request = {
    query: pad(toI16(query(a))),
    shards: [shard],
    exclude: [idOf(a.i)],
    groups: a.group,
    accepts: a.accepts,
    has: a.has,
    rejects: a.rejects,
    conflict: "penalty",
    penalty: 1_000_000_000, // a conflict sinks the item below every clean one
  };
  for (const k of [100, 200]) {
    const t = performance.now();
    const hits = engine.search({ ...request, k });
    searchMs += performance.now() - t;
    const got = new Set(hits.map((h) => indexOf(h.id)));
    recall[k] += truth.filter((i) => got.has(i)).length / TOP;
    if (k === 200) {
      // The exact rerank: score the shortlist with the true formula.
      const reranked = [...got]
        .map((i) => ({ i, s: trueScore(a, people[i]) }))
        .sort((x, z) => z.s - x.s)
        .slice(0, TOP)
        .map((h) => h.i);
      if (reranked.every((i, n) => i === truth[n])) exactAfterRerank++;
    }
  }
}

console.log(`${N.toLocaleString("en")} synthetic people, ${VIEWERS} viewers, ${LANES} of ${engine.dims} lanes used`);
console.log(`fit: ${FEATURES} coefficients by ridge regression on 30,000 pairs, R² = ${r2.toFixed(3)}`);
console.log(`true top ${TOP} found in the shortlist: k=100 ${((100 * recall[100]) / VIEWERS).toFixed(1)}%, k=200 ${((100 * recall[200]) / VIEWERS).toFixed(1)}%`);
console.log(`viewers whose final top ${TOP} after the exact rerank equals the true top ${TOP}: ${((100 * exactAfterRerank) / VIEWERS).toFixed(1)}%`);
console.log(`engine time: ${(searchMs / (VIEWERS * 2)).toFixed(2)} ms per search`);
