// End-to-end surrogate fitting and retrieval evaluation on synthetic profiles.
//
// 1. Generates N synthetic profiles and defines a non-linear ground-truth score.
// 2. Fits a quadratic/bilinear surrogate by ridge regression.
// 3. Quantizes candidate vectors to int8 and query vectors to int16.
// 4. Retrieves shortlists with compatmips and reranks them with the exact score.
//
// Run (after building `.wasm`):  node examples/fit-and-search.mjs [people=20000]

import { readFile } from "node:fs/promises";
import { CompatMips, encodeRecords } from "../js/compatmips.mjs";

const N = Number(process.argv[2] ?? 20_000);
const VIEWERS = 200;
const TOP_N = 20;

let seed = 0x9e3779b97f4a7c15n;
function nextUniform() {
  seed ^= (seed << 13n) & 0xffffffffffffffffn;
  seed ^= seed >> 7n;
  seed ^= (seed << 17n) & 0xffffffffffffffffn;
  return Number(seed & 0xffffffn) / 0x1000000;
}
const clamp01 = (x) => Math.min(1, Math.max(0, x));

const TRAIT_COUNT = 6;
const HABIT_CATS = 4;
const DEALBREAKER_BITS = 8;
const TRAIT_WEIGHTS = [14, 10, 8, 9, 6, 5];

function makePerson(index) {
  const traits = Array.from({ length: TRAIT_COUNT }, () => clamp01(0.5 + (nextUniform() - 0.5) * 1.2));
  const sensitivity = Array.from({ length: HABIT_CATS }, () => nextUniform());
  const habit = Array.from({ length: HABIT_CATS }, (_, c) =>
    clamp01(nextUniform() * (1.2 - sensitivity[c])),
  );
  const east = (nextUniform() - 0.5) * 2;
  const north = (nextUniform() - 0.5) * 2;

  let has = 0n;
  let rejects = 0n;
  for (let b = 0; b < DEALBREAKER_BITS; b++) {
    if (nextUniform() < 0.08) has |= 1n << BigInt(b);
    if (nextUniform() < 0.05) rejects |= 1n << BigInt(b);
  }
  const group = nextUniform() < 0.5 ? 1 : 2;
  const accepts = nextUniform() < 0.7 ? 3 : group;
  return { index, traits, sensitivity, habit, east, north, has, rejects, group, accepts };
}

const people = Array.from({ length: N }, (_, i) => makePerson(i));

// Non-quadratic ground-truth compatibility score with a cap of 45 on deal-breakers.
function exactCompatibility(a, b) {
  let score = 100;
  for (let k = 0; k < TRAIT_COUNT; k++) {
    score -= TRAIT_WEIGHTS[k] * Math.abs(a.traits[k] - b.traits[k]) ** 1.4;
  }
  for (let c = 0; c < HABIT_CATS; c++) {
    score -= 18 * Math.max(a.habit[c] * b.sensitivity[c], b.habit[c] * a.sensitivity[c]);
  }
  const dist = Math.hypot(a.east - b.east, a.north - b.north);
  score -= 12 * Math.min(1, dist / 1.5) ** 2;
  if ((a.has & b.rejects) !== 0n || (b.has & a.rejects) !== 0n) {
    score = Math.min(score, 45);
  }
  return score;
}

function isEligiblePair(a, b) {
  return a !== b && (b.group & a.accepts) !== 0 && (a.group & b.accepts) !== 0;
}

// 1. Fit the bilinear/quadratic surrogate on clean sampled pairs.
const FEATURE_TERMS = TRAIT_COUNT + HABIT_CATS + 1;

function pairFeatures(a, b) {
  const row = new Array(FEATURE_TERMS + 1);
  let pos = 0;
  for (let k = 0; k < TRAIT_COUNT; k++) row[pos++] = -((a.traits[k] - b.traits[k]) ** 2);
  for (let c = 0; c < HABIT_CATS; c++) {
    row[pos++] = -(a.habit[c] * b.sensitivity[c] + b.habit[c] * a.sensitivity[c]);
  }
  row[pos++] = -((a.east - b.east) ** 2 + (a.north - b.north) ** 2);
  row[pos] = 1; // intercept
  return row;
}

function solveRidgeRegression(designMatrix, targets, lambda) {
  const cols = designMatrix[0].length;
  const normal = Array.from({ length: cols }, () => new Array(cols).fill(0));
  const rhs = new Array(cols).fill(0);

  for (let r = 0; r < designMatrix.length; r++) {
    const x = designMatrix[r];
    const y = targets[r];
    for (let i = 0; i < cols; i++) {
      rhs[i] += x[i] * y;
      for (let j = 0; j < cols; j++) normal[i][j] += x[i] * x[j];
    }
  }
  for (let i = 0; i < cols - 1; i++) normal[i][i] += lambda;

  for (let col = 0; col < cols; col++) {
    let pivot = col;
    for (let r = col + 1; r < cols; r++) {
      if (Math.abs(normal[r][col]) > Math.abs(normal[pivot][col])) pivot = r;
    }
    [normal[col], normal[pivot]] = [normal[pivot], normal[col]];
    [rhs[col], rhs[pivot]] = [rhs[pivot], rhs[col]];
    for (let r = 0; r < cols; r++) {
      if (r === col) continue;
      const factor = normal[r][col] / normal[col][col];
      for (let c2 = col; c2 < cols; c2++) normal[r][c2] -= factor * normal[col][c2];
      rhs[r] -= factor * rhs[col];
    }
  }
  return rhs.map((val, i) => val / normal[i][i]);
}

const sampleX = [];
const sampleY = [];
while (sampleX.length < 30_000) {
  const a = people[Math.floor(nextUniform() * N)];
  const b = people[Math.floor(nextUniform() * N)];
  if (a === b || (a.has & b.rejects) !== 0n || (b.has & a.rejects) !== 0n) continue;
  sampleX.push(pairFeatures(a, b));
  sampleY.push(exactCompatibility(a, b));
}

const weights = solveRidgeRegression(sampleX, sampleY, 1).map((w, i) =>
  i < FEATURE_TERMS ? Math.max(0, w) : w,
);
const traitWeights = weights.slice(0, TRAIT_COUNT);
const frictionWeights = weights.slice(TRAIT_COUNT, TRAIT_COUNT + HABIT_CATS);
const geoWeight = weights[TRAIT_COUNT + HABIT_CATS];

let residualSq = 0;
let totalSq = 0;
const targetMean = sampleY.reduce((sum, v) => sum + v, 0) / sampleY.length;
for (let i = 0; i < sampleX.length; i++) {
  let pred = 0;
  for (let j = 0; j < weights.length; j++) pred += sampleX[i][j] * weights[j];
  residualSq += (sampleY[i] - pred) ** 2;
  totalSq += (sampleY[i] - targetMean) ** 2;
}
const r2 = 1 - residualSq / totalSq;

// 2. Build unquantized candidate and query vectors (17 active lanes -> 32-lane schema).
const USED_LANES = TRAIT_COUNT + HABIT_CATS * 2 + 3;
const SCHEMA = { dims: 32, gates: 1, spans: 0, geo: false };

function buildCandidateFloats(p) {
  let candidateBias = geoWeight * (p.east ** 2 + p.north ** 2);
  for (let k = 0; k < TRAIT_COUNT; k++) candidateBias += traitWeights[k] * p.traits[k] ** 2;
  return [...p.traits, ...p.sensitivity, ...p.habit, p.east, p.north, candidateBias];
}

function buildQueryFloats(p) {
  return [
    ...p.traits.map((t, k) => 2 * traitWeights[k] * t),
    ...p.habit.map((h, c) => -frictionWeights[c] * h),
    ...p.sensitivity.map((s, c) => -frictionWeights[c] * s),
    2 * geoWeight * p.east,
    2 * geoWeight * p.north,
    -1,
  ];
}

// Verify algebraic equivalence before quantization: q(a)·c(b) - surrogate(a,b) depends on `a` only.
{
  const viewer = people[0];
  const qVec = buildQueryFloats(viewer);
  let minGap = Infinity;
  let maxGap = -Infinity;
  for (let i = 1; i < Math.min(people.length, 50); i++) {
    const cVec = buildCandidateFloats(people[i]);
    const dotVal = qVec.reduce((acc, qj, j) => acc + qj * cVec[j], 0);
    const surVal = pairFeatures(viewer, people[i]).reduce((acc, xj, j) => acc + xj * weights[j], 0);
    const gap = dotVal - surVal;
    if (gap < minGap) minGap = gap;
    if (gap > maxGap) maxGap = gap;
  }
  if (maxGap - minGap > 1e-9) {
    throw new Error("vector expansion does not match the fitted surrogate");
  }
}

// 3. Per-lane int8 candidate quantization (loop-based so arbitrary N never overflows the call stack).
const rawCandidates = people.map(buildCandidateFloats);
const laneMax = new Float64Array(USED_LANES).fill(1e-9);
for (let i = 0; i < rawCandidates.length; i++) {
  const row = rawCandidates[i];
  for (let j = 0; j < USED_LANES; j++) {
    const abs = Math.abs(row[j]);
    if (abs > laneMax[j]) laneMax[j] = abs;
  }
}

function quantizeCandidate(cFloats) {
  const out = new Int8Array(SCHEMA.dims);
  for (let j = 0; j < USED_LANES; j++) {
    out[j] = Math.max(-127, Math.min(127, Math.round((cFloats[j] / laneMax[j]) * 127)));
  }
  return out;
}

function quantizeQuery(qFloats) {
  const rescaled = new Float64Array(USED_LANES);
  let maxAbs = 1e-9;
  for (let j = 0; j < USED_LANES; j++) {
    const v = (qFloats[j] * laneMax[j]) / 127;
    rescaled[j] = v;
    if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  }
  const out = new Int16Array(SCHEMA.dims);
  for (let j = 0; j < USED_LANES; j++) {
    out[j] = Math.round((rescaled[j] / maxAbs) * 32_000);
  }
  return out;
}

// 4. Load into compatmips and measure Recall@20.
const wasm = await readFile(
  new URL("../target/wasm32-unknown-unknown/release/compatmips.wasm", import.meta.url),
);
const engine = await CompatMips.create(wasm, { seed: 1n });
const shard = engine.createShard(SCHEMA);

function indexToId(i) {
  const id = new Uint8Array(16);
  new DataView(id.buffer).setUint32(12, i, false);
  return id;
}
const uuidToIndex = (uuid) => Number.parseInt(uuid.replaceAll("-", "").slice(24), 16);

engine.loadChunked(
  shard,
  encodeRecords(
    people.map((p, i) => ({
      id: indexToId(i),
      dims: quantizeCandidate(rawCandidates[i]),
      groups: p.group,
      accepts: p.accepts,
      has: p.has,
      rejects: p.rejects,
    })),
    SCHEMA,
  ),
);

const recall = { 100: 0, 200: 0 };
let exactTopMatches = 0;
let totalSearchMs = 0;

for (let v = 0; v < VIEWERS; v++) {
  const viewer = people[Math.floor(nextUniform() * N)];
  const trueTop = people
    .filter((b) => isEligiblePair(viewer, b))
    .map((b) => ({ index: b.index, score: exactCompatibility(viewer, b) }))
    .sort((x, y) => y.score - x.score)
    .slice(0, TOP_N)
    .map((h) => h.index);

  const baseQuery = {
    query: quantizeQuery(buildQueryFloats(viewer)),
    shards: [shard],
    exclude: [indexToId(viewer.index)],
    groups: viewer.group,
    accepts: viewer.accepts,
    has: viewer.has,
    rejects: viewer.rejects,
    conflict: "penalty",
    penalty: 1_000_000_000,
  };

  for (const k of [100, 200]) {
    const t0 = performance.now();
    const hits = engine.search({ ...baseQuery, k });
    totalSearchMs += performance.now() - t0;

    const shortlist = new Set(hits.map((h) => uuidToIndex(h.id)));
    recall[k] += trueTop.filter((idx) => shortlist.has(idx)).length / TOP_N;

    if (k === 200) {
      const reranked = [...shortlist]
        .map((idx) => ({ index: idx, score: exactCompatibility(viewer, people[idx]) }))
        .sort((x, y) => y.score - x.score)
        .slice(0, TOP_N)
        .map((h) => h.index);
      if (reranked.length === trueTop.length && reranked.every((idx, pos) => idx === trueTop[pos])) {
        exactTopMatches++;
      }
    }
  }
}

engine.destroy();

console.log(`${N.toLocaleString("en")} synthetic profiles, ${VIEWERS} viewers, ${USED_LANES}/${SCHEMA.dims} lanes active`);
console.log(`ridge fit on 30,000 non-conflicting pairs: R² = ${r2.toFixed(3)}`);
console.log(
  `recall of true top ${TOP_N}: k=100 ${((100 * recall[100]) / VIEWERS).toFixed(1)}%, k=200 ${((100 * recall[200]) / VIEWERS).toFixed(1)}%`,
);
console.log(
  `viewers with exact top ${TOP_N} order after rerank (k=200): ${((100 * exactTopMatches) / VIEWERS).toFixed(1)}%`,
);
console.log(`mean engine search latency: ${(totalSearchMs / (VIEWERS * 2)).toFixed(2)} ms`);
