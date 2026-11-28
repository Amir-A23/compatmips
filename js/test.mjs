// End-to-end tests for the WebAssembly build (SIMD128 path) and JavaScript SDK.
// Run after building `.wasm`:  node --test js/test.mjs

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  CompatMips,
  CompatMipsError,
  ErrorCode,
  bytesToUuid,
  encodeExclusions,
  encodeQuery,
  encodeRecords,
} from "./compatmips.mjs";
import { countWasmSimdDotOps } from "./wasm-inspect.mjs";

const WASM_URL = new URL("../target/wasm32-unknown-unknown/release/compatmips.wasm", import.meta.url);
const wasmBytes = await readFile(WASM_URL);

function makeRng(seed) {
  let state = BigInt(seed);
  const mask64 = (1n << 64n) - 1n;
  return () => {
    state ^= (state << 13n) & mask64;
    state ^= state >> 7n;
    state ^= (state << 17n) & mask64;
    return Number(state & 0xffffffffn);
  };
}

const CENTRES = [
  [315_000, 10_169_000],
  [5_410_000, 1_003_300],
  [-3_386_000, 15_120_000],
];

function randomSpan(next) {
  if (next() % 10 < 2) return null;
  const a = (next() % 4001) - 1000;
  if (next() % 4 === 0) return [a, a];
  const b = (next() % 4001) - 1000;
  return [Math.min(a, b), Math.max(a, b)];
}

function randomItem(next, schema, centre) {
  const rawId = new Uint8Array(16);
  for (let i = 0; i < 16; i++) rawId[i] = next() & 0xff;
  const groupBit = () => 1 << (next() % 4);
  const gates = Array.from({ length: schema.gates }, () => ({
    groups: groupBit(),
    accepts: next() % 10 < 3 ? 0xffffffff : groupBit(),
  }));
  const spans = Array.from({ length: schema.spans }, () => randomSpan(next));
  let geo = null;
  if (schema.geo && next() % 10 < 9) {
    geo = {
      lat: centre[0] + (next() % 30001) - 15000,
      lng: centre[1] + (next() % 30001) - 15000,
      maxRadiusM: next() % 3 === 0 ? 1000 + (next() % 35000) : 0,
    };
  }
  return {
    id: bytesToUuid(rawId),
    dims: Array.from({ length: schema.dims }, () => (next() % 256) - 128),
    has: next() % 2 ? 1n << BigInt(next() % 32) : 0n,
    rejects: next() % 3 === 0 ? 1n << BigInt(next() % 32) : 0n,
    gates,
    spans,
    geo,
  };
}

// Plain JS reference oracle matching v0.2 semantics.
const toRad = (u) => ((u / 1e5) * Math.PI) / 180;
function haversineKm(lat1, lng1, lat2, lng2) {
  const h =
    Math.sin((toRad(lat2) - toRad(lat1)) / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin((toRad(lng2) - toRad(lng1)) / 2) ** 2;
  return 2 * 6371.0088 * Math.asin(Math.sqrt(Math.min(1, Math.max(0, h))));
}

function itemPassesOracle(q, schema, item) {
  for (let g = 0; g < schema.gates; g++) {
    const qg = q.gates[g];
    const ig = item.gates[g];
    const ok = (ig.groups & qg.accepts) >>> 0 !== 0 && (qg.groups & ig.accepts) >>> 0 !== 0;
    if (!ok) return false;
  }
  for (let s = 0; s < schema.spans; s++) {
    const qf = q.spans[s];
    if (!qf || qf.span === null) continue;
    const ispan = item.spans[s];
    if (ispan === null) {
      if (!qf.missingPasses) return false;
    } else if (!(ispan[0] <= qf.span[1] && qf.span[0] <= ispan[1])) {
      return false;
    }
  }
  if (schema.geo) {
    const r = q.radiusM ?? 0;
    if (!q.location) {
      if (r > 0) return false;
      if (item.geo && item.geo.maxRadiusM > 0) return false;
    } else if (!item.geo) {
      if (r > 0 && !q.missingGeoPasses) return false;
    } else {
      const km = haversineKm(q.location[0], q.location[1], item.geo.lat, item.geo.lng);
      if (r > 0 && km > r / 1000 + 0.001) return false;
      if (item.geo.maxRadiusM > 0 && km > item.geo.maxRadiusM / 1000 + 0.001) return false;
    }
  }
  return true;
}

function itemScoreOracle(q, schema, item) {
  let raw = 0;
  for (let i = 0; i < schema.dims; i++) raw += item.dims[i] * q.query[i];
  const rule = q.conflict;
  const clash = (item.has & rule.rejects) | (rule.has & item.rejects);
  if ((clash & rule.excludeMask) !== 0n) return null;
  if ((clash & rule.penaltyMask) !== 0n) {
    return Math.max(raw - rule.penalty, -(2 ** 31));
  }
  return raw;
}

function referenceSearch(q, schema, shards, excludedSet) {
  const rank = (a, b) => b.score - a.score || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
  const priorIds = new Set();

  if (q.shardMode === "priority") {
    const out = [];
    for (const shard of shards) {
      const rem = q.k - out.length;
      if (rem <= 0) {
        for (const it of shard) priorIds.add(it.id);
        continue;
      }
      const hits = [];
      for (const it of shard) {
        if (!priorIds.has(it.id) && !excludedSet.has(it.id) && itemPassesOracle(q, schema, it)) {
          const s = itemScoreOracle(q, schema, it);
          if (s !== null) hits.push({ id: it.id, score: s });
        }
      }
      for (const it of shard) priorIds.add(it.id);
      hits.sort(rank);
      out.push(...hits.slice(0, rem));
    }
    return out;
  }

  const merged = [];
  for (const shard of shards) {
    for (const it of shard) {
      if (!priorIds.has(it.id) && !excludedSet.has(it.id) && itemPassesOracle(q, schema, it)) {
        const s = itemScoreOracle(q, schema, it);
        if (s !== null) merged.push({ id: it.id, score: s });
      }
    }
    for (const it of shard) priorIds.add(it.id);
  }
  merged.sort(rank);
  return merged.slice(0, q.k);
}

test("WebAssembly code section contains SIMD dot-product instructions", () => {
  const dots = countWasmSimdDotOps(wasmBytes);
  assert.ok(dots >= 4, `expected >= 4 i32x4.dot_i16x8_s instructions in code section, found ${dots}`);
});

test("WebAssembly search matches JS reference across schemas, shard modes, and scan orders", async () => {
  const engine = await CompatMips.create(wasmBytes, { seed: [1n, 2n] });
  const next = makeRng(0x9e3779b97f4a7c15n);

  const schemas = [
    { dims: 32, gates: 0, spans: 2, geo: false },
    { dims: 64, gates: 2, spans: 4, geo: true },
    { dims: 128, gates: 1, spans: 4, geo: true },
    { dims: 256, gates: 3, spans: 6, geo: true },
  ];

  for (const schema of schemas) {
    for (let round = 0; round < 6; round++) {
      const shards = [];
      const handles = [];
      for (const centre of CENTRES) {
        const n = round === 0 ? 30 : 560 + (next() % 200);
        const items = Array.from({ length: n }, () => randomItem(next, schema, centre));
        const h = engine.createShard(schema);
        assert.equal(engine.load(h, items), n);
        shards.push(items);
        handles.push(h);
      }

      const exclHandle = engine.createExclusions();
      const heldIds = shards[0].filter(() => next() % 12 === 0).map((it) => it.id);
      engine.addExclusions(exclHandle, heldIds);

      for (let qi = 0; qi < 10; qi++) {
        const own = next() % 3;
        const order = [own, ...[0, 1, 2].filter((c) => c !== own)];
        const inlineIds = shards[own].filter(() => next() % 15 === 0).map((it) => it.id);
        const has = next() % 2 ? 1n << BigInt(next() % 32) : 0n;
        const rejects = next() % 2 ? 1n << BigInt(next() % 32) : 0n;
        const conflict = {
          has,
          rejects,
          excludeMask: 0x0000ffffn,
          penaltyMask: 0xffff0000n,
          penalty: 250_000,
        };

        const q = {
          schema,
          k: 1 + (next() % 120),
          query: Array.from({ length: schema.dims }, () => (next() % 64001) - 32000),
          shards: order.map((c) => handles[c]),
          shardMode: qi % 2 === 0 ? "priority" : "global",
          scanOrder: ["auto", "dotFirst", "filterFirst"][qi % 3],
          gates: Array.from({ length: schema.gates }, () => ({
            groups: 1 << (next() % 4),
            accepts: next() % 10 < 4 ? 0xffffffff : 1 << (next() % 4),
          })),
          spans: Array.from({ length: schema.spans }, () =>
            next() % 3 === 0
              ? { span: randomSpan(next), missingPasses: next() % 2 === 0 }
              : { span: null, missingPasses: true },
          ),
          conflict,
          location:
            schema.geo && next() % 10 < 8
              ? [CENTRES[own][0] + (next() % 20001) - 10000, CENTRES[own][1] + (next() % 20001) - 10000]
              : null,
          radiusM: schema.geo && next() % 10 < 4 ? 1 + (next() % 30000) : 0,
          missingGeoPasses: schema.geo ? next() % 3 === 0 : false,
          excludeSet: exclHandle,
          exclude: qi % 2 === 0 ? inlineIds : encodeExclusions(inlineIds),
        };

        const allExcluded = new Set([...heldIds, ...inlineIds]);
        const expected = referenceSearch(
          q,
          schema,
          order.map((c) => shards[c]),
          allExcluded,
        );
        const { hits, stats } = engine.searchWithStats(q);
        assert.deepEqual(hits, expected, `dims=${schema.dims} round=${round} q=${qi}`);
        assert.equal(stats.returned, hits.length);
      }

      engine.dropExclusions(exclHandle);
      handles.forEach((h) => engine.dropShard(h));
    }
  }

  engine.destroy();
});

test("get, upsert, remove, chunked load, swapShard, and explain", async () => {
  const engine = await CompatMips.create(wasmBytes, { seed: 42n });
  const schema = { dims: 32, gates: 2, spans: 2, geo: true };
  const live = engine.createShard(schema);
  const staging = engine.createShard(schema);

  const unit = (v) => [v, ...new Array(31).fill(0)];
  const itemA = {
    id: crypto.randomUUID(),
    dims: unit(40),
    has: 0b10n,
    rejects: 0n,
    gates: [
      { groups: 0b01, accepts: 0b10 },
      { groups: 0b01, accepts: 0b01 },
    ],
    spans: [1200, [25, 35]],
    geo: { lat: 315_000, lng: 10_169_000, maxRadiusM: 15_000 },
  };
  const itemB = {
    id: crypto.randomUUID(),
    dims: unit(80),
    gates: [
      { groups: 0b01, accepts: 0b10 },
      { groups: 0b10, accepts: 0b10 }, // language mismatch for viewer in group 0b01
    ],
    spans: [900, [20, 40]],
    geo: { lat: 315_200, lng: 10_169_000, maxRadiusM: 0 },
  };

  assert.equal(engine.loadChunked(staging, encodeRecords([itemA, itemB], schema), 1), 2);
  engine.swapShard(live, staging);
  assert.throws(() => engine.size(staging), (e) => e.kind === "UnknownShard");

  const fetched = engine.get(live, itemA.id);
  assert.equal(fetched.id, itemA.id);
  assert.deepEqual(fetched.spans, [[1200, 1200], [25, 35]]);
  assert.equal(fetched.geo.maxRadiusM, 15_000);

  const query = {
    k: 10,
    query: unit(2),
    shards: [live],
    gates: [
      { groups: 0b10, accepts: 0b01 },
      { groups: 0b01, accepts: 0b01 },
    ],
    spans: [{ max: 1500 }, 28],
    conflict: { has: 0n, rejects: 0b10n, excludeMask: 0b01n, penaltyMask: 0b10n, penalty: 25 },
    location: [315_500, 10_169_000],
    radiusM: 20_000,
  };

  const hits = engine.search(query);
  assert.deepEqual(hits, [{ id: itemA.id, score: 55 }]);

  const expB = engine.explain(live, itemB.id, query);
  assert.equal(expB.eligible, false);
  assert.deepEqual(expB.gatesPassed, [true, false]);

  engine.destroy();
});

test("strict JS input validation rejects typos, silent wraps, and length mismatches", async () => {
  const engine = await CompatMips.create(wasmBytes, { seed: 7n });
  const sh = engine.createShard({ dims: 32, gates: 1, spans: 2, geo: false });
  const validVec32 = new Array(32).fill(1);
  const validId = crypto.randomUUID();

  engine.load(sh, [{ id: validId, dims: validVec32 }]);

  // Typo in conflict mode must NOT silently coerce to "off" (0).
  assert.throws(
    () => engine.search({ k: 5, query: validVec32, shards: [sh], conflict: "Penalty", penalty: 10 }),
    (e) => e instanceof CompatMipsError && e.kind === "BadQuery",
  );
  assert.throws(
    () => engine.search({ k: 5, query: validVec32, shards: [sh], conflict: "penatly" }),
    (e) => e instanceof CompatMipsError && e.kind === "BadQuery",
  );

  // Wrong vector lengths must NOT silently zero-pad or truncate.
  assert.throws(
    () => engine.search({ k: 5, query: [1, 2], shards: [sh] }),
    (e) => e instanceof CompatMipsError && e.kind === "SchemaMismatch",
  );
  assert.throws(
    () => engine.load(sh, [{ id: validId, dims: new Array(64).fill(0) }]),
    (e) => e instanceof CompatMipsError && e.kind === "SchemaMismatch",
  );

  // Out-of-range integers must NOT wrap via DataView.setInt8 / setInt16 / setUint16.
  assert.throws(
    () => engine.load(sh, [{ id: validId, dims: [128, ...new Array(31).fill(0)] }]),
    (e) => e instanceof CompatMipsError && e.kind === "BadRecord",
  );
  assert.throws(
    () => engine.search({ k: 5, query: [40000, ...new Array(31).fill(0)], shards: [sh] }),
    (e) => e instanceof CompatMipsError && e.kind === "BadQuery",
  );
  assert.throws(
    () => engine.search({ k: 65537, query: validVec32, shards: [sh] }),
    (e) => e instanceof CompatMipsError && e.kind === "BadQuery",
  );

  // Non-16-byte Uint8Array IDs must NOT overwrite adjacent vector bytes.
  assert.throws(
    () => engine.load(sh, [{ id: new Uint8Array(20), dims: validVec32 }]),
    (e) => e instanceof CompatMipsError && e.kind === "BadRecord",
  );

  // Inverted spans and geo fields on geo=false schemas are rejected.
  assert.throws(
    () => engine.search({ k: 5, query: validVec32, shards: [sh], spans: [[10, 5]] }),
    (e) => e instanceof CompatMipsError && e.kind === "BadQuery",
  );
  assert.throws(
    () => engine.search({ k: 5, query: validVec32, shards: [sh], radiusM: 1000 }),
    (e) => e instanceof CompatMipsError && e.kind === "BadQuery",
  );

  assert.equal(engine.size(sh), 1, "rejected inputs leave the shard unchanged");
  engine.destroy();
});

test("unknown keys, doubled spellings and non-boolean flags are rejected, not ignored", async () => {
  const engine = await CompatMips.create(wasmBytes, { seed: 8n });
  const schema = { dims: 32, gates: 1, spans: 2, geo: true };
  const sh = engine.createShard(schema);
  const other = engine.createShard({ dims: 64, gates: 1, spans: 2, geo: true });
  const vec = new Array(32).fill(1);
  const near = { id: crypto.randomUUID(), dims: vec, spans: [500, null], geo: [315_000, 10_169_000] };
  const far = { id: crypto.randomUUID(), dims: vec, spans: [5000, null], geo: [5_410_000, 1_003_300] };
  engine.load(sh, [near, far]);
  const base = { k: 10, query: vec, shards: [sh], location: [315_000, 10_169_000] };

  // Correct spellings filter as intended.
  assert.equal(engine.search({ ...base, radiusM: 5000 }).length, 1);
  assert.equal(engine.search({ ...base, spans: [[0, 1000]] }).length, 1);

  const rejects = (input, kind, message) =>
    assert.throws(() => engine.search({ ...base, ...input }), (e) => e instanceof CompatMipsError && e.kind === kind, message);
  rejects({ radiusKm: 5 }, "BadQuery", "misspelled radiusM");
  rejects({ span: [[0, 1000]] }, "BadQuery", "singular span");
  rejects({ ranges: [[0, 1000]] }, "BadQuery", "removed alias ranges");
  rejects({ geo: [315_000, 10_169_000] }, "BadQuery", "removed alias geo on a query");
  rejects({ locationUnknownPasses: true, radiusM: 5000 }, "BadQuery", "removed alias locationUnknownPasses");
  rejects({ radiusM: 5000, missingGeoPasses: "no" }, "BadQuery", "string flag");
  rejects({ spans: [{ lo: 0, hi: 9, unknownPasses: true }] }, "BadQuery", "removed alias unknownPasses");
  rejects({ spans: [{ lo: 0, hi: 9, missingPasses: 1 }] }, "BadQuery", "numeric flag");
  rejects({ spans: [{ lo: 0, min: 1 }] }, "BadQuery", "lo and min together");
  rejects({ spans: [{ span: [0, 9], hi: 3 }] }, "BadQuery", "span and bounds together");
  rejects({ gates: [{ groups: 1 }], groups: 2 }, "BadQuery", "gates and shorthand together");
  rejects({ gates: [{ group: 1 }] }, "BadQuery", "misspelled gate key");
  rejects({ location: { lat: 0, lng: 0, maxRadiusM: 5 } }, "BadQuery", "item-only key on a query location");
  rejects({ conflict: { has: 1n, rejects: 2n }, has: 1n }, "BadQuery", "conflict masks beside a rule object");
  rejects({ conflict: { has: 1n, reject: 2n } }, "BadQuery", "misspelled conflict key");
  assert.throws(
    () => engine.load(sh, [{ ...near, location: [0, 0] }]),
    (e) => e.kind === "BadRecord",
    "removed alias location on a record",
  );
  assert.throws(() => engine.load(sh, [{ ...near, geo: { lat: 0, lng: 0, radius: 9 } }]), (e) => e.kind === "BadRecord");
  assert.throws(() => engine.createShard({ dims: 32, geo: "yes" }), (e) => e.kind === "BadSchema");
  assert.throws(() => engine.createShard({ dims: 32, gate: 1 }), (e) => e.kind === "BadSchema");
  assert.throws(() => new CompatMips({}, { sede: 1n }), (e) => e.kind === "BadQuery");

  // A live handle keeps its schema: swapping in a different one is refused.
  assert.throws(() => engine.swapShard(sh, other), (e) => e.kind === "SchemaMismatch");
  assert.equal(engine.size(sh), 2);

  // A radius with no viewer location matches nobody, even with missingGeoPasses.
  const { location: _, ...noLocation } = base;
  assert.deepEqual(engine.search({ ...noLocation, radiusM: 5000, missingGeoPasses: true }), []);
  engine.destroy();
});

test("encodes the shared Rust wire fixture byte for byte", async () => {
  const fixture = JSON.parse(await readFile(new URL("../tests/fixtures/wire-golden.json", import.meta.url), "utf8"));
  const hex = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  // The same inputs as tests/golden.rs.
  const schema = { dims: 32, gates: 2, spans: 3, geo: true };
  const ascending = "01020304-0506-0708-090a-0b0c0d0e0f10";
  const records = [
    {
      id: ascending,
      dims: Array.from({ length: 32 }, (_, i) => i - 16),
      has: 0b1010n,
      rejects: 1n << 40n,
      gates: [{ groups: 1, accepts: 6 }],
      spans: [[100, 200], null, -5],
      geo: { lat: 315_000, lng: 10_169_000, maxRadiusM: 2_500 },
    },
    {
      id: new Uint8Array(16).fill(0xff),
      dims: Array.from({ length: 32 }, (_, i) => ((i * 7) % 256) - 128),
      spans: [null, [-2147483648, 2147483647], 7],
    },
  ];
  const query = {
    schema,
    k: 25,
    query: Array.from({ length: 32 }, (_, i) => i * 1000 - 16000),
    shards: [3, 1],
    shardMode: "global",
    scanOrder: "filterFirst",
    gates: [{ groups: 2, accepts: 1 }],
    spans: [{ lo: 150, hi: 160, missingPasses: true }, null, [-10, 10]],
    conflict: { has: 1n, rejects: 2n, excludeMask: 0xffn, penaltyMask: 0xff00n, penalty: 500 },
    location: [315_500, 10_169_000],
    radiusM: 5_000,
    missingGeoPasses: true,
    excludeSet: 9,
    exclude: [new Uint8Array(16).fill(0xff), ascending],
  };
  assert.equal(hex(encodeRecords(records, schema)), fixture.batch, "CMR2 bytes differ from Rust");
  assert.equal(hex(encodeQuery(query)), fixture.query, "CMQ2 bytes differ from Rust");
});

test("a WebAssembly trap disables the instance instead of leaving it half-updated", () => {
  let calls = 0;
  const exports = {
    memory: new WebAssembly.Memory({ initial: 1 }),
    cm_abi_version: () => 2,
    cm_engine_create: () => 1,
    cm_shard_len: () => {
      calls++;
      throw new WebAssembly.RuntimeError("unreachable");
    },
  };
  const engine = new CompatMips(exports, { seed: 1n });
  assert.equal(engine.trapped, false);
  assert.throws(
    () => engine.size(1),
    (e) => e instanceof CompatMipsError && e.code === ErrorCode.Trapped && e.cause instanceof WebAssembly.RuntimeError,
  );
  assert.equal(engine.trapped, true);
  assert.throws(() => engine.size(1), (e) => e.kind === "Trapped");
  assert.equal(calls, 1, "no export is called after a trap");
  engine.destroy(); // safe after a trap
});
