// Tests the real WebAssembly build (SIMD path) and the JS glue against an
// independent brute-force reference. Run: node --test js/test.mjs
// (after `cargo build --release --target wasm32-unknown-unknown`).

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { CompatMips, CompatMipsError, UNKNOWN, bytesToUuid, encodeRecords, recordLen } from "./compatmips.mjs";

const WASM = new URL("../target/wasm32-unknown-unknown/release/compatmips.wasm", import.meta.url);
const engine = await CompatMips.create(await readFile(WASM));
const DIMS = engine.dims;

// Deterministic xorshift so failures are reproducible.
function rng(seed) {
  let s = BigInt(seed);
  const M = (1n << 64n) - 1n;
  return () => {
    s ^= (s << 13n) & M;
    s ^= s >> 7n;
    s ^= (s << 17n) & M;
    return Number(s & 0xffffffffn);
  };
}

const CENTRES = [
  [315_000, 10_169_000],
  [5_410_000, 1_003_300],
  [-3_386_000, 15_120_000],
];

function item(next, centre) {
  const id = new Uint8Array(16);
  for (let b = 0; b < 16; b++) id[b] = next() & 0xff;
  const groups = () => 1 << next() % 4;
  return {
    id: bytesToUuid(id),
    dims: Array.from({ length: DIMS }, () => (next() % 256) - 128),
    groups: groups(),
    accepts: next() % 10 < 3 ? 0xffffffff : groups(),
    has: next() % 2 ? 1n << BigInt(next() % 64) : 0n,
    rejects: next() % 3 === 0 ? 1n << BigInt(next() % 64) : 0n,
    attrs: Array.from({ length: 4 }, () => (next() % 100 < 15 ? UNKNOWN : (next() % 4001) - 1000)),
    location: next() % 10 < 9 ? [centre[0] + (next() % 30001) - 15000, centre[1] + (next() % 30001) - 15000] : null,
  };
}

// ---- the reference, written plainly
const rad = (u) => ((u / 1e5) * Math.PI) / 180;
function km(a, b) {
  const h = Math.sin((rad(b[0]) - rad(a[0])) / 2) ** 2 + Math.cos(rad(a[0])) * Math.cos(rad(b[0])) * Math.sin((rad(b[1]) - rad(a[1])) / 2) ** 2;
  return 2 * 6371.0088 * Math.asin(Math.sqrt(Math.min(1, Math.max(0, h))));
}
function passes(r, m) {
  const groupsOk = (m.groups & r.accepts) >>> 0 !== 0 && (r.groups & m.accepts) >>> 0 !== 0;
  const rangesOk = (r.ranges ?? []).every((range, i) => {
    if (!range) return true;
    const v = m.attrs[i];
    return v === UNKNOWN ? range.unknownPasses : range.min <= v && v <= range.max;
  });
  let distanceOk = true;
  if (r.radiusM) {
    if (!r.location) distanceOk = false;
    else if (!m.location) distanceOk = !!r.locationUnknownPasses;
    else distanceOk = km(r.location, m.location) <= r.radiusM / 1000 + 0.001;
  }
  return groupsOk && rangesOk && distanceOk;
}
function score(r, m) {
  let s = 0;
  for (let i = 0; i < DIMS; i++) s += m.dims[i] * r.query[i];
  const conflict = (m.has & r.rejects) !== 0n || (m.rejects & r.has) !== 0n;
  if (!conflict || r.conflict === "off") return s;
  if (r.conflict === "exclude") return null;
  return Math.max(s - r.penalty, -(2 ** 31));
}
function reference(r, shards) {
  const out = [];
  for (const shard of shards) {
    const remaining = r.k - out.length;
    if (remaining <= 0) break;
    const excluded = new Set(r.exclude);
    const hits = shard
      .filter((m) => passes(r, m) && !excluded.has(m.id))
      .map((m) => ({ id: m.id, score: score(r, m) }))
      .filter((h) => h.score !== null);
    hits.sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
    out.push(...hits.slice(0, remaining));
  }
  return out;
}

test("WebAssembly search matches the brute-force reference", () => {
  const next = rng(0x9e3779b97f4a7c15n);
  for (let round = 0; round < 30; round++) {
    const shards = [];
    const handles = [];
    for (const centre of CENTRES) {
      const n = round % 7 === 0 ? next() % 40 : next() % 2000;
      const items = Array.from({ length: n }, () => item(next, centre));
      const h = engine.createShard();
      assert.equal(engine.load(h, encodeRecords(items, DIMS)), n);
      shards.push(items);
      handles.push(h);
    }
    for (let q = 0; q < 20; q++) {
      const own = next() % 3;
      const order = [own, ...[0, 1, 2].filter((c) => c !== own)];
      const range = () => {
        const a = (next() % 4001) - 1000;
        const b = (next() % 4001) - 1000;
        return { min: Math.min(a, b), max: Math.max(a, b), unknownPasses: next() % 2 === 0 };
      };
      const r = {
        k: 1 + (next() % 200),
        query: Array.from({ length: DIMS }, () => (next() % 64001) - 32000),
        shards: order.map((c) => handles[c]),
        groups: 1 << next() % 4,
        accepts: next() % 10 < 3 ? 0xffffffff : 1 << next() % 4,
        has: next() % 2 ? 1n << BigInt(next() % 64) : 0n,
        rejects: next() % 2 ? 1n << BigInt(next() % 64) : 0n,
        conflict: ["off", "penalty", "exclude"][next() % 3],
        penalty: 50_000_000,
        ranges: Array.from({ length: 4 }, () => (next() % 10 < 3 ? range() : null)),
        location: next() % 10 < 9 ? [CENTRES[own][0] + (next() % 20001) - 10000, CENTRES[own][1] + (next() % 20001) - 10000] : null,
        radiusM: next() % 10 < 3 ? 1 + (next() % 30000) : 0,
        locationUnknownPasses: next() % 3 === 0,
        exclude: shards[own].filter(() => next() % 10 === 0).map((m) => m.id),
      };
      assert.deepEqual(engine.search(r), reference(r, order.map((c) => shards[c])), `round ${round} query ${q}`);
    }
    handles.forEach((h) => engine.dropShard(h));
  }
});

test("chunked load gives the same results as one load", () => {
  const next = rng(42);
  const items = Array.from({ length: 5000 }, () => item(next, CENTRES[0]));
  const bytes = encodeRecords(items, DIMS);
  const a = engine.createShard();
  const b = engine.createShard();
  engine.load(a, bytes);
  assert.equal(engine.loadChunked(b, bytes, 777), 5000);
  const r = { k: 100, query: Array.from({ length: DIMS }, () => (next() % 64001) - 32000) };
  assert.deepEqual(engine.search({ ...r, shards: [b] }), engine.search({ ...r, shards: [a] }));
  const dup = encodeRecords([items[0], items[0]], DIMS);
  assert.throws(() => engine.loadChunked(b, dup), (e) => e.kind === "DuplicateId");
  assert.equal(engine.size(b), 0, "a failed chunked load leaves the shard empty");
  engine.dropShard(a);
  engine.dropShard(b);
});

test("upsert, remove, groups both ways and the distance filter", () => {
  const h = engine.createShard();
  const unit = (d0) => [d0, ...Array(DIMS - 1).fill(0)];
  const near = { id: crypto.randomUUID(), dims: unit(10), location: [315_000, 10_169_000] };
  const far = { id: crypto.randomUUID(), dims: unit(20), location: [541_000, 10_033_000] }; // ~300 km
  engine.load(h, encodeRecords([near, far], DIMS));
  const r = { k: 10, query: unit(1), shards: [h] };
  assert.deepEqual(engine.search(r).map((x) => x.id), [far.id, near.id]);
  assert.deepEqual(engine.search({ ...r, location: [310_000, 10_164_000], radiusM: 20_000 }).map((x) => x.id), [near.id], "20 km");
  assert.deepEqual(engine.search({ ...r, radiusM: 20_000 }), [], "a radius without a viewer location matches nothing");

  engine.upsert(h, encodeRecords([{ ...near, dims: unit(30), groups: 0b01, accepts: 0b10 }], DIMS));
  assert.equal(engine.search(r)[0].id, near.id);
  assert.deepEqual(engine.search({ ...r, groups: 0b01 }).map((x) => x.id), [far.id], "near doesn't accept group 1");
  assert.deepEqual(engine.search({ ...r, groups: 0b10, accepts: 0b10 }).map((x) => x.id), [far.id], "the viewer doesn't accept group 0");
  assert.equal(engine.remove(h, [near.id, "00000000-0000-0000-0000-000000000000"]), 1);
  assert.equal(engine.size(h), 1);
  engine.dropShard(h);
});

test("bad input is refused with typed errors and changes nothing", () => {
  const h = engine.createShard();
  const next = rng(1);
  engine.load(h, encodeRecords([item(next, CENTRES[0])], DIMS));
  const bad = encodeRecords([{ ...item(next, CENTRES[0]), location: null }], DIMS);
  new DataView(bad.buffer).setInt32(recordLen(DIMS) - 8, 0, true); // half a location
  assert.throws(() => engine.upsert(h, bad), (e) => e instanceof CompatMipsError && e.kind === "BadRecord");
  assert.throws(() => engine.load(h, new Uint8Array(recordLen(DIMS) + 1)), (e) => e.kind === "BadLength");
  assert.equal(engine.size(h), 1);
  assert.throws(() => engine.search({ k: 0, query: [], shards: [h] }), (e) => e.kind === "BadK");
  assert.throws(() => engine.search({ k: 1, query: [], shards: [999_999] }), (e) => e.kind === "UnknownShard");
  assert.throws(() => engine.search({ k: 1, query: [], shards: [h], ranges: [{ min: 5, max: 4 }] }), (e) => e.kind === "BadRequest");
  const raw = new Uint8Array(12 + 2 * DIMS + 80 + 4);
  raw.set([0x58, 0x58, 0x58, 0x58]);
  assert.throws(() => engine.searchRaw(raw), (e) => e.kind === "BadRequest");
  engine.dropShard(h);
  assert.throws(() => engine.size(h), (e) => e.kind === "UnknownShard");
});
