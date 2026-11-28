// Single-core WebAssembly benchmark across filter profiles.
// Run after building `.wasm`:  node js/bench.mjs [items=1000000]

import { readFile } from "node:fs/promises";
import {
  BATCH_HEADER_LEN,
  CompatMips,
  DEFAULT_SCHEMA,
  encodeRecordInto,
  encodeRecords,
  recordWireLen,
} from "./compatmips.mjs";
import { countWasmSimdDotOps } from "./wasm-inspect.mjs";

const wasm = await readFile(
  new URL("../target/wasm32-unknown-unknown/release/compatmips.wasm", import.meta.url),
);
const simdDots = countWasmSimdDotOps(wasm);
console.log(
  `module: ${(wasm.length / 1024).toFixed(1)} KB, code-section i32x4.dot_i16x8_s instructions: ${simdDots}`,
);

let seed = 0x2545f4914f6cdd1dn;
const next = () => {
  seed ^= (seed << 13n) & 0xffffffffffffffffn;
  seed ^= seed >> 7n;
  seed ^= (seed << 17n) & 0xffffffffffffffffn;
  return Number(seed & 0xffffffffn);
};

function buildBatchBytes(n, schema) {
  const recLen = recordWireLen(schema);
  const out = new Uint8Array(BATCH_HEADER_LEN + n * recLen);
  // Header of an empty batch for this schema, then the real count, which ends the header.
  out.set(encodeRecords([], schema), 0);
  new DataView(out.buffer).setUint32(BATCH_HEADER_LEN - 4, n, true);

  const id = new Uint8Array(16);
  const dims = new Int8Array(schema.dims);
  const rec = {
    id,
    dims,
    has: 0n,
    rejects: 0n,
    groups: 1,
    accepts: 0xffffffff,
    spans: [0, [0, 0], null, null],
    geo: { lat: 0, lng: 0, maxRadiusM: 0 },
  };

  for (let i = 0; i < n; i++) {
    for (let b = 0; b < 16; b++) id[b] = next() & 0xff;
    for (let d = 0; d < schema.dims; d++) dims[d] = (next() % 256) - 128;
    rec.groups = 1 << (next() % 3);
    rec.accepts = next() % 10 < 6 ? 0xffffffff : 1 << (next() % 3);
    rec.has = BigInt(next() & next() & 0xffffff);
    rec.rejects = next() % 10 === 0 ? 1n << BigInt(next() % 24) : 0n;
    const rent = 400 + (next() % 2100);
    rec.spans[0] = rent;
    rec.spans[1] = [20 + (next() % 10), 32 + (next() % 15)];
    rec.geo.lat = 315_000 + (next() % 40_001) - 20_000;
    rec.geo.lng = 10_169_000 + (next() % 40_001) - 20_000;
    encodeRecordInto(rec, schema, out, BATCH_HEADER_LEN + i * recLen);
  }
  return out;
}

function formatStats(ms) {
  const sorted = [...ms].sort((a, b) => a - b);
  const pct = (p) => sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))];
  return { p50: pct(0.5), text: `p50 ${pct(0.5).toFixed(2)} ms, p95 ${pct(0.95).toFixed(2)} ms` };
}

const presets = {
  "no filters": {},
  "two-way gate": { groups: 0b001, accepts: 0b010 },
  "spans + 5 km radius": {
    accepts: 0b010,
    spans: [{ max: 1200 }, 27, null, null],
    location: [315_000, 10_169_000],
    radiusM: 5_000,
  },
  "split conflict": {
    conflict: {
      has: 0b1010n,
      rejects: 0b0101n,
      excludeMask: 0b0001n,
      penaltyMask: 0b1110n,
      penalty: 50_000_000,
    },
  },
};

async function runBench(n) {
  const schema = DEFAULT_SCHEMA;
  const engine = await CompatMips.create(wasm, { seed: 1n });
  const bytes = buildBatchBytes(n, schema);
  const shard = engine.createShard(schema);

  const tLoad = performance.now();
  engine.loadChunked(shard, bytes);
  const loadMs = performance.now() - tLoad;
  engine.releaseBuffers();

  console.log(
    `\n${n.toLocaleString("en")} items × ${schema.dims} lanes: load ${loadMs.toFixed(0)} ms (${(bytes.byteLength / 1048576).toFixed(0)} MB wire), wasm linear memory ${(engine.wasmMemoryBytes() / 1048576).toFixed(0)} MB`,
  );

  const queryVec = new Int16Array(schema.dims);
  for (const [name, preset] of Object.entries(presets)) {
    const samples = [];
    for (let q = 0; q < 100; q++) {
      for (let d = 0; d < schema.dims; d++) queryVec[d] = (next() % 64001) - 32000;
      const req = { k: 100, query: queryVec, shards: [shard], ...preset };
      const t0 = performance.now();
      engine.search(req);
      if (q >= 15) samples.push(performance.now() - t0);
    }
    const { p50, text } = formatStats(samples);
    console.log(`  k=100, ${name.padEnd(22)} ${text}, ${((p50 * 1e6) / n).toFixed(2)} ns/item`);
  }

  engine.destroy();
}

await runBench(100_000);
await runBench(Number(process.argv[2] ?? 1_000_000));
