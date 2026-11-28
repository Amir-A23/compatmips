// Benchmark the WebAssembly build (one core, random data).
// Run: node js/bench.mjs [items=1000000]

import { readFile } from "node:fs/promises";
import { CompatMips, encodeRecord, recordLen } from "./compatmips.mjs";

const wasm = await readFile(new URL("../target/wasm32-unknown-unknown/release/compatmips.wasm", import.meta.url));

// The SIMD dot product compiled in: count `i32x4.dot_i16x8_s` (0xFD 0xBA 0x01).
let dots = 0;
for (let i = 0; i + 2 < wasm.length; i++) if (wasm[i] === 0xfd && wasm[i + 1] === 0xba && wasm[i + 2] === 0x01) dots++;
console.log(`module: ${(wasm.length / 1024).toFixed(1)} KB, i32x4.dot_i16x8_s instructions: ${dots}`);

let seed = 0x2545f4914f6cdd1dn;
const next = () => {
  seed ^= (seed << 13n) & 0xffffffffffffffffn;
  seed ^= seed >> 7n;
  seed ^= (seed << 17n) & 0xffffffffffffffffn;
  return Number(seed & 0xffffffffn);
};

function shardBytes(n, dims) {
  const len = recordLen(dims);
  const out = new Uint8Array(n * len);
  const id = new Uint8Array(16);
  const rec = { id, dims: new Array(dims), attrs: [0, 0, 0, 0], location: [0, 0] };
  for (let i = 0; i < n; i++) {
    for (let b = 0; b < 16; b++) id[b] = next() & 0xff;
    for (let d = 0; d < dims; d++) rec.dims[d] = (next() % 256) - 128;
    rec.groups = 1 << next() % 3;
    rec.accepts = next() % 10 < 6 ? 0xffffffff : 1 << next() % 3;
    rec.has = BigInt(next() & next() & 0xffffff);
    rec.rejects = next() % 10 === 0 ? 1n << BigInt(next() % 24) : 0n;
    rec.attrs[0] = 400 + (next() % 2100);
    rec.attrs[1] = 500 + (next() % 2500);
    rec.location[0] = 315_000 + (next() % 40_001) - 20_000;
    rec.location[1] = 10_169_000 + (next() % 40_001) - 20_000;
    encodeRecord(rec, dims, out, i * len);
  }
  return out;
}

function stats(ms) {
  ms.sort((a, b) => a - b);
  const at = (p) => ms[Math.min(ms.length - 1, Math.floor(p * ms.length))];
  return `p50 ${at(0.5).toFixed(2)} ms · p95 ${at(0.95).toFixed(2)} ms`;
}

const presets = {
  "no filters": {},
  "groups both ways": { groups: 0b001, accepts: 0b010 },
  "range + 5 km radius": { accepts: 0b010, ranges: [{ min: 0, max: 1200 }], location: [315_000, 10_169_000], radiusM: 5_000 },
  "conflict penalty": { has: 0b1010n, rejects: 0b0101n, conflict: "penalty", penalty: 50_000_000 },
};

async function run(n) {
  const engine = await CompatMips.create(wasm);
  const bytes = shardBytes(n, engine.dims);
  const h = engine.createShard();
  let t = performance.now();
  engine.loadChunked(h, bytes);
  const loadMs = performance.now() - t;
  console.log(
    `\n${n.toLocaleString("en")} items × ${engine.dims} lanes: load ${loadMs.toFixed(0)} ms (${(bytes.length / 1048576).toFixed(0)} MB), wasm memory ${(engine.memoryBytes() / 1048576).toFixed(0)} MB`,
  );
  for (const [name, preset] of Object.entries(presets)) {
    const times = [];
    for (let q = 0; q < 120; q++) {
      const req = { k: 100, query: Array.from({ length: engine.dims }, () => (next() % 64001) - 32000), shards: [h], ...preset };
      t = performance.now();
      engine.search(req);
      times.push(performance.now() - t);
    }
    const sorted = times.slice(20);
    const p50 = [...sorted].sort((a, b) => a - b)[Math.floor(sorted.length / 2)];
    console.log(`  k=100, ${name.padEnd(22)} ${stats(sorted)} · ${((p50 * 1e6) / n).toFixed(2)} ns per item`);
  }
}

await run(100_000);
await run(Number(process.argv[2] ?? 1_000_000));
