// JavaScript glue for the compatmips engine (WebAssembly).
//
// Works unchanged in Node, Deno, Bun and browsers: no runtime-specific APIs.
// Memory stays owned by Rust: we ask the engine for its input buffer, copy
// bytes in, call an operation, and read results out of its output buffer.
// Views on `memory.buffer` are created fresh after every call, because the
// buffer is replaced whenever WebAssembly memory grows.

export const ABI_VERSION = 1;
export const ID_LEN = 16;
export const HIT_LEN = 20;
export const ATTRS = 4;
export const MAX_K = 1000;
/** "Not set", for an attribute or a coordinate. */
export const UNKNOWN = -2147483648;
export const recordLen = (dims) => 16 + dims + 48;
export const headerLen = (dims) => 12 + 2 * dims + 80;
export const CONFLICT = { off: 0, penalty: 1, exclude: 2 };

const I32_MAX = 2147483647;
const ALL_GROUPS = 0xffffffff;

const ERROR_NAMES = {
  [-1]: "BadLength",
  [-2]: "BadRecord",
  [-3]: "DuplicateId",
  [-4]: "TooManyRecords",
  [-5]: "UnknownShard",
  [-6]: "TooManyShards",
  [-7]: "BadRequest",
  [-8]: "BadK",
  [-9]: "TooManyExclusions",
  [-10]: "UnsortedExclusions",
  [-11]: "InputTooLarge",
};

export class CompatMipsError extends Error {
  constructor(code, operation) {
    super(`${operation}: ${ERROR_NAMES[code] ?? `error ${code}`}`);
    this.name = "CompatMipsError";
    this.code = code;
    this.kind = ERROR_NAMES[code] ?? "Unknown";
  }
}

export class CompatMips {
  #x;

  /** Instantiate from the .wasm bytes. */
  static async create(wasmBytes) {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    return new CompatMips(instance.exports);
  }

  constructor(exports) {
    if (exports.cm_abi_version() !== ABI_VERSION) throw new Error(`compatmips ABI ${exports.cm_abi_version()}, expected ${ABI_VERSION}`);
    this.#x = exports;
    /** Vector lanes in this build. */
    this.dims = exports.cm_dims();
    this.recordLen = recordLen(this.dims);
  }

  #check(code, operation) {
    if (code < 0) throw new CompatMipsError(code, operation);
    return code;
  }

  #write(bytes, operation) {
    const ptr = this.#x.cm_input(bytes.length);
    if (ptr === 0) throw new CompatMipsError(-11, operation);
    new Uint8Array(this.#x.memory.buffer, ptr, bytes.length).set(bytes);
  }

  /** Create an empty shard; returns its handle. */
  createShard() {
    return this.#check(this.#x.cm_shard_create(), "createShard");
  }

  dropShard(handle) {
    this.#check(this.#x.cm_shard_drop(handle), "dropShard");
  }

  size(handle) {
    return this.#check(this.#x.cm_shard_len(handle), "size");
  }

  /** Replace a shard's contents with n records (all or nothing). */
  load(handle, records) {
    this.#write(records, "load");
    return this.#check(this.#x.cm_shard_load(handle), "load");
  }

  /**
   * Load a shard in chunks so the input buffer stays small (bounded memory)
   * instead of one buffer as large as the shard. Not all-or-nothing across chunks:
   * on error the shard is emptied.
   */
  loadChunked(handle, records, chunkRecords = 65536) {
    const len = this.recordLen;
    if (records.length % len !== 0) throw new CompatMipsError(-1, "loadChunked");
    const n = records.length / len;
    this.#check(this.#x.cm_shard_reset(handle, n), "loadChunked");
    try {
      for (let at = 0; at < records.length; at += chunkRecords * len) {
        this.#write(records.subarray(at, Math.min(records.length, at + chunkRecords * len)), "loadChunked");
        this.#check(this.#x.cm_shard_extend(handle), "loadChunked");
      }
    } catch (e) {
      this.#x.cm_shard_reset(handle, 0);
      throw e;
    }
    return n;
  }

  /** Insert or replace records (all or nothing). */
  upsert(handle, records) {
    this.#write(records, "upsert");
    return this.#check(this.#x.cm_shard_upsert(handle), "upsert");
  }

  /** Remove items by id: an array of ids (UUID strings or 16-byte arrays), or one Uint8Array of n × 16 bytes. */
  remove(handle, ids) {
    this.#write(ids instanceof Uint8Array ? ids : concatIds(ids), "remove");
    return this.#check(this.#x.cm_shard_remove(handle), "remove");
  }

  /** Free the engine's input and output buffers (e.g. after a large load). */
  releaseBuffers() {
    this.#x.cm_release_buffers();
  }

  /** Bytes of WebAssembly memory in use. */
  memoryBytes() {
    return this.#x.memory.buffer.byteLength;
  }

  /** Run a search (see `encodeRequest`); returns [{ id, score }] best first. */
  search(request) {
    return this.searchRaw(request instanceof Uint8Array ? request : encodeRequest(request, this.dims));
  }

  /** Run an already-encoded request. */
  searchRaw(bytes) {
    this.#write(bytes, "search");
    const n = this.#check(this.#x.cm_search(), "search");
    const ptr = this.#x.cm_output_ptr();
    const view = new DataView(this.#x.memory.buffer, ptr, n * HIT_LEN);
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
      const at = i * HIT_LEN;
      out[i] = { id: bytesToUuid(new Uint8Array(view.buffer, ptr + at, ID_LEN)), score: view.getInt32(at + ID_LEN, true) };
    }
    return out;
  }
}

// ---------------------------------------------------------------- encoding

const HEX = Array.from({ length: 256 }, (_, i) => i.toString(16).padStart(2, "0"));

export function uuidToBytes(uuid) {
  const hex = uuid.replaceAll("-", "");
  if (!/^[0-9a-fA-F]{32}$/.test(hex)) throw new Error(`not a UUID: ${uuid}`);
  const out = new Uint8Array(ID_LEN);
  for (let i = 0; i < ID_LEN; i++) out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
}

export function bytesToUuid(bytes) {
  let s = "";
  for (let i = 0; i < ID_LEN; i++) {
    if (i === 4 || i === 6 || i === 8 || i === 10) s += "-";
    s += HEX[bytes[i]];
  }
  return s;
}

function compareBytes(a, b) {
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] - b[i];
  return 0;
}

const idBytes = (id) => (typeof id === "string" ? uuidToBytes(id) : id);

function concatIds(ids) {
  const out = new Uint8Array(ids.length * ID_LEN);
  ids.forEach((id, i) => out.set(idBytes(id), i * ID_LEN));
  return out;
}

const u64 = (v) => BigInt.asUintN(64, BigInt(v ?? 0));

/**
 * One record. Fields:
 *   id (UUID string or 16 bytes), dims (int8 × dims),
 *   groups, accepts (u32 bitmasks; default: every group),
 *   has, rejects (u64 bitmasks as number or BigInt; default 0),
 *   attrs (up to 4 ints; missing or null = UNKNOWN),
 *   location ([lat, lng] in 1e-5 degrees, or null)
 */
export function encodeRecord(r, dims, out, at = 0) {
  const len = recordLen(dims);
  out ??= new Uint8Array(len);
  const v = new DataView(out.buffer, out.byteOffset + at, len);
  out.set(idBytes(r.id), at);
  for (let i = 0; i < dims; i++) v.setInt8(16 + i, r.dims[i] ?? 0);
  const m = 16 + dims;
  v.setUint32(m, r.groups ?? ALL_GROUPS, true);
  v.setUint32(m + 4, r.accepts ?? ALL_GROUPS, true);
  v.setBigUint64(m + 8, u64(r.has), true);
  v.setBigUint64(m + 16, u64(r.rejects), true);
  for (let i = 0; i < ATTRS; i++) v.setInt32(m + 24 + i * 4, r.attrs?.[i] ?? UNKNOWN, true);
  v.setInt32(m + 40, r.location?.[0] ?? UNKNOWN, true);
  v.setInt32(m + 44, r.location?.[1] ?? UNKNOWN, true);
  return out;
}

/** Many records into one buffer. */
export function encodeRecords(records, dims) {
  const len = recordLen(dims);
  const out = new Uint8Array(records.length * len);
  records.forEach((r, i) => encodeRecord(r, dims, out, i * len));
  return out;
}

/**
 * A search request. Fields:
 *   k, query (int16 × dims), shards (handles, priority order),
 *   exclude (ids; sorted and de-duplicated here),
 *   groups, accepts (the viewer's; default: every group),
 *   has, rejects (the viewer's traits; default 0),
 *   conflict ("off" | "penalty" | "exclude"), penalty,
 *   ranges (up to 4 of { min, max, unknownPasses }; missing = open),
 *   location ([lat, lng] in 1e-5 degrees, or null), radiusM (0 = none),
 *   locationUnknownPasses
 */
export function encodeRequest(r, dims) {
  const exclude = (r.exclude ?? []).map(idBytes);
  exclude.sort(compareBytes);
  const unique = exclude.filter((id, i) => i === 0 || compareBytes(id, exclude[i - 1]) !== 0);
  const shards = r.shards ?? [];
  const H = headerLen(dims);
  const out = new Uint8Array(H + shards.length * 4 + unique.length * ID_LEN);
  const v = new DataView(out.buffer);
  out.set([0x43, 0x4d, 0x51, 0x31], 0); // "CMQ1"
  v.setUint16(4, r.k, true);
  v.setUint16(6, shards.length, true);
  v.setUint32(8, unique.length, true);
  for (let i = 0; i < dims; i++) v.setInt16(12 + i * 2, r.query[i] ?? 0, true);
  const b = 12 + 2 * dims;
  v.setUint32(b, r.groups ?? ALL_GROUPS, true);
  v.setUint32(b + 4, r.accepts ?? ALL_GROUPS, true);
  v.setBigUint64(b + 8, u64(r.has), true);
  v.setBigUint64(b + 16, u64(r.rejects), true);
  const mode = CONFLICT[r.conflict ?? "off"];
  let flags = r.locationUnknownPasses ? 1 << 4 : 0;
  const ranges = Array.from({ length: ATTRS }, (_, i) => r.ranges?.[i] ?? null);
  ranges.forEach((range, i) => {
    if (range == null || range.unknownPasses) flags |= 1 << i;
  });
  v.setUint8(b + 24, mode);
  v.setUint8(b + 25, flags);
  v.setUint16(b + 26, 0, true);
  v.setInt32(b + 28, mode === CONFLICT.penalty ? (r.penalty ?? 0) : 0, true);
  ranges.forEach((range, i) => {
    v.setInt32(b + 32 + i * 8, range?.min ?? UNKNOWN, true);
    v.setInt32(b + 36 + i * 8, range?.max ?? I32_MAX, true);
  });
  v.setInt32(b + 64, r.location?.[0] ?? UNKNOWN, true);
  v.setInt32(b + 68, r.location?.[1] ?? UNKNOWN, true);
  v.setUint32(b + 72, r.radiusM ?? 0, true);
  v.setUint32(b + 76, 0, true);
  shards.forEach((h, i) => v.setUint32(H + i * 4, h, true));
  unique.forEach((id, i) => out.set(id, H + shards.length * 4 + i * ID_LEN));
  return out;
}
