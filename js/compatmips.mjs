// WebAssembly JavaScript SDK for compatmips v0.2 (ABI v2).
//
// Runs unchanged in Node.js, Deno, Bun and browsers: no runtime-specific APIs.
// Every input is validated before any wire bytes are written. Unknown keys,
// wrong vector lengths, out-of-range integers and non-boolean flags throw a
// CompatMipsError instead of being ignored, wrapped or coerced.
//
// The byte layouts below mirror src/wire.rs. tests/fixtures/wire-golden.json
// holds bytes encoded by Rust, and both test suites check that they encode
// the same inputs to exactly those bytes.

export const ABI_VERSION = 2;
export const ID_LEN = 16;
export const HIT_LEN = 20;
export const STATS_LEN = 32;
export const BATCH_HEADER_LEN = 16;
export const QUERY_HEADER_LEN = 80;
export const EXPLAIN_HEADER_LEN = 32;
export const MAX_K = 1000;
export const MAX_GATES = 4;
export const MAX_SPANS = 16;
export const MAX_SHARDS_PER_QUERY = 64;
export const MAX_LAT = 9_000_000;
export const MAX_LNG = 18_000_000;

export const DEFAULT_SCHEMA = Object.freeze({
  dims: 128,
  gates: 1,
  spans: 4,
  geo: true,
});

/**
 * Error codes. The negative values match Rust's `Error::code()`; `Trapped` is
 * raised by this SDK when the WebAssembly instance has trapped.
 */
export const ErrorCode = Object.freeze({
  BadLength: -1,
  BadSchema: -2,
  SchemaMismatch: -3,
  BadRecord: -4,
  DuplicateId: -5,
  TooManyRecords: -6,
  UnknownShard: -7,
  TooManyShards: -8,
  UnknownExclusionSet: -9,
  TooManyExclusionSets: -10,
  UnknownEngine: -11,
  TooManyEngines: -12,
  BadQuery: -13,
  TooManyExclusions: -14,
  UnsortedExclusions: -15,
  InputTooLarge: -16,
  Trapped: -100,
});
const E = ErrorCode;
const ERROR_NAMES = Object.freeze(
  Object.fromEntries(Object.entries(ErrorCode).map(([name, code]) => [code, name])),
);

const I32_MIN = -2147483648;
const I32_MAX = 2147483647;
const U32_MAX = 0xffffffff;
const U64_MAX = 0xffffffffffffffffn;
const U128_MAX = (1n << 128n) - 1n;

// ---------------------------------------------------------------------------
// Wire layout (mirrors src/wire.rs)
// ---------------------------------------------------------------------------

const RECORD_BATCH_MAGIC = Object.freeze([0x43, 0x4d, 0x52, 0x32]); // "CMR2"
const QUERY_MAGIC = Object.freeze([0x43, 0x4d, 0x51, 0x32]); // "CMQ2"
/** Each payload's 8-byte schema descriptor follows its 4-byte magic. */
const SCHEMA_AT = 4;
const BATCH_COUNT_AT = 12;
const SCHEMA_FLAG_GEO = 1;
const QUERY_FLAG_MISSING_GEO_PASSES = 1;
const UNSET_SPAN = Object.freeze([1, 0]);
const UNSET_COORD = I32_MIN;

/** Byte offsets of the fixed `CMQ2` header fields. */
const QUERY_AT = Object.freeze({
  k: 12,
  shardMode: 14,
  scanOrder: 15,
  shardCount: 16,
  flags: 18,
  spanMissingMask: 20,
  reserved: 22,
  excludeSet: 24,
  excludeCount: 28,
  has: 32,
  rejects: 40,
  excludeMask: 48,
  penaltyMask: 56,
  penalty: 64,
  lat: 68,
  lng: 72,
  radiusM: 76,
});

/** Byte offsets of the fixed explanation header fields. */
const EXPLAIN_AT = Object.freeze({
  rawScore: 0,
  finalScore: 4,
  conflictBits: 8,
  conflictPenalty: 16,
  distanceKm: 20,
  flags: 28,
  gateCount: 29,
  spanCount: 30,
});

/** Bit positions in the explanation's flags byte. */
const EXPLAIN_FLAG = Object.freeze({
  eligible: 0,
  conflictExcluded: 1,
  distancePassed: 2,
  excluded: 3,
  shadowedByEarlierShard: 4,
  hasDistanceKm: 5,
});

/** `SearchStats` fields in wire order, one `u32` each. */
const STATS_FIELDS = Object.freeze([
  "scanned",
  "scored",
  "passedFilters",
  "belowThreshold",
  "conflictExcluded",
  "conflictPenalized",
  "excluded",
  "returned",
]);

const SHARD_MODES = Object.freeze({ priority: 0, global: 1 });
const SCAN_ORDERS = Object.freeze({ auto: 0, dotFirst: 1, filterFirst: 2 });

/** Byte offsets inside one record body for schema `s`, and its total length. */
function recordLayout(s) {
  const conflict = ID_LEN + s.dims;
  const gates = conflict + 16;
  const spans = gates + s.gates * 8;
  const geo = spans + s.spans * 8;
  return { dims: ID_LEN, conflict, gates, spans, geo, len: geo + (s.geo ? 12 : 0) };
}

// ---------------------------------------------------------------------------
// Errors and validation helpers
// ---------------------------------------------------------------------------

export class CompatMipsError extends Error {
  constructor(code, operation, detail, options) {
    const kind = ERROR_NAMES[code] ?? `Error(${code})`;
    super(detail ? `${operation}: ${kind} (${detail})` : `${operation}: ${kind}`, options);
    this.name = "CompatMipsError";
    this.code = code;
    this.kind = ERROR_NAMES[code] ?? "Unknown";
  }
}

/** Allowed keys for each kind of input object. */
const KEYS = Object.freeze({
  schema: new Set(["dims", "gates", "spans", "geo"]),
  record: new Set(["id", "dims", "has", "rejects", "gates", "groups", "accepts", "spans", "geo"]),
  gate: new Set(["groups", "accepts"]),
  spanValue: new Set(["lo", "hi", "min", "max"]),
  spanFilter: new Set(["span", "lo", "hi", "min", "max", "missingPasses"]),
  geo: new Set(["lat", "lng", "maxRadiusM"]),
  location: new Set(["lat", "lng"]),
  conflict: new Set(["has", "rejects", "excludeMask", "penaltyMask", "penalty"]),
  query: new Set([
    "schema",
    "k",
    "query",
    "shards",
    "shardMode",
    "scanOrder",
    "gates",
    "groups",
    "accepts",
    "spans",
    "has",
    "rejects",
    "conflict",
    "penalty",
    "location",
    "radiusM",
    "missingGeoPasses",
    "excludeSet",
    "exclude",
  ]),
  options: new Set(["seed"]),
});

function isPlainObject(value) {
  return typeof value === "object" && value !== null && !Array.isArray(value) && !ArrayBuffer.isView(value);
}

function checkObject(value, keys, code, op, field) {
  if (!isPlainObject(value)) {
    throw new CompatMipsError(code, op, `${field} must be an object`);
  }
  for (const key of Object.keys(value)) {
    if (!keys.has(key)) {
      throw new CompatMipsError(code, op, `unknown key '${key}' in ${field}`);
    }
  }
  return value;
}

function checkInt(value, min, max, code, op, field) {
  if (typeof value !== "number" || !Number.isInteger(value) || value < min || value > max) {
    throw new CompatMipsError(code, op, `${field} must be an integer in [${min}, ${max}]`);
  }
  return value;
}

function checkBool(value, fallback, code, op, field) {
  if (value === undefined) return fallback;
  if (typeof value !== "boolean") {
    throw new CompatMipsError(code, op, `${field} must be a boolean`);
  }
  return value;
}

function checkU64(value, code, op, field) {
  if (value === undefined) return 0n;
  let b;
  if (typeof value === "bigint") {
    b = value;
  } else if (typeof value === "number" && Number.isSafeInteger(value) && value >= 0) {
    b = BigInt(value);
  } else {
    throw new CompatMipsError(code, op, `${field} must be a non-negative BigInt or safe integer`);
  }
  if (b < 0n || b > U64_MAX) {
    throw new CompatMipsError(code, op, `${field} must be in [0, 2^64 - 1]`);
  }
  return b;
}

/** Reject inputs that give both spellings of one value, such as `lo` and `min`. */
function checkExclusive(obj, a, b, code, op, field) {
  if (obj[a] !== undefined && obj[b] !== undefined) {
    throw new CompatMipsError(code, op, `${field} sets both '${a}' and '${b}'`);
  }
}

export function normalizeSchema(schema = DEFAULT_SCHEMA, op = "schema") {
  checkObject(schema, KEYS.schema, E.BadSchema, op, "schema");
  const dims = schema.dims ?? DEFAULT_SCHEMA.dims;
  const gates = schema.gates ?? DEFAULT_SCHEMA.gates;
  const spans = schema.spans ?? DEFAULT_SCHEMA.spans;
  checkInt(dims, 32, 256, E.BadSchema, op, "schema.dims");
  if (dims % 32 !== 0) {
    throw new CompatMipsError(E.BadSchema, op, "schema.dims must be a multiple of 32");
  }
  checkInt(gates, 0, MAX_GATES, E.BadSchema, op, "schema.gates");
  checkInt(spans, 0, MAX_SPANS, E.BadSchema, op, "schema.spans");
  const geo = checkBool(schema.geo, DEFAULT_SCHEMA.geo, E.BadSchema, op, "schema.geo");
  return { dims, gates, spans, geo };
}

export function recordWireLen(schema) {
  return recordLayout(normalizeSchema(schema)).len;
}

// ---------------------------------------------------------------------------
// UUID and id encoding
// ---------------------------------------------------------------------------

const HEX = Array.from({ length: 256 }, (_, i) => i.toString(16).padStart(2, "0"));

export function uuidToBytes(uuid, code = E.BadRecord, op = "uuidToBytes") {
  if (typeof uuid !== "string") {
    throw new CompatMipsError(code, op, "id string expected");
  }
  const hex = uuid.replaceAll("-", "");
  if (!/^[0-9a-fA-F]{32}$/.test(hex)) {
    throw new CompatMipsError(code, op, `invalid UUID: ${uuid}`);
  }
  const out = new Uint8Array(ID_LEN);
  for (let i = 0; i < ID_LEN; i++) {
    out[i] = Number.parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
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

function toIdBytes(id, code, op) {
  if (typeof id === "string") return uuidToBytes(id, code, op);
  if (id instanceof Uint8Array && id.byteLength === ID_LEN) return id;
  throw new CompatMipsError(code, op, "id must be a UUID string or 16-byte Uint8Array");
}

function compareIdBytes(a, b) {
  for (let i = 0; i < ID_LEN; i++) {
    if (a[i] !== b[i]) return a[i] - b[i];
  }
  return 0;
}

/** Split a raw `n × 16` buffer, or convert an array of ids, into 16-byte arrays. */
function idList(ids, code, op) {
  if (ids instanceof Uint8Array) {
    if (ids.byteLength % ID_LEN !== 0) {
      throw new CompatMipsError(E.BadLength, op, "raw id buffer length must be a multiple of 16");
    }
    return Array.from({ length: ids.byteLength / ID_LEN }, (_, i) =>
      ids.subarray(i * ID_LEN, (i + 1) * ID_LEN),
    );
  }
  if (!Array.isArray(ids)) {
    throw new CompatMipsError(code, op, "ids must be an Array or Uint8Array");
  }
  return ids.map((id) => toIdBytes(id, code, op));
}

function packIds(list) {
  const out = new Uint8Array(list.length * ID_LEN);
  list.forEach((id, i) => out.set(id, i * ID_LEN));
  return out;
}

export function concatIds(ids, code = E.BadRecord, op = "concatIds") {
  const list = idList(ids, code, op); // validates either form
  return ids instanceof Uint8Array ? ids : packIds(list);
}

/**
 * Encode, sort and de-duplicate an exclusion list into a reusable `n × 16`
 * byte buffer that can be passed as `query.exclude` across many searches.
 */
export function encodeExclusions(ids, op = "encodeExclusions") {
  const list = idList(ids, E.BadQuery, op);
  list.sort(compareIdBytes);
  return packIds(list.filter((id, i) => i === 0 || compareIdBytes(id, list[i - 1]) !== 0));
}

// ---------------------------------------------------------------------------
// Wire encoders and decoders (CMR2 and CMQ2)
// ---------------------------------------------------------------------------

function writeMagic(out, magic) {
  out.set(magic, 0);
}

function hasMagic(bytes, magic) {
  return bytes.byteLength >= magic.length && magic.every((b, i) => bytes[i] === b);
}

function writeSchemaHeader(view, s) {
  view.setUint16(SCHEMA_AT, s.dims, true);
  view.setUint8(SCHEMA_AT + 2, s.gates);
  view.setUint8(SCHEMA_AT + 3, s.spans);
  view.setUint8(SCHEMA_AT + 4, s.geo ? SCHEMA_FLAG_GEO : 0);
  // Bytes SCHEMA_AT + 5..8 are reserved and stay zero.
}

function readSchemaHeader(view, offset) {
  return {
    dims: view.getUint16(offset, true),
    gates: view.getUint8(offset + 2),
    spans: view.getUint8(offset + 3),
    geo: (view.getUint8(offset + 4) & SCHEMA_FLAG_GEO) !== 0,
  };
}

function schemasEqual(a, b) {
  return a.dims === b.dims && a.gates === b.gates && a.spans === b.spans && a.geo === b.geo;
}

function writeSpan(view, at, pair) {
  const [lo, hi] = pair ?? UNSET_SPAN;
  view.setInt32(at, lo, true);
  view.setInt32(at + 4, hi, true);
}

/** `null`, an integer `v` (`[v, v]`), `[lo, hi]`, or `{ lo?, hi? }` (also spelled `min` / `max`). */
function normalizeSpanValue(raw, code, op, field) {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === "number") {
    const v = checkInt(raw, I32_MIN, I32_MAX, code, op, field);
    return [v, v];
  }
  let lo;
  let hi;
  if (Array.isArray(raw)) {
    if (raw.length !== 2) {
      throw new CompatMipsError(code, op, `${field} tuple must be [lo, hi]`);
    }
    [lo, hi] = raw;
  } else if (isPlainObject(raw)) {
    checkExclusive(raw, "lo", "min", code, op, field);
    checkExclusive(raw, "hi", "max", code, op, field);
    lo = raw.lo ?? raw.min ?? I32_MIN;
    hi = raw.hi ?? raw.max ?? I32_MAX;
  } else {
    throw new CompatMipsError(code, op, `${field} must be null, an integer, [lo, hi], or { lo, hi }`);
  }
  checkInt(lo, I32_MIN, I32_MAX, code, op, `${field}.lo`);
  checkInt(hi, I32_MIN, I32_MAX, code, op, `${field}.hi`);
  if (lo > hi) throw new CompatMipsError(code, op, `${field} has lo > hi (${lo} > ${hi})`);
  return [lo, hi];
}

/** A record's location: `[lat, lng]`, `[lat, lng, maxRadiusM]`, or `{ lat, lng, maxRadiusM? }`. */
function normalizeRecordGeo(raw, op) {
  if (raw === null || raw === undefined) return null;
  let lat;
  let lng;
  let maxRadiusM = 0;
  if (Array.isArray(raw)) {
    if (raw.length < 2 || raw.length > 3) {
      throw new CompatMipsError(E.BadRecord, op, "geo array must be [lat, lng] or [lat, lng, maxRadiusM]");
    }
    [lat, lng, maxRadiusM = 0] = raw;
  } else {
    checkObject(raw, KEYS.geo, E.BadRecord, op, "geo");
    ({ lat, lng, maxRadiusM = 0 } = raw);
  }
  checkInt(lat, -MAX_LAT, MAX_LAT, E.BadRecord, op, "geo.lat");
  checkInt(lng, -MAX_LNG, MAX_LNG, E.BadRecord, op, "geo.lng");
  checkInt(maxRadiusM, 0, U32_MAX, E.BadRecord, op, "geo.maxRadiusM");
  return { lat, lng, maxRadiusM };
}

/** A query's location: `[lat, lng]` or `{ lat, lng }`. */
function normalizeLocation(raw, op) {
  let lat;
  let lng;
  if (Array.isArray(raw)) {
    if (raw.length !== 2) {
      throw new CompatMipsError(E.BadQuery, op, "location array must be [lat, lng]");
    }
    [lat, lng] = raw;
  } else {
    checkObject(raw, KEYS.location, E.BadQuery, op, "location");
    ({ lat, lng } = raw);
  }
  checkInt(lat, -MAX_LAT, MAX_LAT, E.BadQuery, op, "location.lat");
  checkInt(lng, -MAX_LNG, MAX_LNG, E.BadQuery, op, "location.lng");
  return { lat, lng };
}

/**
 * Gates from `gates: [{ groups, accepts }, ...]`, or from the `groups` /
 * `accepts` shorthand for gate 0. Omitted fields and gates are open.
 */
function normalizeGates(obj, s, code, op, field) {
  const shorthand = obj.groups !== undefined || obj.accepts !== undefined;
  if (obj.gates !== undefined && shorthand) {
    throw new CompatMipsError(code, op, `${field} sets both 'gates' and the 'groups'/'accepts' shorthand`);
  }
  if (obj.gates !== undefined && (!Array.isArray(obj.gates) || obj.gates.length > s.gates)) {
    throw new CompatMipsError(E.SchemaMismatch, op, `${field}.gates must be an array of at most ${s.gates}`);
  }
  if (shorthand && s.gates === 0) {
    throw new CompatMipsError(E.SchemaMismatch, op, `${field} sets groups/accepts on a schema with gates = 0`);
  }
  return Array.from({ length: s.gates }, (_, g) => {
    const entry = obj.gates ? obj.gates[g] : g === 0 && shorthand ? obj : undefined;
    if (obj.gates && entry !== undefined) checkObject(entry, KEYS.gate, code, op, `${field}.gates[${g}]`);
    return {
      groups: checkInt(entry?.groups ?? U32_MAX, 0, U32_MAX, code, op, `${field}.gates[${g}].groups`),
      accepts: checkInt(entry?.accepts ?? U32_MAX, 0, U32_MAX, code, op, `${field}.gates[${g}].accepts`),
    };
  });
}

function writeGates(view, at, gates) {
  gates.forEach((g, i) => {
    view.setUint32(at + i * 8, g.groups, true);
    view.setUint32(at + i * 8 + 4, g.accepts, true);
  });
}

export function encodeRecordInto(record, schema, out, offset) {
  const op = "encodeRecords";
  checkObject(record, KEYS.record, E.BadRecord, op, "record");
  const L = recordLayout(schema);
  out.set(toIdBytes(record.id, E.BadRecord, op), offset);

  const dims = record.dims;
  if ((!Array.isArray(dims) && !(dims instanceof Int8Array)) || dims.length !== schema.dims) {
    throw new CompatMipsError(E.SchemaMismatch, op, `record.dims length must equal schema.dims (${schema.dims})`);
  }
  const view = new DataView(out.buffer, out.byteOffset + offset, L.len);
  for (let i = 0; i < schema.dims; i++) {
    view.setInt8(L.dims + i, checkInt(dims[i], -128, 127, E.BadRecord, op, `dims[${i}]`));
  }
  view.setBigUint64(L.conflict, checkU64(record.has, E.BadRecord, op, "has"), true);
  view.setBigUint64(L.conflict + 8, checkU64(record.rejects, E.BadRecord, op, "rejects"), true);

  writeGates(view, L.gates, normalizeGates(record, schema, E.BadRecord, op, "record"));

  const spans = record.spans;
  if (spans !== undefined && (!Array.isArray(spans) || spans.length > schema.spans)) {
    throw new CompatMipsError(E.SchemaMismatch, op, `record.spans must be an array of at most ${schema.spans}`);
  }
  for (let i = 0; i < schema.spans; i++) {
    writeSpan(view, L.spans + i * 8, normalizeSpanValue(spans?.[i], E.BadRecord, op, `spans[${i}]`));
  }

  if (!schema.geo) {
    if (record.geo !== undefined && record.geo !== null) {
      throw new CompatMipsError(E.SchemaMismatch, op, "record sets geo on a schema with geo = false");
    }
    return;
  }
  const g = normalizeRecordGeo(record.geo, op);
  view.setInt32(L.geo, g ? g.lat : UNSET_COORD, true);
  view.setInt32(L.geo + 4, g ? g.lng : UNSET_COORD, true);
  view.setUint32(L.geo + 8, g ? g.maxRadiusM : 0, true);
}

export function encodeRecords(records, schema = DEFAULT_SCHEMA) {
  const s = normalizeSchema(schema, "encodeRecords");
  if (!Array.isArray(records)) {
    throw new CompatMipsError(E.BadRecord, "encodeRecords", "records must be an Array");
  }
  const recLen = recordLayout(s).len;
  const out = new Uint8Array(BATCH_HEADER_LEN + records.length * recLen);
  writeMagic(out, RECORD_BATCH_MAGIC);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  writeSchemaHeader(view, s);
  view.setUint32(BATCH_COUNT_AT, records.length, true);
  for (let i = 0; i < records.length; i++) {
    encodeRecordInto(records[i], s, out, BATCH_HEADER_LEN + i * recLen);
  }
  return out;
}

export function decodeRecordBody(bytes, schema) {
  const s = normalizeSchema(schema, "decodeRecordBody");
  const L = recordLayout(s);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const dims = Array.from({ length: s.dims }, (_, i) => view.getInt8(L.dims + i));
  const gates = Array.from({ length: s.gates }, (_, g) => ({
    groups: view.getUint32(L.gates + g * 8, true),
    accepts: view.getUint32(L.gates + g * 8 + 4, true),
  }));
  const spans = Array.from({ length: s.spans }, (_, i) => {
    const lo = view.getInt32(L.spans + i * 8, true);
    const hi = view.getInt32(L.spans + i * 8 + 4, true);
    return lo > hi ? null : [lo, hi];
  });
  let geo = null;
  if (s.geo && view.getInt32(L.geo, true) !== UNSET_COORD) {
    geo = {
      lat: view.getInt32(L.geo, true),
      lng: view.getInt32(L.geo + 4, true),
      maxRadiusM: view.getUint32(L.geo + 8, true),
    };
  }
  return {
    id: bytesToUuid(bytes.subarray(0, ID_LEN)),
    dims,
    has: view.getBigUint64(L.conflict, true),
    rejects: view.getBigUint64(L.conflict + 8, true),
    gates,
    spans,
    geo,
  };
}

/**
 * The conflict rule: `conflict: "off" | "exclude" | "penalty"` with top-level
 * `has`, `rejects` (and `penalty` for "penalty"), or `conflict: { has,
 * rejects, excludeMask, penaltyMask, penalty }`.
 */
function normalizeConflict(q, op) {
  const raw = q.conflict ?? "off";
  if (isPlainObject(raw)) {
    for (const key of ["has", "rejects", "penalty"]) {
      if (q[key] !== undefined) {
        throw new CompatMipsError(E.BadQuery, op, `set '${key}' inside the conflict object, not beside it`);
      }
    }
    checkObject(raw, KEYS.conflict, E.BadQuery, op, "conflict");
    const penaltyMask = checkU64(raw.penaltyMask, E.BadQuery, op, "conflict.penaltyMask");
    const penalty = checkInt(raw.penalty ?? 0, 0, I32_MAX, E.BadQuery, op, "conflict.penalty");
    if (penaltyMask === 0n && penalty !== 0) {
      throw new CompatMipsError(E.BadQuery, op, "conflict.penalty must be 0 when penaltyMask is 0");
    }
    return {
      has: checkU64(raw.has, E.BadQuery, op, "conflict.has"),
      rejects: checkU64(raw.rejects, E.BadQuery, op, "conflict.rejects"),
      excludeMask: checkU64(raw.excludeMask, E.BadQuery, op, "conflict.excludeMask"),
      penaltyMask,
      penalty,
    };
  }
  if (typeof raw !== "string" || !["off", "exclude", "penalty"].includes(raw)) {
    throw new CompatMipsError(
      E.BadQuery,
      op,
      `unknown conflict mode '${String(raw)}' (expected 'off', 'penalty', 'exclude', or a rule object)`,
    );
  }
  const has = checkU64(q.has, E.BadQuery, op, "has");
  const rejects = checkU64(q.rejects, E.BadQuery, op, "rejects");
  if (raw !== "penalty" && q.penalty !== undefined && q.penalty !== 0) {
    throw new CompatMipsError(E.BadQuery, op, `penalty must be 0 or omitted when conflict is '${raw}'`);
  }
  if (raw === "exclude") return { has, rejects, excludeMask: U64_MAX, penaltyMask: 0n, penalty: 0 };
  const penalty = raw === "penalty" ? checkInt(q.penalty ?? 0, 0, I32_MAX, E.BadQuery, op, "penalty") : 0;
  return { has, rejects, excludeMask: 0n, penaltyMask: penalty === 0 ? 0n : U64_MAX, penalty };
}

/**
 * One span filter: `null` (open), a value accepted by `normalizeSpanValue`
 * (required: an item without a value fails), or `{ span, missingPasses }` /
 * `{ lo, hi, missingPasses }`.
 */
function normalizeSpanFilter(entry, op, field) {
  if (entry === null || entry === undefined) {
    return { pair: null, missingPasses: true };
  }
  if (!isPlainObject(entry)) {
    return { pair: normalizeSpanValue(entry, E.BadQuery, op, field), missingPasses: false };
  }
  checkObject(entry, KEYS.spanFilter, E.BadQuery, op, field);
  const missingPasses = checkBool(entry.missingPasses, false, E.BadQuery, op, `${field}.missingPasses`);
  if ("span" in entry) {
    for (const key of ["lo", "hi", "min", "max"]) {
      if (entry[key] !== undefined) {
        throw new CompatMipsError(E.BadQuery, op, `${field} sets both 'span' and '${key}'`);
      }
    }
    const pair = normalizeSpanValue(entry.span, E.BadQuery, op, `${field}.span`);
    return { pair, missingPasses: pair === null ? true : missingPasses };
  }
  const { missingPasses: _, ...bounds } = entry;
  return { pair: normalizeSpanValue(bounds, E.BadQuery, op, field), missingPasses };
}

export function encodeQuery(q, schema = DEFAULT_SCHEMA) {
  const op = "encodeQuery";
  checkObject(q, KEYS.query, E.BadQuery, op, "query");
  const s = normalizeSchema(q.schema ?? schema, op);
  const k = checkInt(q.k, 1, MAX_K, E.BadQuery, op, "k");

  const modeName = q.shardMode ?? "priority";
  if (!Object.hasOwn(SHARD_MODES, modeName)) {
    throw new CompatMipsError(E.BadQuery, op, `invalid shardMode '${modeName}'`);
  }
  const orderName = q.scanOrder ?? "auto";
  if (!Object.hasOwn(SCAN_ORDERS, orderName)) {
    throw new CompatMipsError(E.BadQuery, op, `invalid scanOrder '${orderName}'`);
  }

  const shards = q.shards;
  if (!Array.isArray(shards) || shards.length === 0 || shards.length > MAX_SHARDS_PER_QUERY) {
    throw new CompatMipsError(E.BadQuery, op, `shards must be an array of 1..${MAX_SHARDS_PER_QUERY} handles`);
  }
  const seenShards = new Set();
  shards.forEach((h, i) => {
    checkInt(h, 1, I32_MAX, E.BadQuery, op, `shards[${i}]`);
    if (seenShards.has(h)) throw new CompatMipsError(E.BadQuery, op, `duplicate shard handle ${h}`);
    seenShards.add(h);
  });

  const qvec = q.query;
  if ((!Array.isArray(qvec) && !(qvec instanceof Int16Array)) || qvec.length !== s.dims) {
    throw new CompatMipsError(E.SchemaMismatch, op, `query vector length must equal schema.dims (${s.dims})`);
  }
  for (let i = 0; i < s.dims; i++) {
    checkInt(qvec[i], -32768, 32767, E.BadQuery, op, `query[${i}]`);
  }

  const conflict = normalizeConflict(q, op);
  const gates = normalizeGates(q, s, E.BadQuery, op, "query");

  if (q.spans !== undefined && (!Array.isArray(q.spans) || q.spans.length > s.spans)) {
    throw new CompatMipsError(E.SchemaMismatch, op, `query.spans must be an array of at most ${s.spans}`);
  }
  let spanMissingMask = 0;
  const spans = Array.from({ length: s.spans }, (_, i) => {
    const sf = normalizeSpanFilter(q.spans?.[i], op, `spans[${i}]`);
    if (sf.missingPasses) spanMissingMask |= 1 << i;
    return sf.pair;
  });

  const radiusM = checkInt(q.radiusM ?? 0, 0, U32_MAX, E.BadQuery, op, "radiusM");
  const missingGeoPasses = checkBool(q.missingGeoPasses, false, E.BadQuery, op, "missingGeoPasses");
  const hasLocation = q.location !== undefined && q.location !== null;
  if (!s.geo && (hasLocation || radiusM !== 0 || missingGeoPasses)) {
    throw new CompatMipsError(E.BadQuery, op, "location, radiusM and missingGeoPasses need schema.geo");
  }
  const location = hasLocation ? normalizeLocation(q.location, op) : null;

  const excludeSet =
    q.excludeSet === undefined || q.excludeSet === null
      ? 0
      : checkInt(q.excludeSet, 1, I32_MAX, E.BadQuery, op, "excludeSet");
  const exclBytes = q.exclude === undefined ? new Uint8Array(0) : encodeExclusions(q.exclude, op);

  const vecAt = QUERY_HEADER_LEN;
  const gatesAt = vecAt + s.dims * 2;
  const spansAt = gatesAt + s.gates * 8;
  const shardsAt = spansAt + s.spans * 8;
  const exclAt = shardsAt + shards.length * 4;
  const out = new Uint8Array(exclAt + exclBytes.byteLength);
  writeMagic(out, QUERY_MAGIC);
  const view = new DataView(out.buffer);
  writeSchemaHeader(view, s);
  view.setUint16(QUERY_AT.k, k, true);
  view.setUint8(QUERY_AT.shardMode, SHARD_MODES[modeName]);
  view.setUint8(QUERY_AT.scanOrder, SCAN_ORDERS[orderName]);
  view.setUint16(QUERY_AT.shardCount, shards.length, true);
  view.setUint16(QUERY_AT.flags, missingGeoPasses ? QUERY_FLAG_MISSING_GEO_PASSES : 0, true);
  view.setUint16(QUERY_AT.spanMissingMask, spanMissingMask, true);
  view.setUint16(QUERY_AT.reserved, 0, true);
  view.setUint32(QUERY_AT.excludeSet, excludeSet, true);
  view.setUint32(QUERY_AT.excludeCount, exclBytes.byteLength / ID_LEN, true);
  view.setBigUint64(QUERY_AT.has, conflict.has, true);
  view.setBigUint64(QUERY_AT.rejects, conflict.rejects, true);
  view.setBigUint64(QUERY_AT.excludeMask, conflict.excludeMask, true);
  view.setBigUint64(QUERY_AT.penaltyMask, conflict.penaltyMask, true);
  view.setInt32(QUERY_AT.penalty, conflict.penalty, true);
  view.setInt32(QUERY_AT.lat, location ? location.lat : UNSET_COORD, true);
  view.setInt32(QUERY_AT.lng, location ? location.lng : UNSET_COORD, true);
  view.setUint32(QUERY_AT.radiusM, radiusM, true);

  for (let i = 0; i < s.dims; i++) view.setInt16(vecAt + i * 2, qvec[i], true);
  writeGates(view, gatesAt, gates);
  spans.forEach((pair, i) => writeSpan(view, spansAt + i * 8, pair));
  shards.forEach((h, i) => view.setUint32(shardsAt + i * 4, h, true));
  out.set(exclBytes, exclAt);
  return out;
}

// ---------------------------------------------------------------------------
// CompatMips engine wrapper
// ---------------------------------------------------------------------------

function randomSeedPair() {
  if (globalThis.crypto?.getRandomValues) {
    const words = new BigUint64Array(2);
    globalThis.crypto.getRandomValues(words);
    return [words[0], words[1]];
  }
  throw new Error("crypto.getRandomValues unavailable; pass an explicit { seed: [lo, hi] }");
}

function seedWord(value) {
  const b = typeof value === "number" && Number.isSafeInteger(value) ? BigInt(value) : value;
  if (typeof b !== "bigint" || b < 0n || b > U64_MAX) {
    throw new Error("seed words must be BigInts or safe integers in [0, 2^64 - 1]");
  }
  return b;
}

function normalizeSeed(seed) {
  if (seed === undefined) return randomSeedPair();
  if (typeof seed === "bigint") {
    if (seed < 0n || seed > U128_MAX) throw new Error("seed must be in [0, 2^128 - 1]");
    return [seed & U64_MAX, seed >> 64n];
  }
  if (Array.isArray(seed) && seed.length === 2) return [seedWord(seed[0]), seedWord(seed[1])];
  throw new Error("seed must be a BigInt or a [seedLo, seedHi] pair");
}

export class CompatMips {
  #x;
  #engine = 0;
  #schemas = new Map();
  #trapped = null;

  static async create(wasmBytes, options = {}) {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    return new CompatMips(instance.exports, options);
  }

  constructor(exports, options = {}) {
    checkObject(options, KEYS.options, E.BadQuery, "create", "options");
    this.#x = exports;
    const abi = this.#call("cm_abi_version", "create");
    if (abi !== ABI_VERSION) {
      throw new Error(`compatmips ABI v${abi}, expected v${ABI_VERSION}`);
    }
    const [seedLo, seedHi] = normalizeSeed(options.seed);
    this.#engine = this.#check(this.#call("cm_engine_create", "create", seedLo, seedHi), "create");
  }

  /** Whether a call has trapped, after which this instance can't be used. */
  get trapped() {
    return this.#trapped !== null;
  }

  /**
   * Call a WebAssembly export. A Rust panic aborts with a trap, which can
   * leave the module's state mid-update, so after the first trap every call
   * throws `Trapped` and the caller must create a new instance.
   */
  #call(name, operation, ...args) {
    if (this.#trapped) {
      throw new CompatMipsError(E.Trapped, operation, "an earlier call trapped; create a new CompatMips");
    }
    try {
      return this.#x[name](...args);
    } catch (err) {
      if (err instanceof WebAssembly.RuntimeError) {
        this.#trapped = err;
        throw new CompatMipsError(E.Trapped, operation, `WebAssembly trap: ${err.message}`, { cause: err });
      }
      throw err;
    }
  }

  #check(code, operation) {
    if (code < 0) throw new CompatMipsError(code, operation);
    return code;
  }

  #write(bytes, operation) {
    const ptr = this.#call("cm_input", operation, bytes.byteLength);
    if (ptr === 0) throw new CompatMipsError(E.InputTooLarge, operation);
    new Uint8Array(this.#x.memory.buffer, ptr, bytes.byteLength).set(bytes);
  }

  /** The output buffer of the last call. Views are made fresh because memory growth replaces the buffer. */
  #output(operation) {
    const ptr = this.#call("cm_output_ptr", operation);
    const len = this.#call("cm_output_len", operation);
    return { buffer: this.#x.memory.buffer, ptr, len };
  }

  #schemaForShard(handle, operation) {
    const cached = this.#schemas.get(handle);
    if (cached) return cached;
    this.#check(this.#call("cm_shard_schema", operation, this.#engine, handle), operation);
    const { buffer, ptr } = this.#output(operation);
    const s = readSchemaHeader(new DataView(buffer, ptr, 8), 0);
    this.#schemas.set(handle, s);
    return s;
  }

  /** The query's own schema, else the schema of its first shard. */
  #querySchema(q, operation) {
    if (isPlainObject(q) && q.schema !== undefined) return normalizeSchema(q.schema, operation);
    const first = isPlainObject(q) && Array.isArray(q.shards) ? q.shards[0] : undefined;
    if (first === undefined) return DEFAULT_SCHEMA; // encodeQuery reports the missing shards
    return this.#schemaForShard(checkInt(first, 1, I32_MAX, E.BadQuery, operation, "shards[0]"), operation);
  }

  #records(handle, records, operation) {
    return records instanceof Uint8Array
      ? records
      : encodeRecords(records, this.#schemaForShard(handle, operation));
  }

  destroy() {
    if (this.#engine === 0) return;
    const h = this.#engine;
    this.#engine = 0;
    this.#schemas.clear();
    if (!this.#trapped) this.#check(this.#call("cm_engine_drop", "destroy", h), "destroy");
  }

  releaseBuffers() {
    this.#call("cm_release_buffers", "releaseBuffers");
  }

  /** Current size of the WebAssembly linear memory in bytes (it never shrinks). */
  wasmMemoryBytes() {
    return this.#x.memory.buffer.byteLength;
  }

  createShard(schema = DEFAULT_SCHEMA) {
    const s = normalizeSchema(schema, "createShard");
    const h = this.#check(
      this.#call("cm_shard_create", "createShard", this.#engine, s.dims, s.gates, s.spans, s.geo ? 1 : 0),
      "createShard",
    );
    this.#schemas.set(h, s);
    return h;
  }

  dropShard(handle) {
    this.#check(this.#call("cm_shard_drop", "dropShard", this.#engine, handle), "dropShard");
    this.#schemas.delete(handle);
  }

  /** Replace `target` with `replacement` (same schema required) and drop `replacement`. */
  swapShard(target, replacement) {
    this.#check(this.#call("cm_shard_swap", "swapShard", this.#engine, target, replacement), "swapShard");
    this.#schemas.delete(replacement);
  }

  size(handle) {
    return this.#check(this.#call("cm_shard_len", "size", this.#engine, handle), "size");
  }

  shardSchema(handle) {
    return { ...this.#schemaForShard(handle, "shardSchema") };
  }

  load(handle, records) {
    this.#write(this.#records(handle, records, "load"), "load");
    return this.#check(this.#call("cm_shard_load", "load", this.#engine, handle), "load");
  }

  /**
   * Stream records into `handle` in bounded chunks. Not atomic across chunks
   * on its own (it empties `handle` on error); for an atomic reload, fill a
   * new staging shard with `loadChunked` and call `swapShard(live, staging)`.
   */
  loadChunked(handle, records, chunkRecords = 65536) {
    const op = "loadChunked";
    checkInt(chunkRecords, 1, 4_000_000, E.BadQuery, op, "chunkRecords");
    const s = this.#schemaForShard(handle, op);
    const recLen = recordLayout(s).len;
    let total;
    let chunkAt;
    if (records instanceof Uint8Array) {
      if (records.byteLength < BATCH_HEADER_LEN) {
        throw new CompatMipsError(E.BadLength, op, "truncated CMR2 header");
      }
      if (!hasMagic(records, RECORD_BATCH_MAGIC)) {
        throw new CompatMipsError(E.BadRecord, op, "invalid CMR2 magic");
      }
      const header = new DataView(records.buffer, records.byteOffset, BATCH_HEADER_LEN);
      if (!schemasEqual(readSchemaHeader(header, SCHEMA_AT), s)) {
        throw new CompatMipsError(E.SchemaMismatch, op, "batch schema mismatch");
      }
      total = header.getUint32(BATCH_COUNT_AT, true);
      if (records.byteLength !== BATCH_HEADER_LEN + total * recLen) {
        throw new CompatMipsError(E.BadLength, op, "CMR2 byte length mismatch");
      }
      chunkAt = (at, count) => {
        const chunk = new Uint8Array(BATCH_HEADER_LEN + count * recLen);
        chunk.set(records.subarray(0, BATCH_COUNT_AT), 0);
        new DataView(chunk.buffer).setUint32(BATCH_COUNT_AT, count, true);
        const from = BATCH_HEADER_LEN + at * recLen;
        chunk.set(records.subarray(from, from + count * recLen), BATCH_HEADER_LEN);
        return chunk;
      };
    } else if (Array.isArray(records)) {
      total = records.length;
      chunkAt = (at, count) => encodeRecords(records.slice(at, at + count), s);
    } else {
      throw new CompatMipsError(E.BadRecord, op, "records must be an Array or CMR2 Uint8Array");
    }

    this.#check(this.#call("cm_shard_reset", op, this.#engine, handle, total), op);
    try {
      for (let at = 0; at < total; at += chunkRecords) {
        this.#write(chunkAt(at, Math.min(chunkRecords, total - at)), op);
        this.#check(this.#call("cm_shard_extend", op, this.#engine, handle), op);
      }
    } catch (err) {
      if (!this.#trapped) this.#call("cm_shard_reset", op, this.#engine, handle, 0);
      throw err;
    }
    return total;
  }

  extend(handle, records) {
    this.#write(this.#records(handle, records, "extend"), "extend");
    return this.#check(this.#call("cm_shard_extend", "extend", this.#engine, handle), "extend");
  }

  upsert(handle, records) {
    this.#write(this.#records(handle, records, "upsert"), "upsert");
    return this.#check(this.#call("cm_shard_upsert", "upsert", this.#engine, handle), "upsert");
  }

  remove(handle, ids) {
    this.#write(concatIds(ids, E.BadRecord, "remove"), "remove");
    return this.#check(this.#call("cm_shard_remove", "remove", this.#engine, handle), "remove");
  }

  get(handle, id) {
    const s = this.#schemaForShard(handle, "get");
    this.#write(toIdBytes(id, E.BadRecord, "get"), "get");
    const found = this.#check(this.#call("cm_shard_get", "get", this.#engine, handle), "get");
    if (found === 0) return null;
    const { buffer, ptr, len } = this.#output("get");
    return decodeRecordBody(new Uint8Array(buffer, ptr, len), s);
  }

  createExclusions() {
    return this.#check(this.#call("cm_exclusions_create", "createExclusions", this.#engine), "createExclusions");
  }

  dropExclusions(handle) {
    this.#check(this.#call("cm_exclusions_drop", "dropExclusions", this.#engine, handle), "dropExclusions");
  }

  exclusionsSize(handle) {
    return this.#check(this.#call("cm_exclusions_len", "exclusionsSize", this.#engine, handle), "exclusionsSize");
  }

  addExclusions(handle, ids) {
    this.#write(concatIds(ids, E.BadQuery, "addExclusions"), "addExclusions");
    return this.#check(this.#call("cm_exclusions_add", "addExclusions", this.#engine, handle), "addExclusions");
  }

  removeExclusions(handle, ids) {
    this.#write(concatIds(ids, E.BadQuery, "removeExclusions"), "removeExclusions");
    return this.#check(
      this.#call("cm_exclusions_remove", "removeExclusions", this.#engine, handle),
      "removeExclusions",
    );
  }

  clearExclusions(handle) {
    this.#check(this.#call("cm_exclusions_clear", "clearExclusions", this.#engine, handle), "clearExclusions");
  }

  search(query) {
    if (query instanceof Uint8Array) return this.searchRaw(query);
    return this.searchRaw(encodeQuery(query, this.#querySchema(query, "search")));
  }

  searchRaw(bytes) {
    this.#write(bytes, "search");
    const n = this.#check(this.#call("cm_search", "search", this.#engine), "search");
    const { buffer, ptr } = this.#output("search");
    return decodeHits(buffer, ptr, n);
  }

  searchWithStats(query) {
    const op = "searchWithStats";
    const bytes = query instanceof Uint8Array ? query : encodeQuery(query, this.#querySchema(query, op));
    this.#write(bytes, op);
    const n = this.#check(this.#call("cm_search_stats", op, this.#engine), op);
    const { buffer, ptr } = this.#output(op);
    const view = new DataView(buffer, ptr, STATS_LEN);
    const stats = Object.fromEntries(STATS_FIELDS.map((name, i) => [name, view.getUint32(i * 4, true)]));
    return { hits: decodeHits(buffer, ptr + STATS_LEN, n), stats };
  }

  explain(shardHandle, id, query) {
    const op = "explain";
    const idBuf = toIdBytes(id, E.BadRecord, op);
    const qBytes = query instanceof Uint8Array ? query : encodeQuery(query, this.#schemaForShard(shardHandle, op));
    const payload = new Uint8Array(ID_LEN + qBytes.byteLength);
    payload.set(idBuf, 0);
    payload.set(qBytes, ID_LEN);
    this.#write(payload, op);
    const found = this.#check(this.#call("cm_explain", op, this.#engine, shardHandle), op);
    if (found === 0) return null;

    const { buffer, ptr, len } = this.#output(op);
    const view = new DataView(buffer, ptr, len);
    const flags = view.getUint8(EXPLAIN_AT.flags);
    const flag = (bit) => (flags & (1 << bit)) !== 0;
    const gateCount = view.getUint8(EXPLAIN_AT.gateCount);
    const spanCount = view.getUint8(EXPLAIN_AT.spanCount);
    const passed = (from, count) =>
      Array.from({ length: count }, (_, i) => view.getUint8(EXPLAIN_HEADER_LEN + from + i) !== 0);
    const conflictExcluded = flag(EXPLAIN_FLAG.conflictExcluded);
    return {
      eligible: flag(EXPLAIN_FLAG.eligible),
      rawScore: view.getInt32(EXPLAIN_AT.rawScore, true),
      finalScore: conflictExcluded ? null : view.getInt32(EXPLAIN_AT.finalScore, true),
      conflictBits: view.getBigUint64(EXPLAIN_AT.conflictBits, true),
      conflictExcluded,
      conflictPenalty: view.getInt32(EXPLAIN_AT.conflictPenalty, true),
      gatesPassed: passed(0, gateCount),
      spansPassed: passed(gateCount, spanCount),
      distancePassed: flag(EXPLAIN_FLAG.distancePassed),
      distanceKm: flag(EXPLAIN_FLAG.hasDistanceKm) ? view.getFloat64(EXPLAIN_AT.distanceKm, true) : null,
      excluded: flag(EXPLAIN_FLAG.excluded),
      shadowedByEarlierShard: flag(EXPLAIN_FLAG.shadowedByEarlierShard),
    };
  }
}

function decodeHits(buffer, ptr, n) {
  const view = new DataView(buffer, ptr, n * HIT_LEN);
  return Array.from({ length: n }, (_, i) => ({
    id: bytesToUuid(new Uint8Array(buffer, ptr + i * HIT_LEN, ID_LEN)),
    score: view.getInt32(i * HIT_LEN + ID_LEN, true),
  }));
}
