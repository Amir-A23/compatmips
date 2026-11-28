// TypeScript declarations for compatmips v0.2.
//
// The SDK rejects any key not declared here (CompatMipsError), so these
// interfaces are the complete input surface.

export const ABI_VERSION: 2;
export const ID_LEN: 16;
export const HIT_LEN: 20;
export const STATS_LEN: 32;
export const BATCH_HEADER_LEN: 16;
export const QUERY_HEADER_LEN: 80;
export const EXPLAIN_HEADER_LEN: 32;
export const MAX_K: 1000;
export const MAX_GATES: 4;
export const MAX_SPANS: 16;
export const MAX_SHARDS_PER_QUERY: 64;
export const MAX_LAT: 9_000_000;
export const MAX_LNG: 18_000_000;

export type Dims = 32 | 64 | 96 | 128 | 160 | 192 | 224 | 256;

export interface Schema {
  readonly dims: Dims;
  readonly gates: number;
  readonly spans: number;
  readonly geo: boolean;
}

export interface SchemaInput {
  dims?: Dims;
  gates?: number;
  spans?: number;
  geo?: boolean;
}

export const DEFAULT_SCHEMA: Readonly<Schema>;

/** Error codes: negative values match Rust's `Error::code()`; `Trapped` is SDK-only. */
export const ErrorCode: Readonly<{
  BadLength: -1;
  BadSchema: -2;
  SchemaMismatch: -3;
  BadRecord: -4;
  DuplicateId: -5;
  TooManyRecords: -6;
  UnknownShard: -7;
  TooManyShards: -8;
  UnknownExclusionSet: -9;
  TooManyExclusionSets: -10;
  UnknownEngine: -11;
  TooManyEngines: -12;
  BadQuery: -13;
  TooManyExclusions: -14;
  UnsortedExclusions: -15;
  InputTooLarge: -16;
  Trapped: -100;
}>;

export type ErrorKind = keyof typeof ErrorCode | "Unknown";

export class CompatMipsError extends Error {
  readonly code: number;
  readonly kind: ErrorKind;
  constructor(code: number, operation: string, detail?: string, options?: ErrorOptions);
}

export type ItemId = string | Uint8Array;
export type BitMask64 = bigint | number;

export interface Gate {
  groups?: number;
  accepts?: number;
}

/** `null` (unset), an integer `v` (`[v, v]`), `[lo, hi]`, or bounds (`lo` / `min`, `hi` / `max`). */
export type SpanValue =
  | number
  | readonly [number, number]
  | { lo?: number; hi?: number }
  | { min?: number; max?: number }
  | null;

/** `null` (open), a required `SpanValue`, or a filter whose `missingPasses` lets unset items through. */
export type SpanFilterInput =
  | SpanValue
  | { span: SpanValue; missingPasses?: boolean }
  | { lo?: number; hi?: number; missingPasses?: boolean }
  | { min?: number; max?: number; missingPasses?: boolean };

export type GeoInput =
  | readonly [number, number]
  | readonly [number, number, number]
  | { lat: number; lng: number; maxRadiusM?: number }
  | null;

export type LocationInput = readonly [number, number] | { lat: number; lng: number } | null;

interface RecordBase {
  id: ItemId;
  dims: readonly number[] | Int8Array;
  has?: BitMask64;
  rejects?: BitMask64;
  spans?: readonly SpanValue[];
  geo?: GeoInput;
}

/** Gates as an array, or the `groups` / `accepts` shorthand for gate 0 (not both). */
export type RecordInput =
  | (RecordBase & { gates?: readonly Gate[]; groups?: never; accepts?: never })
  | (RecordBase & { gates?: never; groups?: number; accepts?: number });

export interface DecodedRecord {
  id: string;
  dims: number[];
  has: bigint;
  rejects: bigint;
  gates: { groups: number; accepts: number }[];
  spans: ([number, number] | null)[];
  geo: { lat: number; lng: number; maxRadiusM: number } | null;
}

export interface SplitConflictRule {
  has?: BitMask64;
  rejects?: BitMask64;
  excludeMask?: BitMask64;
  penaltyMask?: BitMask64;
  penalty?: number;
}

export type ShardMode = "priority" | "global";
export type ScanOrder = "auto" | "dotFirst" | "filterFirst";

interface QueryBase {
  schema?: SchemaInput;
  k: number;
  query: readonly number[] | Int16Array;
  shards: readonly number[];
  shardMode?: ShardMode;
  scanOrder?: ScanOrder;
  spans?: readonly SpanFilterInput[];
  /** A radius with no `location` matches no item. */
  location?: LocationInput;
  radiusM?: number;
  /** Lets items without a location pass a radius filter; it does not cover a query without one. */
  missingGeoPasses?: boolean;
  excludeSet?: number | null;
  exclude?: readonly ItemId[] | Uint8Array;
}

type QueryGates =
  | { gates?: readonly Gate[]; groups?: never; accepts?: never }
  | { gates?: never; groups?: number; accepts?: number };

/** A conflict mode with top-level masks, or a rule object holding them all. */
type QueryConflict =
  | { conflict?: "off" | "exclude"; has?: BitMask64; rejects?: BitMask64; penalty?: 0 }
  | { conflict: "penalty"; has?: BitMask64; rejects?: BitMask64; penalty?: number }
  | { conflict: SplitConflictRule; has?: never; rejects?: never; penalty?: never };

export type QueryInput = QueryBase & QueryGates & QueryConflict;

export interface Hit {
  id: string;
  score: number;
}

export interface SearchStats {
  scanned: number;
  scored: number;
  passedFilters: number;
  belowThreshold: number;
  conflictExcluded: number;
  conflictPenalized: number;
  excluded: number;
  returned: number;
}

export interface Explanation {
  eligible: boolean;
  rawScore: number;
  finalScore: number | null;
  conflictBits: bigint;
  conflictExcluded: boolean;
  conflictPenalty: number;
  gatesPassed: boolean[];
  spansPassed: boolean[];
  distancePassed: boolean;
  distanceKm: number | null;
  excluded: boolean;
  shadowedByEarlierShard: boolean;
}

export interface CreateOptions {
  seed?: bigint | readonly [bigint | number, bigint | number];
}

export function normalizeSchema(schema?: SchemaInput, op?: string): Schema;
export function recordWireLen(schema?: SchemaInput): number;
export function uuidToBytes(uuid: string): Uint8Array;
export function bytesToUuid(bytes: Uint8Array): string;
export function concatIds(ids: readonly ItemId[] | Uint8Array): Uint8Array;
export function encodeExclusions(ids: readonly ItemId[] | Uint8Array): Uint8Array;
export function encodeRecords(records: readonly RecordInput[], schema?: SchemaInput): Uint8Array;
export function decodeRecordBody(bytes: Uint8Array, schema?: SchemaInput): DecodedRecord;
export function encodeQuery(query: QueryInput, schema?: SchemaInput): Uint8Array;

export class CompatMips {
  static create(wasmBytes: BufferSource, options?: CreateOptions): Promise<CompatMips>;
  constructor(exports: WebAssembly.Exports, options?: CreateOptions);

  /** Whether a call has trapped; every later call then throws `Trapped`. */
  readonly trapped: boolean;

  destroy(): void;
  releaseBuffers(): void;
  wasmMemoryBytes(): number;

  createShard(schema?: SchemaInput): number;
  dropShard(handle: number): void;
  /** Replace `target` with `replacement` (same schema required) and drop `replacement`. */
  swapShard(target: number, replacement: number): void;
  size(handle: number): number;
  shardSchema(handle: number): Schema;

  load(handle: number, records: readonly RecordInput[] | Uint8Array): number;
  loadChunked(handle: number, records: readonly RecordInput[] | Uint8Array, chunkRecords?: number): number;
  extend(handle: number, records: readonly RecordInput[] | Uint8Array): number;
  upsert(handle: number, records: readonly RecordInput[] | Uint8Array): number;
  remove(handle: number, ids: readonly ItemId[] | Uint8Array): number;
  get(handle: number, id: ItemId): DecodedRecord | null;

  createExclusions(): number;
  dropExclusions(handle: number): void;
  exclusionsSize(handle: number): number;
  addExclusions(handle: number, ids: readonly ItemId[] | Uint8Array): number;
  removeExclusions(handle: number, ids: readonly ItemId[] | Uint8Array): number;
  clearExclusions(handle: number): void;

  search(query: QueryInput | Uint8Array): Hit[];
  searchRaw(bytes: Uint8Array): Hit[];
  searchWithStats(query: QueryInput | Uint8Array): { hits: Hit[]; stats: SearchStats };
  explain(shardHandle: number, id: ItemId, query: QueryInput | Uint8Array): Explanation | null;
}
