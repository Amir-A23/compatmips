//! Binary wire encoding and decoding (`CMR2` record batches, `CMQ2` queries,
//! hit buffers, statistics, and explanations).
//!
//! This is the only module in the crate that reads or writes wire bytes.
//! Every header starts with a 4-byte format magic and an 8-byte inline
//! [`Schema`] descriptor, so version or schema mismatches fail before any
//! vector bytes are read as metadata.
//!
//! Each format has one decoder. Record bodies are read by `RecordScratch`
//! into reusable stack buffers, for typed decoding and for streaming a batch
//! into a shard alike. `CMQ2` queries are read by `decode_query_view` into a
//! borrowed query view, which both [`decode_query`] and the zero-copy
//! WebAssembly search path use.

use std::borrow::Cow;

use crate::Error;
use crate::engine::{
    Engine, Explanation, MAX_EXCLUSIONS, MAX_SHARDS_PER_QUERY, PreparedQuery, Query, QueryView,
    ScanOrder, SearchStats, ShardMode,
};
use crate::schema::{
    Conflict, ConflictRule, Gate, Geo, ID_LEN, Id, MAX_DIMS, MAX_GATES, MAX_SPANS, Record,
    RecordRef, Schema, Span, SpanFilter,
};
use crate::shard::{MAX_RECORDS, RecordSource, Shard};
use crate::topk::Hit;

/// Magic header for `v0.2` record batches.
pub const RECORD_BATCH_MAGIC: [u8; 4] = *b"CMR2";
/// Magic header for `v0.2` search queries.
pub const QUERY_MAGIC: [u8; 4] = *b"CMQ2";
/// Byte size of an inline serialized [`Schema`] descriptor.
pub const SCHEMA_WIRE_LEN: usize = 8;
/// Byte size of the `CMR2` batch header (`magic` + `schema` + `count`).
pub const BATCH_HEADER_LEN: usize = 16;
/// Byte size of the fixed `CMQ2` query header before variable-length arrays.
pub const QUERY_HEADER_LEN: usize = 80;
/// Byte size of one serialized [`Hit`] (`id` + `score`).
pub const HIT_LEN: usize = 20;
/// Byte size of serialized [`SearchStats`] (`8 × u32`).
pub const STATS_LEN: usize = 32;
/// Fixed header size of a serialized [`Explanation`] before gate/span pass flags.
pub const EXPLAIN_HEADER_LEN: usize = 32;

const SCHEMA_FLAG_GEO: u8 = 1 << 0;
const QUERY_FLAG_MISSING_GEO_PASSES: u16 = 1 << 0;
const UNSET_SPAN: (i32, i32) = (1, 0);
const UNSET_COORD: i32 = i32::MIN;

/// Serialized byte size of a single record body under `schema`.
pub const fn record_len(schema: Schema) -> usize {
    ID_LEN
        + (schema.dims() as usize)
        + 16
        + (schema.gates() as usize) * 8
        + (schema.spans() as usize) * 8
        + if schema.geo() { 12 } else { 0 }
}

// ---------------------------------------------------------------------------
// Bounds-checked Reader and Writer
// ---------------------------------------------------------------------------

/// Bounds-checked little-endian slice reader. Never panics on untrusted input.
pub(crate) struct Reader<'a> {
    rest: &'a [u8],
}

impl<'a> Reader<'a> {
    pub(crate) const fn new(buf: &'a [u8]) -> Self {
        Self { rest: buf }
    }

    pub(crate) fn take<const N: usize>(&mut self) -> Result<&'a [u8; N], Error> {
        let (head, tail) = self.rest.split_first_chunk::<N>().ok_or(Error::BadLength)?;
        self.rest = tail;
        Ok(head)
    }

    pub(crate) fn take_slice(&mut self, len: usize) -> Result<&'a [u8], Error> {
        let (head, tail) = self.rest.split_at_checked(len).ok_or(Error::BadLength)?;
        self.rest = tail;
        Ok(head)
    }

    pub(crate) fn u8(&mut self) -> Result<u8, Error> {
        let [b] = *self.take::<1>()?;
        Ok(b)
    }

    pub(crate) fn u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(*self.take::<2>()?))
    }

    pub(crate) fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(*self.take::<4>()?))
    }

    pub(crate) fn i32(&mut self) -> Result<i32, Error> {
        Ok(i32::from_le_bytes(*self.take::<4>()?))
    }

    pub(crate) fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(*self.take::<8>()?))
    }

    pub(crate) const fn finish(self) -> Result<(), Error> {
        if self.rest.is_empty() {
            Ok(())
        } else {
            Err(Error::BadLength)
        }
    }
}

/// Little-endian append writer over a `Vec<u8>`.
pub(crate) struct Writer<'a> {
    out: &'a mut Vec<u8>,
}

impl<'a> Writer<'a> {
    pub(crate) fn new(out: &'a mut Vec<u8>) -> Self {
        Self { out }
    }

    #[inline]
    pub(crate) fn bytes(&mut self, slice: &[u8]) {
        self.out.extend_from_slice(slice);
    }

    #[inline]
    pub(crate) fn u8(&mut self, v: u8) {
        self.out.push(v);
    }

    #[inline]
    pub(crate) fn u16(&mut self, v: u16) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub(crate) fn u32(&mut self, v: u32) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub(crate) fn i32(&mut self, v: i32) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub(crate) fn u64(&mut self, v: u64) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub(crate) fn f64(&mut self, v: f64) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }
}

// ---------------------------------------------------------------------------
// Schema and field helpers
// ---------------------------------------------------------------------------

/// Append an 8-byte [`Schema`] descriptor to `out`.
pub fn encode_schema(schema: Schema, out: &mut Vec<u8>) {
    let mut w = Writer::new(out);
    w.u16(schema.dims());
    w.u8(schema.gates());
    w.u8(schema.spans());
    w.u8(if schema.geo() { SCHEMA_FLAG_GEO } else { 0 });
    w.bytes(&[0, 0, 0]);
}

/// Decode an 8-byte [`Schema`] descriptor.
///
/// # Errors
/// [`Error::BadLength`] or [`Error::BadSchema`].
pub fn decode_schema(bytes: &[u8]) -> Result<Schema, Error> {
    let mut r = Reader::new(bytes);
    let schema = read_schema(&mut r)?;
    r.finish()?;
    Ok(schema)
}

fn read_schema(r: &mut Reader<'_>) -> Result<Schema, Error> {
    let dims = r.u16()?;
    let gates = r.u8()?;
    let spans = r.u8()?;
    let flags = r.u8()?;
    let reserved = *r.take::<3>()?;
    if (flags & !SCHEMA_FLAG_GEO) != 0 || reserved != [0, 0, 0] {
        return Err(Error::BadSchema);
    }
    Schema::new(dims, gates, spans, (flags & SCHEMA_FLAG_GEO) != 0)
}

fn write_span(w: &mut Writer<'_>, span: Option<Span>) {
    let (lo, hi) = span.map_or(UNSET_SPAN, |s| (s.lo(), s.hi()));
    w.i32(lo);
    w.i32(hi);
}

fn read_span(r: &mut Reader<'_>, bad_err: Error) -> Result<Option<Span>, Error> {
    let lo = r.i32()?;
    let hi = r.i32()?;
    if (lo, hi) == UNSET_SPAN {
        Ok(None)
    } else {
        Span::new(lo, hi).map(Some).ok_or(bad_err)
    }
}

fn write_geo(w: &mut Writer<'_>, geo: Option<Geo>) {
    if let Some(g) = geo {
        w.i32(g.lat());
        w.i32(g.lng());
        w.u32(g.max_radius_m);
    } else {
        w.i32(UNSET_COORD);
        w.i32(UNSET_COORD);
        w.u32(0);
    }
}

fn read_geo(r: &mut Reader<'_>) -> Result<Option<Geo>, Error> {
    let lat = r.i32()?;
    let lng = r.i32()?;
    let max_radius_m = r.u32()?;
    if lat == UNSET_COORD || lng == UNSET_COORD {
        if lat == UNSET_COORD && lng == UNSET_COORD && max_radius_m == 0 {
            Ok(None)
        } else {
            Err(Error::BadRecord)
        }
    } else {
        Geo::new(lat, lng, max_radius_m)
            .map(Some)
            .ok_or(Error::BadRecord)
    }
}

// ---------------------------------------------------------------------------
// Records and CMR2 batches
// ---------------------------------------------------------------------------

/// Stack buffers for decoding one record body at a time without heap allocation.
struct RecordScratch {
    dims: [i8; MAX_DIMS as usize],
    gates: [Gate; MAX_GATES as usize],
    spans: [Option<Span>; MAX_SPANS as usize],
}

impl RecordScratch {
    const fn new() -> Self {
        Self {
            dims: [0; MAX_DIMS as usize],
            gates: [Gate::OPEN; MAX_GATES as usize],
            spans: [None; MAX_SPANS as usize],
        }
    }

    /// Decode the next record body from `r` into these buffers.
    #[expect(
        clippy::indexing_slicing,
        reason = "schema widths never exceed MAX_DIMS, MAX_GATES and MAX_SPANS"
    )]
    fn read(&mut self, schema: Schema, r: &mut Reader<'_>) -> Result<RecordRef<'_>, Error> {
        let id = *r.take::<ID_LEN>()?;
        let dims = &mut self.dims[..usize::from(schema.dims())];
        let raw = r.take_slice(dims.len())?;
        for (dst, &src) in dims.iter_mut().zip(raw) {
            *dst = src.cast_signed();
        }
        let conflict = Conflict {
            has: r.u64()?,
            rejects: r.u64()?,
        };
        let gates = &mut self.gates[..usize::from(schema.gates())];
        for g in gates.iter_mut() {
            *g = Gate {
                groups: r.u32()?,
                accepts: r.u32()?,
            };
        }
        let spans = &mut self.spans[..usize::from(schema.spans())];
        for s in spans.iter_mut() {
            *s = read_span(r, Error::BadRecord)?;
        }
        let geo = if schema.geo() { read_geo(r)? } else { None };
        Ok(RecordRef {
            id,
            dims,
            conflict,
            gates,
            spans,
            geo,
        })
    }
}

/// Encode one record body (without a batch header) into `out`.
///
/// # Errors
/// [`Error::SchemaMismatch`] if `rec` does not match `schema`.
pub fn encode_record_body(
    schema: Schema,
    rec: RecordRef<'_>,
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    rec.validate_for(schema)?;
    out.reserve(record_len(schema));
    let mut w = Writer::new(out);
    w.bytes(&rec.id);
    for &lane in rec.dims {
        w.u8(lane.cast_unsigned());
    }
    w.u64(rec.conflict.has);
    w.u64(rec.conflict.rejects);
    for g in rec.gates {
        w.u32(g.groups);
        w.u32(g.accepts);
    }
    for &s in rec.spans {
        write_span(&mut w, s);
    }
    if schema.geo() {
        write_geo(&mut w, rec.geo);
    }
    Ok(())
}

/// Decode a single record body (without a batch header).
///
/// # Errors
/// [`Error::BadLength`] or [`Error::BadRecord`].
pub fn decode_record_body(schema: Schema, bytes: &[u8]) -> Result<Record, Error> {
    let mut r = Reader::new(bytes);
    let mut scratch = RecordScratch::new();
    let rec = scratch.read(schema, &mut r)?.to_owned_record();
    r.finish()?;
    Ok(rec)
}

/// Encode a `CMR2` batch header + `records` into a byte vector.
///
/// # Errors
/// [`Error::TooManyRecords`] or [`Error::SchemaMismatch`].
pub fn encode_batch(schema: Schema, records: &[Record]) -> Result<Vec<u8>, Error> {
    if records.len() > MAX_RECORDS {
        return Err(Error::TooManyRecords);
    }
    let count = u32::try_from(records.len()).map_err(|_| Error::TooManyRecords)?;
    let mut out = Vec::with_capacity(BATCH_HEADER_LEN + records.len() * record_len(schema));
    out.extend_from_slice(&RECORD_BATCH_MAGIC);
    encode_schema(schema, &mut out);
    out.extend_from_slice(&count.to_le_bytes());
    for rec in records {
        encode_record_body(schema, rec.as_ref(), &mut out)?;
    }
    Ok(out)
}

/// A parsed `CMR2` header with its body, visited one record at a time.
struct Batch<'a> {
    schema: Schema,
    count: usize,
    body: &'a [u8],
}

impl<'a> Batch<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        let mut r = Reader::new(bytes);
        if *r.take::<4>()? != RECORD_BATCH_MAGIC {
            return Err(Error::BadRecord);
        }
        let schema = read_schema(&mut r)?;
        let count = usize::try_from(r.u32()?).map_err(|_| Error::TooManyRecords)?;
        if count > MAX_RECORDS {
            return Err(Error::TooManyRecords);
        }
        let body_len = count
            .checked_mul(record_len(schema))
            .ok_or(Error::BadLength)?;
        let body = r.take_slice(body_len)?;
        r.finish()?;
        Ok(Self {
            schema,
            count,
            body,
        })
    }

    /// Parse `bytes` and require that the batch uses `schema`.
    fn for_shard(bytes: &'a [u8], schema: Schema) -> Result<Self, Error> {
        let batch = Self::parse(bytes)?;
        if batch.schema == schema {
            Ok(batch)
        } else {
            Err(Error::SchemaMismatch)
        }
    }
}

impl RecordSource for Batch<'_> {
    fn count(&self) -> usize {
        self.count
    }

    fn for_each(
        &self,
        visit: &mut dyn FnMut(RecordRef<'_>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let mut r = Reader::new(self.body);
        let mut scratch = RecordScratch::new();
        for _ in 0..self.count {
            visit(scratch.read(self.schema, &mut r)?)?;
        }
        r.finish()
    }
}

/// Decode a `CMR2` record batch into `(Schema, Vec<Record>)`.
///
/// # Errors
/// [`Error::BadLength`], [`Error::BadSchema`], [`Error::TooManyRecords`], or [`Error::BadRecord`].
pub fn decode_batch(bytes: &[u8]) -> Result<(Schema, Vec<Record>), Error> {
    let batch = Batch::parse(bytes)?;
    let mut out = Vec::with_capacity(batch.count);
    batch.for_each(&mut |rec| {
        out.push(rec.to_owned_record());
        Ok(())
    })?;
    Ok((batch.schema, out))
}

/// Replace `shard`'s contents with a `CMR2` wire batch (all-or-nothing, no
/// per-record heap allocation).
///
/// # Errors
/// [`Error::BadLength`], [`Error::BadSchema`], [`Error::SchemaMismatch`],
/// [`Error::TooManyRecords`], [`Error::BadRecord`], or [`Error::DuplicateId`].
pub fn load_shard_wire(shard: &mut Shard, bytes: &[u8]) -> Result<usize, Error> {
    shard.load_from(&Batch::for_shard(bytes, shard.schema())?)
}

/// Append a `CMR2` wire batch to `shard` (all-or-nothing, no per-record heap allocation).
///
/// # Errors
/// Same as [`load_shard_wire`].
pub fn extend_shard_wire(shard: &mut Shard, bytes: &[u8]) -> Result<usize, Error> {
    shard.extend_from(&Batch::for_shard(bytes, shard.schema())?)
}

/// Upsert a `CMR2` wire batch into `shard` (all-or-nothing, no per-record heap allocation).
///
/// # Errors
/// Same as [`load_shard_wire`].
pub fn upsert_shard_wire(shard: &mut Shard, bytes: &[u8]) -> Result<usize, Error> {
    shard.upsert_from(&Batch::for_shard(bytes, shard.schema())?)
}

/// Decode `n × 16` raw id bytes into a borrowed `&[[u8; 16]]` slice.
///
/// # Errors
/// [`Error::BadLength`] if `bytes.len()` is not a multiple of 16.
pub fn decode_id_slice(bytes: &[u8]) -> Result<&[Id], Error> {
    let (ids, rem) = bytes.as_chunks::<ID_LEN>();
    if rem.is_empty() {
        Ok(ids)
    } else {
        Err(Error::BadLength)
    }
}

// ---------------------------------------------------------------------------
// Queries (CMQ2)
// ---------------------------------------------------------------------------

/// Encode a typed [`Query`] into `CMQ2` wire bytes.
///
/// Inline `exclude_ids` are sorted and de-duplicated in the output.
///
/// # Errors
/// [`Error::SchemaMismatch`], [`Error::BadQuery`], [`Error::TooManyExclusions`],
/// or [`Error::UnsortedExclusions`].
pub fn encode_query(q: &Query) -> Result<Vec<u8>, Error> {
    let v = q.view();
    v.validate()?;

    let shard_count = u16::try_from(v.shards.len()).map_err(|_| Error::BadQuery)?;
    let exclude_count = u32::try_from(v.exclude_ids.len()).map_err(|_| Error::TooManyExclusions)?;
    let shard_mode = match v.shard_mode {
        ShardMode::Priority => 0u8,
        ShardMode::Global => 1u8,
    };
    let scan_order = match v.scan_order {
        ScanOrder::Auto => 0u8,
        ScanOrder::DotFirst => 1u8,
        ScanOrder::FilterFirst => 2u8,
    };
    let flags = if v.missing_geo_passes {
        QUERY_FLAG_MISSING_GEO_PASSES
    } else {
        0
    };
    let span_missing_mask = v
        .spans
        .iter()
        .enumerate()
        .filter(|(_, sf)| sf.missing_passes)
        .fold(0u16, |mask, (i, _)| mask | (1 << i));
    let (lat, lng) = v.location.unwrap_or((UNSET_COORD, UNSET_COORD));

    let mut out = Vec::with_capacity(
        QUERY_HEADER_LEN
            + v.query.len() * 2
            + (v.gates.len() + v.spans.len()) * 8
            + v.shards.len() * 4
            + v.exclude_ids.len() * ID_LEN,
    );
    out.extend_from_slice(&QUERY_MAGIC);
    encode_schema(v.schema, &mut out);
    let mut w = Writer::new(&mut out);
    w.u16(v.k);
    w.u8(shard_mode);
    w.u8(scan_order);
    w.u16(shard_count);
    w.u16(flags);
    w.u16(span_missing_mask);
    w.u16(0); // reserved
    w.u32(v.exclude_set.unwrap_or(0));
    w.u32(exclude_count);
    w.u64(v.conflict.has());
    w.u64(v.conflict.rejects());
    w.u64(v.conflict.exclude_mask());
    w.u64(v.conflict.penalty_mask());
    w.i32(v.conflict.penalty());
    w.i32(lat);
    w.i32(lng);
    w.u32(v.radius_m);
    debug_assert_eq!(w.out.len(), QUERY_HEADER_LEN);

    for &lane in v.query {
        w.u16(lane.cast_unsigned());
    }
    for g in v.gates {
        w.u32(g.groups);
        w.u32(g.accepts);
    }
    for sf in v.spans {
        write_span(&mut w, sf.span);
    }
    for &h in v.shards {
        w.u32(h);
    }
    for id in v.exclude_ids.iter() {
        w.bytes(id);
    }
    Ok(out)
}

struct QueryHeader {
    schema: Schema,
    k: u16,
    shard_mode: ShardMode,
    scan_order: ScanOrder,
    shard_count: usize,
    missing_geo_passes: bool,
    span_missing_mask: u16,
    exclude_set: Option<u32>,
    exclude_count: usize,
    conflict: ConflictRule,
    location: Option<(i32, i32)>,
    radius_m: u32,
}

fn read_query_header(r: &mut Reader<'_>) -> Result<QueryHeader, Error> {
    if *r.take::<4>()? != QUERY_MAGIC {
        return Err(Error::BadQuery);
    }
    let schema = read_schema(r)?;
    let k = r.u16()?;
    let shard_mode = match r.u8()? {
        0 => ShardMode::Priority,
        1 => ShardMode::Global,
        _ => return Err(Error::BadQuery),
    };
    let scan_order = match r.u8()? {
        0 => ScanOrder::Auto,
        1 => ScanOrder::DotFirst,
        2 => ScanOrder::FilterFirst,
        _ => return Err(Error::BadQuery),
    };
    let shard_count = usize::from(r.u16()?);
    if shard_count == 0 || shard_count > MAX_SHARDS_PER_QUERY {
        return Err(Error::BadQuery);
    }
    let flags = r.u16()?;
    if (flags & !QUERY_FLAG_MISSING_GEO_PASSES) != 0 {
        return Err(Error::BadQuery);
    }
    let span_missing_mask = r.u16()?;
    let valid_span_bits: u16 = if schema.spans() == 16 {
        u16::MAX
    } else {
        (1 << schema.spans()) - 1
    };
    if (span_missing_mask & !valid_span_bits) != 0 {
        return Err(Error::BadQuery);
    }
    if r.u16()? != 0 {
        return Err(Error::BadQuery);
    }
    let raw_excl_set = r.u32()?;
    let exclude_count = usize::try_from(r.u32()?).map_err(|_| Error::TooManyExclusions)?;
    if exclude_count > MAX_EXCLUSIONS {
        return Err(Error::TooManyExclusions);
    }
    let conflict = ConflictRule::new(r.u64()?, r.u64()?, r.u64()?, r.u64()?, r.i32()?)?;
    let lat = r.i32()?;
    let lng = r.i32()?;
    let radius_m = r.u32()?;
    let location = match (lat == UNSET_COORD, lng == UNSET_COORD) {
        (true, true) => None,
        (false, false) => Some((lat, lng)),
        _ => return Err(Error::BadQuery),
    };
    Ok(QueryHeader {
        schema,
        k,
        shard_mode,
        scan_order,
        shard_count,
        missing_geo_passes: (flags & QUERY_FLAG_MISSING_GEO_PASSES) != 0,
        span_missing_mask,
        exclude_set: (raw_excl_set != 0).then_some(raw_excl_set),
        exclude_count,
        conflict,
        location,
        radius_m,
    })
}

/// Stack storage that a decoded query view borrows from.
pub(crate) struct QueryStore {
    query: [i16; MAX_DIMS as usize],
    gates: [Gate; MAX_GATES as usize],
    spans: [SpanFilter; MAX_SPANS as usize],
    shards: [u32; MAX_SHARDS_PER_QUERY],
}

impl QueryStore {
    pub(crate) const fn new() -> Self {
        Self {
            query: [0; MAX_DIMS as usize],
            gates: [Gate::OPEN; MAX_GATES as usize],
            spans: [SpanFilter::OPEN; MAX_SPANS as usize],
            shards: [0; MAX_SHARDS_PER_QUERY],
        }
    }
}

/// Parse `CMQ2` bytes into a view borrowing `store` (arrays) and `bytes`
/// (exclusion ids). This is the only `CMQ2` decoder. It checks structure;
/// `QueryView::validate` checks the rest.
#[expect(
    clippy::indexing_slicing,
    reason = "the header bounds shard_count by MAX_SHARDS_PER_QUERY; schema widths fit the store"
)]
pub(crate) fn decode_query_view<'a>(
    bytes: &'a [u8],
    store: &'a mut QueryStore,
) -> Result<QueryView<'a>, Error> {
    let mut r = Reader::new(bytes);
    let h = read_query_header(&mut r)?;
    let QueryStore {
        query,
        gates,
        spans,
        shards,
    } = store;

    let query = &mut query[..usize::from(h.schema.dims())];
    for lane in query.iter_mut() {
        *lane = r.u16()?.cast_signed();
    }
    let gates = &mut gates[..usize::from(h.schema.gates())];
    for g in gates.iter_mut() {
        *g = Gate {
            groups: r.u32()?,
            accepts: r.u32()?,
        };
    }
    let spans = &mut spans[..usize::from(h.schema.spans())];
    for (i, sf) in spans.iter_mut().enumerate() {
        *sf = SpanFilter {
            span: read_span(&mut r, Error::BadQuery)?,
            missing_passes: (h.span_missing_mask & (1 << i)) != 0,
        };
    }
    let shards = &mut shards[..h.shard_count];
    for s in shards.iter_mut() {
        *s = r.u32()?;
    }
    let excl_len = h
        .exclude_count
        .checked_mul(ID_LEN)
        .ok_or(Error::TooManyExclusions)?;
    let (exclude_ids, _) = r.take_slice(excl_len)?.as_chunks::<ID_LEN>();
    r.finish()?;

    Ok(QueryView {
        schema: h.schema,
        k: h.k,
        query,
        shards,
        shard_mode: h.shard_mode,
        scan_order: h.scan_order,
        gates,
        spans,
        conflict: h.conflict,
        location: h.location,
        radius_m: h.radius_m,
        missing_geo_passes: h.missing_geo_passes,
        exclude_set: h.exclude_set,
        exclude_ids: Cow::Borrowed(exclude_ids),
    })
}

/// Decode and validate `CMQ2` wire bytes into an owned [`Query`].
///
/// # Errors
/// [`Error::BadLength`], [`Error::BadSchema`], [`Error::SchemaMismatch`],
/// [`Error::BadQuery`], [`Error::TooManyExclusions`], or [`Error::UnsortedExclusions`].
pub fn decode_query(bytes: &[u8]) -> Result<Query, Error> {
    let mut store = QueryStore::new();
    let view = decode_query_view(bytes, &mut store)?;
    view.validate()?;
    Ok(view.to_query())
}

/// Execute a `CMQ2` wire query without copying it to the heap.
pub(crate) fn execute_query_wire<const STATS: bool>(
    engine: &Engine,
    bytes: &[u8],
) -> Result<(Vec<Hit>, SearchStats), Error> {
    let mut store = QueryStore::new();
    let pq = PreparedQuery::new(decode_query_view(bytes, &mut store)?)?;
    engine.execute::<STATS>(&pq)
}

/// Explain a candidate from a 16-byte id prefix followed by a `CMQ2` query.
pub(crate) fn explain_wire(
    engine: &Engine,
    shard_handle: u32,
    bytes: &[u8],
) -> Result<Option<Explanation>, Error> {
    let (id, query_bytes) = bytes
        .split_first_chunk::<ID_LEN>()
        .ok_or(Error::BadLength)?;
    let mut store = QueryStore::new();
    let pq = PreparedQuery::new(decode_query_view(query_bytes, &mut store)?)?;
    engine.explain_prepared(&pq, shard_handle, id)
}

// ---------------------------------------------------------------------------
// Output serializers (hits, stats, explanation)
// ---------------------------------------------------------------------------

/// Serialize `hits` as `n × (id: 16 bytes, score: i32 LE)` into `out`.
pub fn encode_hits(hits: &[Hit], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(hits.len() * HIT_LEN);
    let mut w = Writer::new(out);
    for h in hits {
        w.bytes(&h.id);
        w.i32(h.score);
    }
}

/// Serialize `stats` (`8 × u32 LE` = 32 bytes) followed by `hits` (`n × 20` bytes) into `out`.
/// Counters above `u32::MAX` saturate.
pub fn encode_stats_and_hits(stats: &SearchStats, hits: &[Hit], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(STATS_LEN + hits.len() * HIT_LEN);
    let sat_u32 = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    let mut w = Writer::new(out);
    for n in [
        stats.scanned,
        stats.scored,
        stats.passed_filters,
        stats.below_threshold,
        stats.conflict_excluded,
        stats.conflict_penalized,
        stats.excluded,
        stats.returned,
    ] {
        w.u32(sat_u32(n));
    }
    for h in hits {
        w.bytes(&h.id);
        w.i32(h.score);
    }
}

/// Serialize an [`Explanation`] into `out`.
pub fn encode_explanation(exp: &Explanation, out: &mut Vec<u8>) {
    out.clear();
    out.reserve(EXPLAIN_HEADER_LEN + exp.gates_passed.len() + exp.spans_passed.len());
    let flags = [
        exp.eligible,
        exp.conflict_excluded,
        exp.distance_passed,
        exp.excluded,
        exp.shadowed_by_earlier_shard,
        exp.distance_km.is_some(),
    ]
    .iter()
    .enumerate()
    .fold(0u8, |acc, (bit, &on)| acc | (u8::from(on) << bit));

    #[expect(
        clippy::cast_possible_truncation,
        reason = "a schema has at most 4 gates and 16 spans"
    )]
    let (gate_count, span_count) = (exp.gates_passed.len() as u8, exp.spans_passed.len() as u8);
    let mut w = Writer::new(out);
    w.i32(exp.raw_score);
    w.i32(exp.final_score.unwrap_or(0));
    w.u64(exp.conflict_bits);
    w.i32(exp.conflict_penalty);
    w.f64(exp.distance_km.unwrap_or(f64::NAN));
    w.u8(flags);
    w.u8(gate_count);
    w.u8(span_count);
    w.u8(0);
    debug_assert_eq!(w.out.len(), EXPLAIN_HEADER_LEN);
    for &ok in exp.gates_passed.iter().chain(&exp.spans_passed) {
        w.u8(u8::from(ok));
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "concise unit assertions"
)]
mod tests {
    use super::*;

    #[test]
    fn batch_and_query_round_trip() {
        let schema = Schema::new(64, 2, 3, true).unwrap();
        let mut rec = Record::for_schema(schema, [7; 16], vec![-12; 64]);
        rec.conflict = Conflict {
            has: 0b101,
            rejects: 1 << 40,
        };
        rec.gates = vec![
            Gate {
                groups: 1,
                accepts: 2,
            },
            Gate {
                groups: 4,
                accepts: 4,
            },
        ];
        rec.spans = vec![
            Some(Span::exact(i32::MIN)),
            None,
            Some(Span::new(-50, 200).unwrap()),
        ];
        rec.geo = Geo::new(315_000, 10_169_000, 15_000);

        let batch = encode_batch(schema, std::slice::from_ref(&rec)).unwrap();
        assert_eq!(batch.len(), BATCH_HEADER_LEN + record_len(schema));
        let (decoded_schema, decoded_recs) = decode_batch(&batch).unwrap();
        assert_eq!(decoded_schema, schema);
        assert_eq!(decoded_recs, vec![rec]);

        let mut q = Query::new(schema, 50, vec![300; 64], vec![2, 5]);
        q.shard_mode = ShardMode::Global;
        q.scan_order = ScanOrder::FilterFirst;
        q.gates[0] = Gate {
            groups: 2,
            accepts: 1,
        };
        q.spans[0] = SpanFilter::required(Span::at_most(0));
        q.spans[1] = SpanFilter::optional(Span::exact(10));
        q.conflict = ConflictRule::new(1, 2, 1, 2, 500).unwrap();
        q.location = Some((315_000, 10_169_000));
        q.radius_m = 5_000;
        q.missing_geo_passes = true;
        q.exclude_set = Some(9);
        q.exclude_ids = vec![[9; 16], [1; 16], [9; 16]];

        let parsed = decode_query(&encode_query(&q).unwrap()).unwrap();
        q.exclude_ids = vec![[1; 16], [9; 16]];
        assert_eq!(parsed, q);
    }

    #[test]
    fn unsorted_wire_exclusions_are_rejected() {
        let schema = Schema::new(32, 0, 0, false).unwrap();
        let mut q = Query::new(schema, 5, vec![1; 32], vec![1]);
        q.exclude_ids = vec![[1; 16], [2; 16]];
        let mut bytes = encode_query(&q).unwrap();
        let n = bytes.len();
        // Swap the two trailing ids so the wire list is descending.
        bytes[n - 32..].rotate_left(16);
        assert_eq!(decode_query(&bytes), Err(Error::UnsortedExclusions));
    }
}
