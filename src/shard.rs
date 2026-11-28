//! Columnar shard storage and all-or-nothing batch mutations.
//!
//! A shard stores its items as struct-of-arrays columns: 32-byte aligned vector
//! [`Block`]s, conflict masks, categorical [`Gate`]s, packed [`Span`]s, optional
//! [`Geo`] locations and [`Id`]s. Every column is a `Strided` vector with a
//! fixed number of entries per item. A column the schema does not use (zero
//! gates, zero spans, or no geo) holds zero entries per item and allocates
//! nothing.
//!
//! `Columns` is private to this module. Every `Columns` method destructures
//! the struct, so adding a column fails to compile until each method handles
//! it, and `Columns::write` is the one place that maps a record onto columns.
//! The engine reads a shard through [`Shard::row`] and [`Shard::all_blocks`].
//! Every batch mutation inserts through `insert_unique` and checks after the
//! batch that all columns still hold one row per item.

use core::iter;
use std::collections::hash_map::Entry;

use crate::Error;
use crate::dot::Block;
use crate::hash::{IdKey, IdMap, IdSet, SeededBuildHasher};
use crate::schema::{BLOCK_LANES, Conflict, Gate, Geo, Id, Record, RecordRef, Schema, Span};

/// Maximum items one shard may hold.
pub const MAX_RECORDS: usize = 4_000_000;

/// Packed storage form of `Option<Span>`. `(1, 0)` represents `None`; every
/// valid `Span` has `lo <= hi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RawSpan {
    lo: i32,
    hi: i32,
}

impl RawSpan {
    const NONE: Self = Self { lo: 1, hi: 0 };

    const fn pack(span: Option<Span>) -> Self {
        match span {
            Some(s) => Self {
                lo: s.lo(),
                hi: s.hi(),
            },
            None => Self::NONE,
        }
    }

    const fn unpack(self) -> Option<Span> {
        Span::new(self.lo, self.hi)
    }
}

/// Packed storage form of a location. `lat == i32::MIN` represents `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RawGeo {
    lat: i32,
    lng: i32,
    max_radius_m: u32,
}

impl RawGeo {
    const NONE: Self = Self {
        lat: i32::MIN,
        lng: i32::MIN,
        max_radius_m: 0,
    };

    const fn pack(geo: Option<Geo>) -> Self {
        match geo {
            Some(g) => Self {
                lat: g.lat(),
                lng: g.lng(),
                max_radius_m: g.max_radius_m,
            },
            None => Self::NONE,
        }
    }

    const fn unpack(self) -> Option<Geo> {
        if self.lat == i32::MIN {
            None
        } else {
            Geo::new(self.lat, self.lng, self.max_radius_m)
        }
    }
}

/// Where a record is written: appended, or over the item at an index.
#[derive(Clone, Copy, Debug)]
enum Slot {
    End,
    At(usize),
}

/// A column holding a fixed number of entries (possibly zero) per item.
#[derive(Clone, Debug)]
struct Strided<T> {
    per_row: usize,
    data: Vec<T>,
}

#[expect(
    clippy::indexing_slicing,
    reason = "row indexes are below the item count, which Columns keeps equal across columns"
)]
impl<T: Copy> Strided<T> {
    fn new(per_row: usize, rows: usize) -> Self {
        Self {
            per_row,
            data: Vec::with_capacity(per_row * rows),
        }
    }

    fn holds(&self, rows: usize) -> bool {
        self.data.len() == self.per_row * rows
    }

    fn reserve(&mut self, rows: usize) {
        self.data.reserve(self.per_row * rows);
    }

    fn reserve_exact(&mut self, rows: usize) {
        self.data.reserve_exact(self.per_row * rows);
    }

    fn clear(&mut self) {
        self.data.clear();
    }

    fn truncate(&mut self, rows: usize) {
        self.data.truncate(self.per_row * rows);
    }

    fn row(&self, i: usize) -> &[T] {
        &self.data[i * self.per_row..(i + 1) * self.per_row]
    }

    /// Append a row (`Slot::End`) or overwrite row `i` (`Slot::At(i)`).
    fn put(&mut self, at: Slot, row: impl ExactSizeIterator<Item = T>) {
        assert_eq!(row.len(), self.per_row, "validated record field length");
        match at {
            Slot::End => self.data.extend(row),
            Slot::At(i) => {
                let p = self.per_row;
                for (dst, src) in self.data[i * p..(i + 1) * p].iter_mut().zip(row) {
                    *dst = src;
                }
            }
        }
    }

    /// Move the last of `rows` rows into row `i`, then drop the last row.
    fn swap_remove(&mut self, i: usize, rows: usize) {
        let p = self.per_row;
        let last = rows - 1;
        if i != last {
            self.data.copy_within(last * p..rows * p, i * p);
        }
        self.data.truncate(last * p);
    }
}

/// Struct-of-arrays storage for one shard, one row per item in every column.
#[derive(Clone, Debug)]
struct Columns {
    schema: Schema,
    blocks: Strided<Block>,
    conflicts: Strided<Conflict>,
    gates: Strided<Gate>,
    spans: Strided<RawSpan>,
    geos: Strided<RawGeo>,
    ids: Strided<Id>,
}

impl Columns {
    fn new(schema: Schema, rows: usize) -> Self {
        Self {
            schema,
            blocks: Strided::new(schema.blocks(), rows),
            conflicts: Strided::new(1, rows),
            gates: Strided::new(usize::from(schema.gates()), rows),
            spans: Strided::new(usize::from(schema.spans()), rows),
            geos: Strided::new(usize::from(schema.geo()), rows),
            ids: Strided::new(1, rows),
        }
    }

    fn len(&self) -> usize {
        self.ids.data.len()
    }

    /// Panic unless every column holds exactly one row per item.
    fn assert_consistent(&self) {
        let Self {
            schema: _,
            blocks,
            conflicts,
            gates,
            spans,
            geos,
            ids,
        } = self;
        let n = ids.data.len();
        assert!(
            blocks.holds(n)
                && conflicts.holds(n)
                && gates.holds(n)
                && spans.holds(n)
                && geos.holds(n),
            "shard columns out of sync"
        );
    }

    fn reserve(&mut self, rows: usize, exact: bool) {
        let Self {
            schema: _,
            blocks,
            conflicts,
            gates,
            spans,
            geos,
            ids,
        } = self;
        if exact {
            blocks.reserve_exact(rows);
            conflicts.reserve_exact(rows);
            gates.reserve_exact(rows);
            spans.reserve_exact(rows);
            geos.reserve_exact(rows);
            ids.reserve_exact(rows);
        } else {
            blocks.reserve(rows);
            conflicts.reserve(rows);
            gates.reserve(rows);
            spans.reserve(rows);
            geos.reserve(rows);
            ids.reserve(rows);
        }
    }

    fn clear(&mut self) {
        let Self {
            schema: _,
            blocks,
            conflicts,
            gates,
            spans,
            geos,
            ids,
        } = self;
        blocks.clear();
        conflicts.clear();
        gates.clear();
        spans.clear();
        geos.clear();
        ids.clear();
    }

    fn truncate(&mut self, rows: usize) {
        let Self {
            schema: _,
            blocks,
            conflicts,
            gates,
            spans,
            geos,
            ids,
        } = self;
        blocks.truncate(rows);
        conflicts.truncate(rows);
        gates.truncate(rows);
        spans.truncate(rows);
        geos.truncate(rows);
        ids.truncate(rows);
    }

    /// Write `rec` at `at`: the one place that maps a record's fields onto columns.
    /// `rec` must already be validated against the schema.
    fn write(&mut self, at: Slot, rec: RecordRef<'_>) {
        let Self {
            schema,
            blocks,
            conflicts,
            gates,
            spans,
            geos,
            ids,
        } = self;
        let (chunks, rest) = rec.dims.as_chunks::<BLOCK_LANES>();
        assert!(rest.is_empty(), "validated dims length");
        blocks.put(at, chunks.iter().map(|c| Block(*c)));
        conflicts.put(at, iter::once(rec.conflict));
        gates.put(at, rec.gates.iter().copied());
        spans.put(at, rec.spans.iter().map(|&s| RawSpan::pack(s)));
        geos.put(at, schema.geo().then(|| RawGeo::pack(rec.geo)).into_iter());
        ids.put(at, iter::once(rec.id));
    }

    fn swap_remove(&mut self, i: usize) {
        let rows = self.len();
        assert!(i < rows, "swap_remove index out of bounds");
        let Self {
            schema: _,
            blocks,
            conflicts,
            gates,
            spans,
            geos,
            ids,
        } = self;
        blocks.swap_remove(i, rows);
        conflicts.swap_remove(i, rows);
        gates.swap_remove(i, rows);
        spans.swap_remove(i, rows);
        geos.swap_remove(i, rows);
        ids.swap_remove(i, rows);
    }

    fn to_record(&self, i: usize) -> Record {
        let row = Row { cols: self, i };
        Record {
            id: *row.id(),
            dims: row.blocks().iter().flat_map(|b| b.0).collect(),
            conflict: row.conflict(),
            gates: row.gates().to_vec(),
            spans: (0..usize::from(self.schema.spans()))
                .map(|slot| row.span(slot))
                .collect(),
            geo: row.geo(),
        }
    }
}

/// Read-only view of one stored item. Fields are read on demand, so a check
/// that fails early never touches the remaining columns.
#[derive(Clone, Copy)]
pub(crate) struct Row<'a> {
    cols: &'a Columns,
    i: usize,
}

#[expect(
    clippy::indexing_slicing,
    reason = "conflict and id columns hold one entry per row; span slots are below schema.spans()"
)]
impl<'a> Row<'a> {
    pub(crate) fn id(self) -> &'a Id {
        &self.cols.ids.row(self.i)[0]
    }

    pub(crate) fn blocks(self) -> &'a [Block] {
        self.cols.blocks.row(self.i)
    }

    pub(crate) fn conflict(self) -> Conflict {
        self.cols.conflicts.row(self.i)[0]
    }

    pub(crate) fn gates(self) -> &'a [Gate] {
        self.cols.gates.row(self.i)
    }

    pub(crate) fn span(self, slot: usize) -> Option<Span> {
        self.cols.spans.row(self.i)[slot].unpack()
    }

    pub(crate) fn geo(self) -> Option<Geo> {
        self.cols.geos.row(self.i).first().and_then(|g| g.unpack())
    }
}

/// A batch of records that can be visited, more than once if needed.
///
/// Typed slices and `CMR2` wire batches both implement it, so every batch
/// mutation has one implementation.
pub(crate) trait RecordSource {
    /// Number of records in the batch.
    fn count(&self) -> usize;

    /// Call `visit` on each record in order, stopping at the first error
    /// (from decoding or from `visit`).
    fn for_each(
        &self,
        visit: &mut dyn FnMut(RecordRef<'_>) -> Result<(), Error>,
    ) -> Result<(), Error>;
}

struct SliceSource<'a>(&'a [Record]);

impl RecordSource for SliceSource<'_> {
    fn count(&self) -> usize {
        self.0.len()
    }

    fn for_each(
        &self,
        visit: &mut dyn FnMut(RecordRef<'_>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.0.iter().try_for_each(|r| visit(r.as_ref()))
    }
}

/// Index values are `u32` (`MAX_RECORDS` is far below `u32::MAX`), and every
/// supported target has a `usize` of at least 32 bits.
const fn idx(at: u32) -> usize {
    at as usize
}

/// Append `rec` to `cols` and `index` if its id is new: the one insertion
/// path for load, extend and wire batches.
fn insert_unique(
    cols: &mut Columns,
    index: &mut IdMap<u32>,
    rec: RecordRef<'_>,
) -> Result<(), Error> {
    rec.validate_for(cols.schema)?;
    if cols.len() >= MAX_RECORDS {
        return Err(Error::TooManyRecords);
    }
    let at = u32::try_from(cols.len()).map_err(|_| Error::TooManyRecords)?;
    match index.entry(IdKey(rec.id)) {
        Entry::Occupied(_) => Err(Error::DuplicateId),
        Entry::Vacant(slot) => {
            slot.insert(at);
            cols.write(Slot::End, rec);
            Ok(())
        }
    }
}

/// One shard of items conforming to a fixed [`Schema`].
pub struct Shard {
    cols: Columns,
    index: IdMap<u32>,
    seed: u128,
}

impl core::fmt::Debug for Shard {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Shard")
            .field("schema", &self.cols.schema)
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

impl Shard {
    /// Create an empty shard with OS-seeded SipHash-2-4.
    ///
    /// Unavailable on bare `wasm32-unknown-unknown`, where [`Shard::with_seed`]
    /// must be used instead.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub fn new(schema: Schema) -> Self {
        Self::with_seed(schema, crate::hash::host_seed())
    }

    /// Create an empty shard with an explicit 128-bit SipHash-2-4 seed.
    pub fn with_seed(schema: Schema, seed: u128) -> Self {
        Self {
            cols: Columns::new(schema, 0),
            index: IdMap::with_hasher(SeededBuildHasher::new(seed)),
            seed,
        }
    }

    /// Schema of items stored in this shard.
    #[inline]
    pub const fn schema(&self) -> Schema {
        self.cols.schema
    }

    /// Number of items currently held.
    #[inline]
    pub fn len(&self) -> usize {
        self.cols.len()
    }

    /// Whether the shard holds zero items.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cols.len() == 0
    }

    /// Whether `id` is present in this shard.
    #[inline]
    pub fn contains(&self, id: &Id) -> bool {
        self.index.contains_key(&IdKey(*id))
    }

    /// Retrieve an owned copy of the stored [`Record`] for `id`, if present.
    pub fn get(&self, id: &Id) -> Option<Record> {
        self.position(id).map(|i| self.cols.to_record(i))
    }

    /// Reserve capacity for `additional` items without reallocating during
    /// subsequent [`Shard::extend`] calls.
    ///
    /// # Errors
    /// [`Error::TooManyRecords`] if `self.len() + additional > MAX_RECORDS`.
    pub fn reserve(&mut self, additional: usize) -> Result<(), Error> {
        if self.len().saturating_add(additional) > MAX_RECORDS {
            return Err(Error::TooManyRecords);
        }
        self.cols.reserve(additional, true);
        self.index.reserve(additional);
        Ok(())
    }

    /// Remove all items while keeping allocated memory capacity.
    pub fn clear(&mut self) {
        self.cols.clear();
        self.index.clear();
    }

    /// Replace the shard's contents with `records` (all-or-nothing).
    ///
    /// # Errors
    /// [`Error::TooManyRecords`], [`Error::SchemaMismatch`], or [`Error::DuplicateId`].
    pub fn load(&mut self, records: &[Record]) -> Result<usize, Error> {
        self.load_from(&SliceSource(records))
    }

    /// Append new items from `records` (all-or-nothing; rolls back on error).
    ///
    /// # Errors
    /// [`Error::TooManyRecords`], [`Error::SchemaMismatch`], or [`Error::DuplicateId`]
    /// if an id appears twice or is already held.
    pub fn extend(&mut self, records: &[Record]) -> Result<usize, Error> {
        self.extend_from(&SliceSource(records))
    }

    /// Insert or overwrite items from `records` (all-or-nothing).
    ///
    /// # Errors
    /// [`Error::TooManyRecords`], [`Error::SchemaMismatch`], or [`Error::DuplicateId`]
    /// if the same id appears twice within `records`.
    pub fn upsert(&mut self, records: &[Record]) -> Result<usize, Error> {
        self.upsert_from(&SliceSource(records))
    }

    /// Remove items by id. Unknown ids are ignored. Returns the number removed.
    pub fn remove(&mut self, ids: &[Id]) -> usize {
        let mut removed = 0;
        for id in ids {
            let Some(at) = self.index.remove(&IdKey(*id)) else {
                continue;
            };
            let i = idx(at);
            self.cols.swap_remove(i);
            if i < self.cols.len() {
                // The former last item now sits at `i`.
                let moved = *Row {
                    cols: &self.cols,
                    i,
                }
                .id();
                self.index.insert(IdKey(moved), at);
            }
            removed += 1;
        }
        self.cols.assert_consistent();
        removed
    }

    /// The item at index `i` (`i < self.len()`).
    pub(crate) fn row(&self, i: usize) -> Row<'_> {
        assert!(i < self.len(), "row index out of bounds");
        Row {
            cols: &self.cols,
            i,
        }
    }

    /// Every item's vector blocks, `schema().blocks()` per item, in index order.
    pub(crate) fn all_blocks(&self) -> &[Block] {
        &self.cols.blocks.data
    }

    /// Index of `id`, if present.
    pub(crate) fn position(&self, id: &Id) -> Option<usize> {
        self.index.get(&IdKey(*id)).map(|&at| idx(at))
    }

    /// Replace the contents with `src` (all-or-nothing: built aside, then swapped in).
    pub(crate) fn load_from(&mut self, src: &dyn RecordSource) -> Result<usize, Error> {
        let count = src.count();
        if count > MAX_RECORDS {
            return Err(Error::TooManyRecords);
        }
        let mut cols = Columns::new(self.schema(), count);
        let mut index = IdMap::with_capacity_and_hasher(count, self.hasher());
        src.for_each(&mut |rec| insert_unique(&mut cols, &mut index, rec))?;
        cols.assert_consistent();
        self.cols = cols;
        self.index = index;
        Ok(self.len())
    }

    /// Append `src` (all-or-nothing: rolled back on the first error).
    pub(crate) fn extend_from(&mut self, src: &dyn RecordSource) -> Result<usize, Error> {
        let count = src.count();
        if self.len().saturating_add(count) > MAX_RECORDS {
            return Err(Error::TooManyRecords);
        }
        let orig_len = self.len();
        self.cols.reserve(count, false);
        self.index.reserve(count);
        let Self { cols, index, .. } = self;
        let result = src.for_each(&mut |rec| insert_unique(cols, index, rec));
        if let Err(err) = result {
            self.rollback(orig_len);
            return Err(err);
        }
        self.cols.assert_consistent();
        Ok(self.len() - orig_len)
    }

    /// Insert or overwrite `src` (all-or-nothing).
    ///
    /// The first pass validates every record, rejects ids repeated within the
    /// batch and counts new ids, changing nothing. The second pass applies the
    /// batch; it cannot fail for a batch the first pass accepted.
    pub(crate) fn upsert_from(&mut self, src: &dyn RecordSource) -> Result<usize, Error> {
        let schema = self.schema();
        let mut seen = IdSet::with_capacity_and_hasher(src.count().min(MAX_RECORDS), self.hasher());
        let mut new_ids = 0usize;
        let mut total = 0usize;
        src.for_each(&mut |rec| {
            rec.validate_for(schema)?;
            if !seen.insert(IdKey(rec.id)) {
                return Err(Error::DuplicateId);
            }
            if !self.index.contains_key(&IdKey(rec.id)) {
                new_ids += 1;
                if self.len().saturating_add(new_ids) > MAX_RECORDS {
                    return Err(Error::TooManyRecords);
                }
            }
            total += 1;
            Ok(())
        })?;

        self.cols.reserve(new_ids, false);
        self.index.reserve(new_ids);
        let Self { cols, index, .. } = self;
        src.for_each(&mut |rec| {
            if let Some(&at) = index.get(&IdKey(rec.id)) {
                cols.write(Slot::At(idx(at)), rec);
            } else {
                let at = u32::try_from(cols.len()).map_err(|_| Error::TooManyRecords)?;
                index.insert(IdKey(rec.id), at);
                cols.write(Slot::End, rec);
            }
            Ok(())
        })?;
        self.cols.assert_consistent();
        Ok(total)
    }

    fn hasher(&self) -> SeededBuildHasher {
        SeededBuildHasher::new(self.seed)
    }

    fn rollback(&mut self, orig_len: usize) {
        for i in orig_len..self.cols.len() {
            let id = *Row {
                cols: &self.cols,
                i,
            }
            .id();
            self.index.remove(&IdKey(id));
        }
        self.cols.truncate(orig_len);
        self.cols.assert_consistent();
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

    fn id(n: u8) -> Id {
        let mut b = [0u8; 16];
        b[15] = n;
        b
    }

    fn make_rec(schema: Schema, n: u8, v: i8) -> Record {
        let mut r = Record::for_schema(schema, id(n), vec![v; usize::from(schema.dims())]);
        if !r.spans.is_empty() {
            r.spans[0] = Some(Span::exact(i32::from(n)));
        }
        r
    }

    fn assert_shard_consistent(s: &Shard) {
        s.cols.assert_consistent();
        assert_eq!(s.index.len(), s.len());
        for i in 0..s.len() {
            assert_eq!(s.position(s.row(i).id()), Some(i));
        }
    }

    #[test]
    fn crud_get_and_rollback() {
        let schema = Schema::new(64, 2, 3, false).unwrap();
        let mut shard = Shard::with_seed(schema, 42);
        assert_eq!(shard.cols.geos.data.capacity(), 0);

        let initial = vec![
            make_rec(schema, 1, 10),
            make_rec(schema, 2, 20),
            make_rec(schema, 3, 30),
        ];
        assert_eq!(shard.load(&initial), Ok(3));
        assert_eq!(shard.get(&id(2)).unwrap().dims[0], 20);
        assert_eq!(shard.get(&id(2)), Some(initial[1].clone()));
        assert_eq!(shard.get(&id(99)), None);

        // Upsert existing + new.
        assert_eq!(
            shard.upsert(&[make_rec(schema, 2, 99), make_rec(schema, 4, 40)]),
            Ok(2)
        );
        assert_eq!(shard.get(&id(2)).unwrap().dims[0], 99);
        assert_eq!(shard.len(), 4);

        // A failed extend rolls back cleanly.
        assert_eq!(
            shard.extend(&[make_rec(schema, 5, 50), make_rec(schema, 2, 0)]),
            Err(Error::DuplicateId)
        );
        assert_eq!(shard.len(), 4);
        assert!(!shard.contains(&id(5)));
        assert_shard_consistent(&shard);

        // A schema mismatch is rejected without changing state.
        let wrong = make_rec(Schema::DEFAULT, 9, 1);
        assert_eq!(shard.upsert(&[wrong]), Err(Error::SchemaMismatch));
        assert_eq!(shard.len(), 4);

        // Remove keeps the index right after swap_remove.
        assert_eq!(shard.remove(&[id(1), id(99)]), 1);
        assert_eq!(shard.len(), 3);
        assert!(!shard.contains(&id(1)));
        assert_shard_consistent(&shard);
        assert_eq!(shard.get(&id(4)).unwrap().dims[0], 40);
    }
}
