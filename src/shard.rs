//! One shard's items (a region, a market, a tenant), stored struct-of-arrays
//! for the scan.
//!
//! Vector rows, conflict masks, filter fields and ids live in four
//! parallel vectors, kept in lockstep. An id → position index supports upserts
//! and removals. Every batch operation validates or rolls back as a whole, so a
//! bad batch leaves the shard exactly as it was.

use core::hash::{BuildHasherDefault, Hash, Hasher};
use std::collections::HashMap;

use crate::Error;
use crate::record::{Conflict, ID_LEN, Id, Meta, Parsed, RECORD_LEN, Row, parse};

/// Most items one shard may hold.
pub const MAX_RECORDS: usize = 4_000_000;

/// Hash key for item ids. The hash folds the two halves and finishes with a
/// multiplicative mix, which is uniform for random ids (e.g. v4 UUIDs). Ids
/// are expected to come from the caller's own system, not from untrusted
/// users who could pick colliding ids.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Key(pub(crate) Id);

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let v = u128::from_le_bytes(self.0);
        #[allow(clippy::cast_possible_truncation)]
        state.write_u64((v as u64) ^ ((v >> 64) as u64).rotate_left(29));
    }
}

/// Finishes a [`Key`] hash with a multiplicative mix and final avalanche.
#[derive(Default)]
pub(crate) struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn write(&mut self, bytes: &[u8]) {
        // Only reached if something other than `Key` is hashed; fold anyway.
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            for (d, s) in word.iter_mut().zip(chunk) {
                *d = *s;
            }
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }

    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 33)
    }
}

type Index = HashMap<Key, u32, BuildHasherDefault<KeyHasher>>;

/// A borrowed, read-only view of a shard's columns (all the same length).
#[derive(Clone, Copy, Debug)]
pub struct ShardView<'a> {
    /// Vector rows.
    pub rows: &'a [Row],
    /// Conflict masks (read only for items that clear the score threshold).
    pub conflicts: &'a [Conflict],
    /// Filter fields.
    pub metas: &'a [Meta],
    /// Item ids.
    pub ids: &'a [Id],
}

/// One shard's items.
#[derive(Default)]
pub struct Shard {
    rows: Vec<Row>,
    conflicts: Vec<Conflict>,
    metas: Vec<Meta>,
    ids: Vec<Id>,
    index: Index,
}

impl core::fmt::Debug for Shard {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Shard")
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

impl Shard {
    /// An empty shard.
    pub fn new() -> Self {
        Self::default()
    }

    /// Items held.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether the shard is empty.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Read-only columns for scanning.
    pub fn view(&self) -> ShardView<'_> {
        ShardView {
            rows: &self.rows,
            conflicts: &self.conflicts,
            metas: &self.metas,
            ids: &self.ids,
        }
    }

    /// Whether this item is held.
    pub fn contains(&self, id: &Id) -> bool {
        self.index.contains_key(&Key(*id))
    }

    /// Replace the contents with `n × RECORD_LEN` record bytes. All or nothing.
    ///
    /// # Errors
    /// [`Error::BadLength`], [`Error::TooManyRecords`], [`Error::BadRecord`]
    /// or [`Error::DuplicateId`]; the shard is unchanged on error.
    pub fn load(&mut self, bytes: &[u8]) -> Result<usize, Error> {
        let records = whole_chunks::<RECORD_LEN>(bytes)?;
        if records.len() > MAX_RECORDS {
            return Err(Error::TooManyRecords);
        }
        let mut next = Self {
            rows: Vec::with_capacity(records.len()),
            conflicts: Vec::with_capacity(records.len()),
            metas: Vec::with_capacity(records.len()),
            ids: Vec::with_capacity(records.len()),
            index: Index::with_capacity_and_hasher(records.len(), BuildHasherDefault::default()),
        };
        for rec in records {
            let p = parse(rec)?;
            next.push_unique(&p)?;
        }
        *self = next;
        Ok(records.len())
    }

    /// Reserve room for `additional` more items, so a load streamed in
    /// chunks ([`Shard::extend`]) never reallocates part-way.
    ///
    /// # Errors
    /// [`Error::TooManyRecords`] if that would pass [`MAX_RECORDS`].
    pub fn reserve(&mut self, additional: usize) -> Result<(), Error> {
        if self.len().saturating_add(additional) > MAX_RECORDS {
            return Err(Error::TooManyRecords);
        }
        self.rows.reserve_exact(additional);
        self.conflicts.reserve_exact(additional);
        self.metas.reserve_exact(additional);
        self.ids.reserve_exact(additional);
        self.index.reserve(additional);
        Ok(())
    }

    /// Append items that aren't held yet, from `n × RECORD_LEN` record bytes.
    /// The fast path for loading a shard in chunks (bounded memory) after
    /// [`Shard::clear`] and [`Shard::reserve`]. All or nothing per call: pushes
    /// directly into the shard without temporary buffers and rolls back cleanly
    /// on any error.
    ///
    /// # Errors
    /// As [`Shard::load`], plus [`Error::DuplicateId`] if an item is
    /// already held; the shard is unchanged on error.
    pub fn extend(&mut self, bytes: &[u8]) -> Result<usize, Error> {
        let records = whole_chunks::<RECORD_LEN>(bytes)?;
        if self.len().saturating_add(records.len()) > MAX_RECORDS {
            return Err(Error::TooManyRecords);
        }
        let orig_len = self.ids.len();
        self.rows.reserve(records.len());
        self.conflicts.reserve(records.len());
        self.metas.reserve(records.len());
        self.ids.reserve(records.len());
        self.index.reserve(records.len());

        for rec in records {
            match parse(rec).and_then(|p| self.push_unique(&p)) {
                Ok(()) => {}
                Err(err) => {
                    self.rollback(orig_len);
                    return Err(err);
                }
            }
        }
        Ok(records.len())
    }

    /// Remove every item (keeps the allocated capacity).
    pub fn clear(&mut self) {
        self.rows.clear();
        self.conflicts.clear();
        self.metas.clear();
        self.ids.clear();
        self.index.clear();
    }

    /// Insert or replace items from `n × RECORD_LEN` record bytes. All or nothing.
    ///
    /// # Errors
    /// As [`Shard::load`]; the shard is unchanged on error.
    pub fn upsert(&mut self, bytes: &[u8]) -> Result<usize, Error> {
        let records = whole_chunks::<RECORD_LEN>(bytes)?;
        let mut parsed: Vec<(Option<usize>, Parsed)> = Vec::with_capacity(records.len());
        let mut seen =
            Index::with_capacity_and_hasher(records.len(), BuildHasherDefault::default());
        let mut added = 0usize;
        for rec in records {
            let p = parse(rec)?;
            if seen.insert(Key(p.id), 0).is_some() {
                return Err(Error::DuplicateId);
            }
            let pos = self.position(&p.id);
            if pos.is_none() {
                added += 1;
            }
            parsed.push((pos, p));
        }
        if self.len().saturating_add(added) > MAX_RECORDS {
            return Err(Error::TooManyRecords);
        }
        // Validated: from here on nothing can fail, and existing positions are
        // already resolved (no second index lookup needed).
        for (pos, p) in parsed {
            match pos {
                Some(i) => self.overwrite(i, &p),
                None => self.push(&p)?,
            }
        }
        Ok(records.len())
    }

    /// Remove items by id (`n × 16` bytes). Unknown ids are ignored.
    /// Returns how many were removed.
    ///
    /// # Errors
    /// [`Error::BadLength`] if the input isn't whole ids; nothing is removed.
    pub fn remove(&mut self, bytes: &[u8]) -> Result<usize, Error> {
        let ids = whole_chunks::<ID_LEN>(bytes)?;
        let mut removed = 0;
        for id in ids {
            if let Some(i) = self
                .index
                .remove(&Key(*id))
                .and_then(|i| usize::try_from(i).ok())
            {
                self.swap_remove(i);
                removed += 1;
            }
        }
        Ok(removed)
    }

    fn position(&self, id: &Id) -> Option<usize> {
        self.index
            .get(&Key(*id))
            .and_then(|&i| usize::try_from(i).ok())
    }

    fn push(&mut self, p: &Parsed) -> Result<(), Error> {
        let at = u32::try_from(self.ids.len()).map_err(|_| Error::TooManyRecords)?;
        self.index.insert(Key(p.id), at);
        self.rows.push(p.row);
        self.conflicts.push(p.conflict);
        self.metas.push(p.meta);
        self.ids.push(p.id);
        Ok(())
    }

    /// Insert a new item in one hash lookup, failing if the id already exists.
    fn push_unique(&mut self, p: &Parsed) -> Result<(), Error> {
        use std::collections::hash_map::Entry;
        let at = u32::try_from(self.ids.len()).map_err(|_| Error::TooManyRecords)?;
        match self.index.entry(Key(p.id)) {
            Entry::Occupied(_) => Err(Error::DuplicateId),
            Entry::Vacant(slot) => {
                slot.insert(at);
                self.rows.push(p.row);
                self.conflicts.push(p.conflict);
                self.metas.push(p.meta);
                self.ids.push(p.id);
                Ok(())
            }
        }
    }

    /// Undo everything appended since `orig_len` (used to keep [`Self::extend`] all or nothing).
    fn rollback(&mut self, orig_len: usize) {
        if let Some(added_ids) = self.ids.get(orig_len..) {
            for id in added_ids {
                self.index.remove(&Key(*id));
            }
        }
        self.rows.truncate(orig_len);
        self.conflicts.truncate(orig_len);
        self.metas.truncate(orig_len);
        self.ids.truncate(orig_len);
    }

    fn overwrite(&mut self, i: usize, p: &Parsed) {
        if let (Some(row), Some(conflict), Some(meta)) = (
            self.rows.get_mut(i),
            self.conflicts.get_mut(i),
            self.metas.get_mut(i),
        ) {
            *row = p.row;
            *conflict = p.conflict;
            *meta = p.meta;
        }
    }

    /// Remove position `i` by moving the last item into it.
    fn swap_remove(&mut self, i: usize) {
        if i >= self.ids.len() {
            return;
        }
        self.rows.swap_remove(i);
        self.conflicts.swap_remove(i);
        self.metas.swap_remove(i);
        self.ids.swap_remove(i);
        // The item that was last now lives at `i`; point its index there.
        if let (Some(moved), Ok(at)) = (self.ids.get(i), u32::try_from(i)) {
            self.index.insert(Key(*moved), at);
        }
    }
}

/// `bytes` as whole `N`-byte chunks, or `BadLength` if there's a remainder.
fn whole_chunks<const N: usize>(bytes: &[u8]) -> Result<&[[u8; N]], Error> {
    let (chunks, rest) = bytes.as_chunks::<N>();
    if rest.is_empty() {
        Ok(chunks)
    } else {
        Err(Error::BadLength)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::record::RecordSpec;

    fn rec(n: u8, d0: i8) -> [u8; RECORD_LEN] {
        let mut dims = [0i8; crate::record::DIMS];
        dims[0] = d0;
        RecordSpec::new([n; 16], dims).encode()
    }

    fn batch(recs: &[[u8; RECORD_LEN]]) -> Vec<u8> {
        recs.iter().flatten().copied().collect()
    }

    fn consistent(s: &Shard) {
        let v = s.view();
        assert_eq!(v.rows.len(), v.ids.len());
        assert_eq!(v.conflicts.len(), v.ids.len());
        assert_eq!(v.metas.len(), v.ids.len());
        assert_eq!(s.index.len(), v.ids.len());
        for (i, id) in v.ids.iter().enumerate() {
            assert_eq!(s.position(id), Some(i));
        }
    }

    #[test]
    fn load_upsert_remove() {
        let mut s = Shard::new();
        assert_eq!(s.load(&batch(&[rec(1, 1), rec(2, 2), rec(3, 3)])), Ok(3));
        assert_eq!(s.upsert(&batch(&[rec(2, 20), rec(4, 4)])), Ok(2));
        assert_eq!(s.len(), 4);
        assert_eq!(s.view().rows[s.position(&[2; 16]).unwrap()].dims[0], 20);
        assert_eq!(s.remove(&[[1u8; 16], [9u8; 16]].concat()), Ok(1));
        assert_eq!(s.len(), 3);
        assert!(!s.contains(&[1; 16]));
        consistent(&s);
    }

    #[test]
    fn bad_batches_change_nothing() {
        let mut s = Shard::new();
        s.load(&batch(&[rec(1, 1), rec(2, 2)])).unwrap();
        let before: Vec<Id> = s.view().ids.to_vec();

        let mut corrupt = rec(5, 5);
        // Latitude set, longitude unknown: half a location.
        corrupt[RECORD_LEN - 8..RECORD_LEN - 4].copy_from_slice(&0i32.to_le_bytes());
        assert_eq!(
            s.upsert(&batch(&[rec(3, 3), corrupt])),
            Err(Error::BadRecord)
        );
        assert_eq!(
            s.upsert(&batch(&[rec(3, 3), rec(3, 4)])),
            Err(Error::DuplicateId)
        );
        assert_eq!(
            s.load(&batch(&[rec(7, 7), rec(7, 7)])),
            Err(Error::DuplicateId)
        );
        assert_eq!(s.load(&[0u8; RECORD_LEN + 1]), Err(Error::BadLength));
        assert_eq!(s.remove(&[0u8; 17]), Err(Error::BadLength));

        assert_eq!(s.view().ids, &before[..]);
        consistent(&s);
    }

    #[test]
    fn chunked_load_equals_one_load() {
        let all: Vec<_> = (0..90u8)
            .map(|n| rec(n, i8::try_from(n % 100).unwrap()))
            .collect();
        let mut whole = Shard::new();
        whole.load(&batch(&all)).unwrap();
        let mut chunked = Shard::new();
        chunked.reserve(all.len()).unwrap();
        for part in all.chunks(32) {
            chunked.extend(&batch(part)).unwrap();
        }
        assert_eq!(chunked.view().ids, whole.view().ids);
        assert_eq!(chunked.view().rows, whole.view().rows);
        assert_eq!(
            chunked.extend(&batch(&[rec(5, 0)])),
            Err(Error::DuplicateId),
            "already held"
        );
        assert_eq!(chunked.len(), 90);
        chunked.clear();
        assert!(chunked.is_empty());
        consistent(&chunked);
        assert_eq!(chunked.reserve(MAX_RECORDS + 1), Err(Error::TooManyRecords));
    }

    #[test]
    fn removal_keeps_index_consistent_under_churn() {
        let mut s = Shard::new();
        let all: Vec<_> = (0..200u8).map(|n| rec(n, 0)).collect();
        s.load(&batch(&all)).unwrap();
        for n in (0..200u8).step_by(3) {
            s.remove(&[n; 16]).unwrap();
            consistent(&s);
        }
        s.upsert(&batch(&[rec(0, 1), rec(3, 1)])).unwrap();
        consistent(&s);
    }
}
