//! Positive `u32` handles for engine-owned objects (engines, shards, exclusion sets).

use std::collections::HashMap;

use crate::Error;

/// Largest handle. Handles stay positive as `i32`, so across the FFI they never
/// collide with negative error codes.
const MAX_HANDLE: u32 = i32::MAX.unsigned_abs();

/// Values keyed by positive handles, with a cap on live entries.
///
/// New handles count up from the last one issued and wrap to `1` after
/// [`MAX_HANDLE`], skipping handles still in use, so a dropped handle is not
/// reissued until the counter comes round again.
#[derive(Debug)]
pub(crate) struct HandleMap<V> {
    items: HashMap<u32, V>,
    last: u32,
    cap: usize,
    full: Error,
}

impl<V> HandleMap<V> {
    /// An empty map holding at most `cap` values; inserting past that returns `full`.
    pub(crate) fn new(cap: usize, full: Error) -> Self {
        Self {
            items: HashMap::new(),
            last: 0,
            cap,
            full,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    pub(crate) fn get(&self, handle: u32) -> Option<&V> {
        self.items.get(&handle)
    }

    pub(crate) fn get_mut(&mut self, handle: u32) -> Option<&mut V> {
        self.items.get_mut(&handle)
    }

    pub(crate) fn remove(&mut self, handle: u32) -> Option<V> {
        self.items.remove(&handle)
    }

    /// Insert the value `make(handle)` under a fresh handle and return the handle.
    ///
    /// # Errors
    /// The map's `full` error when it already holds `cap` values, or any error from `make`.
    pub(crate) fn insert_with(
        &mut self,
        make: impl FnOnce(u32) -> Result<V, Error>,
    ) -> Result<u32, Error> {
        if self.items.len() >= self.cap {
            return Err(self.full);
        }
        // `cap` is far below `MAX_HANDLE`, so a free handle always exists.
        let mut handle = self.last;
        loop {
            handle = if handle >= MAX_HANDLE { 1 } else { handle + 1 };
            if !self.items.contains_key(&handle) {
                break;
            }
        }
        let value = make(handle)?;
        self.last = handle;
        self.items.insert(handle, value);
        Ok(handle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_are_positive_capped_and_not_reused_immediately() {
        let mut map = HandleMap::new(2, Error::TooManyShards);
        assert_eq!(map.insert_with(|h| Ok(h * 10)), Ok(1));
        assert_eq!(map.insert_with(|h| Ok(h * 10)), Ok(2));
        assert_eq!(map.insert_with(|h| Ok(h * 10)), Err(Error::TooManyShards));
        assert_eq!(map.remove(1), Some(10));
        assert_eq!(map.insert_with(|h| Ok(h * 10)), Ok(3));
        assert_eq!(map.get(3), Some(&30));
        assert_eq!(map.len(), 2);

        // A failed `make` inserts nothing and does not use up its handle.
        assert_eq!(map.remove(3), Some(30));
        assert_eq!(
            map.insert_with(|_| Err(Error::BadSchema)),
            Err(Error::BadSchema)
        );
        assert_eq!(map.insert_with(Ok), Ok(4));
    }
}
