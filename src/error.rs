use core::fmt;

/// Why an engine call was refused. Across the WebAssembly boundary these are
/// returned as negative numbers ([`Error::code`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
#[non_exhaustive]
pub enum Error {
    /// The input is shorter than expected, or isn't a whole number of records or ids.
    BadLength = 1,
    /// A record has an out-of-range field (e.g. a bad location).
    BadRecord = 2,
    /// The same item id appears twice in one batch.
    DuplicateId = 3,
    /// A shard would exceed [`crate::shard::MAX_RECORDS`].
    TooManyRecords = 4,
    /// No live shard has this handle.
    UnknownShard = 5,
    /// Already holding [`crate::engine::MAX_LIVE_SHARDS`] shards.
    TooManyShards = 6,
    /// A search request is malformed (magic, flags, modes, ranges, duplicate shard handles).
    BadRequest = 7,
    /// `k` is 0 or above [`crate::query::MAX_K`].
    BadK = 8,
    /// More exclusions than [`crate::query::MAX_EXCLUSIONS`].
    TooManyExclusions = 9,
    /// Exclusions must be sorted ascending (byte order) with no duplicates.
    UnsortedExclusions = 10,
    /// The input buffer would exceed the engine's limit.
    InputTooLarge = 11,
}

impl Error {
    /// The negative status code used across the WebAssembly boundary.
    pub const fn code(self) -> i32 {
        -(self as i32)
    }

    /// The error for a negative status code, if it is one of ours.
    pub const fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            -1 => Self::BadLength,
            -2 => Self::BadRecord,
            -3 => Self::DuplicateId,
            -4 => Self::TooManyRecords,
            -5 => Self::UnknownShard,
            -6 => Self::TooManyShards,
            -7 => Self::BadRequest,
            -8 => Self::BadK,
            -9 => Self::TooManyExclusions,
            -10 => Self::UnsortedExclusions,
            -11 => Self::InputTooLarge,
            _ => return None,
        })
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::BadLength => "input has the wrong length",
            Self::BadRecord => "record has an invalid field",
            Self::DuplicateId => "item id appears twice in one batch",
            Self::TooManyRecords => "shard record limit reached",
            Self::UnknownShard => "unknown shard handle",
            Self::TooManyShards => "live shard limit reached",
            Self::BadRequest => "search request is malformed",
            Self::BadK => "k is out of range",
            Self::TooManyExclusions => "too many exclusions",
            Self::UnsortedExclusions => "exclusions are not sorted and unique",
            Self::InputTooLarge => "input is too large",
        })
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::Error;

    #[test]
    fn codes_round_trip() {
        for e in [
            Error::BadLength,
            Error::BadRecord,
            Error::DuplicateId,
            Error::TooManyRecords,
            Error::UnknownShard,
            Error::TooManyShards,
            Error::BadRequest,
            Error::BadK,
            Error::TooManyExclusions,
            Error::UnsortedExclusions,
            Error::InputTooLarge,
        ] {
            assert!(e.code() < 0);
            assert_eq!(Error::from_code(e.code()), Some(e));
        }
        assert_eq!(Error::from_code(0), None);
        assert_eq!(Error::from_code(-99), None);
    }
}
