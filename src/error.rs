//! Engine and wire error codes.

use core::fmt;

/// Why an engine, shard, or wire call was rejected.
///
/// Across the C / WebAssembly boundary, errors are returned as negative status
/// codes via [`Error::code`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
#[non_exhaustive]
pub enum Error {
    /// Input buffer is truncated, has trailing bytes, or is not a whole multiple of items.
    BadLength = 1,
    /// Schema parameters are outside supported bounds.
    BadSchema = 2,
    /// Record, query, or batch schema does not match the target shard's schema.
    SchemaMismatch = 3,
    /// A record field is malformed (for example an invalid coordinate or span).
    BadRecord = 4,
    /// The same item id appears twice in one batch, or already exists during `extend`.
    DuplicateId = 5,
    /// A shard would exceed [`crate::shard::MAX_RECORDS`].
    TooManyRecords = 6,
    /// No live shard has this handle, or `swap_shard` handles are invalid.
    UnknownShard = 7,
    /// Already holding [`crate::engine::MAX_LIVE_SHARDS`] shards.
    TooManyShards = 8,
    /// No live exclusion set has this handle.
    UnknownExclusionSet = 9,
    /// Already holding [`crate::engine::MAX_EXCLUSION_SETS`] exclusion sets.
    TooManyExclusionSets = 10,
    /// No live engine instance has this handle (FFI).
    UnknownEngine = 11,
    /// Already holding the maximum number of live engines (FFI).
    TooManyEngines = 12,
    /// Query parameters, flags, shard list, or filter values are invalid.
    BadQuery = 13,
    /// Exclusion count exceeds [`crate::engine::MAX_EXCLUSIONS`].
    TooManyExclusions = 14,
    /// Inline exclusion ids are not strictly sorted ascending without duplicates.
    UnsortedExclusions = 15,
    /// Input buffer exceeds the FFI size limit.
    InputTooLarge = 16,
}

impl Error {
    /// Negative status code returned across the C / WebAssembly ABI.
    pub const fn code(self) -> i32 {
        -(self as i32)
    }

    /// Reconstruct an [`Error`] from its negative status code.
    pub const fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            -1 => Self::BadLength,
            -2 => Self::BadSchema,
            -3 => Self::SchemaMismatch,
            -4 => Self::BadRecord,
            -5 => Self::DuplicateId,
            -6 => Self::TooManyRecords,
            -7 => Self::UnknownShard,
            -8 => Self::TooManyShards,
            -9 => Self::UnknownExclusionSet,
            -10 => Self::TooManyExclusionSets,
            -11 => Self::UnknownEngine,
            -12 => Self::TooManyEngines,
            -13 => Self::BadQuery,
            -14 => Self::TooManyExclusions,
            -15 => Self::UnsortedExclusions,
            -16 => Self::InputTooLarge,
            _ => return None,
        })
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::BadLength => "input has an invalid byte length",
            Self::BadSchema => "schema parameters are out of range",
            Self::SchemaMismatch => "schema does not match target shard",
            Self::BadRecord => "record contains an invalid field",
            Self::DuplicateId => "duplicate item id",
            Self::TooManyRecords => "shard record limit exceeded",
            Self::UnknownShard => "unknown shard handle",
            Self::TooManyShards => "live shard limit exceeded",
            Self::UnknownExclusionSet => "unknown exclusion-set handle",
            Self::TooManyExclusionSets => "live exclusion-set limit exceeded",
            Self::UnknownEngine => "unknown engine handle",
            Self::TooManyEngines => "live engine limit exceeded",
            Self::BadQuery => "query is malformed",
            Self::TooManyExclusions => "exclusion limit exceeded",
            Self::UnsortedExclusions => "inline exclusions must be sorted and unique",
            Self::InputTooLarge => "input buffer exceeds maximum size",
        })
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::Error;

    #[test]
    fn codes_round_trip() {
        let all = [
            Error::BadLength,
            Error::BadSchema,
            Error::SchemaMismatch,
            Error::BadRecord,
            Error::DuplicateId,
            Error::TooManyRecords,
            Error::UnknownShard,
            Error::TooManyShards,
            Error::UnknownExclusionSet,
            Error::TooManyExclusionSets,
            Error::UnknownEngine,
            Error::TooManyEngines,
            Error::BadQuery,
            Error::TooManyExclusions,
            Error::UnsortedExclusions,
            Error::InputTooLarge,
        ];
        for (idx, err) in all.into_iter().enumerate() {
            let expected = -i32::try_from(idx + 1).unwrap_or(0);
            assert_eq!(err.code(), expected);
            assert_eq!(Error::from_code(err.code()), Some(err));
            assert_ne!(err.to_string(), "");
        }
        assert_eq!(Error::from_code(0), None);
        assert_eq!(Error::from_code(-999), None);
    }
}
