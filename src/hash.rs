//! Keyed SipHash-2-4 hash tables for 16-byte item ids.
//!
//! The hasher is `core::hash::SipHasher`, which is SipHash-2-4 with
//! caller-supplied keys. It is deprecated in favour of `DefaultHasher`, which
//! cannot be keyed, and the standard library's stability guarantee means it is
//! not removed. Seeding every table with an unpredictable 128-bit key keeps
//! lookups resistant to hash-collision flooding without a crate dependency.

#![expect(
    deprecated,
    reason = "core::hash::SipHasher is the only keyed SipHash-2-4 in the standard library"
)]

use core::hash::{BuildHasher, Hash, Hasher, SipHasher};
use std::collections::{HashMap, HashSet};

use crate::schema::Id;

/// Key wrapper for 16-byte item identifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IdKey(pub(crate) Id);

impl Hash for IdKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write(&self.0);
    }
}

/// A `BuildHasher` backed by a 128-bit SipHash-2-4 key.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SeededBuildHasher {
    k0: u64,
    k1: u64,
}

impl SeededBuildHasher {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "splitting u128 into low and high u64 halves"
    )]
    pub(crate) const fn new(seed: u128) -> Self {
        Self {
            k0: seed as u64,
            k1: (seed >> 64) as u64,
        }
    }
}

impl BuildHasher for SeededBuildHasher {
    type Hasher = SipHasher;

    #[inline]
    fn build_hasher(&self) -> SipHasher {
        SipHasher::new_with_keys(self.k0, self.k1)
    }
}

pub(crate) type IdMap<V> = HashMap<IdKey, V, SeededBuildHasher>;
pub(crate) type IdSet = HashSet<IdKey, SeededBuildHasher>;

/// Derive a 128-bit per-engine seed from the operating system's `RandomState`.
///
/// Unavailable on bare `wasm32-unknown-unknown`, where `RandomState` has no
/// OS entropy source; callers there supply a seed explicitly.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(crate) fn host_seed() -> u128 {
    use std::collections::hash_map::RandomState;
    let a = RandomState::new().hash_one(0x736f_6d65_7073_6575_u64);
    let b = RandomState::new().hash_one(0x646f_7261_6e64_6f6d_u64);
    u128::from(a) | (u128::from(b) << 64)
}

#[cfg(test)]
mod tests {
    use core::hash::{BuildHasher, Hasher};

    use super::SeededBuildHasher;

    /// The keyed tables hash with SipHash-2-4: check the published vectors.
    #[test]
    fn matches_published_siphash_2_4_vectors() {
        let k0 = u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7]);
        let k1 = u64::from_le_bytes([8, 9, 10, 11, 12, 13, 14, 15]);
        let build = SeededBuildHasher::new(u128::from(k0) | (u128::from(k1) << 64));

        // First vectors and the final 63-byte vector from the SipHash paper.
        let known: &[(usize, u64)] = &[
            (0, 0x726f_db47_dd0e_0e31),
            (1, 0x74f8_39c5_93dc_67fd),
            (2, 0x0d6c_8009_d9a9_4f5a),
            (3, 0x8567_6696_d7fb_7e2d),
            (4, 0xcf27_94e0_2771_87b7),
            (7, 0xab02_00f5_8b01_d137),
            (8, 0x93f5_f579_9a93_2462),
            (15, 0xa129_ca61_49be_45e5),
            (16, 0x3f2a_cc7f_57c2_9bdb),
            (
                63,
                u64::from_le_bytes([0x72, 0x45, 0x06, 0xeb, 0x4c, 0x32, 0x8a, 0x95]),
            ),
        ];
        let msg: [u8; 64] = core::array::from_fn(|i| u8::try_from(i).unwrap_or(0));
        for &(len, expected) in known {
            let mut h = build.build_hasher();
            h.write(msg.get(..len).unwrap_or(&[]));
            assert_eq!(h.finish(), expected, "paper vector len {len}");
        }
    }
}
