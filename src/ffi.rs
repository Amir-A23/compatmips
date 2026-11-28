//! Handle-based C / WebAssembly ABI (`ABI_VERSION = 2`).
//!
//! Compiled on all targets (not just `wasm32`) so native integration tests and
//! coverage-guided fuzzers exercise the exact same FFI entry points as JS/Wasm.
//!
//! Memory ownership remains inside Rust: callers request the scratch input
//! buffer (`cm_input`), write bytes into it, invoke an operation, and read
//! results from the output buffer (`cm_output_ptr` / `cm_output_len`).
//! Every export accepts and returns plain integers: `>= 0` indicates success
//! (a count, flag, or handle), while `< 0` is `Error::code()`.

#![expect(
    unsafe_code,
    reason = "#[unsafe(no_mangle)] C ABI exports; no raw pointers are dereferenced"
)]

use std::cell::RefCell;

use crate::Error;
use crate::engine::Engine;
use crate::handles::HandleMap;
use crate::schema::{ID_LEN, Schema};
use crate::wire::{
    decode_id_slice, encode_explanation, encode_hits, encode_record_body, encode_schema,
    encode_stats_and_hits, execute_query_wire, explain_wire, extend_shard_wire, load_shard_wire,
    upsert_shard_wire,
};

/// ABI version spoken by all `cm_*` exports.
pub const ABI_VERSION: u32 = 2;
/// Maximum input buffer size accepted by [`cm_input`] (256 MiB).
pub const MAX_INPUT: usize = 256 << 20;
/// Maximum live [`Engine`] instances held simultaneously in FFI state.
pub const MAX_ENGINES: usize = 256;

struct FfiState {
    engines: HandleMap<Engine>,
    input: Vec<u8>,
    output: Vec<u8>,
}

impl FfiState {
    fn new() -> Self {
        Self {
            engines: HandleMap::new(MAX_ENGINES, Error::TooManyEngines),
            input: Vec::new(),
            output: Vec::new(),
        }
    }

    fn engine(&self, handle: u32) -> Result<&Engine, Error> {
        self.engines.get(handle).ok_or(Error::UnknownEngine)
    }

    fn engine_mut(&mut self, handle: u32) -> Result<&mut Engine, Error> {
        self.engines.get_mut(handle).ok_or(Error::UnknownEngine)
    }
}

thread_local! {
    static STATE: RefCell<FfiState> = RefCell::new(FfiState::new());
}

fn with<R>(f: impl FnOnce(&mut FfiState) -> R) -> R {
    STATE.with_borrow_mut(f)
}

fn status(res: Result<usize, Error>) -> i32 {
    match res {
        Ok(n) => i32::try_from(n).unwrap_or(i32::MAX),
        Err(e) => e.code(),
    }
}

/// ABI version number (`2`).
#[unsafe(no_mangle)]
pub extern "C" fn cm_abi_version() -> u32 {
    ABI_VERSION
}

/// Size the Rust-owned input buffer to `len` bytes and return its pointer, or
/// null if `len` exceeds [`MAX_INPUT`].
#[unsafe(no_mangle)]
pub extern "C" fn cm_input(len: u32) -> *mut u8 {
    with(|s| match usize::try_from(len) {
        Ok(n) if n <= MAX_INPUT => {
            if s.input.len() < n {
                s.input.resize(n, 0);
            } else {
                s.input.truncate(n);
            }
            s.input.as_mut_ptr()
        }
        _ => core::ptr::null_mut(),
    })
}

/// Pointer to the start of the last output buffer.
#[unsafe(no_mangle)]
pub extern "C" fn cm_output_ptr() -> *const u8 {
    with(|s| s.output.as_ptr())
}

/// Byte length of the last output buffer.
#[unsafe(no_mangle)]
pub extern "C" fn cm_output_len() -> u32 {
    with(|s| u32::try_from(s.output.len()).unwrap_or(0))
}

/// Drop allocated capacity of the shared FFI `input` and `output` buffers.
#[unsafe(no_mangle)]
pub extern "C" fn cm_release_buffers() {
    with(|s| {
        s.input = Vec::new();
        s.output = Vec::new();
    });
}

/// Create a new [`Engine`] seeded with `(seed_lo, seed_hi)` and return its handle.
#[unsafe(no_mangle)]
pub extern "C" fn cm_engine_create(seed_lo: u64, seed_hi: u64) -> i32 {
    let seed = u128::from(seed_lo) | (u128::from(seed_hi) << 64);
    with(|s| {
        status(
            s.engines
                .insert_with(|_| Ok(Engine::with_seed(seed)))
                .and_then(|h| usize::try_from(h).map_err(|_| Error::TooManyEngines)),
        )
    })
}

/// Drop an [`Engine`] and all of its shards and exclusion sets.
#[unsafe(no_mangle)]
pub extern "C" fn cm_engine_drop(engine: u32) -> i32 {
    with(|s| {
        s.engines
            .remove(engine)
            .map_or_else(|| Error::UnknownEngine.code(), |_| 0)
    })
}

/// Create a shard in `engine` with `(dims, gates, spans, geo)` (`geo`: `0` or `1`).
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_create(engine: u32, dims: u32, gates: u32, spans: u32, geo: u32) -> i32 {
    with(|s| {
        let res = (|| {
            let dims_u16 = u16::try_from(dims).map_err(|_| Error::BadSchema)?;
            let gates_u8 = u8::try_from(gates).map_err(|_| Error::BadSchema)?;
            let spans_u8 = u8::try_from(spans).map_err(|_| Error::BadSchema)?;
            let geo_bool = match geo {
                0 => false,
                1 => true,
                _ => return Err(Error::BadSchema),
            };
            let schema = Schema::new(dims_u16, gates_u8, spans_u8, geo_bool)?;
            let h = s.engine_mut(engine)?.create_shard(schema)?;
            usize::try_from(h).map_err(|_| Error::TooManyShards)
        })();
        status(res)
    })
}

/// Drop a shard from `engine`.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_drop(engine: u32, shard: u32) -> i32 {
    with(|s| {
        status(
            s.engine_mut(engine)
                .and_then(|e| e.drop_shard(shard))
                .map(|()| 0),
        )
    })
}

/// Atomically replace `target` with `replacement` and drop `replacement`.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_swap(engine: u32, target: u32, replacement: u32) -> i32 {
    with(|s| {
        status(
            s.engine_mut(engine)
                .and_then(|e| e.swap_shard(target, replacement))
                .map(|()| 0),
        )
    })
}

/// Return the number of items in `shard`.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_len(engine: u32, shard: u32) -> i32 {
    with(|s| {
        status(
            s.engine(engine)
                .and_then(|e| e.shard(shard))
                .map(crate::shard::Shard::len),
        )
    })
}

/// Write `shard`'s 8-byte schema descriptor into the output buffer; returns `8`.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_schema(engine: u32, shard: u32) -> i32 {
    with(|s| {
        let FfiState {
            engines, output, ..
        } = s;
        let res = engines
            .get(engine)
            .ok_or(Error::UnknownEngine)
            .and_then(|e| e.shard(shard))
            .map(|sh| {
                output.clear();
                encode_schema(sh.schema(), output);
                output.len()
            });
        status(res)
    })
}

/// Replace `shard`'s contents with the `CMR2` batch in the input buffer.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_load(engine: u32, shard: u32) -> i32 {
    with(|s| {
        let FfiState { engines, input, .. } = s;
        let res = engines
            .get_mut(engine)
            .ok_or(Error::UnknownEngine)
            .and_then(|e| e.shard_mut(shard))
            .and_then(|sh| load_shard_wire(sh, input));
        status(res)
    })
}

/// Clear `shard` and reserve capacity for `reserve_n` items.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_reset(engine: u32, shard: u32, reserve_n: u32) -> i32 {
    with(|s| {
        let res = s
            .engine_mut(engine)
            .and_then(|e| e.shard_mut(shard))
            .and_then(|sh| {
                sh.clear();
                let n = usize::try_from(reserve_n).map_err(|_| Error::TooManyRecords)?;
                sh.reserve(n).map(|()| 0)
            });
        status(res)
    })
}

/// Append the `CMR2` batch in the input buffer to `shard`.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_extend(engine: u32, shard: u32) -> i32 {
    with(|s| {
        let FfiState { engines, input, .. } = s;
        let res = engines
            .get_mut(engine)
            .ok_or(Error::UnknownEngine)
            .and_then(|e| e.shard_mut(shard))
            .and_then(|sh| extend_shard_wire(sh, input));
        status(res)
    })
}

/// Upsert the `CMR2` batch in the input buffer into `shard`.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_upsert(engine: u32, shard: u32) -> i32 {
    with(|s| {
        let FfiState { engines, input, .. } = s;
        let res = engines
            .get_mut(engine)
            .ok_or(Error::UnknownEngine)
            .and_then(|e| e.shard_mut(shard))
            .and_then(|sh| upsert_shard_wire(sh, input));
        status(res)
    })
}

/// Remove the `n × 16` raw item ids in the input buffer from `shard`.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_remove(engine: u32, shard: u32) -> i32 {
    with(|s| {
        let FfiState { engines, input, .. } = s;
        let res = (|| {
            let ids = decode_id_slice(input)?;
            let sh = engines
                .get_mut(engine)
                .ok_or(Error::UnknownEngine)?
                .shard_mut(shard)?;
            Ok(sh.remove(ids))
        })();
        status(res)
    })
}

/// Fetch one record by its 16-byte id in the input buffer.
/// Returns `1` (writing the record body to `output`) if found, or `0` if absent.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_get(engine: u32, shard: u32) -> i32 {
    with(|s| {
        let FfiState {
            engines,
            input,
            output,
            ..
        } = s;
        output.clear();
        let res = (|| {
            if input.len() != ID_LEN {
                return Err(Error::BadLength);
            }
            let id = input.first_chunk::<ID_LEN>().ok_or(Error::BadLength)?;
            let sh = engines
                .get(engine)
                .ok_or(Error::UnknownEngine)?
                .shard(shard)?;
            if let Some(rec) = sh.get(id) {
                encode_record_body(sh.schema(), rec.as_ref(), output)?;
                Ok(1)
            } else {
                Ok(0)
            }
        })();
        status(res)
    })
}

/// Create an engine-managed exclusion set in `engine`; returns its handle.
#[unsafe(no_mangle)]
pub extern "C" fn cm_exclusions_create(engine: u32) -> i32 {
    with(|s| {
        status(
            s.engine_mut(engine)
                .and_then(Engine::create_exclusions)
                .and_then(|h| usize::try_from(h).map_err(|_| Error::TooManyExclusionSets)),
        )
    })
}

/// Drop an exclusion set from `engine`.
#[unsafe(no_mangle)]
pub extern "C" fn cm_exclusions_drop(engine: u32, excl: u32) -> i32 {
    with(|s| {
        status(
            s.engine_mut(engine)
                .and_then(|e| e.drop_exclusions(excl))
                .map(|()| 0),
        )
    })
}

/// Number of ids in `excl`.
#[unsafe(no_mangle)]
pub extern "C" fn cm_exclusions_len(engine: u32, excl: u32) -> i32 {
    with(|s| status(s.engine(engine).and_then(|e| e.exclusions_len(excl))))
}

/// Add `n × 16` raw ids in the input buffer to `excl`; returns the new set length.
#[unsafe(no_mangle)]
pub extern "C" fn cm_exclusions_add(engine: u32, excl: u32) -> i32 {
    with(|s| {
        let FfiState { engines, input, .. } = s;
        let res = (|| {
            let ids = decode_id_slice(input)?;
            engines
                .get_mut(engine)
                .ok_or(Error::UnknownEngine)?
                .exclusions_add(excl, ids)
        })();
        status(res)
    })
}

/// Remove `n × 16` raw ids in the input buffer from `excl`; returns how many were removed.
#[unsafe(no_mangle)]
pub extern "C" fn cm_exclusions_remove(engine: u32, excl: u32) -> i32 {
    with(|s| {
        let FfiState { engines, input, .. } = s;
        let res = (|| {
            let ids = decode_id_slice(input)?;
            engines
                .get_mut(engine)
                .ok_or(Error::UnknownEngine)?
                .exclusions_remove(excl, ids)
        })();
        status(res)
    })
}

/// Clear all ids in `excl`.
#[unsafe(no_mangle)]
pub extern "C" fn cm_exclusions_clear(engine: u32, excl: u32) -> i32 {
    with(|s| {
        status(
            s.engine_mut(engine)
                .and_then(|e| e.exclusions_clear(excl))
                .map(|()| 0),
        )
    })
}

/// Execute the `CMQ2` query in the input buffer; writes `n × 20`-byte hits to `output`
/// and returns `n`.
#[unsafe(no_mangle)]
pub extern "C" fn cm_search(engine: u32) -> i32 {
    with(|s| {
        let FfiState {
            engines,
            input,
            output,
            ..
        } = s;
        let res = engines
            .get(engine)
            .ok_or(Error::UnknownEngine)
            .and_then(|e| execute_query_wire::<false>(e, input));
        match res {
            Ok((hits, _)) => {
                encode_hits(&hits, output);
                status(Ok(hits.len()))
            }
            Err(err) => {
                output.clear();
                err.code()
            }
        }
    })
}

/// Execute the `CMQ2` query in the input buffer with counters; writes 32 bytes
/// of [`crate::SearchStats`] + `n × 20`-byte hits to `output` and returns `n`.
#[unsafe(no_mangle)]
pub extern "C" fn cm_search_stats(engine: u32) -> i32 {
    with(|s| {
        let FfiState {
            engines,
            input,
            output,
            ..
        } = s;
        let res = engines
            .get(engine)
            .ok_or(Error::UnknownEngine)
            .and_then(|e| execute_query_wire::<true>(e, input));
        match res {
            Ok((hits, stats)) => {
                encode_stats_and_hits(&stats, &hits, output);
                status(Ok(hits.len()))
            }
            Err(err) => {
                output.clear();
                err.code()
            }
        }
    })
}

/// Explain an item against a query. Input buffer holds `id` (16 bytes) followed
/// by a `CMQ2` query. Returns `1` (writing explanation bytes to `output`) if
/// found, or `0` if `id` is absent from `shard`.
#[unsafe(no_mangle)]
pub extern "C" fn cm_explain(engine: u32, shard: u32) -> i32 {
    with(|s| {
        let FfiState {
            engines,
            input,
            output,
            ..
        } = s;
        output.clear();
        let res = engines
            .get(engine)
            .ok_or(Error::UnknownEngine)
            .and_then(|e| explain_wire(e, shard, input));
        match res {
            Ok(Some(exp)) => {
                encode_explanation(&exp, output);
                1
            }
            Ok(None) => 0,
            Err(err) => err.code(),
        }
    })
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "concise unit assertions")]
mod tests {
    use super::*;
    use crate::engine::Query;
    use crate::schema::Record;
    use crate::wire::{encode_batch, encode_query};

    fn write_input(bytes: &[u8]) {
        let ptr = cm_input(u32::try_from(bytes.len()).unwrap());
        assert!(!ptr.is_null());
        #[expect(unsafe_code, reason = "copying test payload into cm_input buffer")]
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        }
    }

    fn read_output() -> Vec<u8> {
        let len = usize::try_from(cm_output_len()).unwrap();
        let ptr = cm_output_ptr();
        #[expect(unsafe_code, reason = "reading test output slice from cm_output_ptr")]
        unsafe { core::slice::from_raw_parts(ptr, len) }.to_vec()
    }

    #[test]
    fn ffi_lifecycle_search_get_and_explain() {
        assert_eq!(cm_abi_version(), 2);
        let eng = u32::try_from(cm_engine_create(123, 456)).unwrap();
        let sh = u32::try_from(cm_shard_create(eng, 32, 1, 2, 0)).unwrap();
        let schema = Schema::new(32, 1, 2, false).unwrap();

        let r1 = Record::for_schema(schema, [1; 16], vec![10; 32]);
        let r2 = Record::for_schema(schema, [2; 16], vec![20; 32]);
        let batch = encode_batch(schema, &[r1, r2]).unwrap();
        write_input(&batch);
        assert_eq!(cm_shard_load(eng, sh), 2);
        assert_eq!(cm_shard_len(eng, sh), 2);

        write_input(&[2; 16]);
        assert_eq!(cm_shard_get(eng, sh), 1);
        assert_eq!(read_output().len(), crate::wire::record_len(schema));

        let q = Query::new(schema, 5, vec![1; 32], vec![sh]);
        let q_bytes = encode_query(&q).unwrap();
        write_input(&q_bytes);
        assert_eq!(cm_search(eng), 2);
        assert_eq!(read_output().len(), 40);

        write_input(&q_bytes);
        assert_eq!(cm_search_stats(eng), 2);
        assert_eq!(read_output().len(), 32 + 40);

        let mut exp_in = Vec::from([1u8; 16]);
        exp_in.extend_from_slice(&q_bytes);
        write_input(&exp_in);
        assert_eq!(cm_explain(eng, sh), 1);

        assert_eq!(cm_engine_drop(eng), 0);
        assert_eq!(cm_engine_drop(eng), Error::UnknownEngine.code());
        cm_release_buffers();
    }
}
