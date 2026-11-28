//! The WebAssembly C ABI.
//!
//! Memory ownership stays inside Rust. JavaScript asks for the engine-owned
//! input buffer (`cm_input`), writes bytes into it, then calls an operation
//! that reads it; results land in the engine-owned output buffer
//! (`cm_output_ptr` / `cm_output_len`). JavaScript never allocates or frees
//! Rust memory, so it can't leak or double-free it. A pointer from `cm_input`
//! is valid until the next `cm_input` or `cm_release_buffers` call.
//!
//! Every export takes and returns plain integers. Status codes: `>= 0` is
//! success (a count or handle); `< 0` is `-(Error as i32)`.

// `#[unsafe(no_mangle)]` is the only unsafe item here: no raw pointer is ever
// dereferenced in this module.
#![allow(unsafe_code)]

use std::cell::RefCell;

use crate::Error;
use crate::engine::{Engine, encode_hits};

/// ABI version; bump on any incompatible change to the exports or wire formats.
const ABI_VERSION: u32 = 1;
/// Largest input accepted in one call.
const MAX_INPUT: usize = 256 << 20;

#[derive(Default)]
struct State {
    engine: Engine,
    input: Vec<u8>,
    output: Vec<u8>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    STATE.with_borrow_mut(f)
}

fn status(result: Result<usize, Error>) -> i32 {
    match result {
        Ok(n) => i32::try_from(n).unwrap_or(i32::MAX),
        Err(e) => e.code(),
    }
}

/// The ABI version this module speaks.
#[unsafe(no_mangle)]
pub extern "C" fn cm_abi_version() -> u32 {
    ABI_VERSION
}

/// Vector lanes in this build (32, 64, 128 or 256).
#[unsafe(no_mangle)]
pub extern "C" fn cm_dims() -> u32 {
    u32::try_from(crate::record::DIMS).unwrap_or(0)
}

/// Size the input buffer to `len` zeroed bytes and return where to write
/// them, or null if `len` is above the limit.
///
/// Zero-filling via `resize` avoids `unsafe { set_len }` so the crate keeps
/// `unsafe_code = "deny"` everywhere outside SIMD loads and FFI exports.
#[unsafe(no_mangle)]
pub extern "C" fn cm_input(len: u32) -> *mut u8 {
    with(|s| match usize::try_from(len) {
        Ok(len) if len <= MAX_INPUT => {
            s.input.clear();
            s.input.resize(len, 0);
            s.input.as_mut_ptr()
        }
        _ => core::ptr::null_mut(),
    })
}

/// Free the input and output buffers' memory (e.g. after a large load).
#[unsafe(no_mangle)]
pub extern "C" fn cm_release_buffers() {
    with(|s| {
        s.input = Vec::new();
        s.output = Vec::new();
    });
}

/// Create an empty shard; returns its handle.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_create() -> i32 {
    with(|s| {
        status(
            s.engine
                .create_shard()
                .and_then(|h| usize::try_from(h).map_err(|_| Error::TooManyShards)),
        )
    })
}

/// Drop a shard.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_drop(handle: u32) -> i32 {
    with(|s| status(s.engine.drop_shard(handle).map(|()| 0)))
}

/// Items in a shard.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_len(handle: u32) -> i32 {
    with(|s| status(s.engine.shard(handle).map(crate::shard::Shard::len)))
}

/// Replace a shard's contents with the records in the input buffer.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_load(handle: u32) -> i32 {
    with(|s| {
        let State { engine, input, .. } = s;
        status(engine.shard_mut(handle).and_then(|shard| shard.load(input)))
    })
}

/// Empty a shard and reserve room for `n` items (start of a chunked load).
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_reset(handle: u32, n: u32) -> i32 {
    with(|s| {
        status(s.engine.shard_mut(handle).and_then(|shard| {
            shard.clear();
            let n = usize::try_from(n).map_err(|_| Error::TooManyRecords)?;
            shard.reserve(n).map(|()| 0)
        }))
    })
}

/// Append the records in the input buffer (items must not be held yet).
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_extend(handle: u32) -> i32 {
    with(|s| {
        let State { engine, input, .. } = s;
        status(
            engine
                .shard_mut(handle)
                .and_then(|shard| shard.extend(input)),
        )
    })
}

/// Insert or replace the records in the input buffer.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_upsert(handle: u32) -> i32 {
    with(|s| {
        let State { engine, input, .. } = s;
        status(
            engine
                .shard_mut(handle)
                .and_then(|shard| shard.upsert(input)),
        )
    })
}

/// Remove the item ids in the input buffer.
#[unsafe(no_mangle)]
pub extern "C" fn cm_shard_remove(handle: u32) -> i32 {
    with(|s| {
        let State { engine, input, .. } = s;
        status(
            engine
                .shard_mut(handle)
                .and_then(|shard| shard.remove(input)),
        )
    })
}

/// Run the search request in the input buffer; the hits go to the output
/// buffer. Returns the number of hits.
#[unsafe(no_mangle)]
pub extern "C" fn cm_search() -> i32 {
    with(|s| {
        let State {
            engine,
            input,
            output,
        } = s;
        match engine.search(input) {
            Ok(hits) => {
                encode_hits(&hits, output);
                status(Ok(hits.len()))
            }
            Err(e) => {
                output.clear();
                e.code()
            }
        }
    })
}

/// Where the last search's hits start.
#[unsafe(no_mangle)]
pub extern "C" fn cm_output_ptr() -> *const u8 {
    with(|s| s.output.as_ptr())
}

/// Length in bytes of the last search's hits.
#[unsafe(no_mangle)]
pub extern "C" fn cm_output_len() -> u32 {
    with(|s| u32::try_from(s.output.len()).unwrap_or(0))
}
