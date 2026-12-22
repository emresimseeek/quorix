//! Shared zstd decompression for stored-field fetches.
//!
//! Digesting a dictionary is the expensive part of a dictionary decompression, so it is done
//! once per segment: each reader owns an `Arc<PreparedDict>` (zstd's `DDict`, immutable and
//! `Send + Sync`), built lazily by the first fetch that needs it. Fetches pair that digested
//! dictionary with a plain `DCtx` and an output buffer that live in a per-thread slot, so
//!
//! - no per-fetch or per-block context or buffer allocation happens once a thread is warm,
//! - no per-thread dictionary copy or LRU exists (no thrash with many dictionaries), and
//! - nothing is shared between threads (no lock).
//!
//! A context that returned an error is dropped instead of being kept. An output buffer that
//! grew beyond [`MAX_RETAINED_OUT_BYTES`] is released when the fetch ends.
//!
//! Strictly safe Rust.

use std::cell::RefCell;
use std::io;
use std::sync::{Arc, OnceLock};

use zstd::dict::DecoderDictionary;
use zstd::zstd_safe::DCtx;

/// Largest output buffer a thread keeps between fetches.
pub(crate) const MAX_RETAINED_OUT_BYTES: usize = 1024 * 1024;

/// A digested decompression dictionary shared by every fetch on one reader.
pub(crate) type PreparedDict = Arc<DecoderDictionary<'static>>;

/// Digests `dict_bytes` once (copying them into the zstd dictionary object).
pub(crate) fn prepare_dict(dict_bytes: &[u8]) -> io::Result<PreparedDict> {
    DecoderDictionary::try_copy(dict_bytes).map(Arc::new)
}

/// A dictionary digested on first use, exactly once, and shared by every fetch afterwards.
///
/// The raw dictionary bytes stay with the owner; [`Self::get`] receives them and digests them
/// only when no fetch has done so yet.
pub(crate) struct LazyDict {
    cell: OnceLock<Result<PreparedDict, String>>,
}

impl LazyDict {
    pub(crate) const fn new() -> Self {
        Self {
            cell: OnceLock::new(),
        }
    }

    /// Returns the digested dictionary, digesting `dict_bytes` on the first call.
    pub(crate) fn get(&self, dict_bytes: &[u8]) -> Result<&PreparedDict, String> {
        self.cell
            .get_or_init(|| prepare_dict(dict_bytes).map_err(|err| err.to_string()))
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Heap bytes held by the digested dictionary (`0` until the first fetch built it).
    pub(crate) fn resident_bytes(&self) -> usize {
        match self.cell.get() {
            Some(Ok(dict)) => dict.as_ddict().sizeof(),
            _ => 0,
        }
    }
}

/// Decompression context and output buffer owned by one thread.
struct Scratch {
    ctx: DCtx<'static>,
    out: Vec<u8>,
}

thread_local! {
    static THREAD_SCRATCH: RefCell<Option<Scratch>> = const { RefCell::new(None) };
}

/// One decompression context held for a whole fetch (every block of one request on this
/// thread). The thread's slot is touched once on first use and once on drop.
///
/// A context that returned an error is discarded instead of being kept; the next block then
/// takes a fresh one.
pub(crate) struct FetchCtx {
    scratch: Option<Scratch>,
}

impl FetchCtx {
    pub(crate) const fn new() -> Self {
        Self { scratch: None }
    }

    fn take_scratch() -> Scratch {
        THREAD_SCRATCH
            .try_with(|slot| slot.borrow_mut().take())
            .ok()
            .flatten()
            .unwrap_or_else(|| Scratch {
                ctx: DCtx::create(),
                out: Vec::new(),
            })
    }

    fn run(
        &mut self,
        compressed: &[u8],
        capacity: usize,
        f: impl FnOnce(&mut DCtx<'static>, &mut Vec<u8>, &[u8]) -> Result<usize, usize>,
    ) -> io::Result<&[u8]> {
        let scratch = self.scratch.get_or_insert_with(Self::take_scratch);
        scratch.out.clear();
        scratch.out.reserve(capacity);
        if let Err(code) = f(&mut scratch.ctx, &mut scratch.out, compressed) {
            self.scratch = None;
            return Err(io::Error::other(zstd::zstd_safe::get_error_name(code)));
        }
        Ok(self
            .scratch
            .as_ref()
            .map_or(&[][..], |scratch| scratch.out.as_slice()))
    }

    /// Decompresses one zstd frame without a dictionary; the result is valid until the next call.
    pub(crate) fn decompress_plain(
        &mut self,
        compressed: &[u8],
        capacity: usize,
    ) -> io::Result<&[u8]> {
        self.run(compressed, capacity, |ctx, out, src| {
            ctx.decompress(out, src)
        })
    }

    /// Decompresses one zstd frame with a prepared dictionary; the result is valid until the
    /// next call.
    pub(crate) fn decompress_with_dict(
        &mut self,
        dict: &PreparedDict,
        compressed: &[u8],
        capacity: usize,
    ) -> io::Result<&[u8]> {
        self.run(compressed, capacity, |ctx, out, src| {
            ctx.decompress_using_ddict(out, src, dict.as_ddict())
        })
    }
}

impl Drop for FetchCtx {
    fn drop(&mut self) {
        if let Some(mut scratch) = self.scratch.take() {
            if scratch.out.capacity() > MAX_RETAINED_OUT_BYTES {
                scratch.out = Vec::new();
            }
            // The slot is gone during thread teardown; the context is then simply dropped.
            let _ = THREAD_SCRATCH.try_with(|slot| *slot.borrow_mut() = Some(scratch));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dict_of(seed: u8) -> Vec<u8> {
        (0..4096_u32)
            .map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed))
            .collect()
    }

    #[test]
    fn plain_context_is_reused_and_recovers_from_errors() {
        let data: Vec<u8> = (0..10_000_u32).map(|i| (i % 251) as u8).collect();
        let packed = zstd::bulk::compress(&data, 3).expect("compress");
        let mut ctx = FetchCtx::new();
        for _ in 0..3 {
            assert_eq!(
                ctx.decompress_plain(&packed, data.len()).expect("plain"),
                data
            );
        }
        assert!(ctx.decompress_plain(b"not a zstd frame", 64).is_err());
        assert_eq!(
            ctx.decompress_plain(&packed, data.len())
                .expect("after error"),
            data
        );
    }

    #[test]
    fn many_prepared_dicts_stay_correct() {
        let data: Vec<u8> = (0..8_000_u32).map(|i| (i % 97) as u8).collect();
        let dicts: Vec<Vec<u8>> = (0..10_u8).map(dict_of).collect();
        let prepared: Vec<PreparedDict> = dicts
            .iter()
            .map(|d| prepare_dict(d).expect("dict"))
            .collect();
        let packed: Vec<Vec<u8>> = dicts
            .iter()
            .map(|d| {
                zstd::bulk::Compressor::with_dictionary(3, d)
                    .expect("compressor")
                    .compress(&data)
                    .expect("compress")
            })
            .collect();
        let mut ctx = FetchCtx::new();
        for _ in 0..2 {
            for (dict, frame) in prepared.iter().zip(&packed) {
                assert_eq!(
                    ctx.decompress_with_dict(dict, frame, data.len())
                        .expect("dict"),
                    data
                );
            }
        }
        // Raw-content dictionaries carry no id, so a mismatch is not always an error; it must
        // never yield the original bytes. The payload is the dictionary itself, so the frame
        // is one long match into it and another dictionary cannot reproduce it.
        let payload = dicts[1].clone();
        let frame = zstd::bulk::Compressor::with_dictionary(3, &dicts[1])
            .expect("compressor")
            .compress(&payload)
            .expect("compress");
        assert_eq!(
            ctx.decompress_with_dict(&prepared[1], &frame, payload.len())
                .expect("matching dict"),
            payload
        );
        let mismatched = ctx.decompress_with_dict(&prepared[0], &frame, payload.len());
        assert!(mismatched.map_or(true, |bytes| bytes != payload));
        assert_eq!(
            ctx.decompress_with_dict(&prepared[0], &packed[0], data.len())
                .expect("after error"),
            data
        );
    }

    #[test]
    fn context_used_with_a_dictionary_then_decodes_a_plain_frame() {
        let data: Vec<u8> = (0..12_000_u32).map(|i| (i % 89) as u8).collect();
        let dict = dict_of(3);
        let prepared = prepare_dict(&dict).expect("dict");
        let with_dict = zstd::bulk::Compressor::with_dictionary(3, &dict)
            .expect("compressor")
            .compress(&data)
            .expect("compress dict frame");
        let plain = zstd::bulk::compress(&data, 3).expect("compress plain frame");

        // The very same context alternates between dictionary and plain frames.
        let mut ctx = FetchCtx::new();
        for _ in 0..3 {
            assert_eq!(
                ctx.decompress_with_dict(&prepared, &with_dict, data.len())
                    .expect("dict frame"),
                data
            );
            assert_eq!(
                ctx.decompress_plain(&plain, data.len())
                    .expect("plain frame"),
                data
            );
        }
    }

    #[test]
    fn lazy_dict_digests_once_and_reports_its_size() {
        let dict = dict_of(5);
        let lazy = LazyDict::new();
        assert_eq!(lazy.resident_bytes(), 0);
        let first = Arc::as_ptr(lazy.get(&dict).expect("digest"));
        let second = Arc::as_ptr(lazy.get(&dict).expect("cached"));
        assert_eq!(first, second);
        assert!(lazy.resident_bytes() > 0);
    }

    #[test]
    fn thread_slot_hands_the_context_to_the_next_fetch_and_bounds_the_buffer() {
        let small: Vec<u8> = (0..4_000_u32).map(|i| (i % 31) as u8).collect();
        let small_frame = zstd::bulk::compress(&small, 3).expect("compress");
        let big: Vec<u8> = (0..(MAX_RETAINED_OUT_BYTES as u32 + 4096))
            .map(|i| (i % 253) as u8)
            .collect();
        let big_frame = zstd::bulk::compress(&big, 3).expect("compress");
        std::thread::spawn(move || {
            {
                let mut ctx = FetchCtx::new();
                assert_eq!(
                    ctx.decompress_plain(&small_frame, small.len())
                        .expect("small"),
                    small
                );
            }
            let retained = THREAD_SCRATCH
                .with(|slot| slot.borrow().as_ref().map(|scratch| scratch.out.capacity()));
            assert!(retained.is_some_and(|cap| cap >= small.len()));
            {
                let mut ctx = FetchCtx::new();
                assert_eq!(
                    ctx.decompress_plain(&big_frame, big.len()).expect("big"),
                    big
                );
            }
            let retained = THREAD_SCRATCH
                .with(|slot| slot.borrow().as_ref().map(|scratch| scratch.out.capacity()));
            assert_eq!(retained, Some(0));
        })
        .join()
        .expect("thread");
    }
}
