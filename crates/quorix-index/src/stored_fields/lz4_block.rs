//! LZ4 block decompression into a reusable per-thread buffer.
//!
//! A stored-fields fetch decompresses a handful of small blocks and only reads a few documents
//! out of each one. Taking one buffer per fetch (kept on the thread between fetches) avoids an
//! allocation and a zero fill per block: the buffer is only zero filled when it has to grow.
//!
//! Strictly safe Rust.

use std::cell::Cell;
use std::fmt;

/// Largest buffer capacity kept on a thread between fetches (`1 MiB`); larger buffers, which only
/// occur for oversized documents, are freed instead.
const SCRATCH_RETAIN_BYTES: usize = 1024 * 1024;

thread_local! {
    static SCRATCH: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

/// Failure of one LZ4 block decompression.
#[derive(Debug)]
pub(crate) enum Lz4DecodeError {
    /// The LZ4 stream is malformed or reaches outside the output or the dictionary.
    Malformed(String),
    /// The stream decoded to a length different from the one recorded in the block index.
    LengthMismatch {
        /// Length recorded in the block index.
        expected: usize,
        /// Length the stream decoded to.
        actual: usize,
    },
}

impl fmt::Display for Lz4DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(reason) => f.write_str(reason),
            Self::LengthMismatch { expected, actual } => {
                write!(f, "decoded {actual} bytes, expected {expected}")
            }
        }
    }
}

/// The per-thread decompression buffer, held for the duration of one fetch.
pub(crate) struct Lz4Scratch {
    buf: Vec<u8>,
}

impl Lz4Scratch {
    /// Takes this thread's buffer (empty on first use).
    pub(crate) fn take() -> Self {
        Self {
            buf: SCRATCH.try_with(Cell::take).unwrap_or_default(),
        }
    }

    /// Decompresses `compressed` into the buffer and returns exactly `expected_len` bytes.
    ///
    /// `dict` is the shared dictionary of a [`StoredCompressionCodec::Lz4Dict`] section and
    /// `None` for plain LZ4 blocks.
    ///
    /// [`StoredCompressionCodec::Lz4Dict`]: crate::stored_fields::StoredCompressionCodec::Lz4Dict
    pub(crate) fn decompress(
        &mut self,
        compressed: &[u8],
        expected_len: usize,
        dict: Option<&[u8]>,
    ) -> Result<&[u8], Lz4DecodeError> {
        if self.buf.len() < expected_len {
            self.buf.resize(expected_len, 0);
        }
        let out = &mut self.buf[..expected_len];
        let result = match dict {
            Some(dict) => lz4_flex::block::decompress_into_with_dict(compressed, out, dict),
            None => lz4_flex::block::decompress_into(compressed, out),
        };
        let written = result.map_err(|err| Lz4DecodeError::Malformed(err.to_string()))?;
        if written != expected_len {
            return Err(Lz4DecodeError::LengthMismatch {
                expected: expected_len,
                actual: written,
            });
        }
        Ok(&self.buf[..expected_len])
    }
}

impl Drop for Lz4Scratch {
    fn drop(&mut self) {
        if self.buf.capacity() <= SCRATCH_RETAIN_BYTES {
            let buf = std::mem::take(&mut self.buf);
            let _ = SCRATCH.try_with(|cell| cell.set(buf));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| b"{\"user\":\"alice\",\"n\":"[i % 19])
            .collect()
    }

    #[test]
    fn plain_block_round_trips_and_reuses_the_buffer() {
        let raw = sample(5000);
        let compressed = lz4_flex::block::compress(&raw);
        let mut scratch = Lz4Scratch::take();
        assert_eq!(
            scratch.decompress(&compressed, raw.len(), None).unwrap(),
            raw
        );
        let small = sample(100);
        let small_compressed = lz4_flex::block::compress(&small);
        assert_eq!(
            scratch
                .decompress(&small_compressed, small.len(), None)
                .unwrap(),
            small
        );
        assert!(scratch.buf.len() >= raw.len());
    }

    #[test]
    fn dictionary_block_needs_the_dictionary() {
        let dict = sample(4096);
        let raw = sample(3000);
        let compressed = lz4_flex::block::compress_with_dict(&raw, &dict);
        let mut scratch = Lz4Scratch::take();
        assert_eq!(
            scratch
                .decompress(&compressed, raw.len(), Some(&dict))
                .unwrap(),
            raw
        );
        let other = vec![0xAAu8; 4096];
        let wrong = scratch.decompress(&compressed, raw.len(), Some(&other));
        assert!(wrong.is_err() || wrong.unwrap() != raw);
    }

    #[test]
    fn wrong_expected_length_is_reported() {
        let raw = sample(1000);
        let compressed = lz4_flex::block::compress(&raw);
        let mut scratch = Lz4Scratch::take();
        assert!(
            scratch
                .decompress(&compressed, raw.len() + 10, None)
                .is_err()
        );
        assert!(
            scratch
                .decompress(&compressed, raw.len() - 10, None)
                .is_err()
        );
    }

    #[test]
    fn corrupt_stream_is_an_error() {
        let mut scratch = Lz4Scratch::take();
        assert!(scratch.decompress(&[0xF0, 0xFF, 0xFF], 64, None).is_err());
    }
}
