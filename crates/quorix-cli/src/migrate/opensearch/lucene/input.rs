//! Reads the values of a Lucene file in order. Every length is checked against what is left of
//! the file before a buffer is made for it.

use std::collections::BTreeMap;
use std::io::Read;

/// The most one value (a name, a chunk, a document) may take.
pub const MAX_VALUE: u64 = 256 * 1024 * 1024;

const HEADER_MAGIC: i32 = 0x3fd7_6c17;

pub struct Input<R> {
    reader: R,
    left: u64,
    /// Named in every error.
    name: String,
}

/// The header of a file of an index.
pub struct Header {
    pub codec: String,
    pub version: i32,
    pub id: [u8; 16],
}

impl<R: Read> Input<R> {
    /// `length` is how many bytes the file has.
    pub fn new(name: impl Into<String>, reader: R, length: u64) -> Self {
        Self {
            reader,
            left: length,
            name: name.into(),
        }
    }

    /// What is left of the file in memory, for a reader that has to jump inside it.
    pub fn into_bytes(mut self) -> Result<std::io::Cursor<Vec<u8>>, String> {
        let left = self.left;
        Ok(std::io::Cursor::new(self.bytes(left)?))
    }

    pub fn left(&self) -> u64 {
        self.left
    }

    pub fn error(&self, why: impl std::fmt::Display) -> String {
        format!("{}: {why}", self.name)
    }

    fn fill(&mut self, buffer: &mut [u8]) -> Result<(), String> {
        let wanted = buffer.len() as u64;
        self.left = self
            .left
            .checked_sub(wanted)
            .ok_or_else(|| self.error("ends too early"))?;
        self.reader
            .read_exact(buffer)
            .map_err(|err| self.error(err))
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let mut out = [0; N];
        self.fill(&mut out)?;
        Ok(out)
    }

    pub fn byte(&mut self) -> Result<u8, String> {
        Ok(self.array::<1>()?[0])
    }

    pub fn short(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    pub fn int(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.array()?))
    }

    pub fn long(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.array()?))
    }

    pub fn be_int(&mut self) -> Result<i32, String> {
        Ok(i32::from_be_bytes(self.array()?))
    }

    pub fn be_long(&mut self) -> Result<i64, String> {
        Ok(i64::from_be_bytes(self.array()?))
    }

    pub fn vlong(&mut self) -> Result<u64, String> {
        let mut out = 0_u64;
        for shift in (0..64).step_by(7) {
            let byte = self.byte()?;
            out |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(out);
            }
        }
        Err(self.error("a number longer than 64 bits"))
    }

    pub fn vint(&mut self) -> Result<u32, String> {
        u32::try_from(self.vlong()?).map_err(|_| self.error("a number longer than 32 bits"))
    }

    /// A count of things that take at least `each` bytes of what is left.
    pub fn count(&mut self, count: u64, each: u64) -> Result<usize, String> {
        if count.saturating_mul(each) > self.left {
            return Err(self.error(format!("[{count}] entries do not fit the file")));
        }
        usize::try_from(count).map_err(|_| self.error("too many entries"))
    }

    pub fn bytes(&mut self, length: u64) -> Result<Vec<u8>, String> {
        if length > self.left.min(MAX_VALUE) {
            return Err(self.error(format!("a value of [{length}] bytes does not fit")));
        }
        let mut out = vec![0; usize::try_from(length).map_err(|_| self.error("too long"))?];
        self.fill(&mut out)?;
        Ok(out)
    }

    pub fn skip(&mut self, mut length: u64) -> Result<(), String> {
        let mut buffer = [0; 4096];
        while length > 0 {
            let step = length.min(buffer.len() as u64) as usize;
            self.fill(&mut buffer[..step])?;
            length -= step as u64;
        }
        Ok(())
    }

    pub fn string(&mut self) -> Result<String, String> {
        let length = self.vint()?;
        String::from_utf8(self.bytes(u64::from(length))?).map_err(|_| self.error("not UTF-8"))
    }

    pub fn strings(&mut self) -> Result<Vec<String>, String> {
        let count = u64::from(self.vint()?);
        let count = self.count(count, 1)?;
        (0..count).map(|_| self.string()).collect()
    }

    pub fn map(&mut self) -> Result<BTreeMap<String, String>, String> {
        let count = u64::from(self.vint()?);
        let count = self.count(count, 2)?;
        (0..count)
            .map(|_| Ok((self.string()?, self.string()?)))
            .collect()
    }

    /// The header up to the codec name and version, which every file of Lucene starts with.
    pub fn codec_header(&mut self) -> Result<(String, i32), String> {
        if self.be_int()? != HEADER_MAGIC {
            return Err(self.error("not a file of Lucene"));
        }
        let codec = self.string()?;
        Ok((codec, self.be_int()?))
    }

    /// The header of a file of an index: also the id of its segment and a suffix.
    pub fn index_header(&mut self) -> Result<Header, String> {
        let (codec, version) = self.codec_header()?;
        let id = self.array()?;
        let suffix = self.byte()?;
        self.skip(u64::from(suffix))?;
        Ok(Header { codec, version, id })
    }

    /// An index header of the codec `codec` with a version from `versions`.
    pub fn expect_header(
        &mut self,
        codec: &str,
        versions: std::ops::RangeInclusive<i32>,
    ) -> Result<Header, String> {
        let header = self.index_header()?;
        if header.codec != codec || !versions.contains(&header.version) {
            return Err(self.error(format!(
                "a file of [{}] version {}, which is not read",
                header.codec, header.version
            )));
        }
        Ok(header)
    }
}
