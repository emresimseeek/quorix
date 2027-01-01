//! Field infos (`.fnm`) and stored fields (`.fdm`, `.fdt`).

use std::io::Read;

use super::input::{Input, MAX_VALUE};

/// One field of a segment.
#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub number: i32,
    pub soft_deletes: bool,
    /// Its doc values have a skip index, which stands before their entry.
    pub skip_index: bool,
    /// Suffix of the files of its doc values, as `Lucene90_0`.
    pub doc_values_suffix: Option<String>,
}

pub fn infos<R: Read>(input: &mut Input<R>) -> Result<Vec<Field>, String> {
    let version = input.expect_header("Lucene94FieldInfos", 0..=2)?.version;
    let count = u64::from(input.vint()?);
    let count = input.count(count, 12)?;
    let mut fields = Vec::with_capacity(count);
    for _ in 0..count {
        let name = input.string()?;
        let number = i32::try_from(input.vint()?).map_err(|_| input.error("field number"))?;
        let bits = input.byte()?;
        input.byte()?; // index options
        input.byte()?; // doc values type
        let skip_index = version >= 2 && input.byte()? != 0;
        input.long()?; // generation of the doc values
        let attributes = input.map()?;
        let points = input.vint()?;
        if points != 0 {
            input.vint()?;
            input.vint()?;
        }
        input.vint()?; // vector dimension
        input.byte()?; // vector encoding
        input.byte()?; // vector similarity
        let suffix = attributes
            .get("PerFieldDocValuesFormat.format")
            .zip(attributes.get("PerFieldDocValuesFormat.suffix"))
            .map(|(format, suffix)| format!("{format}_{suffix}"));
        fields.push(Field {
            name,
            number,
            soft_deletes: bits & 0x08 != 0,
            skip_index,
            doc_values_suffix: suffix,
        });
    }
    Ok(fields)
}

/// How the chunks of the stored fields are compressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    Lz4,
    Deflate,
    /// `index.codec: zstd` of OpenSearch's custom codecs, with a dictionary per chunk.
    Zstd,
    /// `index.codec: zstd_no_dict`.
    ZstdNoDictionary,
}

/// A stored value that the import needs; the others are passed over.
#[derive(Debug, Default)]
pub struct Document {
    pub id: Option<Vec<u8>>,
    pub source: Option<Vec<u8>>,
    pub routing: Option<String>,
}

/// The numbers of the three stored fields the import needs.
#[derive(Debug, Clone, Copy, Default)]
pub struct Wanted {
    pub id: Option<i32>,
    pub source: Option<i32>,
    pub routing: Option<i32>,
}

/// The largest chunk of a `.fdm`: it is the size of one slice of a large document.
pub fn chunk_size<R: Read>(input: &mut Input<R>) -> Result<u32, String> {
    input.expect_header("Lucene90FieldsIndexMeta", 0..=1)?;
    input.vint()
}

/// The stored fields of a segment, one document after the other.
pub struct Documents<R> {
    input: Input<R>,
    compression: Compression,
    chunk_size: u64,
    left: u32,
    /// The documents of the chunk at hand: the next one is last.
    chunk: Vec<Document>,
}

impl<R: Read> Documents<R> {
    pub fn new(mut input: Input<R>, chunk_size: u32, documents: u32) -> Result<Self, String> {
        let header = input.index_header()?;
        let compression = match header.codec.as_str() {
            "Lucene90StoredFieldsFastData" => Compression::Lz4,
            "Lucene90StoredFieldsHighData" => Compression::Deflate,
            "CustomStoredFieldsZstd" => Compression::Zstd,
            "CustomStoredFieldsZstdNoDict" => Compression::ZstdNoDictionary,
            other => {
                return Err(input.error(format!("stored fields of [{other}], which are not read")));
            }
        };
        Ok(Self {
            input,
            compression,
            chunk_size: u64::from(chunk_size).max(1),
            left: documents,
            chunk: Vec::new(),
        })
    }

    pub fn next(&mut self, wanted: Wanted) -> Result<Option<Document>, String> {
        if self.chunk.is_empty() {
            if self.left == 0 {
                return Ok(None);
            }
            self.read_chunk(wanted)?;
        }
        Ok(self.chunk.pop())
    }

    /// `count` numbers in the packed form of the stored fields.
    fn numbers(&mut self, count: usize) -> Result<Vec<u64>, String> {
        let bits = self.input.byte()?;
        if bits == 0 {
            let all = u64::from(self.input.vint()?);
            return Ok(vec![all; count]);
        }
        let width = match bits {
            8 | 16 | 32 => u32::from(bits),
            other => return Err(self.input.error(format!("numbers of {other} bits"))),
        };
        let mut out = vec![0_u64; count];
        let mut done = 0;
        // Full blocks of 128 are interleaved over 64 bit words.
        while count - done >= 128 {
            let words = 2 * width as usize;
            let per_word = (64 / width) as usize;
            for i in 0..words {
                let word = self.input.long()? as u64;
                for lane in 0..per_word {
                    let shift = 64 - width * (lane as u32 + 1);
                    out[done + lane * words + i] = (word >> shift) & (u64::MAX >> (64 - width));
                }
            }
            done += 128;
        }
        for slot in &mut out[done..] {
            *slot = match width {
                8 => u64::from(self.input.byte()?),
                16 => u64::from(self.input.short()?),
                _ => u64::from(self.input.int()? as u32),
            };
        }
        Ok(out)
    }

    fn read_chunk(&mut self, wanted: Wanted) -> Result<(), String> {
        self.input.vint()?; // first document
        let token = self.input.vint()?;
        let documents = token >> 2;
        if documents == 0 || documents > self.left || documents > 1 << 20 {
            return Err(self
                .input
                .error(format!("a chunk of {documents} documents")));
        }
        let count = documents as usize;
        let (fields, lengths) = if count == 1 {
            (
                vec![u64::from(self.input.vint()?)],
                vec![u64::from(self.input.vint()?)],
            )
        } else {
            (self.numbers(count)?, self.numbers(count)?)
        };
        let total = lengths
            .iter()
            .try_fold(0_u64, |sum, length| sum.checked_add(*length))
            .filter(|total| *total <= MAX_VALUE)
            .ok_or_else(|| self.input.error("a chunk that is too large"))?;
        let mut data = Vec::new();
        if token & 1 == 0 {
            self.decompress(total, &mut data)?;
        } else {
            // A chunk with a large document is compressed in slices of the chunk size.
            while (data.len() as u64) < total {
                let slice = (total - data.len() as u64).min(self.chunk_size);
                self.decompress(slice, &mut data)?;
            }
        }
        let mut at = 0;
        let mut chunk = Vec::with_capacity(count);
        for (fields, length) in fields.into_iter().zip(lengths) {
            let end = at + length as usize;
            let bytes = data
                .get(at..end)
                .ok_or_else(|| self.input.error("a document past the end of its chunk"))?;
            chunk.push(document(bytes, fields, wanted).map_err(|why| self.input.error(why))?);
            at = end;
        }
        chunk.reverse();
        self.left -= documents;
        self.chunk = chunk;
        Ok(())
    }

    /// Appends `length` bytes of one compressed unit to `out`: a dictionary and then blocks that
    /// are compressed against it.
    fn decompress(&mut self, length: u64, out: &mut Vec<u8>) -> Result<(), String> {
        if length == 0 {
            return Ok(());
        }
        let length = length as usize;
        let dictionary_length = match self.compression {
            Compression::ZstdNoDictionary => 0,
            _ => self.input.vint()? as usize,
        };
        let block_length = self.input.vint()? as usize;
        if dictionary_length > length || block_length == 0 || block_length as u64 > MAX_VALUE {
            return Err(self.input.error("sizes of a compressed chunk"));
        }
        let blocks = (length - dictionary_length).div_ceil(block_length);
        match self.compression {
            Compression::Lz4 => {
                let first = u64::from(self.input.vint()?);
                let sizes = (0..self.input.count(blocks as u64, 1)?)
                    .map(|_| self.input.vint())
                    .collect::<Result<Vec<_>, _>>()?;
                let packed = self.input.bytes(first)?;
                let dictionary = if dictionary_length == 0 {
                    Vec::new()
                } else {
                    lz4_flex::block::decompress(&packed, dictionary_length)
                        .map_err(|err| self.input.error(err))?
                };
                if dictionary.len() != dictionary_length {
                    return Err(self.input.error("a dictionary of another length"));
                }
                out.extend_from_slice(&dictionary);
                let mut done = dictionary_length;
                for size in sizes {
                    let want = block_length.min(length - done);
                    let packed = self.input.bytes(u64::from(size))?;
                    let block = lz4_flex::block::decompress_with_dict(&packed, want, &dictionary)
                        .map_err(|err| self.input.error(err))?;
                    if block.len() != want {
                        return Err(self.input.error("a block of another length"));
                    }
                    out.extend_from_slice(&block);
                    done += want;
                }
            }
            Compression::Zstd | Compression::ZstdNoDictionary => {
                let dictionary = match self.compression {
                    Compression::Zstd => self.unzstd(dictionary_length, &[])?,
                    _ => Vec::new(),
                };
                out.extend_from_slice(&dictionary);
                let mut done = dictionary_length;
                for _ in 0..blocks {
                    let want = block_length.min(length - done);
                    let block = self.unzstd(want, &dictionary)?;
                    out.extend_from_slice(&block);
                    done += want;
                }
            }
            Compression::Deflate => {
                let dictionary = self.inflate(dictionary_length, &[])?;
                out.extend_from_slice(&dictionary);
                let mut done = dictionary_length;
                for _ in 0..blocks {
                    let want = block_length.min(length - done);
                    let block = self.inflate(want, &dictionary)?;
                    out.extend_from_slice(&block);
                    done += want;
                }
            }
        }
        Ok(())
    }

    /// One zstd frame of `length` bytes, compressed against `dictionary`.
    fn unzstd(&mut self, length: usize, dictionary: &[u8]) -> Result<Vec<u8>, String> {
        let packed_length = u64::from(self.input.vint()?);
        if packed_length == 0 && length == 0 {
            return Ok(Vec::new());
        }
        let packed = self.input.bytes(packed_length)?;
        let block = zstd::bulk::Decompressor::with_dictionary(dictionary)
            .and_then(|mut decoder| decoder.decompress(&packed, length))
            .map_err(|err| self.input.error(err))?;
        if block.len() != length {
            return Err(self.input.error("a block of another length"));
        }
        Ok(block)
    }

    /// One raw deflate stream of `length` bytes that may point back into `dictionary`.
    fn inflate(&mut self, length: usize, dictionary: &[u8]) -> Result<Vec<u8>, String> {
        let packed_length = u64::from(self.input.vint()?);
        if packed_length == 0 {
            return if length == 0 {
                Ok(Vec::new())
            } else {
                Err(self.input.error("an empty block"))
            };
        }
        // The dictionary goes before the stream as stored blocks, which puts it into the
        // window of the decoder.
        let mut stream = Vec::new();
        for part in dictionary.chunks(usize::from(u16::MAX)) {
            let size = part.len() as u16;
            stream.push(0);
            stream.extend_from_slice(&size.to_le_bytes());
            stream.extend_from_slice(&(!size).to_le_bytes());
            stream.extend_from_slice(part);
        }
        stream.extend_from_slice(&self.input.bytes(packed_length)?);
        let total = dictionary.len() + length;
        let mut out = Vec::new();
        flate2::read::DeflateDecoder::new(stream.as_slice())
            .take(total as u64 + 1)
            .read_to_end(&mut out)
            .map_err(|err| self.input.error(err))?;
        if out.len() != total {
            return Err(self.input.error("a block of another length"));
        }
        out.drain(..dictionary.len());
        Ok(out)
    }
}

/// Picks the wanted values out of the stored form of one document.
fn document(bytes: &[u8], fields: u64, wanted: Wanted) -> Result<Document, String> {
    let mut input = Input::new("document", bytes, bytes.len() as u64);
    let mut out = Document::default();
    for _ in 0..fields {
        let head = input.vlong()?;
        let field = i32::try_from(head >> 3).map_err(|_| input.error("field number"))?;
        match head & 7 {
            // A string or bytes.
            0 | 1 => {
                let length = u64::from(input.vint()?);
                if Some(field) == wanted.id {
                    out.id = Some(input.bytes(length)?);
                } else if Some(field) == wanted.source {
                    out.source = Some(input.bytes(length)?);
                } else if Some(field) == wanted.routing {
                    out.routing = Some(
                        String::from_utf8(input.bytes(length)?)
                            .map_err(|_| input.error("routing that is not UTF-8"))?,
                    );
                } else {
                    input.skip(length)?;
                }
            }
            // A number. None of the wanted fields is one, and each form says its own length.
            2 => {
                input.vlong()?;
            }
            3 => {
                let first = input.byte()?;
                if first == 0xff {
                    input.skip(4)?;
                } else if first & 0x80 == 0 {
                    input.skip(3)?;
                }
            }
            4 => {
                let first = input.byte()?;
                if first & 0x20 != 0 {
                    input.vlong()?;
                }
            }
            5 => {
                let first = input.byte()?;
                if first == 0xff {
                    input.skip(8)?;
                } else if first == 0xfe {
                    input.skip(4)?;
                } else if first & 0x80 == 0 {
                    input.skip(7)?;
                }
            }
            other => return Err(input.error(format!("a value of kind {other}"))),
        }
    }
    Ok(out)
}
