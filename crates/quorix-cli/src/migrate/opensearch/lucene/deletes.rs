//! Which documents of a segment are deleted: the live docs (`.liv`) and the soft deletes, the
//! documents that have a value in the soft deletes field (`.dvm`, `.dvd`).

use std::io::{Read, Seek, SeekFrom};

use super::fields::Field;
use super::input::Input;

/// A set of document numbers below a known count.
#[derive(Debug, Clone)]
pub struct DocSet {
    words: Vec<u64>,
    documents: u32,
}

impl DocSet {
    pub fn new(documents: u32) -> Self {
        Self {
            words: vec![0; (documents as usize).div_ceil(64)],
            documents,
        }
    }

    pub fn insert(&mut self, doc: u32) {
        if doc < self.documents {
            self.words[doc as usize / 64] |= 1 << (doc % 64);
        }
    }

    pub fn contains(&self, doc: u32) -> bool {
        doc < self.documents && self.words[doc as usize / 64] & (1 << (doc % 64)) != 0
    }

    pub fn count(&self) -> u32 {
        self.words.iter().map(|word| word.count_ones()).sum()
    }
}

/// The deleted documents of a `.liv` file, which holds the live ones.
pub fn hard<R: Read>(input: &mut Input<R>, documents: u32) -> Result<DocSet, String> {
    input.expect_header("Lucene90LiveDocs", 0..=0)?;
    let mut deleted = DocSet::new(documents);
    let words = documents.div_ceil(64);
    input.count(u64::from(words), 8)?;
    for word in 0..words {
        let live = input.long()? as u64;
        for bit in 0..64 {
            if live & (1 << bit) == 0 {
                deleted.insert(word * 64 + bit);
            }
        }
    }
    Ok(deleted)
}

/// Where the documents with a value of a field are listed.
enum WithValue {
    None,
    All,
    At { offset: u64, rank_power: i8 },
}

fn monotonic<R: Read>(input: &mut Input<R>, values: u64, shift: u32) -> Result<(), String> {
    if shift > 30 {
        return Err(input.error("block shift"));
    }
    let blocks = values.div_ceil(1 << shift);
    input.skip(blocks.saturating_mul(21))
}

fn numeric<R: Read>(input: &mut Input<R>) -> Result<(WithValue, i64), String> {
    let offset = input.long()?;
    input.long()?; // length
    input.short()?; // jump table
    let rank_power = input.byte()? as i8;
    let values = input.long()?;
    let table = input.int()?;
    if table > 256 {
        return Err(input.error("table size"));
    }
    if table > 0 {
        input.skip(table as u64 * 8)?;
    }
    input.byte()?; // bits per value
    input.skip(5 * 8)?;
    let with = match offset {
        -2 => WithValue::None,
        -1 => WithValue::All,
        offset => WithValue::At {
            offset: u64::try_from(offset).map_err(|_| input.error("offset"))?,
            rank_power,
        },
    };
    Ok((with, values))
}

fn sorted_numeric<R: Read>(input: &mut Input<R>) -> Result<(), String> {
    let (_, values) = numeric(input)?;
    let documents = i64::from(input.int()?);
    if documents != values {
        input.long()?;
        let shift = input.vint()?;
        monotonic(input, documents.max(0) as u64 + 1, shift)?;
        input.long()?;
    }
    Ok(())
}

fn terms<R: Read>(input: &mut Input<R>) -> Result<(), String> {
    let size = input.vlong()?;
    let shift = input.int()? as u32;
    monotonic(input, size.div_ceil(64), shift)?;
    input.skip(2 * 4 + 4 * 8)?;
    let index_shift = input.int()?;
    if !(0..=30).contains(&index_shift) {
        return Err(input.error("index shift"));
    }
    monotonic(input, 1 + size.div_ceil(1 << index_shift), shift)?;
    input.skip(4 * 8)
}

fn sorted<R: Read>(input: &mut Input<R>) -> Result<(), String> {
    numeric(input)?;
    terms(input)
}

/// The format version of a `.dvm`, which also says which file holds the sets of documents: `.dvd`,
/// and from version 3 (Lucene 10.6) `.dvp`.
pub fn doc_values_version<R: Read>(meta: &mut Input<R>) -> Result<i32, String> {
    Ok(meta
        .expect_header("Lucene90DocValuesMetadata", 0..=3)?
        .version)
}

/// The soft deleted documents: those with a value of `field` in the doc values of one generation.
/// `meta` stands behind its header of `version`, `data` is the file [`doc_values_version`] names.
/// The other fields of the file are passed over.
pub fn soft<R: Read, D: Read + Seek>(
    meta: &mut Input<R>,
    data: &mut D,
    data_length: u64,
    fields: &[Field],
    field: i32,
    documents: u32,
    version: i32,
) -> Result<DocSet, String> {
    loop {
        let number = meta.int()?;
        if number == -1 {
            return Err(meta.error("the soft deletes field has no values here"));
        }
        let info = fields
            .iter()
            .find(|info| info.number == number)
            .ok_or_else(|| meta.error(format!("unknown field number {number}")))?;
        let kind = meta.byte()?;
        if info.skip_index {
            meta.skip(4 * 8 + 2 * 4 + if version >= 2 { 4 } else { 0 })?;
        }
        match kind {
            0 => {
                let (with, _) = numeric(meta)?;
                if number != field {
                    continue;
                }
                let mut set = DocSet::new(documents);
                match with {
                    WithValue::None => {}
                    WithValue::All => (0..documents).for_each(|doc| set.insert(doc)),
                    WithValue::At { offset, rank_power } => {
                        data.seek(SeekFrom::Start(offset))
                            .map_err(|err| meta.error(err))?;
                        let left = data_length.saturating_sub(offset);
                        let mut data = Input::new("doc values", data, left);
                        disi(&mut data, rank_power, &mut set)?;
                    }
                }
                return Ok(set);
            }
            1 => {
                meta.skip(2 * 8)?;
                meta.skip(2 * 8 + 2 + 1)?;
                let with = u64::try_from(meta.int()?).map_err(|_| meta.error("count"))?;
                let min = meta.int()?;
                let max = meta.int()?;
                if min < max {
                    meta.long()?;
                    let shift = meta.vint()?;
                    monotonic(meta, with + 1, shift)?;
                    meta.long()?;
                }
            }
            2 => sorted(meta)?,
            3 => {
                if meta.byte()? == 0 {
                    sorted(meta)?;
                } else {
                    sorted_numeric(meta)?;
                    terms(meta)?;
                }
            }
            4 => sorted_numeric(meta)?,
            other => return Err(meta.error(format!("doc values of kind {other}"))),
        }
    }
}

/// The set of documents in the form of `IndexedDISI`: blocks of 65536 documents, each as a list,
/// a bit map or "all".
fn disi<R: Read>(input: &mut Input<R>, rank_power: i8, set: &mut DocSet) -> Result<(), String> {
    let rank_bytes = match rank_power {
        -1 => 0,
        7..=15 => (1024_u64 >> (rank_power - 6)) * 2,
        other => return Err(input.error(format!("rank power {other}"))),
    };
    loop {
        let block = u32::from(input.short()?);
        let count = u32::from(input.short()?) + 1;
        // The last block stands for "no more documents".
        if block == 0x7fff {
            return Ok(());
        }
        let base = block << 16;
        if count <= 4095 {
            for _ in 0..count {
                set.insert(base | u32::from(input.short()?));
            }
        } else if count == 65536 {
            (0..65536).for_each(|doc| set.insert(base | doc));
        } else {
            input.skip(rank_bytes)?;
            for word in 0..1024_u32 {
                let bits = input.long()? as u64;
                for bit in 0..64 {
                    if bits & (1 << bit) != 0 {
                        set.insert(base | (word * 64 + bit));
                    }
                }
            }
        }
    }
}
