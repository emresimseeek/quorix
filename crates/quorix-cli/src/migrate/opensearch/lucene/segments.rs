//! The list of segments of a commit (`segments_N`), what is said of each (`.si`) and the
//! entries of a compound file (`.cfe`).

use std::collections::BTreeMap;
use std::io::Read;

use super::input::Input;

/// A segment as the commit lists it.
#[derive(Debug)]
pub struct Committed {
    pub name: String,
    pub id: [u8; 16],
    /// Generation of the deletes file, `-1` without one.
    pub del_gen: i64,
    pub del_count: u32,
    pub field_infos_gen: i64,
    pub soft_del_count: u32,
    /// Files of the newer field infos of the segment.
    pub field_info_files: Vec<String>,
    /// Files of the newer doc values of a field, by field number.
    pub doc_value_files: BTreeMap<i32, Vec<String>>,
}

/// The segments of `segments_N`.
pub fn commit<R: Read>(input: &mut Input<R>) -> Result<Vec<Committed>, String> {
    let header = input.index_header()?;
    // 9: Lucene 8.6 and 9; 10: Lucene 10; 11: 10.6, with overlays of doc values.
    if header.codec != "segments" || !(9..=11).contains(&header.version) {
        return Err(input.error(format!("a commit of version {}", header.version)));
    }
    for _ in 0..3 {
        input.vint()?; // Lucene version
    }
    input.vint()?; // major version the index was made with
    input.be_long()?; // version of the commit
    input.vlong()?; // counter of segment names
    let count = u64::try_from(input.be_int()?).map_err(|_| input.error("segment count"))?;
    let count = input.count(count, 32)?;
    if count > 0 {
        for _ in 0..3 {
            input.vint()?;
        }
    }
    let mut segments = Vec::with_capacity(count);
    for _ in 0..count {
        let name = input.string()?;
        let id = input.bytes(16)?.try_into().map_err(|_| input.error("id"))?;
        input.string()?; // codec: each file names its own format
        let del_gen = input.be_long()?;
        let del_count = u32::try_from(input.be_int()?).map_err(|_| input.error("delete count"))?;
        let field_infos_gen = input.be_long()?;
        input.be_long()?; // generation of doc values
        let soft = u32::try_from(input.be_int()?).map_err(|_| input.error("delete count"))?;
        match input.byte()? {
            0 => {}
            1 => input.skip(16)?,
            other => return Err(input.error(format!("marker {other}"))),
        }
        let field_info_files = input.strings()?;
        let mut doc_value_files = BTreeMap::new();
        let fields = u64::try_from(input.be_int()?).map_err(|_| input.error("field count"))?;
        for _ in 0..input.count(fields, 5)? {
            let field = input.be_int()?;
            doc_value_files.insert(field, input.strings()?);
        }
        if header.version >= 11 {
            let overlays = input.be_int()?;
            if overlays != 0 {
                return Err(input.error("doc values with overlays, which are not read"));
            }
        }
        segments.push(Committed {
            name,
            id,
            del_gen,
            del_count,
            field_infos_gen,
            soft_del_count: soft,
            field_info_files,
            doc_value_files,
        });
    }
    Ok(segments)
}

/// What the `.si` of a segment says.
#[derive(Debug)]
pub struct Info {
    pub documents: u32,
    pub compound: bool,
    /// What the codec noted, such as the mode of the stored fields.
    pub attributes: BTreeMap<String, String>,
}

/// With `id`, the segment the commit names; without, any.
pub fn info<R: Read>(input: &mut Input<R>, id: Option<[u8; 16]>) -> Result<Info, String> {
    let header = input.expect_header("Lucene90SegmentInfo", 0..=0)?;
    if id.is_some_and(|id| header.id != id) {
        return Err(input.error("belongs to another segment"));
    }
    for _ in 0..3 {
        input.int()?; // Lucene version
    }
    if input.byte()? == 1 {
        for _ in 0..3 {
            input.int()?; // oldest version of its documents
        }
    }
    let documents = u32::try_from(input.int()?).map_err(|_| input.error("document count"))?;
    let compound = input.byte()? == 1;
    input.byte()?; // whether the segment has blocks of documents
    input.map()?; // diagnostics
    input.strings()?; // files
    Ok(Info {
        documents,
        compound,
        attributes: input.map()?,
    })
}

/// The files inside a compound file: suffix of the name (`.fdt`) to offset and length.
pub fn compound<R: Read>(input: &mut Input<R>) -> Result<BTreeMap<String, (u64, u64)>, String> {
    input.expect_header("Lucene90CompoundEntries", 0..=0)?;
    let count = u64::from(input.vint()?);
    let mut entries = BTreeMap::new();
    for _ in 0..input.count(count, 17)? {
        let name = input.string()?;
        let offset = u64::try_from(input.long()?).map_err(|_| input.error("offset"))?;
        let length = u64::try_from(input.long()?).map_err(|_| input.error("length"))?;
        entries.insert(name, (offset, length));
    }
    Ok(entries)
}
