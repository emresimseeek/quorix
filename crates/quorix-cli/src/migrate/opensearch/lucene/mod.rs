//! Reads the live documents of one shard out of the files of its Lucene 9 or 10 index: their id,
//! source and routing. Only what that needs is read; nothing is searched.

pub mod deletes;
pub mod fields;
pub mod input;
pub mod segments;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Take};

use deletes::DocSet;
use fields::{Documents, Field, Wanted};
use input::Input;

/// Gives the files of a shard, fetched and verified, by their name in the index.
pub trait Files {
    fn open(&self, name: &str) -> impl Future<Output = Result<File, String>> + Send;
}

pub type FileInput = Input<BufReader<Take<File>>>;

/// A file of the index, or of the compound file of a segment.
fn whole(name: &str, mut file: File, offset: u64, length: u64) -> Result<FileInput, String> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|err| format!("{name}: {err}"))?;
    Ok(Input::new(name, BufReader::new(file.take(length)), length))
}

async fn open(files: &impl Files, name: &str) -> Result<FileInput, String> {
    let file = files.open(name).await?;
    let length = file
        .metadata()
        .map_err(|err| format!("{name}: {err}"))?
        .len();
    whole(name, file, 0, length)
}

/// The files of one segment: single ones or entries of its compound file.
struct Segment<'a, F> {
    files: &'a F,
    name: String,
    compound: Option<BTreeMap<String, (u64, u64)>>,
}

impl<F: Files> Segment<'_, F> {
    /// The file `<segment><suffix>` that was written with the segment.
    async fn open(&self, suffix: &str) -> Result<FileInput, String> {
        let name = format!("{}{suffix}", self.name);
        let Some(entries) = &self.compound else {
            return open(self.files, &name).await;
        };
        let (offset, length) = *entries
            .get(suffix)
            .ok_or_else(|| format!("{name}: not in the compound file"))?;
        let file = self.files.open(&format!("{}.cfs", self.name)).await?;
        let total = file
            .metadata()
            .map_err(|err| format!("{name}: {err}"))?
            .len();
        if offset.checked_add(length).is_none_or(|end| end > total) {
            return Err(format!("{name}: lies past the end of the compound file"));
        }
        whole(&name, file, offset, length)
    }
}

fn base36(mut number: u64) -> String {
    let mut digits = Vec::new();
    loop {
        digits.push(char::from_digit((number % 36) as u32, 36).unwrap_or('0'));
        number /= 36;
        if number == 0 {
            return digits.into_iter().rev().collect();
        }
    }
}

/// The documents of one segment that are not deleted.
pub struct Live {
    documents: Documents<BufReader<Take<File>>>,
    wanted: Wanted,
    deleted: DocSet,
    next: u32,
    /// How many documents the commit says are live.
    pub live: u32,
}

impl Live {
    pub fn next_live(&mut self) -> Result<Option<fields::Document>, String> {
        while let Some(document) = self.documents.next(self.wanted)? {
            let number = self.next;
            self.next += 1;
            if !self.deleted.contains(number) {
                return Ok(Some(document));
            }
        }
        Ok(None)
    }
}

/// The segments of the commit of a shard, whose list is the file `commit`.
pub async fn commit(files: &impl Files, commit: &str) -> Result<Vec<segments::Committed>, String> {
    segments::commit(&mut open(files, commit).await?)
}

/// Opens the live documents of a segment.
pub async fn segment<F: Files>(files: &F, committed: &segments::Committed) -> Result<Live, String> {
    let name = &committed.name;
    let info = segments::info(
        &mut open(files, &format!("{name}.si")).await?,
        Some(committed.id),
    )?;
    let compound = if info.compound {
        let mut entries = open(files, &format!("{name}.cfe")).await?;
        Some(segments::compound(&mut entries)?)
    } else {
        None
    };
    let segment = Segment {
        files,
        name: name.clone(),
        compound,
    };

    let infos: Vec<Field> = match committed
        .field_info_files
        .iter()
        .find(|file| file.ends_with(".fnm"))
    {
        Some(file) if committed.field_infos_gen >= 0 => {
            fields::infos(&mut open(files, file).await?)?
        }
        _ => fields::infos(&mut segment.open(".fnm").await?)?,
    };
    let number = |wanted: &str| {
        infos
            .iter()
            .find(|field| field.name == wanted)
            .map(|field| field.number)
    };
    let wanted = Wanted {
        id: number("_id"),
        source: number("_source"),
        routing: number("_routing"),
    };

    let documents = info.documents;
    let mut deleted = DocSet::new(documents);
    if committed.del_gen >= 0 {
        let file = format!("{name}_{}.liv", base36(committed.del_gen as u64));
        deleted = deletes::hard(&mut open(files, &file).await?, documents)?;
    }
    if deleted.count() != committed.del_count {
        return Err(format!(
            "{name}: {} deleted documents, and the commit counts {}",
            deleted.count(),
            committed.del_count
        ));
    }
    let mut soft_count = 0;
    if committed.soft_del_count > 0 {
        let field = infos
            .iter()
            .find(|field| field.soft_deletes)
            .ok_or_else(|| format!("{name}: soft deletes without their field"))?;
        // Newer values than the segment was written with are in files of their own.
        let updated = committed.doc_value_files.get(&field.number);
        let suffix = field.doc_values_suffix.as_deref();
        let doc_values = async |end: &str| match updated {
            Some(updated) => {
                let file = updated
                    .iter()
                    .find(|file| file.ends_with(end))
                    .ok_or_else(|| format!("{name}: no {end} file for the soft deletes"))?;
                open(files, file).await
            }
            None => {
                let suffix =
                    suffix.ok_or_else(|| format!("{name}: soft deletes without doc values"))?;
                segment.open(&format!("_{suffix}{end}")).await
            }
        };
        let mut meta = doc_values(".dvm").await?;
        let version = deletes::doc_values_version(&mut meta)?;
        let data = doc_values(if version >= 3 { ".dvp" } else { ".dvd" }).await?;
        // The offsets in the metadata count from the start of the data file.
        let data_length = data.left();
        let mut data = data.into_bytes()?;
        let soft = deletes::soft(
            &mut meta,
            &mut data,
            data_length,
            &infos,
            field.number,
            documents,
            version,
        )?;
        for doc in 0..documents {
            if soft.contains(doc) && !deleted.contains(doc) {
                deleted.insert(doc);
                soft_count += 1;
            }
        }
    }
    if soft_count != committed.soft_del_count {
        return Err(format!(
            "{name}: {soft_count} soft deleted documents, and the commit counts {}",
            committed.soft_del_count
        ));
    }

    let mut meta = segment.open(".fdm").await?;
    let chunk_size = fields::chunk_size(&mut meta)?;
    let stored = segment.open(".fdt").await?;
    Ok(Live {
        live: documents - deleted.count(),
        documents: Documents::new(stored, chunk_size, documents)?,
        wanted,
        deleted,
        next: 0,
    })
}
