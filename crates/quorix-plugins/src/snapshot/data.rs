//! The data path of a snapshot: files of a pinned commit are cut into chunks that are stored
//! as content-addressed blobs, and read back chunk by chunk into a sink that verifies them.
//!
//! One chunk is in memory at a time, whatever the size of the index. A chunk that the
//! repository holds already is not written again. Blobs are written before the manifest that
//! names them, so an interrupted snapshot leaves only blobs nobody refers to.

#![deny(unsafe_code)]

use std::fmt::Write as _;

use quorix_storage::{ObjectStoreError, PutCasMode};
use serde_json::{Value, json};

use crate::snapshot::engine::{SnapshotError, xxh3_128_hex};
use crate::snapshot::repo::SnapshotRepository;

/// Largest piece of a file that is held in memory and stored as one blob.
pub const CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// A file of a commit. `xxh3` is the XXH3-128 of the whole file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardFile {
    /// Name in the shard directory.
    pub name: String,
    /// Length in bytes.
    pub len: u64,
    /// XXH3-128 of the file content.
    pub xxh3: u128,
}

/// The pinned commit of one index: its files stay in place until the value is dropped.
pub trait SnapshotShardSource: Send + Sync {
    /// Content of the commit file.
    fn commit(&self) -> &[u8];
    /// The files the commit references.
    fn files(&self) -> &[ShardFile];
    /// Reads at most `len` bytes of file `name` from `offset`.
    ///
    /// # Errors
    ///
    /// Returns the reason the file cannot be read.
    fn read(&self, name: &str, offset: u64, len: usize) -> Result<Vec<u8>, String>;
}

/// Receives the files of an index that is restored, and checks them.
pub trait RestoreSink: Send {
    /// Writes a piece of a file.
    ///
    /// # Errors
    ///
    /// Returns the reason the piece cannot be written.
    fn write(&mut self, name: &str, offset: u64, data: &[u8]) -> Result<(), String>;
    /// Verifies lengths and hashes of `files` and opens the index from them.
    ///
    /// # Errors
    ///
    /// Returns the reason the files are not a valid copy.
    fn finish(&mut self, commit: &[u8], files: &[ShardFile]) -> Result<(), String>;
}

/// One stored piece of a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkRef {
    /// Content hash; the blob is `blobs/<hash>`.
    pub hash: String,
    /// Length in bytes.
    pub len: u64,
}

/// A file of a snapshot: where its content is and what it must hash to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotFileRef {
    /// Name in the shard directory.
    pub name: String,
    /// Length in bytes.
    pub len: u64,
    /// XXH3-128 of the whole file, 32 lowercase hex characters.
    pub xxh3: String,
    /// The pieces in order.
    pub chunks: Vec<ChunkRef>,
    /// Bytes of this file that were written by this snapshot (the others were there already).
    pub new_bytes: u64,
}

/// What the copy of one index put into the repository.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct UploadedIndex {
    /// Content of the commit file.
    pub commit: Vec<u8>,
    /// The files of the commit.
    pub files: Vec<SnapshotFileRef>,
}

/// Lowercase hexadecimal text of `bytes`.
#[must_use]
pub fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// The bytes of a hexadecimal text, `None` when it is not one.
#[must_use]
pub fn from_hex(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) || !text.is_ascii() {
        return None;
    }
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).ok())
        .collect()
}

fn is_blob_hash(hash: &str) -> bool {
    hash.len() == 32 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_file_name(name: &str) -> bool {
    !name.is_empty() && !name.starts_with('.') && !name.contains(['/', '\\', '\0']) && name != ".."
}

impl SnapshotFileRef {
    /// The file as a JSON object.
    #[must_use]
    pub fn to_value(&self) -> Value {
        json!({
            "name": self.name,
            "len": self.len,
            "xxh3": self.xxh3,
            "new_bytes": self.new_bytes,
            "chunks": self.chunks.iter().map(|c| json!([c.hash, c.len])).collect::<Vec<_>>(),
        })
    }

    /// Reads a file written by [`Self::to_value`].
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Invalid`] for a malformed entry.
    pub fn from_value(value: &Value) -> Result<Self, SnapshotError> {
        let bad = |what: &str| SnapshotError::Invalid(format!("snapshot file entry: {what}"));
        let name = value
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| bad("name"))?;
        if !is_file_name(name) {
            return Err(bad("invalid file name"));
        }
        let len = value
            .get("len")
            .and_then(Value::as_u64)
            .ok_or_else(|| bad("len"))?;
        let xxh3 = value
            .get("xxh3")
            .and_then(Value::as_str)
            .filter(|h| u128::from_str_radix(h, 16).is_ok() && h.len() == 32)
            .ok_or_else(|| bad("xxh3"))?;
        let mut chunks = Vec::new();
        for c in value
            .get("chunks")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("chunks"))?
        {
            let hash = c
                .get(0)
                .and_then(Value::as_str)
                .filter(|h| is_blob_hash(h))
                .ok_or_else(|| bad("chunk hash"))?;
            let clen = c
                .get(1)
                .and_then(Value::as_u64)
                .ok_or_else(|| bad("chunk len"))?;
            chunks.push(ChunkRef {
                hash: hash.to_owned(),
                len: clen,
            });
        }
        Ok(Self {
            name: name.to_owned(),
            len,
            xxh3: xxh3.to_owned(),
            chunks,
            new_bytes: value.get("new_bytes").and_then(Value::as_u64).unwrap_or(0),
        })
    }

    /// The file as a [`ShardFile`].
    #[must_use]
    pub fn shard_file(&self) -> ShardFile {
        ShardFile {
            name: self.name.clone(),
            len: self.len,
            xxh3: u128::from_str_radix(&self.xxh3, 16).unwrap_or(0),
        }
    }
}

impl UploadedIndex {
    /// The upload as a JSON object.
    #[must_use]
    pub fn to_value(&self) -> Value {
        json!({
            "commit": to_hex(&self.commit),
            "files": self.files.iter().map(SnapshotFileRef::to_value).collect::<Vec<_>>(),
        })
    }

    /// Reads an upload written by [`Self::to_value`].
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Invalid`] for a malformed value.
    pub fn from_value(value: &Value) -> Result<Self, SnapshotError> {
        let commit = value
            .get("commit")
            .and_then(Value::as_str)
            .and_then(from_hex)
            .ok_or_else(|| SnapshotError::Invalid("snapshot index entry: commit".to_owned()))?;
        let mut files = Vec::new();
        for f in value
            .get("files")
            .and_then(Value::as_array)
            .ok_or_else(|| SnapshotError::Invalid("snapshot index entry: files".to_owned()))?
        {
            files.push(SnapshotFileRef::from_value(f)?);
        }
        Ok(Self { commit, files })
    }
}

fn blob_key(repo: &SnapshotRepository, hash: &str) -> String {
    repo.object_key(&format!("blobs/{hash}"))
}

/// Stores one chunk unless the repository has it. `true` when it was written.
async fn put_chunk(
    repo: &SnapshotRepository,
    hash: &str,
    data: Vec<u8>,
) -> Result<bool, SnapshotError> {
    let key = blob_key(repo, hash);
    let len = data.len() as u64;
    match repo.store.head(&key).await {
        Ok(meta) if meta.size == len => return Ok(false),
        // A blob of another length is damaged: it is replaced.
        Ok(_) => {
            repo.store
                .put_bytes(&key, data, PutCasMode::Overwrite)
                .await?;
            return Ok(true);
        }
        Err(ObjectStoreError::NotFound { .. }) => {}
        Err(err) => return Err(SnapshotError::Store(err.to_string())),
    }
    match repo
        .store
        .put_bytes(&key, data, PutCasMode::CreateOnly)
        .await
    {
        Ok(_) => Ok(true),
        Err(ObjectStoreError::AlreadyExists { .. }) => Ok(false),
        Err(err) => Err(SnapshotError::Store(err.to_string())),
    }
}

/// Copies the files of a pinned commit into the repository, chunk by chunk.
///
/// # Errors
///
/// Returns [`SnapshotError`] when a file cannot be read or the repository refuses a blob.
pub async fn upload_shard(
    repo: &SnapshotRepository,
    source: &dyn SnapshotShardSource,
) -> Result<UploadedIndex, SnapshotError> {
    let mut files = Vec::with_capacity(source.files().len());
    for file in source.files() {
        let mut chunks = Vec::new();
        let mut new_bytes = 0u64;
        let mut offset = 0u64;
        while offset < file.len {
            let want =
                usize::try_from(file.len - offset).map_or(CHUNK_BYTES, |r| r.min(CHUNK_BYTES));
            let data = source
                .read(&file.name, offset, want)
                .map_err(|e| SnapshotError::Store(format!("cannot read [{}]: {e}", file.name)))?;
            if data.is_empty() {
                return Err(SnapshotError::Store(format!(
                    "file [{}] ended at {offset} of {} bytes",
                    file.name, file.len
                )));
            }
            let len = data.len() as u64;
            let hash = xxh3_128_hex(&data);
            if put_chunk(repo, &hash, data).await? {
                new_bytes += len;
            }
            chunks.push(ChunkRef { hash, len });
            offset += len;
        }
        files.push(SnapshotFileRef {
            name: file.name.clone(),
            len: file.len,
            xxh3: format!("{:032x}", file.xxh3),
            chunks,
            new_bytes,
        });
    }
    Ok(UploadedIndex {
        commit: source.commit().to_vec(),
        files,
    })
}

/// Reads the chunks of `files` from the repository into `sink`, checking every chunk against
/// its hash and length, and lets the sink verify and open the result.
///
/// # Errors
///
/// Returns [`SnapshotError::IntegrityMismatch`] for a chunk that differs from its record, and
/// [`SnapshotError::Store`] for a missing blob or a sink that refuses.
pub async fn restore_files(
    repo: &SnapshotRepository,
    commit: &[u8],
    files: &[SnapshotFileRef],
    sink: &mut dyn RestoreSink,
) -> Result<(), SnapshotError> {
    for file in files {
        let mut offset = 0u64;
        for chunk in &file.chunks {
            if !is_blob_hash(&chunk.hash) {
                return Err(SnapshotError::Invalid(format!(
                    "invalid blob name [{}]",
                    chunk.hash
                )));
            }
            let (data, _meta) = repo.store.get_bytes(&blob_key(repo, &chunk.hash)).await?;
            let actual = xxh3_128_hex(&data);
            if data.len() as u64 != chunk.len || actual != chunk.hash {
                return Err(SnapshotError::IntegrityMismatch {
                    expected: chunk.hash.clone(),
                    actual,
                });
            }
            sink.write(&file.name, offset, &data)
                .map_err(SnapshotError::Store)?;
            offset += chunk.len;
        }
        if offset != file.len {
            return Err(SnapshotError::IntegrityMismatch {
                expected: format!("{} bytes of [{}]", file.len, file.name),
                actual: format!("{offset} bytes"),
            });
        }
    }
    let shard_files: Vec<ShardFile> = files.iter().map(SnapshotFileRef::shard_file).collect();
    sink.finish(commit, &shard_files)
        .map_err(SnapshotError::Store)
}

/// Checks that every blob of `files` is in the repository with the recorded length, without
/// reading it. A restore calls this before it removes or creates anything.
///
/// # Errors
///
/// Returns [`SnapshotError::Store`] for a missing blob and
/// [`SnapshotError::IntegrityMismatch`] for one of another length.
pub async fn verify_blobs_present(
    repo: &SnapshotRepository,
    files: &[SnapshotFileRef],
) -> Result<(), SnapshotError> {
    for file in files {
        for chunk in &file.chunks {
            if !is_blob_hash(&chunk.hash) {
                return Err(SnapshotError::Invalid(format!(
                    "invalid blob name [{}]",
                    chunk.hash
                )));
            }
            match repo.store.head(&blob_key(repo, &chunk.hash)).await {
                Ok(meta) if meta.size == chunk.len => {}
                Ok(meta) => {
                    return Err(SnapshotError::IntegrityMismatch {
                        expected: format!("{} bytes in blob [{}]", chunk.len, chunk.hash),
                        actual: format!("{} bytes", meta.size),
                    });
                }
                Err(ObjectStoreError::NotFound { .. }) => {
                    return Err(SnapshotError::Store(format!(
                        "snapshot blob [{}] of file [{}] is missing from the repository",
                        chunk.hash, file.name
                    )));
                }
                Err(err) => return Err(SnapshotError::Store(err.to_string())),
            }
        }
    }
    Ok(())
}

/// The blob hashes of `files`.
pub fn chunk_hashes(files: &[SnapshotFileRef]) -> impl Iterator<Item = &str> {
    files
        .iter()
        .flat_map(|f| f.chunks.iter().map(|c| c.hash.as_str()))
}

/// Files and bytes of `files`, and of those a snapshot wrote itself.
#[must_use]
pub fn count_files(files: &[SnapshotFileRef]) -> (usize, u64, usize, u64) {
    let total_files = files.len();
    let total_bytes = files.iter().map(|f| f.len).sum();
    let incr_files = files.iter().filter(|f| f.new_bytes > 0).count();
    let incr_bytes = files.iter().map(|f| f.new_bytes).sum();
    (total_files, total_bytes, incr_files, incr_bytes)
}
