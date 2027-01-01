//! Reads what a snapshot repository of OpenSearch 2.x and 3.x says about its snapshots: the
//! indices, their mappings, settings and aliases, and the files of their shards. Nothing is
//! written to the repository and no lock is taken in it.
//!
//! Every blob comes from somebody else's program: lengths are checked before they are used,
//! and what is decompressed has a limit.

pub mod codec;
pub mod document;
pub mod fetch;
pub mod lucene;

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use codec::decode_metadata;

/// Reads the blobs of a repository.
pub trait Blobs: Sync {
    /// The bytes of the blob `path`, refusing one longer than `limit`.
    fn read<'a>(
        &'a self,
        path: &'a str,
        limit: u64,
    ) -> quorix_common::BoxFuture<'a, Result<Vec<u8>, String>>;

    /// The bytes `range` of the blob `path`.
    fn read_range<'a>(
        &'a self,
        path: &'a str,
        range: std::ops::Range<u64>,
    ) -> quorix_common::BoxFuture<'a, Result<Vec<u8>, String>>;
}

/// The longest metadata blob that is read.
pub const MAX_METADATA_BLOB: u64 = 64 * 1024 * 1024;

/// One file of a shard, as the snapshot lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardFile {
    /// Name of the blob, `__…`, or `v__…` for a file that only the list itself holds.
    pub blob: String,
    /// Name of the file in the index of Lucene.
    pub name: String,
    pub length: u64,
    /// Bytes of each blob part; a file longer than this is split into `<blob>.part<n>`.
    pub part_size: u64,
    /// The checksum in the footer of the file, as Lucene writes it (base 36 of the CRC32).
    pub checksum: String,
    /// The bytes of a file that is held in the list, base64.
    pub inline: Option<String>,
}

/// One index of a snapshot.
#[derive(Debug, Clone)]
pub struct Index {
    pub name: String,
    /// The id of its directory in the repository.
    pub id: String,
    /// The mappings of the index, without the `_doc` around them.
    pub mappings: Value,
    /// Flat settings, `index.…`.
    pub settings: Map<String, Value>,
    pub aliases: Map<String, Value>,
    /// The files of each shard, by shard number.
    pub shards: Vec<Vec<ShardFile>>,
}

impl Index {
    /// Why the documents of this index cannot be read from its snapshot, if they cannot.
    #[must_use]
    pub fn refusal(&self) -> Option<String> {
        let setting = |key: &str| self.settings.get(key).and_then(Value::as_str);
        if setting("index.store.type") == Some("remote_snapshot") {
            return Some("it is a searchable snapshot: its files are not in this one".to_owned());
        }
        if setting("index.derived_source.enabled") == Some("true") {
            return Some("its source is derived from doc values and is not stored".to_owned());
        }
        let source = self.mappings.get("_source")?;
        if source.get("enabled") == Some(&Value::Bool(false)) {
            return Some("its mapping switches `_source` off".to_owned());
        }
        let cuts = |key: &str| {
            source
                .get(key)
                .and_then(Value::as_array)
                .is_some_and(|list| !list.is_empty())
        };
        (cuts("includes") || cuts("excludes")).then(|| {
            "its `_source` keeps only part of each document (`includes` or `excludes`)".to_owned()
        })
    }
}

/// The names of the indices of one snapshot and where their metadata lies.
#[derive(Debug, Clone)]
pub struct Snapshot {
    pub uuid: String,
    /// Index name to the id of its directory.
    pub indices: BTreeMap<String, String>,
    /// Index name to the blob id of its metadata.
    metadata: BTreeMap<String, String>,
}

fn text<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("`{key}` is missing"))
}

/// A name out of the repository that becomes part of a path.
fn plain_name(name: &str) -> Result<&str, String> {
    if name.is_empty() || name.contains(['/', '\\']) || name == "." || name == ".." {
        return Err(format!("[{name}] is no name of a blob"));
    }
    Ok(name)
}

/// An index or pipeline name out of the repository that becomes part of a URL of the target.
pub fn url_name(name: &str) -> Result<&str, String> {
    let plain = plain_name(name)?;
    if plain.starts_with('_')
        || plain.contains(['*', '?', '"', '<', '>', '|', ' ', ',', '#', ':', '%'])
    {
        return Err(format!("[{name}] is a name that is not sent to the target"));
    }
    Ok(plain)
}

/// Finds the snapshot `name` in the list of the repository.
pub async fn open(blobs: &impl Blobs, name: &str) -> Result<Snapshot, String> {
    let latest = blobs.read("index.latest", 8).await.map_err(|err| {
        format!("this is not a snapshot repository of OpenSearch: index.latest: {err}")
    })?;
    let generation = <[u8; 8]>::try_from(latest.as_slice())
        .map(i64::from_be_bytes)
        .map_err(|_| "index.latest is not 8 bytes long".to_owned())?;
    let path = format!("index-{generation}");
    let list: Value = serde_json::from_slice(&blobs.read(&path, MAX_METADATA_BLOB).await?)
        .map_err(|err| format!("{path}: {err}"))?;
    let snapshots = list["snapshots"].as_array().cloned().unwrap_or_default();
    let entry = snapshots
        .iter()
        .find(|entry| entry["name"] == name)
        .ok_or_else(|| {
            let known: Vec<&str> = snapshots
                .iter()
                .filter_map(|s| s["name"].as_str())
                .collect();
            format!(
                "snapshot [{name}] was not found; the repository has [{}]",
                known.join(", ")
            )
        })?;
    let uuid = plain_name(text(entry, "uuid")?)?.to_owned();
    let mut snapshot = Snapshot {
        uuid: uuid.clone(),
        indices: BTreeMap::new(),
        metadata: BTreeMap::new(),
    };
    for (index, data) in list["indices"].as_object().into_iter().flatten() {
        let holds = data["snapshots"]
            .as_array()
            .is_some_and(|ids| ids.iter().any(|id| id == uuid.as_str()));
        if !holds {
            continue;
        }
        url_name(index)?;
        let id = plain_name(text(data, "id")?)?.to_owned();
        // The metadata blob is shared between snapshots that saw the same index metadata.
        let blob = entry["index_metadata_lookup"][id.as_str()]
            .as_str()
            .and_then(|key| list["index_metadata_identifiers"][key].as_str())
            .unwrap_or(&uuid);
        snapshot
            .metadata
            .insert(index.clone(), plain_name(blob)?.to_owned());
        snapshot.indices.insert(index.clone(), id);
    }

    let path = format!("snap-{uuid}.dat");
    let bytes = blobs.read(&path, MAX_METADATA_BLOB).await?;
    let info = decode_metadata(&path, "snapshot", &bytes)?;
    let info = &info["snapshot"];
    if info["remote_store_index_shallow_copy"] == Value::Bool(true) {
        return Err(format!(
            "snapshot [{name}] is a shallow copy of a remote store: its files are not in this repository"
        ));
    }
    let state = info["state"].as_str().unwrap_or("unknown");
    if state != "SUCCESS" {
        return Err(format!(
            "snapshot [{name}] is in state [{state}]; only a complete snapshot is imported"
        ));
    }
    Ok(snapshot)
}

/// Reads the metadata of the index `name` of `snapshot` and the file lists of its shards.
pub async fn index(blobs: &impl Blobs, snapshot: &Snapshot, name: &str) -> Result<Index, String> {
    let (Some(id), Some(blob)) = (snapshot.indices.get(name), snapshot.metadata.get(name)) else {
        return Err(format!("the snapshot has no index [{name}]"));
    };
    let path = format!("indices/{id}/meta-{blob}.dat");
    let bytes = blobs.read(&path, MAX_METADATA_BLOB).await?;
    let document = decode_metadata(&path, "index-metadata", &bytes)?;
    let meta = &document[name];
    let settings = meta["settings"]
        .as_object()
        .ok_or_else(|| format!("{path}: no settings"))?
        .clone();
    let mappings = match &meta["mappings"][0] {
        Value::Object(types) => types.values().next().cloned().unwrap_or_default(),
        Value::Null => Value::Object(Map::new()),
        _ => return Err(format!("{path}: mappings in a form that is not known")),
    };
    let shard_count: u32 = settings
        .get("index.number_of_shards")
        .and_then(Value::as_str)
        .and_then(|count| count.parse().ok())
        .filter(|count| (1..=1024).contains(count))
        .ok_or_else(|| format!("{path}: no usable `index.number_of_shards`"))?;

    let mut shards = Vec::new();
    for shard in 0..shard_count {
        let path = format!("indices/{id}/{shard}/snap-{}.dat", snapshot.uuid);
        let bytes = blobs.read(&path, MAX_METADATA_BLOB).await?;
        let list = decode_metadata(&path, "snapshot", &bytes)?;
        let files = list["files"]
            .as_array()
            .ok_or_else(|| format!("{path}: no files"))?;
        shards.push(
            files
                .iter()
                .map(|file| shard_file(file).map_err(|err| format!("{path}: {err}")))
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    Ok(Index {
        name: name.to_owned(),
        id: id.clone(),
        mappings,
        settings,
        aliases: meta["aliases"].as_object().cloned().unwrap_or_default(),
        shards,
    })
}

fn shard_file(file: &Value) -> Result<ShardFile, String> {
    let number = |key: &str| {
        file[key]
            .as_u64()
            .ok_or_else(|| format!("`{key}` is missing"))
    };
    let length = number("length")?;
    let blob = plain_name(text(file, "name")?)?.to_owned();
    let inline = file["meta_hash"].as_str().map(str::to_owned);
    if blob.starts_with("v__") && inline.is_none() {
        return Err(format!("[{blob}] has no content in the list"));
    }
    Ok(ShardFile {
        name: plain_name(text(file, "physical_name")?)?.to_owned(),
        length,
        part_size: file["part_size"].as_u64().unwrap_or(length).max(1),
        checksum: text(file, "checksum")?.to_owned(),
        inline: inline.filter(|_| blob.starts_with("v__")),
        blob,
    })
}
