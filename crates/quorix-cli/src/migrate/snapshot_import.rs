//! Offline import of a snapshot of OpenSearch 2.x or 3.x (`quorix migrate snapshot-import`) from a
//! repository of the type `fs` or `s3`, without the cluster that wrote it.
//!
//! For each chosen index it creates the index with the mappings, settings and aliases of the
//! snapshot, reads the live documents out of the Lucene segments of each shard (`_id`, `_source`,
//! `_routing`) and creates them through `_bulk`. A document that is there already is left as it is,
//! so an import that stopped can be run again; with `--state` it also skips the segments it has
//! finished. `--dry-run` only lists what the snapshot holds and what cannot be imported.
//!
//! The repository is not changed and no lock is taken in it. Nothing is written to the target when
//! a chosen index is refused.

use std::collections::BTreeSet;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use quorix_storage::{
    CloudObjectStore, ObjectStoreBackendConfig, ObjectStoreError, QuorixObjectStore,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::clone_meta::strip_readonly_settings;
use super::http_client::{HttpClientConfig, MigrateHttpClient, MigrateHttpError};
use super::opensearch::fetch::{self, Fetched};
use super::opensearch::{self, Blobs, document, lucene};

/// Default `_bulk` batch size for `snapshot-import`.
pub const DEFAULT_SNAPSHOT_IMPORT_BATCH_SIZE: usize = 500;
/// A `_bulk` request is sent once it is this long, whatever its count.
const BULK_BYTES: usize = 8 * 1024 * 1024;
const BULK_RETRIES: u32 = 6;

/// Parsed CLI flags for `quorix migrate snapshot-import`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotImportArgs {
    /// Repository location (`--repo <fs-path|fs://path|s3://bucket/prefix>`).
    pub repo: String,
    /// Snapshot name to import (`--snapshot <name>`).
    pub snapshot: String,
    /// Target Quorix URL (`--target <url>`).
    pub target: String,
    /// Optional Basic Auth for the target cluster (`--user <user:pass>`).
    pub user: Option<String>,
    /// Optional PEM CA certificate path (`--ca-cert <path>`).
    pub ca_cert: Option<PathBuf>,
    /// Skip TLS certificate verification (`--insecure`).
    pub insecure: bool,
    /// Optional explicit index allowlist (`--indices <csv>`); supports wildcard patterns.
    pub indices: Option<Vec<String>>,
    /// Documents per `_bulk` batch (`--batch-size <N>`).
    pub batch_size: usize,
    /// Parse and plan without mutating the target cluster (`--dry-run`).
    pub dry_run: bool,
    /// Emit structured JSON output (`--json`).
    pub json: bool,
    /// Where the files of the segment at hand are kept (`--work-dir`), else the temporary
    /// directory of the system. It needs room for the largest segment.
    pub work_dir: Option<PathBuf>,
    /// File that lists the finished segments (`--state`).
    pub state: Option<PathBuf>,
}

/// What the snapshot holds of one index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotIndexResult {
    pub index: String,
    pub shards: usize,
    pub files: usize,
    pub bytes: u64,
    pub aliases: Vec<String>,
    /// Why its documents cannot be imported, if they cannot.
    pub refused: Option<String>,
    /// Live documents read from the segments.
    pub read: u64,
    /// Documents created in the target.
    pub created: u64,
    /// Documents that were there already and were left as they are.
    pub present: u64,
}

/// Full report produced by [`run_snapshot_import`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotImportReport {
    pub repo: String,
    pub snapshot: String,
    pub target: String,
    pub dry_run: bool,
    pub indices: Vec<SnapshotIndexResult>,
    pub elapsed_ms: u64,
    pub errors: Vec<String>,
    /// What the target lacks for the imported indices to work as they did.
    #[serde(default)]
    pub warnings: Vec<String>,
}

impl SnapshotImportReport {
    /// Returns exit code `0` when nothing stands in the way, `2` otherwise.
    #[must_use]
    pub fn exit_code(&self) -> u8 {
        if self.errors.is_empty() { 0 } else { 2 }
    }
}

#[derive(Debug, Clone)]
struct RepoReader {
    store: Arc<dyn QuorixObjectStore>,
    prefix: String,
}

impl RepoReader {
    fn prefixed(&self, rel: &str) -> String {
        let rel = rel.trim_start_matches('/');
        if self.prefix.is_empty() {
            rel.to_owned()
        } else {
            format!("{}/{}", self.prefix.trim_end_matches('/'), rel)
        }
    }
}

impl Blobs for RepoReader {
    fn read<'a>(
        &'a self,
        path: &'a str,
        limit: u64,
    ) -> quorix_common::BoxFuture<'a, Result<Vec<u8>, String>> {
        Box::pin(async move {
            let key = self.prefixed(path);
            let failed = |err: ObjectStoreError| format!("{path}: {err}");
            // The size first, so that a blob longer than it may be is never held in memory.
            let size = self.store.head(&key).await.map_err(failed)?.size;
            if size > limit {
                return Err(format!(
                    "{path}: {size} bytes, more than the {limit} it may have"
                ));
            }
            let (bytes, _) = self.store.get_bytes(&key).await.map_err(failed)?;
            Ok(bytes)
        })
    }

    fn read_range<'a>(
        &'a self,
        path: &'a str,
        range: std::ops::Range<u64>,
    ) -> quorix_common::BoxFuture<'a, Result<Vec<u8>, String>> {
        Box::pin(async move {
            self.store
                .get_range(&self.prefixed(path), range)
                .await
                .map_err(|err| format!("{path}: {err}"))
        })
    }
}

fn map_object_store_err(err: ObjectStoreError) -> MigrateHttpError {
    MigrateHttpError::Io(format!("snapshot repository: {err}"))
}

/// Runs `snapshot-import` from the repository encoded in `args.repo` into `args.target`.
pub async fn run_snapshot_import(
    args: &SnapshotImportArgs,
) -> Result<SnapshotImportReport, MigrateHttpError> {
    let target = MigrateHttpClient::new(
        HttpClientConfig::new(&args.target)
            .with_basic_auth(args.user.clone())
            .with_ca_cert(args.ca_cert.clone())
            .with_insecure(args.insecure),
    )?;
    let reader = build_repo_reader(&args.repo)?;
    run_snapshot_import_with_reader(&reader, &target, args).await
}

/// Runs `snapshot-import` using a pre-built object store (local, S3, or `SimObjectStore`).
pub async fn run_snapshot_import_with_store(
    store: Arc<dyn QuorixObjectStore>,
    target: &MigrateHttpClient,
    args: &SnapshotImportArgs,
) -> Result<SnapshotImportReport, MigrateHttpError> {
    let reader = RepoReader {
        store,
        prefix: String::new(),
    };
    run_snapshot_import_with_reader(&reader, target, args).await
}

fn build_repo_reader(repo: &str) -> Result<RepoReader, MigrateHttpError> {
    if let Some(rest) = repo.strip_prefix("s3://") {
        let (bucket, prefix) = match rest.split_once('/') {
            Some((bucket, prefix)) => (bucket, prefix.trim_matches('/')),
            None => (rest, ""),
        };
        if bucket.is_empty() {
            return Err(MigrateHttpError::InvalidUrl(format!(
                "s3 repository URL [{repo}] is missing a bucket name"
            )));
        }
        let region = std::env::var("AWS_REGION")
            .or_else(|_| std::env::var("AWS_DEFAULT_REGION"))
            .unwrap_or_else(|_| "us-east-1".to_owned());
        let endpoint = std::env::var("AWS_ENDPOINT_URL_S3")
            .or_else(|_| std::env::var("AWS_ENDPOINT_URL"))
            .ok();
        let allow_http = endpoint
            .as_deref()
            .is_some_and(|e| e.starts_with("http://"));
        let config = ObjectStoreBackendConfig::S3 {
            bucket: bucket.to_owned(),
            region,
            endpoint,
            access_key_id: std::env::var("AWS_ACCESS_KEY_ID").ok(),
            secret_access_key: std::env::var("AWS_SECRET_ACCESS_KEY").ok(),
            allow_http,
            express_one_zone: false,
        };
        let store = CloudObjectStore::from_config(&config).map_err(map_object_store_err)?;
        return Ok(RepoReader {
            store: Arc::new(store),
            prefix: prefix.to_owned(),
        });
    }

    let raw = repo
        .strip_prefix("fs://")
        .or_else(|| repo.strip_prefix("file://"))
        .unwrap_or(repo);
    let root = PathBuf::from(raw);
    if !root.exists() {
        return Err(MigrateHttpError::Io(format!(
            "snapshot repository path [{}] does not exist",
            root.display()
        )));
    }
    if !root.is_dir() {
        return Err(MigrateHttpError::Io(format!(
            "snapshot repository path [{}] is not a directory",
            root.display()
        )));
    }
    let root = std::fs::canonicalize(&root).unwrap_or(root);
    let store = CloudObjectStore::from_config(&ObjectStoreBackendConfig::Local { root })
        .map_err(map_object_store_err)?;
    Ok(RepoReader {
        store: Arc::new(store),
        prefix: String::new(),
    })
}

async fn run_snapshot_import_with_reader(
    repo: &RepoReader,
    target: &MigrateHttpClient,
    args: &SnapshotImportArgs,
) -> Result<SnapshotImportReport, MigrateHttpError> {
    let started = Instant::now();
    let mut report = SnapshotImportReport {
        repo: args.repo.clone(),
        snapshot: args.snapshot.clone(),
        target: target.base_url().to_owned(),
        dry_run: args.dry_run,
        indices: Vec::new(),
        elapsed_ms: 0,
        errors: Vec::new(),
        warnings: Vec::new(),
    };
    let snapshot = opensearch::open(repo, &args.snapshot)
        .await
        .map_err(MigrateHttpError::Io)?;
    let mut chosen = Vec::new();
    for name in snapshot.indices.keys() {
        // System indices are the cluster's own, not the user's data.
        let wanted = match args.indices.as_deref() {
            Some(patterns) => index_selected(name, patterns),
            None => !name.starts_with('.'),
        };
        if !wanted {
            continue;
        }
        let index = opensearch::index(repo, &snapshot, name)
            .await
            .map_err(MigrateHttpError::Io)?;
        let mut refused = index.refusal();
        for files in &index.shards {
            if refused.is_none() {
                refused = fetch::refusal(files).map_err(MigrateHttpError::Io)?;
            }
        }
        if let Some(why) = &refused {
            report.errors.push(format!(
                "index [{name}] cannot be imported: {why}; leave it out with --indices"
            ));
        }
        report.indices.push(SnapshotIndexResult {
            index: name.clone(),
            shards: index.shards.len(),
            files: index.shards.iter().map(Vec::len).sum(),
            bytes: index
                .shards
                .iter()
                .flatten()
                .fold(0, |sum, file| sum.saturating_add(file.length)),
            aliases: index.aliases.keys().cloned().collect(),
            refused,
            read: 0,
            created: 0,
            present: 0,
        });
        chosen.push(index);
    }
    if chosen.is_empty() {
        report
            .errors
            .push("no index of the snapshot is selected".to_owned());
    }
    if !args.dry_run && report.errors.is_empty() {
        let header = format!(
            "import into cluster {} of snapshot {}",
            cluster_uuid(target).await.map_err(MigrateHttpError::Io)?,
            snapshot.uuid
        );
        let state = State::open(args.state.as_deref(), &header).map_err(MigrateHttpError::Io)?;
        for index in &chosen {
            if state.has_finished(&index.id)
                && !target
                    .head_exists(&format!("/{}", index.name))
                    .await
                    .map_err(|err| MigrateHttpError::Io(err.to_string()))?
            {
                report.errors.push(format!(
                    "index [{}]: the state file has finished segments of it and the target does \
                     not have it; remove the state file to import it again",
                    index.name
                ));
            }
        }
        if !report.errors.is_empty() {
            report.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            return Ok(report);
        }
        let work = WorkDir::new(args.work_dir.as_deref()).map_err(MigrateHttpError::Io)?;
        let batch = args.batch_size.clamp(1, 10_000);
        let mut run = Run {
            work: &work,
            state,
            batch,
        };
        for (index, result) in chosen.iter().zip(&mut report.indices) {
            let imported =
                import_index(repo, target, index, &mut run, result, &mut report.warnings).await;
            if let Err(why) = imported {
                report.errors.push(format!("index [{}]: {why}", index.name));
                break;
            }
        }
    }
    report.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(report)
}

/// The segments that are done, one line each in the file of `--state`. A line `begun <segment>`
/// says that its documents were being written.
struct State {
    done: BTreeSet<String>,
    file: Option<std::fs::File>,
}

impl State {
    /// Whether a segment of the index with this id is done.
    fn has_finished(&self, index: &str) -> bool {
        self.done
            .iter()
            .any(|line| line.split('/').next() == Some(index))
    }

    /// `header` names the target and the snapshot; a file of another pair is refused, for its
    /// finished segments are not in this target.
    fn open(path: Option<&std::path::Path>, header: &str) -> Result<Self, String> {
        let Some(path) = path else {
            return Ok(Self {
                done: BTreeSet::new(),
                file: None,
            });
        };
        let failed = |err: std::io::Error| format!("{}: {err}", path.display());
        let (done, new): (BTreeSet<String>, bool) = match std::fs::read_to_string(path) {
            Ok(text) if text.is_empty() => (BTreeSet::new(), true),
            Ok(text) => {
                let mut lines = text.lines();
                let first = lines.next().unwrap_or_default();
                if first != header {
                    return Err(format!(
                        "{}: this state file is of another import ([{first}], and this is \
                         [{header}]); give each target and snapshot its own",
                        path.display()
                    ));
                }
                (lines.map(str::to_owned).collect(), false)
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => (BTreeSet::new(), true),
            Err(err) => return Err(failed(err)),
        };
        let file = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(path)
            .map_err(failed)?;
        let mut state = Self {
            done,
            file: Some(file),
        };
        if new {
            state.line(header)?;
        }
        Ok(state)
    }

    fn begun(&mut self, segment: &str) -> Result<(), String> {
        self.line(&format!("begun {segment}"))
    }

    fn line(&mut self, line: &str) -> Result<(), String> {
        if let Some(file) = &mut self.file {
            writeln!(file, "{line}")
                .and_then(|()| file.sync_data())
                .map_err(|err| format!("state file: {err}"))?;
        }
        Ok(())
    }

    fn finished(&mut self, segment: String) -> Result<(), String> {
        self.line(&segment)?;
        self.done.insert(segment);
        Ok(())
    }
}

/// A directory of this run alone, removed at its end.
struct WorkDir(PathBuf);

impl WorkDir {
    fn new(parent: Option<&std::path::Path>) -> Result<Self, String> {
        let parent = parent.map_or_else(std::env::temp_dir, std::path::Path::to_path_buf);
        let path = parent.join(format!("quorix-snapshot-import-{}", uuid_like()));
        std::fs::create_dir_all(&path).map_err(|err| format!("{}: {err}", path.display()))?;
        Ok(Self(path))
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.0) {
            eprintln!(
                "level=warn component=migrate event=work_dir_left path={} error={err}",
                self.0.display()
            );
        }
    }
}

fn uuid_like() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos());
    format!(
        "{}-{time}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

/// What the indices of one run share.
struct Run<'a> {
    work: &'a WorkDir,
    state: State,
    /// Documents per `_bulk` request.
    batch: usize,
}

async fn import_index(
    repo: &RepoReader,
    target: &MigrateHttpClient,
    index: &opensearch::Index,
    run: &mut Run<'_>,
    result: &mut SnapshotIndexResult,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    create_index(target, index).await?;
    let mut checked = false;
    for (shard, files) in index.shards.iter().enumerate() {
        let local = run.work.0.join(format!("{}-{shard}", index.id));
        std::fs::create_dir_all(&local).map_err(|err| format!("{}: {err}", local.display()))?;
        let directory = format!("indices/{}/{shard}", index.id);
        let fetched = Fetched::new(repo, directory, files, local);
        for committed in lucene::commit(&fetched, fetched.commit()?).await? {
            // The id of the segment and its deletes: a later snapshot of it is another one.
            let key = format!(
                "{}/{shard}/{}/{}/{}",
                index.id,
                committed.name,
                u128::from_be_bytes(committed.id),
                committed.del_count + committed.soft_del_count
            );
            if run.state.done.contains(&key) {
                continue;
            }
            if !checked {
                writable(target, &index.name).await?;
                checked = true;
            }
            // Said before the first write: a segment that is begun and not finished may stand
            // in the index in part. A further run completes it.
            run.state.begun(&key)?;
            let read = import_segment(target, index, &fetched, &committed, run.batch, result)
                .await
                .map_err(|why| {
                    format!(
                        "shard {shard}, segment {}: {why}; documents of this segment may be \
                         written in part, a further run with the same `--state` completes it",
                        committed.name
                    )
                })?;
            result.read += read;
            run.state.finished(key)?;
            fetched.forget(&committed.name)?;
        }
    }
    complete(target, index, warnings).await
}

/// The settings that wait until the documents are there: a pipeline would change them a second
/// time, and a block would refuse them.
fn is_deferred(key: &str) -> bool {
    matches!(key, "index.default_pipeline" | "index.final_pipeline")
        || key.starts_with("index.blocks.")
}

async fn cluster_uuid(target: &MigrateHttpClient) -> Result<String, String> {
    let (status, reply) = target.get_json("/").await.map_err(|err| err.to_string())?;
    reply["cluster_uuid"]
        .as_str()
        .filter(|_| status.is_success())
        .map(str::to_owned)
        .ok_or_else(|| format!("the target does not say which cluster it is: HTTP {status}"))
}

/// The settings the target index has now, by their flat keys.
async fn target_settings(
    target: &MigrateHttpClient,
    index: &str,
) -> Result<Map<String, Value>, String> {
    let (status, reply) = target
        .get_json(&format!("/{index}/_settings?flat_settings=true"))
        .await
        .map_err(|err| err.to_string())?;
    reply[index]["settings"]
        .as_object()
        .filter(|_| status.is_success())
        .cloned()
        .ok_or_else(|| format!("reading its settings failed with HTTP {status}: {reply}"))
}

/// Whether documents can be written to the index as they were stored.
async fn writable(target: &MigrateHttpClient, index: &str) -> Result<(), String> {
    let settings = target_settings(target, index).await?;
    let text = |key: &str| settings.get(key).and_then(Value::as_str);
    if let Some(pipeline) = text("index.final_pipeline").filter(|p| *p != "_none") {
        return Err(format!(
            "it has the final pipeline [{pipeline}], which no request can pass by and which would \
             run over the stored documents again; remove `index.final_pipeline` for the import and \
             set it again"
        ));
    }
    for block in ["write", "read_only", "read_only_allow_delete"] {
        let key = format!("index.blocks.{block}");
        if text(&key) == Some("true") {
            return Err(format!(
                "it has `{key}`; remove it for the import and set it again"
            ));
        }
    }
    Ok(())
}

/// Gives the index, now that its documents are there, what the snapshot had and was left out:
/// pipelines, then aliases, then blocks, which could refuse the other two.
async fn complete(
    target: &MigrateHttpClient,
    index: &opensearch::Index,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let have = target_settings(target, &index.name).await?;
    let missing = |blocks: bool| -> Map<String, Value> {
        index
            .settings
            .iter()
            .filter(|(key, _)| {
                is_deferred(key)
                    && key.starts_with("index.blocks.") == blocks
                    && !have.contains_key(*key)
            })
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    };
    for key in ["index.default_pipeline", "index.final_pipeline"] {
        let Some(pipeline) = index.settings.get(key).and_then(Value::as_str) else {
            continue;
        };
        if pipeline == "_none" {
            continue;
        }
        let found = match opensearch::url_name(pipeline) {
            Ok(id) => target
                .get_json(&format!("/_ingest/pipeline/{id}"))
                .await
                .map_err(|err| err.to_string())?
                .0
                .is_success(),
            Err(_) => false,
        };
        if !found {
            warnings.push(format!(
                "index [{}]: `{key}` names the pipeline [{pipeline}], which the target does not \
                 have; create it before anything else writes to the index",
                index.name
            ));
        }
    }
    put_settings(target, &index.name, missing(false), warnings).await?;
    add_aliases(target, index).await?;
    put_settings(target, &index.name, missing(true), warnings).await
}

async fn put_settings(
    target: &MigrateHttpClient,
    index: &str,
    settings: Map<String, Value>,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    if settings.is_empty() {
        return Ok(());
    }
    let keys = settings.keys().cloned().collect::<Vec<_>>().join(", ");
    let (status, reply) = target
        .put_json(&format!("/{index}/_settings"), &Value::Object(settings))
        .await
        .map_err(|err| err.to_string())?;
    if !status.is_success() {
        warnings.push(format!(
            "index [{index}]: setting {keys} failed with HTTP {status}: {reply}"
        ));
    }
    Ok(())
}

/// Writes the live documents of one segment and returns how many there were.
async fn import_segment<B: opensearch::Blobs>(
    target: &MigrateHttpClient,
    index: &opensearch::Index,
    fetched: &Fetched<'_, B>,
    committed: &lucene::segments::Committed,
    batch: usize,
    result: &mut SnapshotIndexResult,
) -> Result<u64, String> {
    let mut live = lucene::segment(fetched, committed).await?;
    let mut body = Vec::new();
    let mut held = 0;
    let mut read = 0;
    while let Some(document) = live.next_live()? {
        // A child of a `nested` field is a document of its own without id and source.
        if document.source.is_none() && has_nested(&index.mappings) {
            continue;
        }
        document::create(&index.name, document, &mut body)?;
        held += 1;
        read += 1;
        if held == batch || body.len() >= BULK_BYTES {
            send(target, &mut body, result).await?;
            held = 0;
        }
    }
    send(target, &mut body, result).await?;
    if !has_nested(&index.mappings) && read != u64::from(live.live) {
        return Err(format!("{read} documents read, and {} are live", live.live));
    }
    Ok(read)
}

fn has_nested(mappings: &Value) -> bool {
    match mappings {
        Value::Object(map) => {
            map.get("type").and_then(Value::as_str) == Some("nested")
                || map.values().any(has_nested)
        }
        _ => false,
    }
}

async fn create_index(target: &MigrateHttpClient, index: &opensearch::Index) -> Result<(), String> {
    let path = format!("/{}", index.name);
    if target
        .head_exists(&path)
        .await
        .map_err(|err| err.to_string())?
    {
        return Ok(());
    }
    let mut kept = index.settings.clone();
    kept.retain(|key, _| !is_deferred(key));
    let settings = strip_readonly_settings(&Value::Object(kept));
    let body = json!({ "settings": settings, "mappings": index.mappings });
    let (status, reply) = target
        .put_json(&path, &body)
        .await
        .map_err(|err| err.to_string())?;
    if !status.is_success() {
        return Err(format!("creating it failed with HTTP {status}: {reply}"));
    }
    Ok(())
}

async fn add_aliases(target: &MigrateHttpClient, index: &opensearch::Index) -> Result<(), String> {
    let (status, reply) = target
        .get_json(&format!("/{}/_alias", index.name))
        .await
        .map_err(|err| err.to_string())?;
    // An alias that is there is left: adding it again is a change that a block refuses.
    let have = reply[&index.name]["aliases"]
        .as_object()
        .filter(|_| status.is_success());
    let actions: Vec<Value> = index
        .aliases
        .iter()
        .filter(|(alias, _)| have.is_none_or(|have| !have.contains_key(*alias)))
        .map(|(alias, config)| {
            let mut add = config.as_object().cloned().unwrap_or_default();
            add.insert("index".to_owned(), Value::String(index.name.clone()));
            add.insert("alias".to_owned(), Value::String(alias.clone()));
            json!({ "add": add })
        })
        .collect();
    if actions.is_empty() {
        return Ok(());
    }
    let (status, reply) = target
        .post_json("/_aliases", &json!({ "actions": actions }))
        .await
        .map_err(|err| err.to_string())?;
    if !status.is_success() {
        return Err(format!(
            "adding its aliases failed with HTTP {status}: {reply}"
        ));
    }
    Ok(())
}

/// Sends what `body` holds and empties it. A conflict means that the document is there.
async fn send(
    target: &MigrateHttpClient,
    body: &mut Vec<u8>,
    result: &mut SnapshotIndexResult,
) -> Result<(), String> {
    if body.is_empty() {
        return Ok(());
    }
    let mut attempt = 0;
    loop {
        let (status, reply) = target
            .post_ndjson("/_bulk?pipeline=_none", body)
            .await
            .map_err(|err| err.to_string())?;
        let items = reply["items"].as_array();
        // A refusal of the whole request, or of items for lack of room, is tried again.
        let busy = status.as_u16() == 429
            || status.as_u16() == 503
            || items.is_some_and(|items| {
                items
                    .iter()
                    .any(|item| matches!(item["create"]["status"].as_u64(), Some(429 | 503)))
            });
        if busy && attempt < BULK_RETRIES {
            attempt += 1;
            tokio::time::sleep(std::time::Duration::from_millis(250 << attempt)).await;
            continue;
        }
        let Some(items) = items.filter(|_| status.is_success()) else {
            return Err(format!("_bulk failed with HTTP {status}: {reply}"));
        };
        let (mut created, mut present) = (0, 0);
        for item in items {
            match item["create"]["status"].as_u64() {
                Some(200 | 201) => created += 1,
                Some(409) => present += 1,
                _ => return Err(format!("_bulk refused a document: {}", item["create"])),
            }
        }
        result.created += created;
        result.present += present;
        body.clear();
        return Ok(());
    }
}

fn index_selected(name: &str, patterns: &[String]) -> bool {
    patterns.iter().any(|pattern| {
        if pattern.contains('*') || pattern.contains('?') {
            quorix_common::wildcard_match(pattern, name)
        } else {
            pattern == name
        }
    })
}

/// The report as text.
#[must_use]
pub fn format_snapshot_import_report(report: &SnapshotImportReport) -> String {
    let mode = if report.dry_run { "DRY-RUN" } else { "APPLY" };
    let mut out = format!(
        "Quorix Migrate snapshot-import ({mode})\nRepo: {}\nSnapshot: {}\nTarget: {}\n\n",
        report.repo, report.snapshot, report.target
    );
    for index in &report.indices {
        let status = if index.refused.is_some() {
            "REFUSED"
        } else {
            "READ"
        };
        out.push_str(&format!(
            "  [{status}] {}: shards={} files={} bytes={} documents={} created={} present={}\n",
            index.index,
            index.shards,
            index.files,
            index.bytes,
            index.read,
            index.created,
            index.present
        ));
        if !index.aliases.is_empty() {
            out.push_str(&format!("         aliases: {}\n", index.aliases.join(", ")));
        }
    }
    for warning in &report.warnings {
        out.push_str(&format!("warning: {warning}\n"));
    }
    for err in &report.errors {
        out.push_str(&format!("error: {err}\n"));
    }
    out.push_str(if report.exit_code() == 0 {
        "\nResult: PASS\n"
    } else {
        "\nResult: FAIL\n"
    });
    out
}
