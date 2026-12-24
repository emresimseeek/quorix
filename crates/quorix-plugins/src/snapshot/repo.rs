//! Snapshot repository registry supporting `fs`, `s3`, `gcs`, `azure`, and `sim` backends
//! over [`QuorixObjectStore`].

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, RwLock};

use quorix_common::{QuorixClock, SystemClock};
use quorix_ml::SsrfPolicy;
use quorix_storage::{
    CloudObjectStore, ObjectStoreBackendConfig, ObjectStoreError, PutCasMode, QuorixObjectStore,
    SimObjectStore,
};

use crate::snapshot::json::{SnapJson, escape_json};

const REDACTED_SETTING: &str = "[REDACTED]";

fn is_sensitive_setting(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "secret_access_key"
            | "aws_secret_access_key"
            | "session_token"
            | "aws_session_token"
            | "access_key"
            | "secret_key"
            | "sas_token"
            | "password"
            | "token"
            | "service_account_key"
            | "credentials"
    )
}

fn parse_repo_json(
    name: &str,
    body: &[u8],
) -> Result<(RepositoryType, BTreeMap<String, String>), RepositoryError> {
    if name.trim().is_empty() {
        return Err(RepositoryError::Invalid(
            "repository name must not be empty".to_owned(),
        ));
    }
    if name.contains([' ', '"', '*', '\\', '<', '|', ',', '>', '/', '?', '#']) {
        return Err(RepositoryError::Invalid(format!(
            "[{name}] must not contain the following characters [ , \", *, \\, <, |, ,, >, /, ?]"
        )));
    }
    let parsed = crate::snapshot::json::parse_snap_json(body).map_err(RepositoryError::Invalid)?;
    let raw_type = parsed
        .get("type")
        .and_then(SnapJson::as_str)
        .ok_or_else(|| RepositoryError::Invalid(format!("[{name}] repository type is missing")))?;
    let repo_type = RepositoryType::parse(raw_type).map_err(RepositoryError::Invalid)?;

    let mut settings = BTreeMap::new();
    if let Some(obj) = parsed.get("settings").and_then(SnapJson::as_object) {
        for (k, v) in obj {
            let s = match v {
                SnapJson::String(s) => s.clone(),
                SnapJson::Bool(b) => b.to_string(),
                SnapJson::Number(n) => {
                    if n.fract() == 0.0 {
                        format!("{}", *n as i64)
                    } else {
                        n.to_string()
                    }
                }
                other => other.to_json_string(),
            };
            settings.insert(k.clone(), s);
        }
    }
    Ok((repo_type, settings))
}

fn validate_repo_location(
    name: &str,
    location: &str,
    allowed_roots: &[PathBuf],
) -> Result<PathBuf, RepositoryError> {
    if allowed_roots.is_empty() {
        return Err(RepositoryError::Invalid(format!(
            "[{name}] location [{location}] doesn't match any of the locations specified by path.repo because this setting is empty"
        )));
    }
    let raw = Path::new(location);
    if raw.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(RepositoryError::Invalid(format!(
            "[{name}] location [{location}] must not contain parent directory traversal ('..')"
        )));
    }
    // A relative location lies below the first allowed root.
    let below_root = allowed_roots[0].join(raw);
    let normalized = normalize_path_allowing_missing(&below_root).map_err(|e| {
        RepositoryError::Invalid(format!(
            "[{name}] failed to resolve location [{location}]: {e}"
        ))
    })?;
    for root in allowed_roots {
        let Ok(canon_root) = normalize_path_allowing_missing(root) else {
            continue;
        };
        if normalized.starts_with(&canon_root) {
            return Ok(normalized);
        }
    }
    Err(RepositoryError::Invalid(format!(
        "[{name}] location [{location}] doesn't match any of the locations specified by path.repo"
    )))
}

/// Glob match where `*` stands for any run of characters.
fn glob_match(pattern: &str, text: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    let (first, rest) = parts.split_first().unwrap_or((&"", &[]));
    let Some(mut tail) = text.strip_prefix(first) else {
        return false;
    };
    let Some((last, middle)) = rest.split_last() else {
        return tail.is_empty();
    };
    for part in middle {
        let Some(at) = tail.find(part) else {
            return false;
        };
        tail = &tail[at + part.len()..];
    }
    tail.ends_with(last) && tail.len() >= last.len()
}

/// Checks the `url` of a `url` repository. Returns the local root for `file:` urls.
fn validate_repo_url(
    name: &str,
    url: &str,
    allowed_roots: &[PathBuf],
    allowed_urls: &[String],
) -> Result<Option<PathBuf>, RepositoryError> {
    let not_allowed = || {
        RepositoryError::Invalid(format!(
            "[{name}] file url [{url}] doesn't match any of the locations specified by path.repo or repositories.url.allowed_urls"
        ))
    };
    let Some((scheme, rest)) = url.split_once(':') else {
        return Err(RepositoryError::Invalid(format!(
            "[{name}] invalid url [{url}]"
        )));
    };
    if url.contains(['\\', '%']) || url.chars().any(char::is_control) {
        return Err(not_allowed());
    }
    match scheme {
        "file" => {
            let path = rest.strip_prefix("//").unwrap_or(rest);
            if !path.starts_with('/') {
                return Err(not_allowed());
            }
            validate_repo_location(name, path, allowed_roots)
                .map(Some)
                .map_err(|_| not_allowed())
        }
        "http" | "https" | "ftp" | "jar" => {
            let after = rest.strip_prefix("//").unwrap_or(rest);
            let authority = after.split(['/', '?', '#']).next().unwrap_or("");
            if authority.is_empty() || authority.contains('@') {
                return Err(not_allowed());
            }
            if allowed_urls.iter().any(|p| glob_match(p, url)) {
                Ok(None)
            } else {
                Err(not_allowed())
            }
        }
        other => Err(RepositoryError::Invalid(format!(
            "[{name}] unsupported url protocol [{other}]"
        ))),
    }
}

fn normalize_path_allowing_missing(path: &Path) -> std::io::Result<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut existing = abs.as_path();
    let mut suffix = Vec::new();
    while !existing.exists() {
        let Some(file_name) = existing.file_name() else {
            break;
        };
        suffix.push(file_name.to_os_string());
        let Some(parent) = existing.parent() else {
            break;
        };
        existing = parent;
    }
    let mut resolved = std::fs::canonicalize(existing)?;
    for part in suffix.into_iter().rev() {
        resolved.push(part);
    }
    Ok(resolved)
}

fn validate_s3_endpoint(
    name: &str,
    endpoint: &str,
    allow_private_for_tests: bool,
) -> Result<(), RepositoryError> {
    let policy = if allow_private_for_tests {
        SsrfPolicy::for_tests_with_patterns(std::iter::empty::<&str>())
    } else {
        SsrfPolicy::from_patterns(std::iter::empty::<&str>())
    }
    .map_err(|e| RepositoryError::Invalid(e.to_string()))?;

    policy.validate_url(endpoint).map_err(|e| {
        RepositoryError::Invalid(format!("[{name}] invalid S3 endpoint [{endpoint}]: {e}"))
    })?;
    Ok(())
}

/// Supported snapshot repository backend types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RepositoryType {
    /// Local filesystem repository (`fs`).
    Fs,
    /// Amazon S3 or S3-compatible repository (`s3`).
    S3,
    /// Google Cloud Storage repository (`gcs`).
    Gcs,
    /// Azure Blob Storage repository (`azure`).
    Azure,
    /// Deterministic in-memory [`SimObjectStore`] repository (`sim`).
    Sim,
    /// Read-only repository addressed by URL (`url`).
    Url,
}

impl RepositoryType {
    /// Parses a repository `type` string from REST payloads.
    ///
    /// # Errors
    ///
    /// Returns an error string for unsupported repository types.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fs" | "local" => Ok(Self::Fs),
            "s3" => Ok(Self::S3),
            "gcs" => Ok(Self::Gcs),
            "azure" => Ok(Self::Azure),
            "sim" | "memory" | "in_memory" => Ok(Self::Sim),
            "url" => Ok(Self::Url),
            other => Err(format!("unknown repository type [{other}]")),
        }
    }

    /// Returns the OpenSearch canonical type string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fs => "fs",
            Self::S3 => "s3",
            Self::Gcs => "gcs",
            Self::Azure => "azure",
            Self::Sim => "sim",
            Self::Url => "url",
        }
    }
}

impl fmt::Display for RepositoryType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Registered snapshot repository metadata and backing [`QuorixObjectStore`].
#[derive(Clone)]
pub struct SnapshotRepository {
    /// Repository name.
    pub name: String,
    /// Backend type (`fs`, `s3`, `gcs`, `azure`, `sim`).
    pub repo_type: RepositoryType,
    /// Key-value settings map preserved for `GET /_snapshot/{repository}`.
    pub settings: BTreeMap<String, String>,
    /// Optional key prefix inside the bucket/container (`base_path`).
    pub base_path: String,
    /// Backing object store implementation.
    pub store: Arc<dyn QuorixObjectStore>,
}

impl fmt::Debug for SnapshotRepository {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SnapshotRepository")
            .field("name", &self.name)
            .field("repo_type", &self.repo_type)
            .field("base_path", &self.base_path)
            .finish_non_exhaustive()
    }
}

impl SnapshotRepository {
    /// Whether snapshots can only be read from this repository.
    #[must_use]
    pub fn read_only(&self) -> bool {
        self.repo_type == RepositoryType::Url
            || self.settings.get("readonly").is_some_and(|v| v == "true")
    }

    /// Normalizes a logical object key under this repository's `base_path`.
    #[must_use]
    pub fn object_key(&self, relative: &str) -> String {
        let rel = relative.trim_matches('/');
        if self.base_path.is_empty() {
            rel.to_owned()
        } else if rel.is_empty() {
            self.base_path.clone()
        } else {
            format!("{}/{rel}", self.base_path)
        }
    }

    /// Serializes this repository descriptor into the OpenSearch JSON shape with secrets redacted.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"type\":\"");
        out.push_str(self.repo_type.as_str());
        out.push_str("\",\"settings\":{");
        for (i, (k, v)) in self.settings.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&escape_json(k));
            out.push_str("\":\"");
            if is_sensitive_setting(k) {
                out.push_str(REDACTED_SETTING);
            } else {
                out.push_str(&escape_json(v));
            }
            out.push('"');
        }
        out.push_str("}}");
        out
    }
}

/// Verified node entry returned by `POST /_snapshot/{repository}/_verify`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedNode {
    /// Node identifier.
    pub id: String,
    /// Node display name.
    pub name: String,
}

/// Result of `POST /_snapshot/{repository}/_verify`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepositoryVerifyResult {
    /// Nodes that passed the write/read/delete probe.
    pub nodes: Vec<VerifiedNode>,
}

/// Result of `POST /_snapshot/{repository}/_cleanup`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepositoryCleanupResult {
    /// Number of unreferenced content-addressed blobs deleted.
    pub deleted_blobs: usize,
    /// Total bytes reclaimed from deleted blobs.
    pub deleted_bytes: u64,
    /// Blob hashes retained because at least one snapshot manifest references them.
    pub retained_blobs: usize,
}

/// Errors produced by repository registry operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RepositoryError {
    /// Repository does not exist (`404 repository_missing_exception`).
    Missing(String),
    /// Invalid repository definition (`400 repository_exception`).
    Invalid(String),
    /// Backing object store failed (`500 repository_verification_exception`).
    Store(String),
}

impl RepositoryError {
    /// Maps this error to an OpenSearch HTTP status code.
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        match self {
            Self::Missing(_) => 404,
            Self::Invalid(_) => 400,
            Self::Store(_) => 500,
        }
    }

    /// Maps this error to an OpenSearch exception type string.
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        match self {
            Self::Missing(_) => "repository_missing_exception",
            Self::Invalid(_) => "repository_exception",
            Self::Store(_) => "repository_verification_exception",
        }
    }
}

impl fmt::Display for RepositoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(name) => write!(f, "[{name}] missing"),
            Self::Invalid(msg) | Self::Store(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for RepositoryError {}

impl From<ObjectStoreError> for RepositoryError {
    fn from(err: ObjectStoreError) -> Self {
        Self::Store(err.to_string())
    }
}

/// Thread-safe registry of snapshot repositories.
pub struct RepositoryRegistry {
    clock: Arc<dyn QuorixClock>,
    node_id: String,
    node_name: String,
    allowed_repo_paths: RwLock<Vec<PathBuf>>,
    allow_private_s3_endpoints_for_tests: bool,
    allowed_urls: RwLock<Vec<String>>,
    repos: RwLock<BTreeMap<String, SnapshotRepository>>,
}

impl fmt::Debug for RepositoryRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<String> = self
            .repos
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .keys()
            .cloned()
            .collect();
        f.debug_struct("RepositoryRegistry")
            .field("node_id", &self.node_id)
            .field("repos", &names)
            .finish()
    }
}

impl Default for RepositoryRegistry {
    fn default() -> Self {
        Self::new(
            Arc::new(SystemClock::new()),
            "quorix-node-1",
            "quorix-node-1",
        )
    }
}

impl RepositoryRegistry {
    /// Creates an empty [`RepositoryRegistry`] with no `path.repo` roots allowed by default.
    #[must_use]
    pub fn new(
        clock: Arc<dyn QuorixClock>,
        node_id: impl Into<String>,
        node_name: impl Into<String>,
    ) -> Self {
        Self {
            clock,
            node_id: node_id.into(),
            node_name: node_name.into(),
            allowed_repo_paths: RwLock::new(Vec::new()),
            allow_private_s3_endpoints_for_tests: false,
            allowed_urls: RwLock::new(Vec::new()),
            repos: RwLock::new(BTreeMap::new()),
        }
    }

    /// Configures the `path.repo` allowlist for `fs` snapshot repositories.
    #[must_use]
    pub fn with_allowed_repo_paths(self, paths: impl IntoIterator<Item = PathBuf>) -> Self {
        self.set_allowed_repo_paths(paths);
        self
    }

    /// Updates the `path.repo` allowlist for `fs` snapshot repositories.
    pub fn set_allowed_repo_paths(&self, paths: impl IntoIterator<Item = PathBuf>) {
        let mut guard = self
            .allowed_repo_paths
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = paths.into_iter().collect();
    }

    /// Sets the `repositories.url.allowed_urls` patterns for `url` repositories.
    pub fn set_allowed_urls(&self, patterns: impl IntoIterator<Item = String>) {
        *self
            .allowed_urls
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = patterns.into_iter().collect();
    }

    /// Explicitly allows loopback/private S3 endpoints (intended for local mock tests only).
    #[must_use]
    pub fn with_allow_private_s3_endpoints_for_tests(mut self, allow: bool) -> Self {
        self.allow_private_s3_endpoints_for_tests = allow;
        self
    }

    /// Registers a pre-built repository backed by any [`QuorixObjectStore`].
    pub fn register_with_store(
        &self,
        name: impl Into<String>,
        repo_type: RepositoryType,
        settings: BTreeMap<String, String>,
        store: Arc<dyn QuorixObjectStore>,
    ) -> SnapshotRepository {
        let name = name.into();
        let base_path = settings
            .get("base_path")
            .map(|p| p.trim_matches('/').to_owned())
            .unwrap_or_default();
        let repo = SnapshotRepository {
            name: name.clone(),
            repo_type,
            settings,
            base_path,
            store,
        };
        self.repos
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(name, repo.clone());
        repo
    }

    /// Creates a repository from JSON without registering it in memory.
    ///
    /// Used when a node verifies settings for a `PUT /_snapshot/{repo}` request before the
    /// repository is saved to cluster state.
    ///
    /// # Errors
    ///
    /// Returns [`RepositoryError`] if the type or settings are invalid.
    pub fn build_temp_from_json(
        &self,
        name: &str,
        body: &[u8],
    ) -> Result<SnapshotRepository, RepositoryError> {
        let (repo_type, settings) = parse_repo_json(name, body)?;
        let store = self.build_store(name, repo_type, &settings)?;
        let base_path = settings
            .get("base_path")
            .map(|s| s.trim_matches('/').to_owned())
            .unwrap_or_default();
        Ok(SnapshotRepository {
            name: name.to_owned(),
            repo_type,
            settings,
            base_path,
            store,
        })
    }

    /// Parses and registers a repository from a JSON request body.
    ///
    /// # Errors
    ///
    /// Returns [`RepositoryError::Invalid`] if the type or settings are invalid.
    pub fn create_from_json(
        &self,
        name: &str,
        body: &[u8],
    ) -> Result<SnapshotRepository, RepositoryError> {
        let (repo_type, settings) = parse_repo_json(name, body)?;
        let store = self.build_store(name, repo_type, &settings)?;
        Ok(self.register_with_store(name, repo_type, settings, store))
    }

    fn build_store(
        &self,
        name: &str,
        repo_type: RepositoryType,
        settings: &BTreeMap<String, String>,
    ) -> Result<Arc<dyn QuorixObjectStore>, RepositoryError> {
        match repo_type {
            RepositoryType::Sim => Ok(Arc::new(SimObjectStore::with_seed(
                Arc::clone(&self.clock),
                0,
            ))),
            RepositoryType::Fs => {
                let location = settings.get("location").ok_or_else(|| {
                    RepositoryError::Invalid(format!(
                        "[{name}] location property is required for [fs] repository"
                    ))
                })?;
                let allowed = self
                    .allowed_repo_paths
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                let root = validate_repo_location(name, location, &allowed)?;
                let config = ObjectStoreBackendConfig::Local { root };
                let store = CloudObjectStore::from_config(&config)
                    .map_err(|e| RepositoryError::Store(e.to_string()))?;
                Ok(Arc::new(store))
            }
            RepositoryType::Url => {
                let url = settings
                    .get("url")
                    .ok_or_else(|| RepositoryError::Invalid(format!("[{name}] missing url")))?;
                let allowed_roots = self
                    .allowed_repo_paths
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                let allowed_urls = self
                    .allowed_urls
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                let config = match validate_repo_url(name, url, &allowed_roots, &allowed_urls)? {
                    Some(root) => ObjectStoreBackendConfig::Local { root },
                    // Remote URLs are never fetched from here.
                    None => ObjectStoreBackendConfig::InMemory,
                };
                let store = CloudObjectStore::from_config(&config)
                    .map_err(|e| RepositoryError::Store(e.to_string()))?;
                Ok(Arc::new(store))
            }
            RepositoryType::S3 => {
                let bucket = settings.get("bucket").cloned().ok_or_else(|| {
                    RepositoryError::Invalid(format!(
                        "[{name}] bucket property is required for [s3] repository"
                    ))
                })?;
                let region = settings
                    .get("region")
                    .cloned()
                    .unwrap_or_else(|| "us-east-1".to_owned());
                let endpoint = settings.get("endpoint").cloned();
                if let Some(ref ep) = endpoint {
                    validate_s3_endpoint(name, ep, self.allow_private_s3_endpoints_for_tests)?;
                }
                let access_key_id = settings.get("access_key_id").cloned();
                let secret_access_key = settings.get("secret_access_key").cloned();
                let allow_http = settings.get("allow_http").is_some_and(|v| v == "true");
                let config = ObjectStoreBackendConfig::S3 {
                    bucket,
                    region,
                    endpoint,
                    access_key_id,
                    secret_access_key,
                    allow_http,
                    express_one_zone: false,
                };
                let store = CloudObjectStore::from_config(&config)
                    .map_err(|e| RepositoryError::Store(e.to_string()))?;
                Ok(Arc::new(store))
            }
            RepositoryType::Gcs => {
                let bucket = settings.get("bucket").cloned().ok_or_else(|| {
                    RepositoryError::Invalid(format!(
                        "[{name}] bucket property is required for [gcs] repository"
                    ))
                })?;
                let service_account_path = settings.get("service_account_path").cloned();
                let config = ObjectStoreBackendConfig::Gcs {
                    bucket,
                    service_account_path,
                };
                let store = CloudObjectStore::from_config(&config)
                    .map_err(|e| RepositoryError::Store(e.to_string()))?;
                Ok(Arc::new(store))
            }
            RepositoryType::Azure => {
                let container = settings.get("container").cloned().ok_or_else(|| {
                    RepositoryError::Invalid(format!(
                        "[{name}] container property is required for [azure] repository"
                    ))
                })?;
                let account = settings.get("account").cloned().ok_or_else(|| {
                    RepositoryError::Invalid(format!(
                        "[{name}] account property is required for [azure] repository"
                    ))
                })?;
                let access_key = settings.get("access_key").cloned().ok_or_else(|| {
                    RepositoryError::Invalid(format!(
                        "[{name}] access_key property is required for [azure] repository"
                    ))
                })?;
                let config = ObjectStoreBackendConfig::Azure {
                    container,
                    account,
                    access_key,
                };
                let store = CloudObjectStore::from_config(&config)
                    .map_err(|e| RepositoryError::Store(e.to_string()))?;
                Ok(Arc::new(store))
            }
        }
    }

    /// Returns a single repository by name.
    ///
    /// # Errors
    ///
    /// Returns [`RepositoryError::Missing`] when not registered.
    pub fn get(&self, name: &str) -> Result<SnapshotRepository, RepositoryError> {
        self.repos
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(name)
            .cloned()
            .ok_or_else(|| RepositoryError::Missing(name.to_owned()))
    }

    /// Lists all registered repositories sorted by name.
    #[must_use]
    pub fn list(&self) -> Vec<SnapshotRepository> {
        self.repos
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .cloned()
            .collect()
    }

    /// Deletes a registered repository by name.
    ///
    /// # Errors
    ///
    /// Returns [`RepositoryError::Missing`] when not registered.
    pub fn delete(&self, name: &str) -> Result<SnapshotRepository, RepositoryError> {
        self.repos
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(name)
            .ok_or_else(|| RepositoryError::Missing(name.to_owned()))
    }

    async fn check_read_only_access(&self, repo: &SnapshotRepository) -> Result<(), String> {
        // For local fs, verify the directory exists and is readable without listing all entries.
        if repo.repo_type == RepositoryType::Fs
            && let Some(location) = repo.settings.get("location")
        {
            let allowed = self
                .allowed_repo_paths
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            let root = validate_repo_location(&repo.name, location, &allowed)
                .map_err(|e| e.to_string())?;
            let path = if repo.base_path.is_empty() {
                root
            } else {
                root.join(&repo.base_path)
            };
            std::fs::read_dir(&path)
                .map_err(|e| format!("directory [{}] is not accessible: {e}", path.display()))?;
            return Ok(());
        }
        // Single O(1) blob probe: NotFound means the store is reachable but empty.
        let latest_key = repo.object_key("index.latest");
        match repo.store.get_bytes(&latest_key).await {
            Ok(_) | Err(ObjectStoreError::NotFound { .. }) => Ok(()),
            Err(e) => Err(e.to_string()),
        }
    }

    /// Starts verification by writing `tests-<seed>/master.dat` (or checking readability for
    /// read-only repositories, returning `"read-only"`).
    ///
    /// # Errors
    ///
    /// Returns [`RepositoryError`] if the repository is missing or not accessible.
    pub async fn start_verification(&self, name: &str) -> Result<String, RepositoryError> {
        let repo = self.get(name)?;
        if repo.read_only() {
            self.check_read_only_access(&repo).await.map_err(|e| {
                RepositoryError::Store(format!("[{name}] repository path is not accessible: {e}"))
            })?;
            return Ok("read-only".to_owned());
        }
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let now = self.clock.now_unix_ms();
        let seed = format!("{now}-{seq}");
        let master_key = repo.object_key(&format!("tests-{seed}/master.dat"));
        repo.store
            .put_bytes(&master_key, seed.as_bytes().to_vec(), PutCasMode::Overwrite)
            .await
            .map_err(|e| {
                RepositoryError::Store(format!(
                    "[{name}] path is not accessible on cluster-manager node: {e}"
                ))
            })?;
        Ok(seed)
    }

    /// Verifies that a single node can read `master.dat` and write its own `data-<node_id>.dat`
    /// under `tests-<seed>/`. Read-only repositories only check listing.
    ///
    /// # Errors
    ///
    /// Returns [`RepositoryError`] if the repository is missing or the node cannot verify it.
    pub async fn verify_repo_on_node(
        &self,
        repo: &SnapshotRepository,
        seed: &str,
        node_id: &str,
        node_name: &str,
    ) -> Result<(), RepositoryError> {
        let name = &repo.name;
        if repo.read_only() || seed == "read-only" {
            self.check_read_only_access(repo).await.map_err(|e| {
                RepositoryError::Store(format!(
                    "[{name}] path is not accessible on node [{node_name}] ({node_id}): {e}"
                ))
            })?;
            return Ok(());
        }
        let data_key = repo.object_key(&format!("tests-{seed}/data-{node_id}.dat"));
        repo.store
            .put_bytes(&data_key, seed.as_bytes().to_vec(), PutCasMode::Overwrite)
            .await
            .map_err(|e| {
                RepositoryError::Store(format!(
                    "[{name}] store location is not accessible on node [{node_name}] ({node_id}): {e}"
                ))
            })?;

        let master_key = repo.object_key(&format!("tests-{seed}/master.dat"));
        let (read_back, _meta) = repo.store.get_bytes(&master_key).await.map_err(|e| {
            RepositoryError::Store(format!(
                "[{name}] a file written by cluster-manager cannot be accessed on node [{node_name}] ({node_id}): {e}"
            ))
        })?;
        if read_back != seed.as_bytes() {
            return Err(RepositoryError::Store(format!(
                "[{name}] seed mismatch on node [{node_name}] ({node_id})"
            )));
        }
        Ok(())
    }

    /// Verifies the registered repository `name` on one node against `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`RepositoryError`] if the repository is missing or verification fails.
    pub async fn verify_node(
        &self,
        name: &str,
        seed: &str,
        node_id: &str,
        node_name: &str,
    ) -> Result<(), RepositoryError> {
        let repo = self.get(name)?;
        self.verify_repo_on_node(&repo, seed, node_id, node_name)
            .await
    }

    /// Deletes all test files and the `tests-<seed>` directory written during verification.
    ///
    /// # Errors
    ///
    /// Returns [`RepositoryError`] if the repository is missing or cleanup fails.
    pub async fn end_verification(&self, name: &str, seed: &str) -> Result<(), RepositoryError> {
        let repo = self.get(name)?;
        if repo.read_only() || seed == "read-only" {
            return Ok(());
        }
        let prefix = repo.object_key(&format!("tests-{seed}"));
        let mut first_err = None;
        if let Ok(entries) = repo.store.list_prefix(&prefix).await {
            for obj in entries {
                if let Err(e) = repo.store.delete(&obj.path).await
                    && first_err.is_none()
                {
                    first_err = Some(RepositoryError::Store(format!(
                        "[{name}] cannot delete test data [{}]: {e}",
                        obj.path
                    )));
                }
            }
        }
        // LocalFileSystem::delete removes files only, leaving the empty tests-<seed> directory.
        if repo.repo_type == RepositoryType::Fs
            && let Some(location) = repo.settings.get("location")
        {
            let allowed = self
                .allowed_repo_paths
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if let Ok(root) = validate_repo_location(name, location, &allowed) {
                let test_dir = root.join(prefix);
                if let Err(e) = std::fs::remove_dir_all(&test_dir)
                    && e.kind() != std::io::ErrorKind::NotFound
                    && first_err.is_none()
                {
                    first_err = Some(RepositoryError::Store(format!(
                        "[{name}] cannot delete test directory [{}]: {e}",
                        test_dir.display()
                    )));
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    /// Performs a real write -> read -> verify -> delete probe against the repository's
    /// [`QuorixObjectStore`] and returns the verified node list.
    ///
    /// # Errors
    ///
    /// Returns [`RepositoryError`] if the repository is missing or the probe fails.
    pub async fn verify(&self, name: &str) -> Result<RepositoryVerifyResult, RepositoryError> {
        let seed = self.start_verification(name).await?;
        let verify_res = self
            .verify_node(name, &seed, &self.node_id, &self.node_name)
            .await;
        let cleanup_res = self.end_verification(name, &seed).await;
        verify_res?;
        cleanup_res?;
        Ok(RepositoryVerifyResult {
            nodes: vec![VerifiedNode {
                id: self.node_id.clone(),
                name: self.node_name.clone(),
            }],
        })
    }

    /// Garbage-collects unreferenced content-addressed blobs under `blobs/` for `name`.
    ///
    /// # Errors
    ///
    /// Returns [`RepositoryError`] if listing or deleting fails.
    pub async fn cleanup_unreferenced_blobs(
        &self,
        name: &str,
        referenced_hashes: &BTreeSet<String>,
    ) -> Result<RepositoryCleanupResult, RepositoryError> {
        let repo = self.get(name)?;
        let prefix = repo.object_key("blobs");
        let objects = repo.store.list_prefix(&prefix).await?;
        let mut deleted_blobs = 0usize;
        let mut deleted_bytes = 0u64;
        let mut retained_blobs = 0usize;

        for obj in objects {
            let hash = obj.path.rsplit('/').next().unwrap_or(&obj.path);
            if referenced_hashes.contains(hash) {
                retained_blobs += 1;
                continue;
            }
            repo.store.delete(&obj.path).await?;
            deleted_blobs += 1;
            deleted_bytes = deleted_bytes.saturating_add(obj.size);
        }

        Ok(RepositoryCleanupResult {
            deleted_blobs,
            deleted_bytes,
            retained_blobs,
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn url_repositories_only_reach_allowed_addresses() {
        let allowed = vec!["http://snapshot.*".to_owned()];
        let roots: Vec<PathBuf> = Vec::new();
        assert!(validate_repo_url("r", "http://snapshot.one/x", &roots, &allowed).is_ok());
        assert!(validate_repo_url("r", "http://169.254.169.254/", &roots, &allowed).is_err());
        assert!(validate_repo_url("r", "http://snapshot.one@evil/", &roots, &allowed).is_err());
        assert!(validate_repo_url("r", "http://snapshot.%2e/", &roots, &allowed).is_err());
        assert!(validate_repo_url("r", "http://snapshot.one", &roots, &[]).is_err());
        assert!(validate_repo_url("r", "file:///etc", &roots, &allowed).is_err());
        assert!(validate_repo_url("r", "gopher://snapshot.one", &roots, &allowed).is_err());
    }

    #[test]
    fn glob_patterns_match_whole_text() {
        assert!(glob_match("a*c", "abbc"));
        assert!(!glob_match("a*c", "abbcd"));
        assert!(glob_match("*", ""));
        assert!(glob_match("ab", "ab"));
        assert!(!glob_match("ab", "abc"));
    }

    use super::*;

    #[test]
    fn a_relative_location_lies_below_the_first_allowed_root() {
        let base = std::fs::canonicalize(std::env::temp_dir()).expect("root");
        let roots = [base.clone()];
        let root = validate_repo_location("r", "quorix-no-such/daily", &roots).expect("location");
        assert_eq!(root, base.join("quorix-no-such/daily"));
        assert!(validate_repo_location("r", "../outside", &roots).is_err());
    }

    #[test]
    fn fs_repo_enforces_path_repo_allowlist_and_blocks_traversal() {
        let base =
            std::env::temp_dir().join(format!("quorix-snap-repo-test-{}", std::process::id()));
        let allowed = base.join("allowed");
        let outside = base.join("outside");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&allowed).expect("create allowed");
        std::fs::create_dir_all(&outside).expect("create outside");

        // Unconfigured path.repo rejects all fs repositories.
        let unconfigured = RepositoryRegistry::default();
        let body = format!(
            r#"{{"type":"fs","settings":{{"location":"{}"}}}}"#,
            allowed.display()
        );
        let err = unconfigured
            .create_from_json("r0", body.as_bytes())
            .expect_err("unconfigured path.repo must fail");
        assert!(err.to_string().contains("path.repo"));

        // Configured path.repo allows child dir, rejects traversal and outside dirs.
        let reg = RepositoryRegistry::default().with_allowed_repo_paths(vec![allowed.clone()]);
        let child = allowed.join("sub");
        let ok_body = format!(
            r#"{{"type":"fs","settings":{{"location":"{}"}}}}"#,
            child.display()
        );
        assert!(reg.create_from_json("ok", ok_body.as_bytes()).is_ok());

        let trav_body = format!(
            r#"{{"type":"fs","settings":{{"location":"{}/../outside"}}}}"#,
            allowed.display()
        );
        assert!(reg.create_from_json("trav", trav_body.as_bytes()).is_err());

        let out_body = format!(
            r#"{{"type":"fs","settings":{{"location":"{}"}}}}"#,
            outside.display()
        );
        let out_err = reg
            .create_from_json("out", out_body.as_bytes())
            .expect_err("outside path.repo must fail");
        assert!(
            out_err.to_string().contains(&format!(
                "[out] location [{}] doesn't match any of the locations specified by path.repo",
                outside.display()
            )),
            "unexpected error: {out_err}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn s3_repo_rejects_ssrf_endpoints() {
        let reg = RepositoryRegistry::default();
        for bad_endpoint in [
            "http://169.254.169.254/latest/meta-data",
            "http://127.0.0.1:9000",
            "http://localhost:9000",
            "http://10.0.0.1:9000",
            "http://user:pass@s3.example.com",
            "file:///etc/passwd",
        ] {
            let body = format!(
                r#"{{"type":"s3","settings":{{"bucket":"b","endpoint":"{bad_endpoint}","allow_http":"true"}}}}"#
            );
            let err = reg
                .create_from_json("bad", body.as_bytes())
                .expect_err("SSRF endpoint must be rejected");
            assert_eq!(err.status_code(), 400, "endpoint {bad_endpoint}: {err}");
        }
    }

    #[test]
    fn snapshot_repo_json_and_debug_redact_secrets() {
        let reg = RepositoryRegistry::default();
        let mut settings = BTreeMap::new();
        settings.insert("bucket".to_owned(), "my-bucket".to_owned());
        settings.insert("access_key_id".to_owned(), "AKIAEXAMPLE".to_owned());
        settings.insert(
            "secret_access_key".to_owned(),
            "SUPER-SECRET-VALUE-123".to_owned(),
        );
        settings.insert("session_token".to_owned(), "TOKEN-SECRET-456".to_owned());
        let repo = reg.register_with_store(
            "s3-repo",
            RepositoryType::S3,
            settings,
            Arc::new(SimObjectStore::with_seed(Arc::new(SystemClock::new()), 0)),
        );

        let json = repo.to_json();
        assert!(!json.contains("SUPER-SECRET-VALUE-123"));
        assert!(!json.contains("TOKEN-SECRET-456"));
        assert!(json.contains("\"secret_access_key\":\"[REDACTED]\""));
        assert!(json.contains("\"session_token\":\"[REDACTED]\""));
        assert!(json.contains("\"bucket\":\"my-bucket\""));

        let dbg = format!("{repo:?}");
        assert!(!dbg.contains("SUPER-SECRET-VALUE-123"));
        assert!(!dbg.contains("TOKEN-SECRET-456"));
    }
}
