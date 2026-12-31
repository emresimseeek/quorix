//! Unified object store abstraction over [`object_store`] backends.
//!
//! Provides a `dyn`-compatible [`QuorixObjectStore`] contract, CAS-aware put modes,
//! structured [`ObjectStoreError`] status mapping, and [`CloudObjectStore`] covering
//! Local filesystem, S3-compatible (`AmazonS3Builder`), GCS, Azure, and in-memory backends.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::fmt;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures_util::TryStreamExt;
use object_store::aws::AmazonS3Builder;
use object_store::azure::MicrosoftAzureBuilder;
use object_store::gcp::GoogleCloudStorageBuilder;
use object_store::local::LocalFileSystem;
use object_store::memory::InMemory;
use object_store::path::Path as ObjectPath;
use object_store::{
    Error as OsError, ObjectStore, ObjectStoreExt, PutMode as OsPutMode, PutOptions, UpdateVersion,
};
use quorix_common::{BoxFuture, durability};

/// Metadata for a stored object returned by [`QuorixObjectStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectMeta {
    /// Normalized object key / path.
    pub path: String,
    /// Object payload length in bytes.
    pub size: u64,
    /// Backend entity tag, when available.
    pub e_tag: Option<String>,
    /// Backend version identifier, when available.
    pub version: Option<String>,
    /// Last modification time as Unix epoch milliseconds.
    pub last_modified_unix_ms: u64,
}

/// Result of a successful put or multipart upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PutObjectResult {
    /// Newly assigned entity tag.
    pub e_tag: String,
    /// Optional backend version identifier.
    pub version: Option<String>,
}

/// Conditional-write mode for object puts.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum PutCasMode {
    /// Unconditionally overwrite any existing object.
    #[default]
    Overwrite,
    /// Create the object only when it does not already exist.
    CreateOnly,
    /// Overwrite only when the current entity tag matches `e_tag`.
    IfMatch {
        /// Expected current entity tag.
        e_tag: String,
    },
}

/// Structured object store error preserving HTTP/status parity across backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObjectStoreError {
    /// `412 Precondition Failed` — `If-Match` CAS e_tag did not match (or object was absent).
    PreconditionFailed {
        /// Object path.
        path: String,
        /// Expected e_tag supplied by the caller.
        expected_etag: String,
    },
    /// `409 Conflict` — `CreateOnly` put collided with an existing object.
    AlreadyExists {
        /// Object path.
        path: String,
    },
    /// `404 Not Found`.
    NotFound {
        /// Object path.
        path: String,
    },
    /// `503 Service Unavailable` / `SlowDown` throttling response.
    Throttled503 {
        /// Object path.
        path: String,
    },
    /// Request or retry deadline exceeded (`408`).
    Timeout {
        /// Object path.
        path: String,
        /// Elapsed simulated or wall-clock milliseconds.
        elapsed_ms: u64,
    },
    /// Stream/range returned fewer bytes than expected.
    PartialRead {
        /// Object path.
        path: String,
        /// Expected byte count.
        expected_len: u64,
        /// Actual byte count delivered.
        actual_len: u64,
    },
    /// Operation aborted via [`crate::ObjectCancelToken`].
    Cancelled {
        /// Object path.
        path: String,
    },
    /// Invalid object path.
    InvalidPath {
        /// Original path string.
        path: String,
        /// Human-readable validation reason.
        reason: String,
    },
    /// Invalid byte range request.
    InvalidRange {
        /// Object path.
        path: String,
        /// Requested range start.
        start: u64,
        /// Requested range end (exclusive).
        end: u64,
        /// Object length in bytes.
        len: u64,
    },
    /// Backend feature or operation is not supported by the configured store.
    NotSupported {
        /// Operation name.
        operation: String,
        /// Backend diagnostic.
        message: String,
    },
    /// Local filesystem I/O failure.
    Io {
        /// Object path or filesystem root.
        path: String,
        /// Underlying error message.
        message: String,
    },
    /// Other backend error.
    Backend {
        /// Underlying error message.
        message: String,
    },
}

impl ObjectStoreError {
    /// Returns whether this error is transient and safe for [`crate::RetryingObjectStore`] to retry.
    ///
    /// CAS conflicts (`PreconditionFailed`/`AlreadyExists`), `NotFound`, `Cancelled`, and all
    /// I/O/configuration errors are never retried.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::Throttled503 { .. } | Self::Timeout { .. } | Self::PartialRead { .. }
        )
    }

    /// Maps the error to an HTTP-like status code for REST parity diagnostics.
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        match self {
            Self::PreconditionFailed { .. } => 412,
            Self::AlreadyExists { .. } => 409,
            Self::NotFound { .. } => 404,
            Self::Throttled503 { .. } => 503,
            Self::Timeout { .. } => 408,
            Self::PartialRead { .. } => 502,
            Self::Cancelled { .. } => 499,
            Self::InvalidPath { .. } | Self::InvalidRange { .. } => 400,
            Self::NotSupported { .. } => 501,
            Self::Io { .. } | Self::Backend { .. } => 500,
        }
    }
}

impl fmt::Display for ObjectStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PreconditionFailed {
                path,
                expected_etag,
            } => {
                write!(
                    f,
                    "precondition failed for '{path}': expected e_tag '{expected_etag}'"
                )
            }
            Self::AlreadyExists { path } => write!(f, "object '{path}' already exists"),
            Self::NotFound { path } => write!(f, "object '{path}' not found"),
            Self::Throttled503 { path } => write!(f, "backend throttled (503) for '{path}'"),
            Self::Timeout { path, elapsed_ms } => {
                write!(f, "request timed out for '{path}' after {elapsed_ms}ms")
            }
            Self::PartialRead {
                path,
                expected_len,
                actual_len,
            } => write!(
                f,
                "partial read for '{path}': expected {expected_len} bytes, got {actual_len}"
            ),
            Self::Cancelled { path } => write!(f, "operation cancelled for '{path}'"),
            Self::InvalidPath { path, reason } => {
                write!(f, "invalid object path '{path}': {reason}")
            }
            Self::InvalidRange {
                path,
                start,
                end,
                len,
            } => write!(
                f,
                "invalid range {start}..{end} for '{path}' with length {len}"
            ),
            Self::NotSupported { operation, message } => {
                write!(f, "operation '{operation}' not supported: {message}")
            }
            Self::Io { path, message } => {
                write!(f, "object store I/O error for '{path}': {message}")
            }
            Self::Backend { message } => write!(f, "object store backend error: {message}"),
        }
    }
}

impl std::error::Error for ObjectStoreError {}

/// Backend configuration for [`CloudObjectStore`].
#[derive(Clone, PartialEq, Eq)]
pub enum ObjectStoreBackendConfig {
    /// Local filesystem root directory (`LocalFileSystem`).
    Local {
        /// Root directory containing object files.
        root: PathBuf,
    },
    /// S3 or S3-compatible object storage (AWS S3, MinIO, R2, etc.).
    S3 {
        /// Bucket name.
        bucket: String,
        /// Signing region.
        region: String,
        /// Optional custom endpoint URL (for MinIO/R2).
        endpoint: Option<String>,
        /// Optional static access key ID.
        access_key_id: Option<String>,
        /// Optional static secret access key.
        secret_access_key: Option<String>,
        /// Allow plaintext `http://` endpoints.
        allow_http: bool,
        /// Enable S3 Express One Zone semantics.
        express_one_zone: bool,
    },
    /// Google Cloud Storage bucket.
    Gcs {
        /// Bucket name.
        bucket: String,
        /// Optional path to a service account JSON key file.
        service_account_path: Option<String>,
    },
    /// Azure Blob Storage container.
    Azure {
        /// Container name.
        container: String,
        /// Storage account name.
        account: String,
        /// Base64-encoded storage account access key.
        access_key: String,
    },
    /// Process-local in-memory object store (`InMemory`).
    InMemory,
}

impl fmt::Debug for ObjectStoreBackendConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Local { root } => f.debug_struct("Local").field("root", root).finish(),
            Self::S3 {
                bucket,
                region,
                endpoint,
                access_key_id,
                secret_access_key,
                allow_http,
                express_one_zone,
            } => f
                .debug_struct("S3")
                .field("bucket", bucket)
                .field("region", region)
                .field("endpoint", endpoint)
                .field(
                    "access_key_id",
                    &access_key_id.as_ref().map(|_| "[REDACTED]"),
                )
                .field(
                    "secret_access_key",
                    &secret_access_key.as_ref().map(|_| "[REDACTED]"),
                )
                .field("allow_http", allow_http)
                .field("express_one_zone", express_one_zone)
                .finish(),
            Self::Gcs {
                bucket,
                service_account_path,
            } => f
                .debug_struct("Gcs")
                .field("bucket", bucket)
                .field(
                    "service_account_path",
                    &service_account_path.as_ref().map(|_| "[REDACTED]"),
                )
                .finish(),
            Self::Azure {
                container,
                account,
                access_key: _,
            } => f
                .debug_struct("Azure")
                .field("container", container)
                .field("account", account)
                .field("access_key", &"[REDACTED]")
                .finish(),
            Self::InMemory => f.write_str("InMemory"),
        }
    }
}

/// `dyn`-compatible object store contract shared by cloud, local, and deterministic simulators.
pub trait QuorixObjectStore: Send + Sync + fmt::Debug + 'static {
    /// Writes a complete object payload atomically with the requested CAS mode.
    fn put_bytes<'a>(
        &'a self,
        path: &str,
        data: Vec<u8>,
        mode: PutCasMode,
    ) -> BoxFuture<'a, Result<PutObjectResult, ObjectStoreError>>;

    /// Streams a multipart upload from `chunks` and completes it atomically.
    fn put_multipart<'a>(
        &'a self,
        path: &str,
        chunks: Vec<Vec<u8>>,
        mode: PutCasMode,
    ) -> BoxFuture<'a, Result<PutObjectResult, ObjectStoreError>>;

    /// Reads the full object and its metadata.
    fn get_bytes<'a>(
        &'a self,
        path: &str,
    ) -> BoxFuture<'a, Result<(Vec<u8>, ObjectMeta), ObjectStoreError>>;

    /// Reads a byte range (`start..end`, end clamped to object length).
    fn get_range<'a>(
        &'a self,
        path: &str,
        range: Range<u64>,
    ) -> BoxFuture<'a, Result<Vec<u8>, ObjectStoreError>>;

    /// Returns metadata for an object without fetching its payload.
    fn head<'a>(&'a self, path: &str) -> BoxFuture<'a, Result<ObjectMeta, ObjectStoreError>>;

    /// Lists all objects under a path-segment prefix, sorted by path.
    fn list_prefix<'a>(
        &'a self,
        prefix: &str,
    ) -> BoxFuture<'a, Result<Vec<ObjectMeta>, ObjectStoreError>>;

    /// Deletes an object (idempotent when already absent where the backend supports it).
    fn delete<'a>(&'a self, path: &str) -> BoxFuture<'a, Result<(), ObjectStoreError>>;

    /// Makes the deletes below `prefix` survive a loss of power. A caller does this before it
    /// removes what the deleted objects referred to. Writes are durable without it, and so are
    /// the deletes of every backend but `local`.
    fn persist_deletes<'a>(&'a self, _prefix: &str) -> BoxFuture<'a, Result<(), ObjectStoreError>> {
        Box::pin(async { Ok(()) })
    }
}

/// Object store adapter over any [`object_store::ObjectStore`] implementation.
///
/// Maps [`PutCasMode`] to native `PutMode::Create` / `PutMode::Update(UpdateVersion)` and
/// provides a process-serialized CAS fallback for backends (such as `LocalFileSystem`) that
/// do not natively implement conditional `PutMode::Update`.
#[derive(Debug)]
pub struct CloudObjectStore {
    store: Arc<dyn ObjectStore>,
    backend_label: String,
    cas_fallback_lock: tokio::sync::Mutex<()>,
    /// The directory of the `local` backend.
    local_root: Option<PathBuf>,
}

impl CloudObjectStore {
    /// Creates an adapter from an already constructed backend store.
    #[must_use]
    pub fn new(store: Arc<dyn ObjectStore>) -> Self {
        let backend_label = store.to_string();
        Self {
            store,
            backend_label,
            cas_fallback_lock: tokio::sync::Mutex::new(()),
            local_root: None,
        }
    }

    /// Builds the configured backend and wraps it in a [`CloudObjectStore`].
    ///
    /// # Errors
    ///
    /// Returns [`ObjectStoreError::Io`] if a local root cannot be created, or
    /// [`ObjectStoreError::Backend`] if backend builder configuration is invalid.
    pub fn from_config(config: &ObjectStoreBackendConfig) -> Result<Self, ObjectStoreError> {
        if matches!(
            config,
            ObjectStoreBackendConfig::S3 { .. }
                | ObjectStoreBackendConfig::Gcs { .. }
                | ObjectStoreBackendConfig::Azure { .. }
        ) {
            install_tls_provider();
        }
        let (store, label): (Arc<dyn ObjectStore>, String) = match config {
            ObjectStoreBackendConfig::Local { root } => {
                create_dir_durably(root).map_err(|err| ObjectStoreError::Io {
                    path: root.display().to_string(),
                    message: err.to_string(),
                })?;
                // Without `with_fsync` a successful write can be gone after a loss of power.
                let local = LocalFileSystem::new_with_prefix(root)
                    .map_err(|err| ObjectStoreError::Io {
                        path: root.display().to_string(),
                        message: err.to_string(),
                    })?
                    .with_fsync(true);
                (Arc::new(local), format!("local({})", root.display()))
            }
            ObjectStoreBackendConfig::S3 {
                bucket,
                region,
                endpoint,
                access_key_id,
                secret_access_key,
                allow_http,
                express_one_zone,
            } => {
                let mut builder = AmazonS3Builder::new()
                    .with_bucket_name(bucket)
                    .with_region(region);
                if let Some(endpoint) = endpoint {
                    builder = builder
                        .with_endpoint(endpoint)
                        .with_virtual_hosted_style_request(false);
                }
                if let Some(key_id) = access_key_id {
                    builder = builder.with_access_key_id(key_id);
                }
                if let Some(secret) = secret_access_key {
                    builder = builder.with_secret_access_key(secret);
                }
                if *allow_http {
                    builder = builder.with_allow_http(true);
                }
                if *express_one_zone {
                    builder = builder.with_s3_express(true);
                }
                let s3 = builder.build().map_err(|err| ObjectStoreError::Backend {
                    message: format!("failed to build S3 object store: {err}"),
                })?;
                (Arc::new(s3), format!("s3({bucket})"))
            }
            ObjectStoreBackendConfig::Gcs {
                bucket,
                service_account_path,
            } => {
                let mut builder = GoogleCloudStorageBuilder::new().with_bucket_name(bucket);
                if let Some(path) = service_account_path {
                    builder = builder.with_service_account_path(path);
                }
                let gcs = builder.build().map_err(|err| ObjectStoreError::Backend {
                    message: format!("failed to build GCS object store: {err}"),
                })?;
                (Arc::new(gcs), format!("gcs({bucket})"))
            }
            ObjectStoreBackendConfig::Azure {
                container,
                account,
                access_key,
            } => {
                let azure = MicrosoftAzureBuilder::new()
                    .with_account(account)
                    .with_container_name(container)
                    .with_access_key(access_key)
                    .build()
                    .map_err(|err| ObjectStoreError::Backend {
                        message: format!("failed to build Azure object store: {err}"),
                    })?;
                (Arc::new(azure), format!("azure({account}/{container})"))
            }
            ObjectStoreBackendConfig::InMemory => {
                (Arc::new(InMemory::new()), "in-memory".to_string())
            }
        };
        Ok(Self {
            store,
            backend_label: label,
            cas_fallback_lock: tokio::sync::Mutex::new(()),
            local_root: match config {
                ObjectStoreBackendConfig::Local { root } => Some(root.clone()),
                _ => None,
            },
        })
    }

    /// Returns a human-readable backend label.
    #[must_use]
    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    /// Returns a clone of the underlying `object_store` trait object.
    #[must_use]
    pub fn inner(&self) -> Arc<dyn ObjectStore> {
        Arc::clone(&self.store)
    }
}

/// Installs the `ring` crypto provider the HTTPS client of the cloud backends needs.
///
/// A provider installed earlier by the process stays in place. [`CloudObjectStore::from_config`]
/// calls it for every cloud backend; callers that build an `object_store` builder themselves
/// call it first.
#[allow(deprecated)] // The workspace uses the ring provider everywhere (no aws-lc-rs).
pub fn install_tls_provider() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}

fn parse_object_path(path: &str) -> Result<ObjectPath, ObjectStoreError> {
    if path.trim_matches('/').is_empty() {
        return Err(ObjectStoreError::InvalidPath {
            path: path.to_string(),
            reason: "object path must not be empty".to_string(),
        });
    }
    ObjectPath::parse(path).map_err(|err| ObjectStoreError::InvalidPath {
        path: path.to_string(),
        reason: err.to_string(),
    })
}

fn os_put_mode(mode: &PutCasMode) -> OsPutMode {
    match mode {
        PutCasMode::Overwrite => OsPutMode::Overwrite,
        PutCasMode::CreateOnly => OsPutMode::Create,
        PutCasMode::IfMatch { e_tag } => OsPutMode::Update(UpdateVersion {
            e_tag: Some(e_tag.clone()),
            version: None,
        }),
    }
}

fn expected_etag(mode: &PutCasMode) -> Option<String> {
    match mode {
        PutCasMode::IfMatch { e_tag } => Some(e_tag.clone()),
        PutCasMode::Overwrite | PutCasMode::CreateOnly => None,
    }
}

fn meta_from_os(meta: object_store::ObjectMeta) -> ObjectMeta {
    let last_modified_unix_ms = u64::try_from(meta.last_modified.timestamp_millis()).unwrap_or(0);
    ObjectMeta {
        path: meta.location.to_string(),
        size: meta.size,
        e_tag: meta.e_tag,
        version: meta.version,
        last_modified_unix_ms,
    }
}

fn map_os_error(err: OsError, path: &str, expected: Option<&str>) -> ObjectStoreError {
    match err {
        OsError::NotFound { path: p, .. } => ObjectStoreError::NotFound {
            path: if p.is_empty() { path.to_string() } else { p },
        },
        OsError::AlreadyExists { path: p, .. } => ObjectStoreError::AlreadyExists {
            path: if p.is_empty() { path.to_string() } else { p },
        },
        OsError::Precondition { path: p, .. } => ObjectStoreError::PreconditionFailed {
            path: if p.is_empty() { path.to_string() } else { p },
            expected_etag: expected.unwrap_or_default().to_string(),
        },
        OsError::InvalidPath { source } => ObjectStoreError::InvalidPath {
            path: path.to_string(),
            reason: source.to_string(),
        },
        OsError::NotSupported { source } => ObjectStoreError::NotSupported {
            operation: path.to_string(),
            message: source.to_string(),
        },
        OsError::NotImplemented {
            operation,
            implementer,
        } => ObjectStoreError::NotSupported {
            operation,
            message: implementer,
        },
        OsError::Generic { store, source } => {
            let message = format!("{store}: {source}");
            map_generic_message(message, path)
        }
        other => {
            let message = other.to_string();
            map_generic_message(message, path)
        }
    }
}

fn map_generic_message(message: String, path: &str) -> ObjectStoreError {
    let lower = message.to_ascii_lowercase();
    if lower.contains("503")
        || lower.contains("slowdown")
        || lower.contains("slow down")
        || lower.contains("too many requests")
        || lower.contains(" 429")
    {
        ObjectStoreError::Throttled503 {
            path: path.to_string(),
        }
    } else if lower.contains("timed out") || lower.contains("timeout") {
        ObjectStoreError::Timeout {
            path: path.to_string(),
            elapsed_ms: 0,
        }
    } else {
        ObjectStoreError::Backend { message }
    }
}

fn is_not_supported(err: &OsError) -> bool {
    matches!(
        err,
        OsError::NotImplemented { .. } | OsError::NotSupported { .. }
    )
}

fn put_result_from_os(result: object_store::PutResult) -> PutObjectResult {
    PutObjectResult {
        e_tag: result.e_tag.unwrap_or_default(),
        version: result.version,
    }
}

impl CloudObjectStore {
    /// `object_store` syncs the files of the `local` backend itself, where a test of power loss
    /// cannot see it; this tells the test which file and directory that was.
    fn report_sync(&self, object_path: &ObjectPath) -> std::io::Result<()> {
        let Some(root) = &self.local_root else {
            return Ok(());
        };
        if !durability::intercepting() {
            return Ok(());
        }
        let file = root.join(object_path.as_ref());
        durability::sync_all(&std::fs::File::open(&file)?)?;
        file.parent().map_or(Ok(()), durability::sync_dir)
    }

    async fn fallback_cas_put(
        &self,
        path: &str,
        object_path: &ObjectPath,
        data: Vec<u8>,
        mode: &PutCasMode,
    ) -> Result<PutObjectResult, ObjectStoreError> {
        let _guard = self.cas_fallback_lock.lock().await;
        match self.store.head(object_path).await {
            Ok(meta) => match mode {
                PutCasMode::CreateOnly => Err(ObjectStoreError::AlreadyExists {
                    path: path.to_string(),
                }),
                PutCasMode::IfMatch { e_tag } => {
                    if meta.e_tag.as_deref() == Some(e_tag.as_str()) {
                        let result = self
                            .store
                            .put_opts(
                                object_path,
                                data.into(),
                                PutOptions {
                                    mode: OsPutMode::Overwrite,
                                    ..PutOptions::default()
                                },
                            )
                            .await
                            .map_err(|err| map_os_error(err, path, Some(e_tag)))?;
                        Ok(put_result_from_os(result))
                    } else {
                        Err(ObjectStoreError::PreconditionFailed {
                            path: path.to_string(),
                            expected_etag: e_tag.clone(),
                        })
                    }
                }
                PutCasMode::Overwrite => {
                    unreachable!("fallback CAS handles conditional modes only")
                }
            },
            Err(OsError::NotFound { .. }) => match mode {
                PutCasMode::CreateOnly => {
                    let result = self
                        .store
                        .put_opts(
                            object_path,
                            data.into(),
                            PutOptions {
                                mode: OsPutMode::Create,
                                ..PutOptions::default()
                            },
                        )
                        .await
                        .map_err(|err| map_os_error(err, path, None))?;
                    Ok(put_result_from_os(result))
                }
                PutCasMode::IfMatch { e_tag } => Err(ObjectStoreError::PreconditionFailed {
                    path: path.to_string(),
                    expected_etag: e_tag.clone(),
                }),
                PutCasMode::Overwrite => {
                    unreachable!("fallback CAS handles conditional modes only")
                }
            },
            Err(err) => Err(map_os_error(err, path, expected_etag(mode).as_deref())),
        }
    }

    async fn preflight_multipart_cas(
        &self,
        path: &str,
        object_path: &ObjectPath,
        mode: &PutCasMode,
    ) -> Result<(), ObjectStoreError> {
        match mode {
            PutCasMode::Overwrite => Ok(()),
            PutCasMode::CreateOnly => match self.store.head(object_path).await {
                Ok(_) => Err(ObjectStoreError::AlreadyExists {
                    path: path.to_string(),
                }),
                Err(OsError::NotFound { .. }) => Ok(()),
                Err(err) => Err(map_os_error(err, path, None)),
            },
            PutCasMode::IfMatch { e_tag } => match self.store.head(object_path).await {
                Ok(meta) if meta.e_tag.as_deref() == Some(e_tag.as_str()) => Ok(()),
                Ok(_) | Err(OsError::NotFound { .. }) => {
                    Err(ObjectStoreError::PreconditionFailed {
                        path: path.to_string(),
                        expected_etag: e_tag.clone(),
                    })
                }
                Err(err) => Err(map_os_error(err, path, Some(e_tag))),
            },
        }
    }
}

impl QuorixObjectStore for CloudObjectStore {
    fn put_bytes<'a>(
        &'a self,
        path: &str,
        data: Vec<u8>,
        mode: PutCasMode,
    ) -> BoxFuture<'a, Result<PutObjectResult, ObjectStoreError>> {
        let path = path.to_string();
        Box::pin(async move {
            let object_path = parse_object_path(&path)?;
            let expected = expected_etag(&mode);
            let options = PutOptions {
                mode: os_put_mode(&mode),
                ..PutOptions::default()
            };
            let written = match self
                .store
                .put_opts(&object_path, data.clone().into(), options)
                .await
            {
                Ok(result) => Ok(put_result_from_os(result)),
                Err(err) if is_not_supported(&err) && !matches!(mode, PutCasMode::Overwrite) => {
                    self.fallback_cas_put(&path, &object_path, data, &mode)
                        .await
                }
                Err(err) => Err(map_os_error(err, &path, expected.as_deref())),
            };
            if written.is_ok() {
                self.report_sync(&object_path)
                    .map_err(|err| ObjectStoreError::Io {
                        path: path.clone(),
                        message: err.to_string(),
                    })?;
            }
            written
        })
    }

    fn put_multipart<'a>(
        &'a self,
        path: &str,
        chunks: Vec<Vec<u8>>,
        mode: PutCasMode,
    ) -> BoxFuture<'a, Result<PutObjectResult, ObjectStoreError>> {
        let path = path.to_string();
        Box::pin(async move {
            let object_path = parse_object_path(&path)?;
            let expected = expected_etag(&mode);
            self.preflight_multipart_cas(&path, &object_path, &mode)
                .await?;
            let mut upload = self
                .store
                .put_multipart(&object_path)
                .await
                .map_err(|err| map_os_error(err, &path, expected.as_deref()))?;
            for chunk in chunks {
                if chunk.is_empty() {
                    continue;
                }
                if let Err(err) = upload.put_part(chunk.into()).await {
                    let _ = upload.abort().await;
                    return Err(map_os_error(err, &path, expected.as_deref()));
                }
            }
            match upload.complete().await {
                Ok(result) => Ok(put_result_from_os(result)),
                Err(err) => {
                    let _ = upload.abort().await;
                    Err(map_os_error(err, &path, expected.as_deref()))
                }
            }
        })
    }

    fn get_bytes<'a>(
        &'a self,
        path: &str,
    ) -> BoxFuture<'a, Result<(Vec<u8>, ObjectMeta), ObjectStoreError>> {
        let path = path.to_string();
        Box::pin(async move {
            let object_path = parse_object_path(&path)?;
            let result = self
                .store
                .get(&object_path)
                .await
                .map_err(|err| map_os_error(err, &path, None))?;
            let meta = meta_from_os(result.meta.clone());
            let bytes = result
                .bytes()
                .await
                .map_err(|err| map_os_error(err, &path, None))?;
            let actual_len = bytes.len() as u64;
            if actual_len != meta.size {
                return Err(ObjectStoreError::PartialRead {
                    path,
                    expected_len: meta.size,
                    actual_len,
                });
            }
            Ok((bytes.to_vec(), meta))
        })
    }

    fn get_range<'a>(
        &'a self,
        path: &str,
        range: Range<u64>,
    ) -> BoxFuture<'a, Result<Vec<u8>, ObjectStoreError>> {
        let path = path.to_string();
        Box::pin(async move {
            let object_path = parse_object_path(&path)?;
            let bytes = self
                .store
                .get_range(&object_path, range)
                .await
                .map_err(|err| map_os_error(err, &path, None))?;
            Ok(bytes.to_vec())
        })
    }

    fn head<'a>(&'a self, path: &str) -> BoxFuture<'a, Result<ObjectMeta, ObjectStoreError>> {
        let path = path.to_string();
        Box::pin(async move {
            let object_path = parse_object_path(&path)?;
            let meta = self
                .store
                .head(&object_path)
                .await
                .map_err(|err| map_os_error(err, &path, None))?;
            Ok(meta_from_os(meta))
        })
    }

    fn list_prefix<'a>(
        &'a self,
        prefix: &str,
    ) -> BoxFuture<'a, Result<Vec<ObjectMeta>, ObjectStoreError>> {
        let prefix = prefix.to_string();
        Box::pin(async move {
            let prefix_path = if prefix.trim_matches('/').is_empty() {
                None
            } else {
                Some(parse_object_path(&prefix)?)
            };
            let stream = self.store.list(prefix_path.as_ref());
            let mut items: Vec<ObjectMeta> = stream
                .map_ok(meta_from_os)
                .try_collect::<Vec<_>>()
                .await
                .map_err(|err| map_os_error(err, &prefix, None))?;
            items.sort_by(|a, b| a.path.cmp(&b.path));
            Ok(items)
        })
    }

    fn delete<'a>(&'a self, path: &str) -> BoxFuture<'a, Result<(), ObjectStoreError>> {
        let path = path.to_string();
        Box::pin(async move {
            let object_path = parse_object_path(&path)?;
            self.store
                .delete(&object_path)
                .await
                .map_err(|err| map_os_error(err, &path, None))
        })
    }

    fn persist_deletes<'a>(&'a self, prefix: &str) -> BoxFuture<'a, Result<(), ObjectStoreError>> {
        let path = prefix.to_string();
        Box::pin(async move {
            let Some(root) = &self.local_root else {
                return Ok(());
            };
            let dir = root.join(parse_object_path(&path)?.as_ref());
            let synced = tokio::task::spawn_blocking(move || match durability::sync_dir(&dir) {
                // Nothing was ever written below the prefix.
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
                other => other,
            })
            .await;
            synced
                .map_err(std::io::Error::other)
                .and_then(|result| result)
                .map_err(|err| ObjectStoreError::Io {
                    path,
                    message: err.to_string(),
                })
        })
    }
}

/// `create_dir_all` whose new directories survive a loss of power.
fn create_dir_durably(dir: &Path) -> std::io::Result<()> {
    let existing = dir.ancestors().find(|a| a.exists());
    std::fs::create_dir_all(dir)?;
    // Each new directory is an entry of the one above it.
    for parent in dir.ancestors().skip(1) {
        match existing {
            Some(existing) if parent.starts_with(existing) => durability::sync_dir(parent)?,
            _ => break,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_redacts_object_store_credentials() {
        let s3 = ObjectStoreBackendConfig::S3 {
            bucket: "b".to_owned(),
            region: "us-east-1".to_owned(),
            endpoint: Some("https://s3.example.com".to_owned()),
            access_key_id: Some("AKIA-SUPER-SECRET-ID".to_owned()),
            secret_access_key: Some("S3-SECRET-KEY-XYZ".to_owned()),
            allow_http: false,
            express_one_zone: false,
        };
        let s3_dbg = format!("{s3:?}");
        assert!(!s3_dbg.contains("AKIA-SUPER-SECRET-ID"));
        assert!(!s3_dbg.contains("S3-SECRET-KEY-XYZ"));
        assert!(s3_dbg.contains("[REDACTED]"));

        let gcs = ObjectStoreBackendConfig::Gcs {
            bucket: "g".to_owned(),
            service_account_path: Some("/secret/sa.json".to_owned()),
        };
        let gcs_dbg = format!("{gcs:?}");
        assert!(!gcs_dbg.contains("/secret/sa.json"));
        assert!(gcs_dbg.contains("[REDACTED]"));

        let azure = ObjectStoreBackendConfig::Azure {
            container: "c".to_owned(),
            account: "acct".to_owned(),
            access_key: "AZURE-SUPER-SECRET-KEY".to_owned(),
        };
        let azure_dbg = format!("{azure:?}");
        assert!(!azure_dbg.contains("AZURE-SUPER-SECRET-KEY"));
        assert!(azure_dbg.contains("[REDACTED]"));
    }
}
