//! Primary checkpoint publishing and Plane 2 segment file streaming.
//!
//! Strictly 100% safe Rust. All mutable and immutable file reads go through [`StorageIo`] and
//! [`AlignedBufPool`]; mutable files are never `mmap`'d.

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use quorix_common::{BoxFuture, QuorixClock, QuorixError, QuorixResult, SystemClock};
use quorix_storage::{AlignedBufPool, OpenFlags, PAGE_SIZE, RandomReadWrite, StorageIo};
use quorix_transport::{
    BulkWalBatch, QuicServerHandler, RpcOpcode, SEGMENT_CHUNK_BYTES, SearchHitBlock,
    SegmentChunkBlock, SegmentFetchRequest, TransportFrame, TransportSearchRequest,
};
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::pinning_lease::{LeaseId, PinningLeaseStats, SegmentPinningLeaseManager};

/// Classification of immutable shard artifacts tracked inside a [`ReplicationCheckpoint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SegmentFileKind {
    /// Immutable `.qseg` segment bundle.
    Qseg,
    /// Immutable `.qvec` DiskANN vector index file.
    Qvec,
    /// Immutable `.del` live-docs tombstone bitmap.
    Del,
    /// Atomic `.qmeta` commit metadata snapshot.
    Qmeta,
}

impl SegmentFileKind {
    /// Classifies a segment artifact by its filename extension.
    #[must_use]
    pub fn from_file_name(name: &str) -> Option<Self> {
        if name.ends_with(".qseg") {
            Some(Self::Qseg)
        } else if name.ends_with(".qvec") {
            Some(Self::Qvec)
        } else if name.ends_with(".del") {
            Some(Self::Del)
        } else if name.ends_with(".qmeta") {
            Some(Self::Qmeta)
        } else {
            None
        }
    }

    /// Returns the canonical dotted file extension.
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Qseg => ".qseg",
            Self::Qvec => ".qvec",
            Self::Del => ".del",
            Self::Qmeta => ".qmeta",
        }
    }
}

/// Manifest entry describing a single immutable shard file and its `XXH3-128` digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentFileSpec {
    /// Single-component filename relative to the shard directory.
    pub file_name: String,
    /// File kind (`.qseg`, `.qvec`, `.del`, or `.qmeta`).
    pub file_kind: SegmentFileKind,
    /// Exact byte length of the file.
    pub length_bytes: u64,
    /// Whole-file `XXH3-128` digest.
    pub file_xxh3_128: u128,
}

/// Primary-published replication checkpoint carrying `(term, seg_gen, seq_no, mapping_ver)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicationCheckpoint {
    /// Target index name.
    pub index_name: String,
    /// Target shard identifier.
    pub shard_id: u32,
    /// Monotonic shard primary term.
    pub primary_term: u64,
    /// Monotonic segment checkpoint generation.
    pub segment_gen: u64,
    /// Highest assigned sequence number reflected in this checkpoint.
    pub max_seq_no: u64,
    /// Cluster-wide safe sequence number at publish time.
    pub global_checkpoint: u64,
    /// Minimum Raft-committed `mapping_version` required before a replica may commit.
    pub mapping_version: u64,
    /// Complete manifest of immutable files forming this checkpoint.
    pub files: Vec<SegmentFileSpec>,
    /// Unix epoch timestamp in milliseconds when the primary published this checkpoint.
    pub published_at_ms: u64,
}

impl ReplicationCheckpoint {
    /// Returns `true` if this checkpoint strictly advances `(local_term, local_gen)`.
    #[must_use]
    pub const fn is_newer_than(&self, local_term: u64, local_gen: u64) -> bool {
        self.primary_term > local_term
            || (self.primary_term == local_term && self.segment_gen > local_gen)
    }

    /// Returns `true` if this checkpoint is stale relative to `(local_term, local_gen)`.
    #[must_use]
    pub const fn is_stale_for(&self, local_term: u64, local_gen: u64) -> bool {
        !self.is_newer_than(local_term, local_gen)
    }

    /// Returns the total byte size of all files in this checkpoint manifest.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.files
            .iter()
            .fold(0u64, |acc, f| acc.saturating_add(f.length_bytes))
    }

    /// Validates filename safety and uniqueness across the checkpoint manifest.
    pub fn validate(&self) -> QuorixResult<()> {
        if self.index_name.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "replication checkpoint index_name must not be empty".to_owned(),
            });
        }
        let mut seen = BTreeSet::new();
        for file in &self.files {
            validate_single_file_name(&file.file_name)?;
            if !seen.insert(&file.file_name) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "duplicate file '{}' in replication checkpoint",
                        file.file_name
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Validates that `name` is a single safe filename with no directory traversal components.
pub(crate) fn validate_single_file_name(name: &str) -> QuorixResult<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!("invalid segment file name '{name}'"),
        });
    }
    if Path::new(name).file_name().and_then(|n| n.to_str()) != Some(name) {
        return Err(QuorixError::IllegalArgument {
            reason: format!("segment file name '{name}' must not contain path separators"),
        });
    }
    Ok(())
}

/// Computes the exact byte length and whole-file `XXH3-128` digest of `dir/file_name` via `StorageIo`.
pub async fn compute_segment_file_spec<S: StorageIo>(
    io: &S,
    buf_pool: &Arc<AlignedBufPool>,
    dir: &Path,
    file_name: &str,
) -> QuorixResult<SegmentFileSpec> {
    validate_single_file_name(file_name)?;
    let file_kind =
        SegmentFileKind::from_file_name(file_name).ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("unsupported segment artifact extension for '{file_name}'"),
        })?;
    let path = dir.join(file_name);
    let file = io.open_buffered(&path, OpenFlags::read_only()).await?;
    let length_bytes = file.len().await?;
    let chunk_cap = SEGMENT_CHUNK_BYTES.max(PAGE_SIZE);
    let mut buf = buf_pool.acquire(chunk_cap);
    let mut hasher = Xxh3::new();
    let mut offset = 0u64;

    while offset < length_bytes {
        let want = (length_bytes - offset).min(buf.cap() as u64) as usize;
        buf.clear();
        let (res, returned) = file.read_at(offset, want, buf).await;
        buf = returned;
        let got = res?;
        if got == 0 {
            return Err(QuorixError::Io {
                reason: format!(
                    "unexpected EOF while hashing '{}' at offset {offset} (expected {length_bytes} bytes)",
                    path.display()
                ),
                caused_by: None,
            });
        }
        hasher.update(&buf.as_slice()[..got]);
        offset += got as u64;
    }

    Ok(SegmentFileSpec {
        file_name: file_name.to_owned(),
        file_kind,
        length_bytes,
        file_xxh3_128: hasher.digest128(),
    })
}

fn current_epoch_ms(clock: &dyn QuorixClock) -> u64 {
    clock.now_unix_ms()
}

#[derive(Debug)]
struct PublisherState {
    primary_term: u64,
    segment_gen: u64,
    max_seq_no: u64,
    global_checkpoint: u64,
    mapping_version: u64,
    latest_checkpoint: Option<ReplicationCheckpoint>,
}

/// Publishes monotonic [`ReplicationCheckpoint`] manifests on the primary and streams 64 KiB
/// checksummed [`SegmentChunkBlock`]s directly from [`StorageIo`].
pub struct PrimaryCheckpointPublisher<S: StorageIo> {
    io: Arc<S>,
    buf_pool: Arc<AlignedBufPool>,
    shard_dir: PathBuf,
    index_name: String,
    shard_id: u32,
    clock: Arc<dyn QuorixClock>,
    lease_manager: Arc<SegmentPinningLeaseManager>,
    state: Mutex<PublisherState>,
}

impl<S: StorageIo> std::fmt::Debug for PrimaryCheckpointPublisher<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrimaryCheckpointPublisher")
            .field("index_name", &self.index_name)
            .field("shard_id", &self.shard_id)
            .field("shard_dir", &self.shard_dir)
            .finish()
    }
}

impl<S: StorageIo> PrimaryCheckpointPublisher<S> {
    /// Creates a new [`PrimaryCheckpointPublisher`] for `(index_name, shard_id)`.
    #[must_use]
    pub fn new(
        io: Arc<S>,
        buf_pool: Arc<AlignedBufPool>,
        shard_dir: PathBuf,
        index_name: impl Into<String>,
        shard_id: u32,
        initial_term: u64,
    ) -> Self {
        Self {
            io,
            buf_pool,
            shard_dir,
            index_name: index_name.into(),
            shard_id,
            clock: Arc::new(SystemClock::new()),
            lease_manager: Arc::new(SegmentPinningLeaseManager::default()),
            state: Mutex::new(PublisherState {
                primary_term: initial_term,
                segment_gen: 0,
                max_seq_no: 0,
                global_checkpoint: 0,
                mapping_version: 0,
                latest_checkpoint: None,
            }),
        }
    }

    /// Overrides the clock used to stamp `published_at_ms` (useful for deterministic tests).
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn QuorixClock>) -> Self {
        self.clock = clock;
        self
    }

    /// Overrides the [`SegmentPinningLeaseManager`] used for chunk-progress renewal and eviction checks.
    #[must_use]
    pub fn with_lease_manager(mut self, lease_manager: Arc<SegmentPinningLeaseManager>) -> Self {
        self.lease_manager = lease_manager;
        self
    }

    /// Returns the shared [`SegmentPinningLeaseManager`] attached to this publisher.
    #[must_use]
    pub fn lease_manager(&self) -> Arc<SegmentPinningLeaseManager> {
        Arc::clone(&self.lease_manager)
    }

    /// Returns the managed index name.
    #[must_use]
    pub fn index_name(&self) -> &str {
        &self.index_name
    }

    /// Returns the managed shard ID.
    #[must_use]
    pub const fn shard_id(&self) -> u32 {
        self.shard_id
    }

    /// Monotonically advances the primary term.
    pub fn advance_term(&self, new_term: u64) -> QuorixResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if new_term < guard.primary_term {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "cannot regress primary_term from {} to {new_term}",
                    guard.primary_term
                ),
            });
        }
        guard.primary_term = new_term;
        Ok(())
    }

    /// Returns the most recently published checkpoint, if any.
    #[must_use]
    pub fn latest_checkpoint(&self) -> Option<ReplicationCheckpoint> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .latest_checkpoint
            .clone()
    }

    /// Builds, records, and returns the next monotonic [`ReplicationCheckpoint`].
    ///
    /// Every file in `file_names` is hashed with `XXH3-128` via [`StorageIo`].
    pub async fn publish_checkpoint(
        &self,
        file_names: &[String],
        max_seq_no: u64,
        global_checkpoint: u64,
        mapping_version: u64,
    ) -> QuorixResult<ReplicationCheckpoint> {
        let mut files = Vec::with_capacity(file_names.len());
        let mut seen = BTreeSet::new();
        for name in file_names {
            if !seen.insert(name.as_str()) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("duplicate file '{name}' in publish_checkpoint"),
                });
            }
            let spec =
                compute_segment_file_spec(&*self.io, &self.buf_pool, &self.shard_dir, name).await?;
            files.push(spec);
        }
        files.sort_by(|a, b| a.file_name.cmp(&b.file_name));

        let published_at_ms = current_epoch_ms(&*self.clock);
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if max_seq_no < guard.max_seq_no {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "max_seq_no must be monotonic: previous {}, got {max_seq_no}",
                    guard.max_seq_no
                ),
            });
        }
        let next_gen =
            guard
                .segment_gen
                .checked_add(1)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "segment_gen overflow".to_owned(),
                })?;
        guard.segment_gen = next_gen;
        guard.max_seq_no = max_seq_no;
        guard.global_checkpoint = global_checkpoint;
        guard.mapping_version = guard.mapping_version.max(mapping_version);

        let checkpoint = ReplicationCheckpoint {
            index_name: self.index_name.clone(),
            shard_id: self.shard_id,
            primary_term: guard.primary_term,
            segment_gen: next_gen,
            max_seq_no,
            global_checkpoint,
            mapping_version,
            files,
            published_at_ms,
        };
        guard.latest_checkpoint = Some(checkpoint.clone());
        Ok(checkpoint)
    }

    /// Streams the requested byte range of `req.file_name` in 64 KiB `SegmentChunkBlock`s with
    /// per-chunk `checksum_xxh3` directly from [`StorageIo`].
    pub async fn serve_segment_fetch(
        &self,
        req: &SegmentFetchRequest,
    ) -> QuorixResult<Vec<SegmentChunkBlock>> {
        self.serve_segment_fetch_inner(req, None).await
    }

    /// Streams the requested byte range of `req.file_name` in 64 KiB `SegmentChunkBlock`s,
    /// renewing `lease_id` on every chunk served and aborting immediately with a structured
    /// `LeaseEvicted` error if the lease was evicted mid-transfer.
    pub async fn serve_segment_fetch_with_lease(
        &self,
        req: &SegmentFetchRequest,
        lease_id: LeaseId,
    ) -> QuorixResult<Vec<SegmentChunkBlock>> {
        self.serve_segment_fetch_inner(req, Some((lease_id, &self.lease_manager)))
            .await
    }

    pub(crate) async fn serve_segment_fetch_with_manager(
        &self,
        req: &SegmentFetchRequest,
        lease_id: LeaseId,
        lease_manager: &SegmentPinningLeaseManager,
    ) -> QuorixResult<Vec<SegmentChunkBlock>> {
        self.serve_segment_fetch_inner(req, Some((lease_id, lease_manager)))
            .await
    }

    async fn serve_segment_fetch_inner(
        &self,
        req: &SegmentFetchRequest,
        lease_ctx: Option<(LeaseId, &SegmentPinningLeaseManager)>,
    ) -> QuorixResult<Vec<SegmentChunkBlock>> {
        if req.index != self.index_name || req.shard_id != self.shard_id {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "shard".to_owned(),
                resource_id: format!("{}[{}]", req.index, req.shard_id),
                reason: format!(
                    "shard not hosted on this publisher: {}[{}]",
                    req.index, req.shard_id
                ),
            });
        }
        validate_single_file_name(&req.file_name)?;
        if let Some((lid, lm)) = lease_ctx {
            lm.ensure_active(lid)?;
        }
        let path = self.shard_dir.join(&req.file_name);
        let file = self.io.open_buffered(&path, OpenFlags::read_only()).await?;
        let file_len = file.len().await?;
        if req.offset > file_len {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "segment fetch offset {} exceeds file length {file_len} for '{}'",
                    req.offset, req.file_name
                ),
            });
        }

        let remaining_in_file = file_len - req.offset;
        let to_send = if req.length == 0 {
            remaining_in_file
        } else {
            remaining_in_file.min(u64::from(req.length))
        };

        let chunk_size = SEGMENT_CHUNK_BYTES;
        let mut buf = self.buf_pool.acquire(chunk_size.max(PAGE_SIZE));
        let mut offset = req.offset;
        let mut remaining = to_send;
        let mut chunk_index = 0u32;
        let mut out = Vec::new();

        while remaining > 0 {
            let want = remaining.min(chunk_size as u64) as usize;
            buf.clear();
            let (res, returned) = file.read_at(offset, want, buf).await;
            buf = returned;
            let got = res?;
            if got == 0 {
                return Err(QuorixError::Io {
                    reason: format!(
                        "unexpected EOF reading '{}' at offset {offset}",
                        path.display()
                    ),
                    caused_by: None,
                });
            }
            let payload = buf.as_slice()[..got].to_vec();
            if let Some((lid, lm)) = lease_ctx {
                let now_ms = current_epoch_ms(&*self.clock);
                lm.record_chunk_progress(lid, got as u64, now_ms)?;
            }
            let checksum_xxh3 = xxh3_64(&payload);
            out.push(SegmentChunkBlock {
                segment_id: req.segment_id.clone(),
                chunk_index,
                offset,
                checksum_xxh3,
                payload,
            });
            offset += got as u64;
            remaining -= got as u64;
            chunk_index = chunk_index.saturating_add(1);
        }

        Ok(out)
    }
}

type PublisherMap<S> = std::collections::HashMap<(String, u32), Arc<PrimaryCheckpointPublisher<S>>>;
type PeerLeaseMap = std::collections::HashMap<(String, u32, SocketAddr), LeaseId>;

/// Plane 2 [`QuicServerHandler`] serving [`SegmentFetchRequest`]s from registered primary
/// shard publishers with optional per-peer [`SegmentPinningLeaseManager`] renewal.
pub struct SegmentFileServer<S: StorageIo> {
    publishers: Mutex<PublisherMap<S>>,
    peer_leases: Mutex<PeerLeaseMap>,
    lease_manager: Arc<SegmentPinningLeaseManager>,
}

impl<S: StorageIo> Default for SegmentFileServer<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: StorageIo> SegmentFileServer<S> {
    /// Creates an empty [`SegmentFileServer`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_lease_manager(Arc::new(SegmentPinningLeaseManager::default()))
    }

    /// Creates a [`SegmentFileServer`] backed by a shared [`SegmentPinningLeaseManager`].
    #[must_use]
    pub fn with_lease_manager(lease_manager: Arc<SegmentPinningLeaseManager>) -> Self {
        Self {
            publishers: Mutex::new(std::collections::HashMap::new()),
            peer_leases: Mutex::new(std::collections::HashMap::new()),
            lease_manager,
        }
    }

    /// Returns the shared [`SegmentPinningLeaseManager`].
    #[must_use]
    pub fn lease_manager(&self) -> Arc<SegmentPinningLeaseManager> {
        Arc::clone(&self.lease_manager)
    }

    /// Returns the current [`PinningLeaseStats`] snapshot.
    #[must_use]
    pub fn pinning_stats(&self) -> PinningLeaseStats {
        self.lease_manager.stats()
    }

    /// Associates a peer address fetching `(index_name, shard_id)` with `lease_id` so every
    /// served 64 KiB chunk renews that lease (or fails with `LeaseEvicted` if evicted).
    pub fn bind_peer_lease(
        &self,
        index_name: &str,
        shard_id: u32,
        peer: SocketAddr,
        lease_id: LeaseId,
    ) {
        self.peer_leases
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert((index_name.to_owned(), shard_id, peer), lease_id);
    }

    /// Removes the peer lease binding for `(index_name, shard_id, peer)`.
    pub fn clear_peer_lease(
        &self,
        index_name: &str,
        shard_id: u32,
        peer: SocketAddr,
    ) -> Option<LeaseId> {
        self.peer_leases
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(index_name.to_owned(), shard_id, peer))
    }

    fn lookup_peer_lease(
        &self,
        index_name: &str,
        shard_id: u32,
        peer: SocketAddr,
    ) -> Option<LeaseId> {
        self.peer_leases
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(index_name.to_owned(), shard_id, peer))
            .copied()
    }

    /// Registers a primary shard publisher to serve Plane 2 segment fetches.
    pub fn register(&self, publisher: Arc<PrimaryCheckpointPublisher<S>>) {
        let key = (publisher.index_name().to_owned(), publisher.shard_id());
        self.publishers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, publisher);
    }

    /// Removes a shard publisher from the server table.
    pub fn unregister(&self, index_name: &str, shard_id: u32) {
        self.publishers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(index_name.to_owned(), shard_id));
    }

    fn lookup(
        &self,
        index_name: &str,
        shard_id: u32,
    ) -> Option<Arc<PrimaryCheckpointPublisher<S>>> {
        self.publishers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(index_name.to_owned(), shard_id))
            .cloned()
    }
}

impl<S: StorageIo> QuicServerHandler for SegmentFileServer<S> {
    fn handle_control(
        &self,
        _peer: SocketAddr,
        mut frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            frame.header.set_flag(quorix_transport::FLAG_IS_RESPONSE);
            if frame.header.opcode == RpcOpcode::Ping {
                frame.header.opcode = RpcOpcode::Pong;
            }
            Ok(frame)
        })
    }

    fn handle_bulk_wal(
        &self,
        _peer: SocketAddr,
        _mapping_version: u64,
        _batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            Err(QuorixError::IllegalArgument {
                reason: "SegmentFileServer does not handle bulk WAL replication".to_owned(),
            })
        })
    }

    fn handle_search_stream(
        &self,
        _peer: SocketAddr,
        _req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<Vec<SearchHitBlock>>> {
        Box::pin(async move {
            Err(QuorixError::IllegalArgument {
                reason: "SegmentFileServer does not handle search streams".to_owned(),
            })
        })
    }

    fn handle_segment_fetch(
        &self,
        peer: SocketAddr,
        req: SegmentFetchRequest,
        _mapping_version: u64,
    ) -> BoxFuture<'_, QuorixResult<Vec<SegmentChunkBlock>>> {
        let publisher = self.lookup(&req.index, req.shard_id);
        let peer_lease = self.lookup_peer_lease(&req.index, req.shard_id, peer);
        let server_lm = Arc::clone(&self.lease_manager);
        Box::pin(async move {
            let publisher = publisher.ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "shard".to_owned(),
                resource_id: format!("{}[{}]", req.index, req.shard_id),
                reason: format!(
                    "no publisher registered for {}[{}]",
                    req.index, req.shard_id
                ),
            })?;
            if let Some(lease_id) = peer_lease {
                publisher
                    .serve_segment_fetch_with_manager(&req, lease_id, &server_lm)
                    .await
            } else {
                publisher.serve_segment_fetch(&req).await
            }
        })
    }
}
