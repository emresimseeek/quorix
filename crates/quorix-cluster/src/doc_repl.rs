//! Optional Document Replication mode (`index.replication.type: DOCUMENT`).
//!
//! In default [`ReplicationType::Segment`](crate::wal_repl::ReplicationType::Segment) mode, replicas
//! persist Plane 2 WAL frames durably for RPO=0 failover (`replica_indexing_ops == 0`) and serve
//! reads from segments pulled via [`ReplicaPullCoordinator`](crate::ReplicaPullCoordinator).
//!
//! In optional [`ReplicationType::Document`](crate::wal_repl::ReplicationType::Document) mode,
//! replicas also replay replicated [`BulkWalOp`] entries directly into their own local
//! [`DwptPool`] via [`DwptReplicaApplier`], incrementing `replica_indexing_ops` and refreshing
//! locally for read-after-refresh parity with `SEGMENT` mode.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) with zero hot-path JSON DOM allocations.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use quorix_common::{FieldId, PrimaryTerm, QuorixError, QuorixResult};
use quorix_index::DocumentId;
use quorix_index::dwpt::{
    ConcurrencyCheck, DocOpType, DwptDocument, DwptFieldKind, DwptFieldValue, DwptPool,
};
use quorix_transport::{BulkWalOp, BulkWalOpKind};

/// Callback boundary invoked by [`ReplicaWalReceiver`](crate::wal_repl::ReplicaWalReceiver) when
/// operating in `DOCUMENT` replication mode.
///
/// Implementations must be safe to call after the operation has been durably appended and
/// `fsync`'d to the replica's local WAL.
pub trait ReplicaDocApplier: Send + Sync {
    /// Applies a single replicated [`BulkWalOp`] into the replica's local index state.
    fn apply_op(&self, op: &BulkWalOp, mapping_version: u64) -> QuorixResult<()>;

    /// Flushes buffered writes so subsequent local searches observe replicated operations.
    fn refresh(&self) -> QuorixResult<()>;
}

/// Snapshot of local document-replication execution counters on a replica.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DocReplicationStats {
    /// Total replicated operations indexed or deleted on the replica.
    pub replica_indexing_ops: u64,
    /// Total `Index` / `Create` operations applied to the local [`DwptPool`].
    pub docs_indexed: u64,
    /// Total `Update` operations applied to the local [`DwptPool`].
    pub docs_updated: u64,
    /// Total `Delete` operations applied to the local [`DwptPool`].
    pub docs_deleted: u64,
    /// Total local `refresh()` calls executed.
    pub refreshes: u64,
}

/// Schema entry mapping a JSON field name to its [`FieldId`] and [`DwptFieldKind`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicatedFieldSpec {
    /// Stable field identifier within the index mapping.
    pub field_id: FieldId,
    /// Field name as it appears in the raw UTF-8 JSON `_source`.
    pub name: String,
    /// Canonical DWPT field kind.
    pub kind: DwptFieldKind,
}

impl ReplicatedFieldSpec {
    /// Constructs a new [`ReplicatedFieldSpec`].
    #[must_use]
    pub fn new(field_id: FieldId, name: impl Into<String>, kind: DwptFieldKind) -> Self {
        Self {
            field_id,
            name: name.into(),
            kind,
        }
    }
}

/// Replica-side `DOCUMENT` replication applier backed directly by a [`DwptPool`].
///
/// Parses raw UTF-8 JSON `_source` payloads with a lightweight zero-DOM streaming scanner
/// (never allocating `sonic_rs::Value` or `serde_json::Value`).
pub struct DwptReplicaApplier {
    dwpt_pool: Arc<DwptPool>,
    fields: Vec<ReplicatedFieldSpec>,
    replica_indexing_ops: AtomicU64,
    docs_indexed: AtomicU64,
    docs_updated: AtomicU64,
    docs_deleted: AtomicU64,
    refreshes: AtomicU64,
}

impl std::fmt::Debug for DwptReplicaApplier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DwptReplicaApplier")
            .field("fields", &self.fields.len())
            .field("stats", &self.stats())
            .finish()
    }
}

impl DwptReplicaApplier {
    /// Creates a new [`DwptReplicaApplier`] writing into `dwpt_pool` using `fields`.
    #[must_use]
    pub fn new(dwpt_pool: Arc<DwptPool>, fields: Vec<ReplicatedFieldSpec>) -> Self {
        Self {
            dwpt_pool,
            fields,
            replica_indexing_ops: AtomicU64::new(0),
            docs_indexed: AtomicU64::new(0),
            docs_updated: AtomicU64::new(0),
            docs_deleted: AtomicU64::new(0),
            refreshes: AtomicU64::new(0),
        }
    }

    /// Returns a reference to the underlying [`DwptPool`].
    #[must_use]
    pub fn dwpt_pool(&self) -> &Arc<DwptPool> {
        &self.dwpt_pool
    }

    /// Returns a snapshot of local document replication counters.
    #[must_use]
    pub fn stats(&self) -> DocReplicationStats {
        DocReplicationStats {
            replica_indexing_ops: self.replica_indexing_ops.load(Ordering::Acquire),
            docs_indexed: self.docs_indexed.load(Ordering::Acquire),
            docs_updated: self.docs_updated.load(Ordering::Acquire),
            docs_deleted: self.docs_deleted.load(Ordering::Acquire),
            refreshes: self.refreshes.load(Ordering::Acquire),
        }
    }
}

fn parsing_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

impl ReplicaDocApplier for DwptReplicaApplier {
    fn apply_op(&self, op: &BulkWalOp, _mapping_version: u64) -> QuorixResult<()> {
        let term = PrimaryTerm::new(op.primary_term);
        match op.kind {
            BulkWalOpKind::Delete => {
                self.dwpt_pool
                    .delete_document(&op.doc_id, term, ConcurrencyCheck::None)?;
                self.docs_deleted.fetch_add(1, Ordering::Relaxed);
                self.replica_indexing_ops.fetch_add(1, Ordering::Release);
                Ok(())
            }
            BulkWalOpKind::Index | BulkWalOpKind::Create | BulkWalOpKind::Update => {
                let source_str = std::str::from_utf8(&op.source).map_err(|err| {
                    parsing_err(format!(
                        "replicated document '{}' contains invalid UTF-8 _source: {err}",
                        op.doc_id
                    ))
                })?;

                let mut extracted: Vec<(FieldId, &str, DwptFieldValue<'_>)> =
                    Vec::with_capacity(self.fields.len());
                extract_flat_json_fields(source_str, &self.fields, &mut extracted)?;

                let op_type = if op.kind == BulkWalOpKind::Create {
                    DocOpType::Create
                } else {
                    DocOpType::Index
                };
                let doc_id = DocumentId::user_provided(op.doc_id.as_str()).map_err(|err| {
                    QuorixError::IllegalArgument {
                        reason: format!("invalid replicated document id '{}': {err}", op.doc_id),
                    }
                })?;

                let doc = DwptDocument {
                    id: doc_id,
                    op_type,
                    concurrency: ConcurrencyCheck::None,
                    primary_term: term,
                    fields: &extracted,
                    raw_source: &op.source,
                };
                self.dwpt_pool.index_document(&doc)?;

                if op.kind == BulkWalOpKind::Update {
                    self.docs_updated.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.docs_indexed.fetch_add(1, Ordering::Relaxed);
                }
                self.replica_indexing_ops.fetch_add(1, Ordering::Release);
                Ok(())
            }
        }
    }

    fn refresh(&self) -> QuorixResult<()> {
        let _ = self.dwpt_pool.refresh()?;
        self.refreshes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// Zero-DOM streaming extractor for flat JSON object fields matching `schema`.
///
/// Only extracts string and scalar fields declared in `schema` and never allocates a JSON DOM tree.
fn extract_flat_json_fields<'a>(
    input: &'a str,
    schema: &'a [ReplicatedFieldSpec],
    out: &mut Vec<(FieldId, &'a str, DwptFieldValue<'a>)>,
) -> QuorixResult<()> {
    let bytes = input.as_bytes();
    let mut pos = skip_ws(bytes, 0);
    if pos >= bytes.len() {
        return Ok(());
    }
    if bytes[pos] != b'{' {
        return Err(parsing_err("replicated _source must be a JSON object"));
    }
    pos = skip_ws(bytes, pos + 1);
    if pos < bytes.len() && bytes[pos] == b'}' {
        return Ok(());
    }

    while pos < bytes.len() {
        let (key, next_pos) = scan_json_string(input, pos)?;
        pos = skip_ws(bytes, next_pos);
        if pos >= bytes.len() || bytes[pos] != b':' {
            return Err(parsing_err(format!(
                "expected ':' after field '{key}' in replicated _source"
            )));
        }
        pos = skip_ws(bytes, pos + 1);

        let matched = schema.iter().find(|spec| spec.name == key);
        if let Some(spec) = matched {
            let (val_opt, after_val) = parse_typed_json_scalar(input, pos, spec.kind)?;
            if let Some(val) = val_opt {
                out.push((spec.field_id, spec.name.as_str(), val));
            }
            pos = after_val;
        } else {
            pos = skip_json_value(bytes, pos)?;
        }

        pos = skip_ws(bytes, pos);
        if pos >= bytes.len() {
            break;
        }
        match bytes[pos] {
            b',' => {
                pos = skip_ws(bytes, pos + 1);
            }
            b'}' => break,
            other => {
                return Err(parsing_err(format!(
                    "unexpected byte '{}' while scanning replicated _source",
                    other as char
                )));
            }
        }
    }
    Ok(())
}

fn skip_ws(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t' | b'\r' | b'\n') {
        pos += 1;
    }
    pos
}

fn scan_json_string(input: &str, start: usize) -> QuorixResult<(&str, usize)> {
    let bytes = input.as_bytes();
    if start >= bytes.len() || bytes[start] != b'"' {
        return Err(parsing_err("expected '\"' starting JSON string"));
    }
    let mut pos = start + 1;
    while pos < bytes.len() {
        match bytes[pos] {
            b'\\' => {
                pos += 2;
            }
            b'"' => {
                return Ok((&input[start + 1..pos], pos + 1));
            }
            _ => pos += 1,
        }
    }
    Err(parsing_err(
        "unterminated JSON string in replicated _source",
    ))
}

fn parse_typed_json_scalar<'a>(
    input: &'a str,
    start: usize,
    kind: DwptFieldKind,
) -> QuorixResult<(Option<DwptFieldValue<'a>>, usize)> {
    let bytes = input.as_bytes();
    if start + 4 <= bytes.len() && &bytes[start..start + 4] == b"null" {
        return Ok((None, start + 4));
    }

    match kind {
        DwptFieldKind::Text => {
            let (s, next) = scan_json_string(input, start)?;
            Ok((Some(DwptFieldValue::Text(s)), next))
        }
        DwptFieldKind::Keyword => {
            let (s, next) = scan_json_string(input, start)?;
            Ok((Some(DwptFieldValue::Keyword(s)), next))
        }
        DwptFieldKind::Long => {
            let (tok, next) = scan_json_token(input, start);
            let parsed = tok
                .parse::<i64>()
                .map_err(|err| parsing_err(format!("invalid long value '{tok}': {err}")))?;
            Ok((Some(DwptFieldValue::Long(parsed)), next))
        }
        DwptFieldKind::UnsignedLong => {
            let (tok, next) = scan_json_token(input, start);
            let parsed = tok.parse::<u64>().map_err(|err| {
                parsing_err(format!("invalid unsigned_long value '{tok}': {err}"))
            })?;
            Ok((Some(DwptFieldValue::UnsignedLong(parsed)), next))
        }
        DwptFieldKind::Double => {
            let (tok, next) = scan_json_token(input, start);
            let parsed = tok
                .parse::<f64>()
                .map_err(|err| parsing_err(format!("invalid double value '{tok}': {err}")))?;
            Ok((Some(DwptFieldValue::Double(parsed)), next))
        }
        DwptFieldKind::Boolean => {
            let (tok, next) = scan_json_token(input, start);
            let parsed = match tok {
                "true" => true,
                "false" => false,
                _ => {
                    return Err(parsing_err(format!("invalid boolean value '{tok}'")));
                }
            };
            Ok((Some(DwptFieldValue::Boolean(parsed)), next))
        }
        DwptFieldKind::Date => {
            let (tok, next) = scan_json_token(input, start);
            let parsed = tok
                .parse::<i64>()
                .map_err(|err| parsing_err(format!("invalid date epoch millis '{tok}': {err}")))?;
            Ok((Some(DwptFieldValue::DateEpochMillis(parsed)), next))
        }
        DwptFieldKind::RankFeatures | DwptFieldKind::SparseVector => {
            let next = skip_json_value(bytes, start)?;
            Ok((None, next))
        }
    }
}

fn scan_json_token(input: &str, start: usize) -> (&str, usize) {
    let bytes = input.as_bytes();
    let mut pos = start;
    while pos < bytes.len()
        && !matches!(
            bytes[pos],
            b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'
        )
    {
        pos += 1;
    }
    (&input[start..pos], pos)
}

fn skip_json_value(bytes: &[u8], start: usize) -> QuorixResult<usize> {
    if start >= bytes.len() {
        return Err(parsing_err("unexpected EOF while skipping JSON value"));
    }
    match bytes[start] {
        b'"' => {
            let mut pos = start + 1;
            while pos < bytes.len() {
                match bytes[pos] {
                    b'\\' => pos += 2,
                    b'"' => return Ok(pos + 1),
                    _ => pos += 1,
                }
            }
            Err(parsing_err("unterminated JSON string"))
        }
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut pos = start;
            while pos < bytes.len() {
                match bytes[pos] {
                    b'"' => {
                        pos = skip_json_value(bytes, pos)?;
                        continue;
                    }
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            return Ok(pos + 1);
                        }
                    }
                    _ => {}
                }
                pos += 1;
            }
            Err(parsing_err("unterminated nested JSON value"))
        }
        _ => {
            let mut pos = start;
            while pos < bytes.len()
                && !matches!(
                    bytes[pos],
                    b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'
                )
            {
                pos += 1;
            }
            Ok(pos)
        }
    }
}
