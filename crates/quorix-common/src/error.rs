//! Central error types and OpenSearch 3.10.1-compatible JSON error envelopes.

use std::borrow::Cow;
use std::error::Error;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::ids::ShardId;

/// Result alias for Quorix operations returning [`QuorixError`].
pub type QuorixResult<T> = Result<T, QuorixError>;

/// Top-level HTTP JSON error envelope matching OpenSearch 3.10.1 responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenSearchErrorEnvelope {
    /// Structured OpenSearch error body (`root_cause`, `type`, `reason`, context, `caused_by`).
    pub error: OpenSearchErrorBody,
    /// HTTP status code mirrored in the JSON payload.
    pub status: u16,
}

impl OpenSearchErrorEnvelope {
    /// Serializes this error envelope to a compact JSON string.
    pub fn to_json_string(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Serializes this error envelope to a compact UTF-8 JSON byte vector.
    pub fn to_json_vec(&self) -> Result<Vec<u8>, serde_json::Error> {
        serde_json::to_vec(self)
    }
}

/// Where in a script an error happened (`position` of a `script_exception`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptPosition {
    /// Character offset of the failing element.
    pub offset: u32,
    /// Start of the shown excerpt.
    pub start: u32,
    /// End of the shown excerpt.
    pub end: u32,
}

/// The script fields of a `script_exception`, written next to `type` and `reason`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptDetails {
    /// Excerpt of the script and a line that points at the failing element.
    pub script_stack: Vec<String>,
    /// Source of the script.
    pub script: String,
    /// Language of the script.
    pub lang: String,
    /// Position of the failing element, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<ScriptPosition>,
}

/// A script that failed to compile or run (`400`, `script_exception`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptFailure {
    /// `compile error` or `runtime error`.
    pub reason: String,
    /// Where it happened.
    pub details: ScriptDetails,
    /// The exception that made the script fail.
    pub cause: Option<CausedBy>,
}

/// Nested causal chain entry serialized under OpenSearch `caused_by`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausedBy {
    /// Canonical OpenSearch exception identifier (e.g., `"illegal_argument_exception"`).
    #[serde(rename = "type")]
    pub error_type: String,
    /// Human-readable diagnostic message.
    pub reason: String,
    /// Index UUID, for causes that belong to an index.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_uuid: Option<String>,
    /// Index name, for causes that belong to an index.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<String>,
    /// Script fields, for a `script_exception`.
    #[serde(flatten, default, skip_serializing_if = "Option::is_none")]
    pub script: Option<ScriptDetails>,
    /// Bucket limit that was exceeded (`too_many_buckets_exception`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_buckets: Option<u64>,
    /// 1-based line number for nested parsing causes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    /// 1-based column number for nested parsing causes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub col: Option<u32>,
    /// Optional deeper underlying cause.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caused_by: Option<Box<CausedBy>>,
}

impl CausedBy {
    /// Creates a new [`CausedBy`] node with no inner cause.
    #[must_use]
    pub fn new(error_type: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            error_type: error_type.into(),
            reason: reason.into(),
            index_uuid: None,
            index: None,
            script: None,
            max_buckets: None,
            line: None,
            col: None,
            caused_by: None,
        }
    }

    /// Attaches a nested [`CausedBy`] entry to this cause.
    #[must_use]
    pub fn with_cause(mut self, cause: CausedBy) -> Self {
        self.caused_by = Some(Box::new(cause));
        self
    }
}

/// Individual root-cause record inside OpenSearch `error.root_cause[]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RootCause {
    /// Canonical OpenSearch exception identifier.
    #[serde(rename = "type")]
    pub error_type: String,
    /// Human-readable diagnostic message.
    pub reason: String,
    /// Resource kind (serialized as `"resource.type"`).
    #[serde(rename = "resource.type", skip_serializing_if = "Option::is_none")]
    pub resource_type: Option<String>,
    /// Resource identifier (serialized as `"resource.id"`).
    #[serde(rename = "resource.id", skip_serializing_if = "Option::is_none")]
    pub resource_id: Option<String>,
    /// Index UUID string (or `"_na_"` when absent in OpenSearch).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index_uuid: Option<String>,
    /// Decimal shard ID string (e.g., `"0"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shard: Option<String>,
    /// Index name associated with the failure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<String>,
    /// Bytes requested when a circuit breaker trips.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_wanted: Option<u64>,
    /// Configured circuit breaker byte limit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_limit: Option<u64>,
    /// Circuit breaker durability (`"TRANSIENT"` or `"PERMANENT"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub durability: Option<String>,
    /// 1-based line number for parsing errors.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    /// 1-based column number for parsing errors.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub col: Option<u32>,
    /// Script fields, for a `script_exception`.
    #[serde(flatten, default, skip_serializing_if = "Option::is_none")]
    pub script: Option<ScriptDetails>,
}

impl RootCause {
    /// Creates a minimal [`RootCause`] with all optional contextual fields set to `None`.
    #[must_use]
    pub fn new(error_type: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            error_type: error_type.into(),
            reason: reason.into(),
            resource_type: None,
            resource_id: None,
            index_uuid: None,
            shard: None,
            index: None,
            bytes_wanted: None,
            bytes_limit: None,
            durability: None,
            line: None,
            col: None,
            script: None,
        }
    }
}

/// Top-level `error` object in an [`OpenSearchErrorEnvelope`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenSearchErrorBody {
    /// Non-empty list of shard/node root causes.
    pub root_cause: Vec<RootCause>,
    /// Canonical OpenSearch exception identifier.
    #[serde(rename = "type")]
    pub error_type: String,
    /// Human-readable diagnostic message.
    pub reason: String,
    /// Resource kind (serialized as `"resource.type"`).
    #[serde(rename = "resource.type", skip_serializing_if = "Option::is_none")]
    pub resource_type: Option<String>,
    /// Resource identifier (serialized as `"resource.id"`).
    #[serde(rename = "resource.id", skip_serializing_if = "Option::is_none")]
    pub resource_id: Option<String>,
    /// Index UUID string (or `"_na_"` when absent in OpenSearch).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index_uuid: Option<String>,
    /// Decimal shard ID string (e.g., `"0"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shard: Option<String>,
    /// Index name associated with the failure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<String>,
    /// Bytes requested when a circuit breaker trips.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_wanted: Option<u64>,
    /// Configured circuit breaker byte limit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_limit: Option<u64>,
    /// Circuit breaker durability (`"TRANSIENT"` or `"PERMANENT"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub durability: Option<String>,
    /// 1-based line number for parsing errors.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    /// 1-based column number for parsing errors.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub col: Option<u32>,
    /// Script fields, for a `script_exception`.
    #[serde(flatten, default, skip_serializing_if = "Option::is_none")]
    pub script: Option<ScriptDetails>,
    /// Search phase that failed (`search_phase_execution_exception`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    /// Whether `failed_shards` holds one entry per distinct failure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grouped: Option<bool>,
    /// The shards that failed (`search_phase_execution_exception`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_shards: Option<Vec<FailedShard>>,
    /// Optional nested causal exception chain.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caused_by: Option<Box<CausedBy>>,
}

/// One entry of `failed_shards` and of `_shards.failures`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailedShard {
    /// Shard number.
    pub shard: i32,
    /// Index of the shard.
    pub index: Option<String>,
    /// Node the shard runs on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    /// Why the shard failed.
    pub reason: CausedBy,
}

/// The cause OpenSearch reports below an `Invalid format: [..]: <cause>` refusal of a date format.
fn invalid_format_cause(reason: &str) -> Option<Box<CausedBy>> {
    let rest = reason.strip_prefix("Invalid format: [")?;
    let (_, cause) = rest.split_once("]: ")?;
    Some(Box::new(CausedBy::new("illegal_argument_exception", cause)))
}

/// A failure while one shard ran a search request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardSearchFailure {
    /// Index of the shard.
    pub index: String,
    /// UUID of the index.
    pub index_uuid: Option<String>,
    /// Shard number.
    pub shard: u32,
    /// Node the shard runs on.
    pub node: Option<String>,
    /// What went wrong.
    pub cause: Box<QuorixError>,
}

impl ShardSearchFailure {
    /// The reason of the failure, as shown in `failed_shards` and `_shards.failures`.
    #[must_use]
    pub fn reason_body(&self) -> CausedBy {
        let inner = self.cause.to_envelope().error;
        let mut body = CausedBy::new(inner.error_type, inner.reason);
        body.index = inner.index;
        body.index_uuid = inner.index_uuid;
        body.script = inner.script;
        body.caused_by = inner.caused_by;
        if matches!(*self.cause, QuorixError::QueryShard { .. }) {
            body.index_uuid = Some(self.index_uuid.clone().unwrap_or_else(|| "_na_".to_owned()));
            body.index = Some(self.index.clone());
        }
        body
    }

    /// The innermost OpenSearch exception of the failure: a query that fails with one is reported
    /// as that exception, any other cause is reported as the query failure around it.
    fn root_body(&self) -> CausedBy {
        match self.cause.as_ref() {
            QuorixError::QueryShard {
                cause: Some(cause), ..
            } if matches!(
                **cause,
                QuorixError::Generic { .. } | QuorixError::ParseException { .. }
            ) =>
            {
                let inner = cause.to_envelope().error;
                CausedBy::new(inner.error_type, inner.reason)
            }
            _ => self.reason_body(),
        }
    }

    /// The root cause that OpenSearch names for this failure.
    #[must_use]
    pub fn root_cause(&self) -> RootCause {
        let body = self.root_body();
        let mut root = RootCause::new(body.error_type, body.reason);
        root.index = body.index;
        root.index_uuid = body.index_uuid;
        root.script = body.script;
        root
    }

    /// The entry of `failed_shards` and `_shards.failures` for this failure.
    #[must_use]
    pub fn failed_shard(&self) -> FailedShard {
        FailedShard {
            shard: i32::try_from(self.shard).unwrap_or(i32::MAX),
            index: (!self.index.is_empty()).then(|| self.index.clone()),
            node: self.node.clone(),
            reason: self.reason_body(),
        }
    }

    /// Whether two failures are the same for `groupBy`: same index, type and reason.
    fn same_group(&self, other: &Self) -> bool {
        self.index == other.index && {
            let (a, b) = (self.reason_body(), other.reason_body());
            a.error_type == b.error_type && a.reason == b.reason
        }
    }
}

/// Keeps the first failure of every group of failures that are alike.
#[must_use]
pub fn group_shard_failures(failures: &[ShardSearchFailure]) -> Vec<&ShardSearchFailure> {
    let mut grouped: Vec<&ShardSearchFailure> = Vec::new();
    for failure in failures {
        if !grouped.iter().any(|seen| seen.same_group(failure)) {
            grouped.push(failure);
        }
    }
    grouped
}

impl OpenSearchErrorBody {
    /// Builds an [`OpenSearchErrorBody`] mirroring a single [`RootCause`] at top level.
    #[must_use]
    pub fn from_root_cause(root_cause: RootCause, caused_by: Option<Box<CausedBy>>) -> Self {
        Self {
            error_type: root_cause.error_type.clone(),
            reason: root_cause.reason.clone(),
            resource_type: root_cause.resource_type.clone(),
            resource_id: root_cause.resource_id.clone(),
            index_uuid: root_cause.index_uuid.clone(),
            shard: root_cause.shard.clone(),
            index: root_cause.index.clone(),
            bytes_wanted: root_cause.bytes_wanted,
            bytes_limit: root_cause.bytes_limit,
            durability: root_cause.durability.clone(),
            line: root_cause.line,
            col: root_cause.col,
            script: root_cause.script.clone(),
            phase: None,
            grouped: None,
            failed_shards: None,
            root_cause: vec![root_cause],
            caused_by,
        }
    }
}

/// Error type of a request that found no cluster manager and ran nowhere.
pub const NO_LEADER_ERROR_TYPE: &str = "cluster_manager_not_discovered_exception";
/// Error type of a write that reached a node that is not the primary and ran nowhere.
pub const NOT_PRIMARY_ERROR_TYPE: &str = "illegal_index_shard_state_exception";

/// Why a copy of an index refused or could not take part in replication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplicationFault {
    /// The operations carry a primary term below the one the copy knows.
    StalePrimaryTerm {
        /// Term the copy knows.
        known: u64,
        /// Term of the refused operations.
        got: u64,
    },
    /// An operation uses a field that the mapping of the copy does not have yet.
    MappingMissing,
    /// The operations that were asked for are no longer retained.
    OpsNotRetained,
    /// This node is not the active primary of the index.
    NotPrimary,
    /// A copy that is being recovered holds more buffered operations than it may keep; the
    /// recovery has to start again.
    RecoveryBufferFull,
}

/// Canonical domain error enum mapped centrally to [`OpenSearchErrorEnvelope`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuorixError {
    /// Invalid request parameter or domain invariant violation (`400`, `illegal_argument_exception`).
    IllegalArgument {
        /// Human-readable error explanation.
        reason: String,
    },
    /// Request/DSL syntax or XContent parsing failure (`400`, `parsing_exception`).
    Parsing {
        /// Human-readable parse error explanation.
        reason: String,
        /// Optional 1-based line number.
        line: Option<u32>,
        /// Optional 1-based column number.
        col: Option<u32>,
        /// Optional inner cause.
        caused_by: Option<Box<CausedBy>>,
    },
    /// A text that cannot be read as the value it should be, such as a date that does not fit its
    /// format (`400`, `parse_exception`).
    ParseException {
        /// What cannot be read.
        reason: String,
        /// Why it cannot be read.
        caused_by: Option<Box<CausedBy>>,
    },
    /// Field mapping / coercion failure (`400`, `mapper_parsing_exception`).
    MapperParsing {
        /// Human-readable mapping error explanation.
        reason: String,
        /// Optional target index name.
        index: Option<String>,
        /// Optional inner cause.
        caused_by: Option<Box<CausedBy>>,
    },
    /// Dynamic field introduction rejected because `dynamic` is set to `"strict"`
    /// (`400`, `strict_dynamic_mapping_exception`).
    StrictDynamicMapping {
        /// Human-readable strict dynamic mapping error explanation.
        reason: String,
        /// Optional target index name.
        index: Option<String>,
    },
    /// Request validation failure (`400`, `action_request_validation_exception`).
    ActionRequestValidation {
        /// Validation failure description.
        reason: String,
    },
    /// An item of a request breaks a rule of its index (`400`, `validation_exception`).
    IndexRuleViolation {
        /// Validation failure description.
        reason: String,
    },
    /// Index, template, or resource already exists (`400`, `resource_already_exists_exception`).
    ResourceAlreadyExists {
        /// Resource kind (e.g., `"index"`).
        resource_type: String,
        /// Conflicting resource identifier.
        resource_id: String,
        /// Optional index UUID.
        index_uuid: Option<String>,
        /// Human-readable conflict explanation.
        reason: String,
    },
    /// Invalid index name (`400`, `invalid_index_name_exception`).
    InvalidIndexName {
        /// Rejected index name.
        index: String,
        /// Reason the index name is invalid.
        reason: String,
    },
    /// Authentication missing or invalid (`401`, `security_exception`).
    Unauthorized {
        /// Authentication failure explanation.
        reason: String,
    },
    /// Authenticated principal lacks required permission (`403`, `security_exception`).
    Forbidden {
        /// Authorization failure explanation.
        reason: String,
    },
    /// Cluster or index metadata block prevents operation (`403`, `cluster_block_exception`).
    ClusterBlock {
        /// Block reason.
        reason: String,
        /// Optional blocked index name.
        index: Option<String>,
    },
    /// The index is closed (`400`, `index_closed_exception`).
    IndexClosed {
        /// Name of the closed index.
        index: String,
        /// UUID of the closed index.
        index_uuid: String,
    },
    /// Target index or alias does not exist (`404`, `index_not_found_exception`).
    IndexNotFound {
        /// Missing index or alias name.
        index: String,
        /// Optional index UUID (`"_na_"` if unknown).
        index_uuid: Option<String>,
    },
    /// Document does not exist (`404`, `document_missing_exception`).
    DocumentMissing {
        /// Target index name.
        index: String,
        /// Optional index UUID.
        index_uuid: Option<String>,
        /// Optional shard ID.
        shard: Option<ShardId>,
        /// Missing document `_id`.
        doc_id: String,
    },
    /// An operation on an index that requires routing came without one (`400`,
    /// `routing_missing_exception`).
    RoutingMissing {
        /// Target index name.
        index: String,
        /// Document `_id`.
        doc_id: String,
    },
    /// Generic missing resource (`404`, `resource_not_found_exception`).
    ResourceNotFound {
        /// Resource kind.
        resource_type: String,
        /// Resource identifier.
        resource_id: String,
        /// Human-readable explanation.
        reason: String,
    },
    /// Unsupported or missing `Content-Type` / `Accept` media type (`406`, `not_acceptable_exception`).
    NotAcceptable {
        /// Content negotiation failure explanation.
        reason: String,
    },
    /// Optimistic concurrency version / sequence-number conflict (`409`, `version_conflict_engine_exception`).
    VersionConflict {
        /// Target index name.
        index: String,
        /// Optional index UUID.
        index_uuid: Option<String>,
        /// Optional shard ID.
        shard: Option<ShardId>,
        /// Detailed conflict reason.
        reason: String,
    },
    /// Memory or admission circuit breaker tripped (`429`, `circuit_breaking_exception`).
    CircuitBreaking {
        /// Breaker diagnostic message.
        reason: String,
        /// Requested bytes that tripped the breaker.
        bytes_wanted: u64,
        /// Configured breaker limit in bytes.
        bytes_limit: u64,
        /// Optional durability (`"TRANSIENT"` or `"PERMANENT"`).
        durability: Option<String>,
    },
    /// Execution queue saturated (`429`, `rejected_execution_exception`).
    RejectedExecution {
        /// Saturation explanation.
        reason: String,
    },
    /// Unexpected internal error (`500`, `internal_server_error`).
    Internal {
        /// Diagnostic message.
        reason: String,
        /// Optional inner cause.
        caused_by: Option<Box<CausedBy>>,
    },
    /// Storage corruption / checksum mismatch (`500`, `corrupt_index_exception`).
    StorageCorruption {
        /// Corruption diagnostic message.
        reason: String,
        /// Optional inner cause.
        caused_by: Option<Box<CausedBy>>,
    },
    /// Underlying I/O error (`500`, `io_exception`).
    Io {
        /// I/O failure message.
        reason: String,
        /// Optional inner cause.
        caused_by: Option<Box<CausedBy>>,
    },
    /// Primary or required shard copies are unavailable (`503`, `unavailable_shards_exception`).
    UnavailableShards {
        /// Target index name.
        index: String,
        /// Optional index UUID.
        index_uuid: Option<String>,
        /// Optional shard ID.
        shard: Option<ShardId>,
        /// Availability diagnostic message.
        reason: String,
    },
    /// Cluster manager / quorum not discovered (`503`, `cluster_manager_not_discovered_exception`).
    ClusterManagerNotDiscovered {
        /// Discovery failure explanation.
        reason: String,
    },
    /// The request must run on the Raft leader, which is another node or not known yet
    /// (`503`, `cluster_manager_not_discovered_exception`).
    NotLeader {
        /// Raft id of the current leader, when known.
        leader_raft_id: Option<u64>,
        /// Control-plane address of the current leader, when known.
        leader_control_addr: Option<String>,
        /// Human-readable explanation.
        reason: String,
    },
    /// This node holds no copy of the index (`503`, `no_shard_available_action_exception`).
    NoLocalCopy {
        /// Index name.
        index: String,
    },
    /// A request has no shard copy to run on, as the explanation says
    /// (`503`, `no_shard_available_action_exception`).
    NoShardAvailable {
        /// What the request wanted to reach.
        reason: String,
    },
    /// Node or subsystem temporarily unavailable (`503`, `service_unavailable_exception`).
    ServiceUnavailable {
        /// Unavailability explanation.
        reason: String,
    },
    /// A search option is not allowed in this kind of search (`500`, `search_exception`).
    Search {
        /// What is wrong.
        reason: String,
    },
    /// A failure that OpenSearch reports without a type of its own (`500`, `exception`).
    Generic {
        /// What is wrong.
        reason: String,
    },
    /// An internal state that must not happen (`500`, `illegal_state_exception`).
    IllegalState {
        /// What is wrong.
        reason: String,
    },
    /// An operation that the target does not support (`500`, `unsupported_operation_exception`).
    UnsupportedOperation {
        /// What is wrong.
        reason: String,
    },
    /// In-flight request or task was cancelled (`400`, `task_cancelled_exception`).
    TaskCancelled {
        /// Cancellation reason.
        reason: String,
    },
    /// Request exceeded its execution deadline (`408`, `timeout_exception`).
    Timeout {
        /// Timeout reason.
        reason: String,
    },
    /// Aggregation execution failed (e.g., invalid/cyclic `buckets_path`)
    /// (`400`, `aggregation_execution_exception`).
    AggregationExecution {
        /// Aggregation execution failure explanation.
        reason: String,
    },
    /// Automaton query (`wildcard`, `regexp`, `fuzzy`) exceeded determinization limits
    /// (`400`, `too_complex_to_determinize_exception`).
    TooComplexToDeterminize {
        /// Determinization failure explanation.
        reason: String,
    },
    /// A failure that comes with its own type and status, such as the answer of a remote
    /// cluster or a wrapped parse error.
    Typed {
        /// HTTP status.
        status: u16,
        /// OpenSearch exception type.
        error_type: String,
        /// What is wrong.
        reason: String,
        /// Optional inner cause.
        caused_by: Option<Box<CausedBy>>,
    },
    /// A failure while a shard ran a search request. It becomes a failed shard in
    /// `_shards.failures`, or `search_phase_execution_exception` when no shard can answer.
    ShardFailed {
        /// Phase that failed (`query`, `fetch`).
        phase: String,
        /// The failed shard.
        failure: Box<ShardSearchFailure>,
    },
    /// The query of a request cannot be built on a shard (`400`, `query_shard_exception`). The
    /// index is added where the shard failure is recorded.
    QueryShard {
        /// What is wrong.
        reason: String,
        /// The failure that made the query fail, when there is one.
        cause: Option<Box<QuorixError>>,
    },
    /// A search phase that failed (`search_phase_execution_exception`); the status is the one
    /// of the shard failures.
    SearchPhase {
        /// Name of the phase (`query`, `fetch`).
        phase: String,
        /// Why the phase failed (`all shards failed`, `Partial shards failure`).
        reason: String,
        /// The shards that failed.
        failures: Vec<ShardSearchFailure>,
    },
    /// A copy of an index took part in replication and could not (`503` for a missing copy or
    /// primary, `409` for a stale term, `500` otherwise; `illegal_state_exception`).
    Replication {
        /// Typed reason that callers match on.
        fault: ReplicationFault,
        /// Explanation.
        reason: String,
    },
    /// A script failed to compile or run (`400`, `script_exception`).
    Script(Box<ScriptFailure>),
    /// Write targeted a rolled-over data stream backing index using a stale `ClusterState`
    /// generation (`409`, `stale_write_index_exception`, retryable).
    StaleWriteIndex {
        /// Data stream name.
        data_stream: String,
        /// Write index generation expected by the caller.
        expected_generation: u64,
        /// Current active write index generation in `ClusterState`.
        current_generation: u64,
        /// Current active write backing index name.
        current_write_index: String,
    },
}

impl QuorixError {
    /// Returns `true` for transient errors safe to retry after refreshing routing metadata.
    #[must_use]
    pub const fn is_retryable(&self) -> bool {
        matches!(self, Self::StaleWriteIndex { .. })
    }

    /// Returns the HTTP status code associated with this error variant.
    #[must_use]
    pub fn status_code(&self) -> u16 {
        match self {
            Self::IllegalArgument { .. }
            | Self::Parsing { .. }
            | Self::ParseException { .. }
            | Self::MapperParsing { .. }
            | Self::StrictDynamicMapping { .. }
            | Self::ActionRequestValidation { .. }
            | Self::RoutingMissing { .. }
            | Self::IndexRuleViolation { .. }
            | Self::ResourceAlreadyExists { .. }
            | Self::InvalidIndexName { .. }
            | Self::IndexClosed { .. }
            | Self::TaskCancelled { .. }
            | Self::TooComplexToDeterminize { .. }
            | Self::Script(_) => 400,
            // The aggregations of a request that cannot add up are a failure of the node.
            Self::AggregationExecution { reason }
                if reason.starts_with("buckets_path must reference")
                    || reason.starts_with("Aggregation [") =>
            {
                500
            }
            Self::AggregationExecution { .. } => 400,
            Self::Unauthorized { .. } => 401,
            Self::Forbidden { .. } | Self::ClusterBlock { .. } => 403,
            Self::IndexNotFound { .. }
            | Self::DocumentMissing { .. }
            | Self::ResourceNotFound { .. } => 404,
            Self::NotAcceptable { .. } => 406,
            Self::Timeout { .. } => 408,
            Self::VersionConflict { .. } | Self::StaleWriteIndex { .. } => 409,
            Self::Replication { fault, .. } => match fault {
                ReplicationFault::StalePrimaryTerm { .. } => 409,
                ReplicationFault::NotPrimary => 503,
                ReplicationFault::MappingMissing
                | ReplicationFault::OpsNotRetained
                | ReplicationFault::RecoveryBufferFull => 500,
            },
            Self::ShardFailed { failure, .. } => failure.cause.status_code(),
            Self::Typed { status, .. } => *status,
            Self::QueryShard { .. } => 400,
            Self::SearchPhase { failures, .. } => phase_status(failures),
            Self::CircuitBreaking { .. } | Self::RejectedExecution { .. } => 429,
            Self::Internal { .. }
            | Self::StorageCorruption { .. }
            | Self::Io { .. }
            | Self::Search { .. }
            | Self::Generic { .. }
            | Self::IllegalState { .. }
            | Self::UnsupportedOperation { .. } => 500,
            Self::UnavailableShards { .. }
            | Self::ClusterManagerNotDiscovered { .. }
            | Self::NotLeader { .. }
            | Self::NoLocalCopy { .. }
            | Self::NoShardAvailable { .. }
            | Self::ServiceUnavailable { .. } => 503,
        }
    }

    /// Returns the canonical OpenSearch `error.type` string for this error variant.
    #[must_use]
    pub fn error_type(&self) -> &str {
        match self {
            Self::IllegalArgument { .. } => "illegal_argument_exception",
            Self::Parsing { .. } => "parsing_exception",
            Self::ParseException { .. } => "parse_exception",
            Self::MapperParsing { .. } => "mapper_parsing_exception",
            Self::StrictDynamicMapping { .. } => "strict_dynamic_mapping_exception",
            Self::ActionRequestValidation { .. } => "action_request_validation_exception",
            Self::IndexRuleViolation { .. } => "validation_exception",
            Self::ResourceAlreadyExists { .. } => "resource_already_exists_exception",
            Self::InvalidIndexName { .. } => "invalid_index_name_exception",
            Self::IndexClosed { .. } => "index_closed_exception",
            Self::Unauthorized { .. } | Self::Forbidden { .. } => "security_exception",
            Self::ClusterBlock { .. } => "cluster_block_exception",
            Self::IndexNotFound { .. } => "index_not_found_exception",
            Self::DocumentMissing { .. } => "document_missing_exception",
            Self::RoutingMissing { .. } => "routing_missing_exception",
            Self::ResourceNotFound { .. } => "resource_not_found_exception",
            Self::NotAcceptable { .. } => "not_acceptable_exception",
            Self::VersionConflict { .. } => "version_conflict_engine_exception",
            Self::CircuitBreaking { .. } => "circuit_breaking_exception",
            Self::RejectedExecution { .. } => "rejected_execution_exception",
            Self::Internal { .. } => "internal_server_error",
            Self::StorageCorruption { .. } => "corrupt_index_exception",
            Self::Io { .. } => "io_exception",
            Self::UnavailableShards { .. } => "unavailable_shards_exception",
            Self::ClusterManagerNotDiscovered { .. } | Self::NotLeader { .. } => {
                NO_LEADER_ERROR_TYPE
            }
            Self::NoLocalCopy { .. } | Self::NoShardAvailable { .. } => {
                "no_shard_available_action_exception"
            }
            Self::ServiceUnavailable { .. } => "service_unavailable_exception",
            Self::Search { .. } => "search_exception",
            Self::Generic { .. } => "exception",
            Self::Replication {
                fault: ReplicationFault::NotPrimary,
                ..
            } => NOT_PRIMARY_ERROR_TYPE,
            Self::IllegalState { .. } | Self::Replication { .. } => "illegal_state_exception",
            Self::UnsupportedOperation { .. } => "unsupported_operation_exception",
            Self::TaskCancelled { .. } => "task_cancelled_exception",
            Self::Timeout { .. } => "timeout_exception",
            Self::Typed { error_type, .. } => error_type.as_str(),
            Self::AggregationExecution { .. } => "aggregation_execution_exception",
            Self::TooComplexToDeterminize { .. } => "too_complex_to_determinize_exception",
            Self::StaleWriteIndex { .. } => "stale_write_index_exception",
            Self::ShardFailed { .. } | Self::SearchPhase { .. } => {
                "search_phase_execution_exception"
            }
            Self::QueryShard { .. } => "query_shard_exception",
            Self::Script(_) => "script_exception",
        }
    }

    /// The reason alone, without the error type and status that `Display` adds.
    #[must_use]
    pub fn formatted_reason(&self) -> Cow<'_, str> {
        match self {
            Self::IllegalArgument { reason }
            | Self::Parsing { reason, .. }
            | Self::ParseException { reason, .. }
            | Self::MapperParsing { reason, .. }
            | Self::StrictDynamicMapping { reason, .. }
            | Self::ActionRequestValidation { reason }
            | Self::IndexRuleViolation { reason }
            | Self::ResourceAlreadyExists { reason, .. }
            | Self::InvalidIndexName { reason, .. }
            | Self::Unauthorized { reason }
            | Self::Forbidden { reason }
            | Self::ClusterBlock { reason, .. }
            | Self::ResourceNotFound { reason, .. }
            | Self::NotAcceptable { reason }
            | Self::VersionConflict { reason, .. }
            | Self::CircuitBreaking { reason, .. }
            | Self::RejectedExecution { reason }
            | Self::Internal { reason, .. }
            | Self::StorageCorruption { reason, .. }
            | Self::Io { reason, .. }
            | Self::UnavailableShards { reason, .. }
            | Self::NoShardAvailable { reason }
            | Self::ClusterManagerNotDiscovered { reason }
            | Self::NotLeader { reason, .. }
            | Self::ServiceUnavailable { reason }
            | Self::Search { reason }
            | Self::Generic { reason }
            | Self::IllegalState { reason }
            | Self::UnsupportedOperation { reason }
            | Self::Replication { reason, .. }
            | Self::Typed { reason, .. }
            | Self::TaskCancelled { reason }
            | Self::Timeout { reason }
            | Self::AggregationExecution { reason }
            | Self::TooComplexToDeterminize { reason } => Cow::Borrowed(reason.as_str()),
            Self::ShardFailed { .. } => Cow::Borrowed(ALL_SHARDS_FAILED),
            Self::IndexClosed { .. } => Cow::Borrowed("closed"),
            Self::Script(failure) => Cow::Borrowed(failure.reason.as_str()),
            Self::SearchPhase { reason, .. } | Self::QueryShard { reason, .. } => {
                Cow::Borrowed(reason.as_str())
            }
            Self::IndexNotFound { index, .. } => Cow::Owned(format!("no such index [{index}]")),
            Self::NoLocalCopy { index } => {
                Cow::Owned(format!("this node holds no copy of index [{index}]"))
            }
            Self::DocumentMissing { doc_id, .. } => {
                Cow::Owned(format!("[{doc_id}]: document missing"))
            }
            Self::RoutingMissing { index, doc_id } => {
                Cow::Owned(format!("routing is required for [{index}]/[{doc_id}]"))
            }
            Self::StaleWriteIndex {
                data_stream,
                expected_generation,
                current_generation,
                current_write_index,
            } => Cow::Owned(format!(
                "data stream [{data_stream}] write index generation mismatch: expected [{expected_generation}], current [{current_generation}] (current write index [{current_write_index}])"
            )),
        }
    }

    /// A search phase that failed because the shards in `failures` did.
    #[must_use]
    pub fn search_phase(phase: &str, reason: &str, failures: Vec<ShardSearchFailure>) -> Self {
        Self::SearchPhase {
            phase: phase.to_owned(),
            reason: reason.to_owned(),
            failures,
        }
    }

    /// A failure of the shard of `index` in `phase` of a search request.
    #[must_use]
    pub fn shard_failed(phase: &str, index: &str, cause: Self) -> Self {
        Self::ShardFailed {
            phase: phase.to_owned(),
            failure: Box::new(ShardSearchFailure {
                index: index.to_owned(),
                index_uuid: None,
                shard: 0,
                node: None,
                cause: Box::new(cause),
            }),
        }
    }

    /// A date text that its format cannot read: `parse_exception` around the explanation of the
    /// formatter, the way OpenSearch reports it.
    #[must_use]
    pub fn date_parse_failed(text: &str, format: &str, detail: &str) -> Self {
        let line = format!("failed to parse date field [{text}] with format [{format}]");
        let mut formatter = CausedBy::new("date_time_parse_exception", detail);
        formatter.caused_by = None;
        let mut argument = CausedBy::new("illegal_argument_exception", line.clone());
        argument.caused_by = Some(Box::new(formatter));
        Self::ParseException {
            reason: format!("{line}: [{line}]"),
            caused_by: Some(Box::new(argument)),
        }
    }

    /// The failure of a query that cannot be built because `cause` went wrong: OpenSearch
    /// reports it as `failed to create query: <reason of the cause>`.
    #[must_use]
    pub fn query_creation_failed(cause: Self) -> Self {
        Self::QueryShard {
            reason: format!("failed to create query: {}", cause.formatted_reason()),
            cause: Some(Box::new(cause)),
        }
    }

    /// The envelope of a search phase: root causes of the distinct failures, the failed shards
    /// and the cause of the first failure.
    fn search_phase_envelope(
        phase: &str,
        reason: &str,
        failures: &[ShardSearchFailure],
        status: u16,
    ) -> OpenSearchErrorEnvelope {
        let grouped = group_shard_failures(failures);
        let root_cause: Vec<RootCause> = grouped.iter().map(|f| f.root_cause()).collect();
        let failed_shards: Vec<FailedShard> = grouped.iter().map(|f| f.failed_shard()).collect();
        // With every shard failed, the cause is the root cause of the first failure, which keeps
        // the cause it wraps; otherwise it is the failure of the first shard.
        let caused_by = grouped.first().map(|first| {
            let mut cause = if reason == ALL_SHARDS_FAILED {
                first.root_body()
            } else {
                first.reason_body()
            };
            // A cause that is no OpenSearch exception is wrapped into one when it becomes the
            // root cause.
            if reason == ALL_SHARDS_FAILED
                && matches!(
                    *first.cause,
                    Self::IllegalArgument { .. }
                        | Self::TooComplexToDeterminize { .. }
                        | Self::RejectedExecution { .. }
                )
            {
                let mut wrapper = CausedBy::new(cause.error_type.clone(), cause.reason.clone());
                wrapper.caused_by = Some(Box::new(cause));
                cause = wrapper;
            }
            Box::new(cause)
        });
        let mut error = OpenSearchErrorBody::from_root_cause(
            RootCause::new("search_phase_execution_exception", reason),
            caused_by,
        );
        error.root_cause = root_cause;
        error.phase = Some(phase.to_owned());
        error.grouped = Some(true);
        error.failed_shards = Some(failed_shards);
        OpenSearchErrorEnvelope { error, status }
    }

    /// Converts this error into an OpenSearch 3.10.1-compatible [`OpenSearchErrorEnvelope`].
    #[must_use]
    pub fn to_envelope(&self) -> OpenSearchErrorEnvelope {
        match self {
            Self::ShardFailed { phase, failure } => {
                return Self::search_phase_envelope(
                    phase,
                    ALL_SHARDS_FAILED,
                    std::slice::from_ref(failure.as_ref()),
                    self.status_code(),
                );
            }
            Self::SearchPhase {
                phase,
                reason,
                failures,
            } => {
                return Self::search_phase_envelope(phase, reason, failures, self.status_code());
            }
            _ => {}
        }
        let mut root_cause =
            RootCause::new(self.error_type(), self.formatted_reason().into_owned());
        let mut outer_cause: Option<Box<CausedBy>> = None;
        let mut parser_root: Option<RootCause> = None;

        match self {
            Self::IllegalArgument { reason } => {
                outer_cause = invalid_format_cause(reason);
            }
            Self::ActionRequestValidation { .. }
            | Self::IndexRuleViolation { .. }
            | Self::Unauthorized { .. }
            | Self::Forbidden { .. }
            | Self::NotAcceptable { .. }
            | Self::RejectedExecution { .. }
            | Self::ClusterManagerNotDiscovered { .. }
            | Self::NotLeader { .. }
            | Self::ServiceUnavailable { .. }
            | Self::UnavailableShards { .. }
            | Self::NoShardAvailable { .. }
            | Self::Search { .. }
            | Self::Generic { .. }
            | Self::IllegalState { .. }
            | Self::UnsupportedOperation { .. }
            | Self::Replication { .. }
            | Self::TaskCancelled { .. }
            | Self::Timeout { .. }
            | Self::AggregationExecution { .. }
            | Self::TooComplexToDeterminize { .. } => {}
            Self::Typed {
                error_type,
                caused_by,
                ..
            } => {
                error_type.clone_into(&mut root_cause.error_type);
                outer_cause = caused_by.clone();
            }
            Self::Parsing {
                line,
                col,
                caused_by,
                ..
            } => {
                root_cause.line = *line;
                root_cause.col = *col;
                outer_cause = caused_by.clone();
            }
            Self::ParseException { caused_by, .. } => {
                outer_cause = caused_by.clone();
            }
            Self::MapperParsing { caused_by, .. } => {
                outer_cause = caused_by.clone();
                // A parser exception below the mapper is the root cause, like in OpenSearch.
                if let Some(cause) = caused_by
                    && matches!(
                        cause.error_type.as_str(),
                        "parsing_exception" | "parse_exception" | "x_content_parse_exception"
                    )
                {
                    parser_root = Some(RootCause::new(
                        cause.error_type.clone(),
                        cause.reason.clone(),
                    ));
                }
            }
            Self::StrictDynamicMapping { index, .. } => {
                root_cause.index = index.clone();
            }
            Self::ResourceAlreadyExists {
                resource_type,
                resource_id,
                index_uuid,
                ..
            } => {
                root_cause.index_uuid = index_uuid.clone();
                if resource_type == "index" || resource_type == "index_or_alias" {
                    root_cause.index = Some(resource_id.clone());
                } else {
                    root_cause.resource_type = Some(resource_type.clone());
                    root_cause.resource_id = Some(resource_id.clone());
                }
            }
            Self::InvalidIndexName { index, .. } => {
                root_cause.index = Some(index.clone());
                root_cause.index_uuid = Some("_na_".to_owned());
            }
            Self::IndexClosed { index, index_uuid } => {
                root_cause.index = Some(index.clone());
                root_cause.index_uuid = Some(index_uuid.clone());
            }
            Self::NoLocalCopy { index } => {
                root_cause.index = Some(index.clone());
            }
            Self::RoutingMissing { index, .. } => {
                root_cause.index = Some(index.clone());
                root_cause.index_uuid = Some("_na_".to_owned());
            }
            Self::IndexNotFound { index, index_uuid } => {
                root_cause.resource_type = Some("index_or_alias".to_owned());
                root_cause.resource_id = Some(index.clone());
                root_cause.index_uuid =
                    Some(index_uuid.clone().unwrap_or_else(|| "_na_".to_owned()));
                root_cause.index = Some(index.clone());
            }
            Self::DocumentMissing {
                index,
                index_uuid,
                shard,
                ..
            }
            | Self::VersionConflict {
                index,
                index_uuid,
                shard,
                ..
            } => {
                root_cause.index_uuid = index_uuid.clone();
                root_cause.shard = shard.map(|s| s.as_u32().to_string());
                root_cause.index = Some(index.clone());
            }
            Self::ResourceNotFound {
                resource_type,
                resource_id,
                ..
            } => {
                if !resource_type.is_empty() {
                    root_cause.resource_type = Some(resource_type.clone());
                    root_cause.resource_id = Some(resource_id.clone());
                }
                if resource_type == "index_or_alias" || resource_type == "index_expression" {
                    // A missing index that comes with its own explanation.
                    "index_not_found_exception".clone_into(&mut root_cause.error_type);
                    root_cause.index_uuid = Some("_na_".to_owned());
                    root_cause.index = Some(resource_id.clone());
                }
            }
            Self::StaleWriteIndex {
                data_stream,
                current_write_index,
                ..
            } => {
                root_cause.resource_type = Some("data_stream".to_owned());
                root_cause.resource_id = Some(data_stream.clone());
                root_cause.index = Some(current_write_index.clone());
            }
            Self::CircuitBreaking {
                bytes_wanted,
                bytes_limit,
                durability,
                ..
            } => {
                root_cause.bytes_wanted = Some(*bytes_wanted);
                root_cause.bytes_limit = Some(*bytes_limit);
                root_cause.durability = durability.clone();
            }
            Self::Internal { caused_by, .. }
            | Self::StorageCorruption { caused_by, .. }
            | Self::Io { caused_by, .. } => {
                outer_cause = caused_by.clone();
            }
            // The text of a block names its index.
            Self::ShardFailed { .. } | Self::SearchPhase { .. } | Self::ClusterBlock { .. } => {}
            Self::Script(failure) => {
                root_cause.script = Some(failure.details.clone());
                outer_cause = failure.cause.clone().map(Box::new);
            }
            Self::QueryShard { cause, .. } => {
                outer_cause = cause.as_ref().map(|cause| {
                    let inner = cause.to_envelope().error;
                    Box::new(CausedBy {
                        error_type: inner.error_type,
                        reason: inner.reason,
                        index_uuid: None,
                        index: None,
                        script: inner.script,
                        max_buckets: None,
                        line: None,
                        col: None,
                        caused_by: inner.caused_by,
                    })
                });
            }
        }

        let mut error = OpenSearchErrorBody::from_root_cause(root_cause, outer_cause);
        if let Some(inner) = parser_root {
            error.root_cause = vec![inner];
        }
        OpenSearchErrorEnvelope {
            error,
            status: self.status_code(),
        }
    }
}

/// Reason of a search phase in which no shard answered.
pub const ALL_SHARDS_FAILED: &str = "all shards failed";

impl ShardSearchFailure {
    /// The HTTP status of this failure.
    #[must_use]
    pub fn status(&self) -> u16 {
        self.cause.status_code()
    }
}

/// Status of a failed phase: that of the first failure, unless a later one is a server error.
fn phase_status(failures: &[ShardSearchFailure]) -> u16 {
    let Some(first) = failures.first() else {
        return 503;
    };
    failures
        .iter()
        .skip(1)
        .map(ShardSearchFailure::status)
        .rfind(|status| *status >= 500)
        .unwrap_or_else(|| first.status())
}

impl From<&QuorixError> for OpenSearchErrorEnvelope {
    fn from(err: &QuorixError) -> Self {
        err.to_envelope()
    }
}

impl From<QuorixError> for OpenSearchErrorEnvelope {
    fn from(err: QuorixError) -> Self {
        err.to_envelope()
    }
}

impl From<std::io::Error> for QuorixError {
    fn from(err: std::io::Error) -> Self {
        Self::Io {
            reason: err.to_string(),
            caused_by: None,
        }
    }
}

impl fmt::Display for QuorixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({}): {}",
            self.error_type(),
            self.status_code(),
            self.formatted_reason()
        )
    }
}

impl Error for QuorixError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quorix_error_size_stays_under_clippy_threshold() {
        assert!(
            std::mem::size_of::<QuorixError>() < 128,
            "QuorixError grew to {} bytes",
            std::mem::size_of::<QuorixError>()
        );
    }

    #[test]
    fn golden_400_bad_request_envelopes() {
        let parsing = QuorixError::Parsing {
            reason: "unknown query [bogus]".to_owned(),
            line: Some(4),
            col: Some(12),
            caused_by: None,
        };
        let parsing_env = parsing.to_envelope();
        let parsing_json = parsing_env.to_json_string().expect("serialize 400 parsing");
        assert_eq!(
            parsing_json,
            r#"{"error":{"root_cause":[{"type":"parsing_exception","reason":"unknown query [bogus]","line":4,"col":12}],"type":"parsing_exception","reason":"unknown query [bogus]","line":4,"col":12},"status":400}"#
        );

        let mapper = QuorixError::MapperParsing {
            reason: "failed to parse field [count] of type [long]".to_owned(),
            index: Some("orders".to_owned()),
            caused_by: Some(Box::new(CausedBy::new(
                "illegal_argument_exception",
                "For input string: \"abc\"",
            ))),
        };
        let mapper_env = OpenSearchErrorEnvelope::from(&mapper);
        let mapper_json = mapper_env.to_json_string().expect("serialize 400 mapper");
        assert_eq!(
            mapper_json,
            r#"{"error":{"root_cause":[{"type":"mapper_parsing_exception","reason":"failed to parse field [count] of type [long]"}],"type":"mapper_parsing_exception","reason":"failed to parse field [count] of type [long]","caused_by":{"type":"illegal_argument_exception","reason":"For input string: \"abc\""}},"status":400}"#
        );
        let parsed: serde_json::Value = serde_json::from_str(&mapper_json).expect("valid json");
        assert_eq!(parsed["status"], 400);
        assert!(parsed["error"].get("shard").is_none());
        assert!(parsed["error"].get("bytes_wanted").is_none());

        let illegal = QuorixError::IllegalArgument {
            reason: "routing_num_shards must be > 0".to_owned(),
        };
        assert_eq!(illegal.status_code(), 400);
        assert_eq!(
            illegal.to_envelope().to_json_string().expect("400 illegal"),
            r#"{"error":{"root_cause":[{"type":"illegal_argument_exception","reason":"routing_num_shards must be > 0"}],"type":"illegal_argument_exception","reason":"routing_num_shards must be > 0"},"status":400}"#
        );
    }

    #[test]
    fn golden_400_strict_dynamic_mapping_envelope() {
        let err = QuorixError::StrictDynamicMapping {
            reason: "mapping set to strict, dynamic introduction of [extra_field] within [_doc] is not allowed".to_owned(),
            index: Some("orders".to_owned()),
        };
        assert_eq!(err.status_code(), 400);
        assert_eq!(err.error_type(), "strict_dynamic_mapping_exception");
        assert!(err.to_string().contains("strict_dynamic_mapping_exception"));

        let env = err.to_envelope();
        let json = env
            .to_json_string()
            .expect("serialize 400 strict_dynamic_mapping");
        assert_eq!(
            json,
            r#"{"error":{"root_cause":[{"type":"strict_dynamic_mapping_exception","reason":"mapping set to strict, dynamic introduction of [extra_field] within [_doc] is not allowed","index":"orders"}],"type":"strict_dynamic_mapping_exception","reason":"mapping set to strict, dynamic introduction of [extra_field] within [_doc] is not allowed","index":"orders"},"status":400}"#
        );
        let round_trip: OpenSearchErrorEnvelope =
            serde_json::from_str(&json).expect("round-trip 400 strict_dynamic_mapping");
        assert_eq!(round_trip, env);

        let no_index = QuorixError::StrictDynamicMapping {
            reason:
                "mapping set to strict, dynamic introduction of [foo] within [_doc] is not allowed"
                    .to_owned(),
            index: None,
        };
        let no_index_json = no_index
            .to_envelope()
            .to_json_string()
            .expect("serialize strict_dynamic_mapping without index");
        assert!(!no_index_json.contains("\"index\""));
    }

    #[test]
    fn golden_404_not_found_envelopes() {
        let missing_index = QuorixError::IndexNotFound {
            index: "my-index-name".to_owned(),
            index_uuid: None,
        };
        let json = missing_index
            .to_envelope()
            .to_json_string()
            .expect("serialize 404 index_not_found");
        assert_eq!(
            json,
            r#"{"error":{"root_cause":[{"type":"index_not_found_exception","reason":"no such index [my-index-name]","resource.type":"index_or_alias","resource.id":"my-index-name","index_uuid":"_na_","index":"my-index-name"}],"type":"index_not_found_exception","reason":"no such index [my-index-name]","resource.type":"index_or_alias","resource.id":"my-index-name","index_uuid":"_na_","index":"my-index-name"},"status":404}"#
        );
        let round_trip: OpenSearchErrorEnvelope =
            serde_json::from_str(&json).expect("round-trip 404");
        assert_eq!(round_trip, missing_index.to_envelope());

        let missing_doc = QuorixError::DocumentMissing {
            index: "logs".to_owned(),
            index_uuid: Some("abc123".to_owned()),
            shard: Some(ShardId::new(2)),
            doc_id: "doc-42".to_owned(),
        };
        assert_eq!(
            missing_doc.to_envelope().to_json_string().expect("404 doc"),
            r#"{"error":{"root_cause":[{"type":"document_missing_exception","reason":"[doc-42]: document missing","index_uuid":"abc123","shard":"2","index":"logs"}],"type":"document_missing_exception","reason":"[doc-42]: document missing","index_uuid":"abc123","shard":"2","index":"logs"},"status":404}"#
        );
    }

    #[test]
    fn golden_409_conflict_envelope() {
        let conflict = QuorixError::VersionConflict {
            index: "your-index-name".to_owned(),
            index_uuid: Some("F3exampleUUID".to_owned()),
            shard: Some(ShardId::new(0)),
            reason: "[doc-id]: version conflict, required seqNo [10], primary term [1]. current document has seqNo [11] and primary term [1]".to_owned(),
        };
        let json = conflict
            .to_envelope()
            .to_json_string()
            .expect("serialize 409 conflict");
        assert_eq!(
            json,
            r#"{"error":{"root_cause":[{"type":"version_conflict_engine_exception","reason":"[doc-id]: version conflict, required seqNo [10], primary term [1]. current document has seqNo [11] and primary term [1]","index_uuid":"F3exampleUUID","shard":"0","index":"your-index-name"}],"type":"version_conflict_engine_exception","reason":"[doc-id]: version conflict, required seqNo [10], primary term [1]. current document has seqNo [11] and primary term [1]","index_uuid":"F3exampleUUID","shard":"0","index":"your-index-name"},"status":409}"#
        );
    }

    #[test]
    fn golden_429_rate_limit_envelopes() {
        let breaker = QuorixError::CircuitBreaking {
            reason: "[parent] Data too large, data for [<http_request>] would be [1073741824/1gb], which is larger than the limit of [751619276/716.8mb]".to_owned(),
            bytes_wanted: 1_073_741_824,
            bytes_limit: 751_619_276,
            durability: Some("TRANSIENT".to_owned()),
        };
        let json = breaker
            .to_envelope()
            .to_json_string()
            .expect("serialize 429 breaker");
        assert_eq!(
            json,
            r#"{"error":{"root_cause":[{"type":"circuit_breaking_exception","reason":"[parent] Data too large, data for [<http_request>] would be [1073741824/1gb], which is larger than the limit of [751619276/716.8mb]","bytes_wanted":1073741824,"bytes_limit":751619276,"durability":"TRANSIENT"}],"type":"circuit_breaking_exception","reason":"[parent] Data too large, data for [<http_request>] would be [1073741824/1gb], which is larger than the limit of [751619276/716.8mb]","bytes_wanted":1073741824,"bytes_limit":751619276,"durability":"TRANSIENT"},"status":429}"#
        );

        let rejected = QuorixError::RejectedExecution {
            reason: "rejected execution of coordinating operation".to_owned(),
        };
        assert_eq!(
            rejected
                .to_envelope()
                .to_json_string()
                .expect("serialize 429 rejected"),
            r#"{"error":{"root_cause":[{"type":"rejected_execution_exception","reason":"rejected execution of coordinating operation"}],"type":"rejected_execution_exception","reason":"rejected execution of coordinating operation"},"status":429}"#
        );
    }

    #[test]
    fn golden_500_internal_and_caused_by_envelopes() {
        let internal = QuorixError::Internal {
            reason: "unexpected shard state".to_owned(),
            caused_by: Some(Box::new(CausedBy::new(
                "illegal_state_exception",
                "writer already closed",
            ))),
        };
        let json = internal
            .to_envelope()
            .to_json_string()
            .expect("serialize 500 internal");
        assert_eq!(
            json,
            r#"{"error":{"root_cause":[{"type":"internal_server_error","reason":"unexpected shard state"}],"type":"internal_server_error","reason":"unexpected shard state","caused_by":{"type":"illegal_state_exception","reason":"writer already closed"}},"status":500}"#
        );

        let corrupt = QuorixError::StorageCorruption {
            reason: "segment footer xxh3 mismatch".to_owned(),
            caused_by: Some(Box::new(
                CausedBy::new("corrupt_index_exception", "checksum failed in seg_01")
                    .with_cause(CausedBy::new("eof_exception", "unexpected EOF")),
            )),
        };
        let corrupt_bytes = corrupt
            .to_envelope()
            .to_json_vec()
            .expect("serialize 500 corrupt vec");
        assert_eq!(
            String::from_utf8(corrupt_bytes).expect("utf8"),
            r#"{"error":{"root_cause":[{"type":"corrupt_index_exception","reason":"segment footer xxh3 mismatch"}],"type":"corrupt_index_exception","reason":"segment footer xxh3 mismatch","caused_by":{"type":"corrupt_index_exception","reason":"checksum failed in seg_01","caused_by":{"type":"eof_exception","reason":"unexpected EOF"}}},"status":500}"#
        );
    }

    #[test]
    fn remaining_status_codes_and_traits_work() {
        let cases = [
            (
                QuorixError::ActionRequestValidation {
                    reason: "Validation Failed: 1: no requests added;".to_owned(),
                },
                400,
                "action_request_validation_exception",
            ),
            (
                QuorixError::ResourceAlreadyExists {
                    resource_type: "index".to_owned(),
                    resource_id: "logs".to_owned(),
                    index_uuid: Some("uuid1".to_owned()),
                    reason: "index [logs/uuid1] already exists".to_owned(),
                },
                400,
                "resource_already_exists_exception",
            ),
            (
                QuorixError::InvalidIndexName {
                    index: "Logs".to_owned(),
                    reason: "Invalid index name [Logs], must be lowercase".to_owned(),
                },
                400,
                "invalid_index_name_exception",
            ),
            (
                QuorixError::Unauthorized {
                    reason: "Unauthorized".to_owned(),
                },
                401,
                "security_exception",
            ),
            (
                QuorixError::Forbidden {
                    reason: "no permissions for [indices:data/read/search]".to_owned(),
                },
                403,
                "security_exception",
            ),
            (
                QuorixError::ClusterBlock {
                    reason: "index [logs] blocked by: [FORBIDDEN/12/index read-only]".to_owned(),
                    index: Some("logs".to_owned()),
                },
                403,
                "cluster_block_exception",
            ),
            (
                QuorixError::ResourceNotFound {
                    resource_type: "snapshot".to_owned(),
                    resource_id: "snap-1".to_owned(),
                    reason: "snapshot [snap-1] is missing".to_owned(),
                },
                404,
                "resource_not_found_exception",
            ),
            (
                QuorixError::NotAcceptable {
                    reason: "Content-Type header [text/plain] is not supported".to_owned(),
                },
                406,
                "not_acceptable_exception",
            ),
            (
                QuorixError::UnavailableShards {
                    index: "logs".to_owned(),
                    index_uuid: Some("uuid1".to_owned()),
                    shard: Some(ShardId::new(1)),
                    reason: "[logs][1] primary shard is not active".to_owned(),
                },
                503,
                "unavailable_shards_exception",
            ),
            (
                QuorixError::ClusterManagerNotDiscovered {
                    reason: "ClusterManagerNotDiscoveredException".to_owned(),
                },
                503,
                "cluster_manager_not_discovered_exception",
            ),
            (
                QuorixError::ServiceUnavailable {
                    reason: "node is shutting down".to_owned(),
                },
                503,
                "service_unavailable_exception",
            ),
            (
                QuorixError::AggregationExecution {
                    reason: "Invalid pipeline aggregation buckets_path".to_owned(),
                },
                400,
                "aggregation_execution_exception",
            ),
            (
                QuorixError::TooComplexToDeterminize {
                    reason: "Determinizing automaton would result in too many states".to_owned(),
                },
                400,
                "too_complex_to_determinize_exception",
            ),
        ];

        for (err, expected_status, expected_type) in cases {
            assert_eq!(err.status_code(), expected_status);
            assert_eq!(err.error_type(), expected_type);
            let display = err.to_string();
            assert!(display.contains(expected_type));
            let env = OpenSearchErrorEnvelope::from(err.clone());
            assert_eq!(env.status, expected_status);
            assert_eq!(env.error.error_type, expected_type);
            assert_eq!(env.error.root_cause.len(), 1);
            let _: &dyn Error = &err;
        }

        let io_err = QuorixError::from(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "access denied",
        ));
        assert_eq!(io_err.status_code(), 500);
        assert_eq!(io_err.error_type(), "io_exception");
        assert!(io_err.to_string().contains("access denied"));
    }

    fn failure(index: &str, cause: QuorixError) -> ShardSearchFailure {
        ShardSearchFailure {
            index: index.to_owned(),
            index_uuid: Some("uuid".to_owned()),
            shard: 0,
            node: Some("n1".to_owned()),
            cause: Box::new(cause),
        }
    }

    #[test]
    fn all_shards_failed_wraps_the_cause_of_a_plain_failure_once_more() {
        let err = QuorixError::search_phase(
            "query",
            ALL_SHARDS_FAILED,
            vec![failure(
                "i",
                QuorixError::IllegalArgument {
                    reason: "r".to_owned(),
                },
            )],
        );
        assert_eq!(
            err.to_envelope().to_json_string().expect("serialize"),
            r#"{"error":{"root_cause":[{"type":"illegal_argument_exception","reason":"r"}],"type":"search_phase_execution_exception","reason":"all shards failed","phase":"query","grouped":true,"failed_shards":[{"shard":0,"index":"i","node":"n1","reason":{"type":"illegal_argument_exception","reason":"r"}}],"caused_by":{"type":"illegal_argument_exception","reason":"r","caused_by":{"type":"illegal_argument_exception","reason":"r"}}},"status":400}"#
        );
    }

    #[test]
    fn query_shard_failures_carry_the_index_and_group_by_index_and_reason() {
        let query_failure = |index: &str| {
            failure(
                index,
                QuorixError::query_creation_failed(QuorixError::IllegalArgument {
                    reason: "r".to_owned(),
                }),
            )
        };
        let err = QuorixError::search_phase(
            "query",
            "Partial shards failure",
            vec![query_failure("a"), query_failure("a"), query_failure("b")],
        );
        let envelope = err.to_envelope();
        assert_eq!(envelope.status, 400);
        let body = envelope.error;
        assert_eq!(body.root_cause.len(), 2);
        assert_eq!(body.root_cause[0].error_type, "query_shard_exception");
        assert_eq!(body.root_cause[0].reason, "failed to create query: r");
        assert_eq!(body.root_cause[0].index.as_deref(), Some("a"));
        assert_eq!(body.root_cause[0].index_uuid.as_deref(), Some("uuid"));
        let failed = body.failed_shards.expect("failed shards");
        assert_eq!(failed.len(), 2);
        let inner = failed[1].reason.caused_by.as_deref().expect("inner cause");
        assert_eq!(inner.error_type, "illegal_argument_exception");
        assert_eq!(inner.reason, "r");
        // A partial failure shows the failure of the first shard as it is.
        let cause = body.caused_by.expect("cause");
        assert_eq!(cause.error_type, "query_shard_exception");
        assert_eq!(cause.index.as_deref(), Some("a"));
    }

    #[test]
    fn a_phase_without_failures_is_unavailable_and_a_server_error_wins() {
        assert_eq!(
            QuorixError::search_phase("fetch", "x", Vec::new()).status_code(),
            503
        );
        let err = QuorixError::search_phase(
            "query",
            "x",
            vec![
                failure(
                    "a",
                    QuorixError::IllegalArgument {
                        reason: "r".to_owned(),
                    },
                ),
                failure(
                    "b",
                    QuorixError::Internal {
                        reason: "boom".to_owned(),
                        caused_by: None,
                    },
                ),
            ],
        );
        assert_eq!(err.status_code(), 500);
    }
}
