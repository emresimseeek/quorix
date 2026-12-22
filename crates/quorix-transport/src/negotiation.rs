//! ALPN/Hello capability negotiation for transport Plane 0 handshakes.
//!
//! Every Plane 0 connection exchanges a [`HelloRequest`] / [`HelloResponse`] carrying the
//! wire-version range, feature bitmask, binary cluster version, supported cluster-version
//! range, and node roles. The client computes and caches the resulting negotiated link
//! parameters ([`NegotiatedCapabilities`]) while the server rejects incompatible wire ranges
//! and stale nodes that attempt to rejoin after a cluster upgrade barrier has advanced.

use std::fmt;
use std::sync::{Arc, RwLock};

use quorix_common::{NodeId, QuorixError, QuorixResult};

use crate::config::QuicConfig;
use crate::proto_codec::{HelloRequest, HelloResponse};
use crate::upgrade_barrier::ClusterUpgradeBarrier;

/// Lowest wire protocol version understood by this build.
pub const MIN_WIRE_VERSION: u16 = 1;

/// Highest wire protocol version understood by this build.
pub const MAX_WIRE_VERSION: u16 = 2;

/// Wire protocol version 1 (original 24-byte header framing).
pub const WIRE_VERSION_V1: u16 = 1;

/// Wire protocol version 2 (adds feature-bit negotiation and cluster-version gating).
pub const WIRE_VERSION_V2: u16 = 2;

/// Default schema version advertised in handshakes.
pub const DEFAULT_SCHEMA_VERSION: u16 = 1;

/// Default node binary cluster version.
pub const DEFAULT_NODE_VERSION: u32 = 1;

/// Default active cluster version before any upgrade barrier advances.
pub const DEFAULT_ACTIVE_CLUSTER_VERSION: u32 = 1;

/// Feature bit constants negotiated by intersecting local and remote masks.
pub mod features {
    /// Version-pinned `rkyv` payload codec support.
    pub const RKYV: u64 = 1 << 0;
    /// LZ4 frame payload compression support.
    pub const LZ4: u64 = 1 << 1;
    /// W3C Trace Context TLV support.
    pub const TRACE_TLV: u64 = 1 << 2;
    /// Plane 1 search stream cancellation support.
    pub const SEARCH_CANCEL: u64 = 1 << 3;
    /// Plane 2 64 KiB segment chunk streaming support.
    pub const SEGMENT_CHUNK: u64 = 1 << 4;
    /// Cluster-wide upgrade barrier protocol support.
    pub const UPGRADE_BARRIER: u64 = 1 << 5;
    /// Cluster version 2 state-machine features (gated on recorded `cluster_version`).
    pub const CLUSTER_VERSION_V2: u64 = 1 << 6;

    /// Baseline feature bits enabled by default on version 1 nodes.
    pub const BASELINE: u64 = RKYV | LZ4 | TRACE_TLV | SEARCH_CANCEL | SEGMENT_CHUNK;

    /// Feature bits enabled on version 2 nodes (`BASELINE` plus upgrade/version-2 bits).
    pub const V2: u64 = BASELINE | UPGRADE_BARRIER | CLUSTER_VERSION_V2;
}

/// Default feature bits advertised by a transport node.
pub const DEFAULT_FEATURE_BITS: u64 = features::BASELINE;

/// Builds a uniformly formatted version-mismatch error.
#[must_use]
pub fn version_mismatch_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!("version mismatch: {}", reason.into()),
    }
}

/// Converts a protobuf `uint32` version field into a `u16`, reporting protocol parsing errors.
fn u16_version(field: &str, value: u32) -> QuorixResult<u16> {
    u16::try_from(value).map_err(|_| QuorixError::Parsing {
        reason: format!("{field} value {value} exceeds u16"),
        line: None,
        col: None,
        caused_by: None,
    })
}

/// Shared, updatable cluster uuid of the local node (empty while it has none).
#[derive(Debug, Clone, Default)]
pub struct ClusterUuidCell(Arc<RwLock<String>>);

impl ClusterUuidCell {
    /// Creates a cell holding `uuid`.
    #[must_use]
    pub fn new(uuid: impl Into<String>) -> Self {
        Self(Arc::new(RwLock::new(uuid.into())))
    }

    /// Returns the current uuid (empty when unknown).
    #[must_use]
    pub fn get(&self) -> String {
        self.0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Replaces the uuid.
    pub fn set(&self, uuid: impl Into<String>) {
        *self
            .0
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = uuid.into();
    }
}

/// Refuses a peer that belongs to another cluster.
///
/// The cluster name must match. Two uuids must match when both are known; an empty uuid on
/// either side is accepted because a node that has not joined yet has none.
pub fn validate_cluster_identity(
    local_cluster_name: &str,
    local_cluster_uuid: &str,
    remote_node: &str,
    remote_cluster_name: &str,
    remote_cluster_uuid: &str,
) -> QuorixResult<()> {
    if local_cluster_name != remote_cluster_name {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "node [{remote_node}] belongs to cluster [{remote_cluster_name}] but this node belongs to cluster [{local_cluster_name}]"
            ),
        });
    }
    if !local_cluster_uuid.is_empty()
        && !remote_cluster_uuid.is_empty()
        && local_cluster_uuid != remote_cluster_uuid
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "node [{remote_node}] has cluster uuid [{remote_cluster_uuid}] but this node has cluster uuid [{local_cluster_uuid}]"
            ),
        });
    }
    Ok(())
}

/// Transport capability payload exchanged during the Plane 0 `Hello` handshake.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HelloCapabilities {
    /// Sending node identifier.
    pub node_id: NodeId,
    /// Cluster name the sender belongs to.
    pub cluster_name: String,
    /// Build/version string.
    pub version: String,
    /// Advertised human-readable capability names.
    pub capabilities: Vec<String>,
    /// Minimum supported wire protocol version.
    pub min_wire_ver: u16,
    /// Maximum supported wire protocol version.
    pub max_wire_ver: u16,
    /// Feature capability bitmask.
    pub feature_bits: u64,
    /// Binary cluster version supported by the node.
    pub node_version: u32,
    /// Minimum cluster version the node can participate in.
    pub min_cluster_version: u32,
    /// Maximum cluster version the node can participate in.
    pub max_cluster_version: u32,
    /// Node roles (e.g., `voter`, `learner`, `data`, `ingest`, `ml`).
    pub node_roles: Vec<String>,
    /// Minimum supported schema version.
    pub min_schema_version: u16,
    /// Maximum supported schema version.
    pub max_schema_version: u16,
    /// Human-readable node name.
    pub node_name: String,
    /// Cluster uuid known to the node (empty while it has none).
    pub cluster_uuid: String,
}

impl HelloCapabilities {
    /// Decodes capabilities from a [`HelloRequest`].
    pub fn from_request(request: &HelloRequest) -> QuorixResult<Self> {
        Ok(Self {
            node_id: NodeId::new(request.node_id.clone())?,
            cluster_name: request.cluster_name.clone(),
            version: request.version.clone(),
            capabilities: request.capabilities.clone(),
            min_wire_ver: u16_version("min_wire_version", request.min_wire_version)?,
            max_wire_ver: u16_version("max_wire_version", request.max_wire_version)?,
            feature_bits: request.feature_bits,
            node_version: request.node_version,
            min_cluster_version: request.min_cluster_version,
            max_cluster_version: request.max_cluster_version,
            node_roles: request.node_roles.clone(),
            min_schema_version: u16_version("min_schema_version", request.min_schema_version)?,
            max_schema_version: u16_version("max_schema_version", request.max_schema_version)?,
            node_name: request.node_name.clone(),
            cluster_uuid: request.cluster_uuid.clone(),
        })
    }

    /// Decodes capabilities from a [`HelloResponse`].
    pub fn from_response(response: &HelloResponse) -> QuorixResult<Self> {
        Ok(Self {
            node_id: NodeId::new(response.node_id.clone())?,
            cluster_name: response.cluster_name.clone(),
            version: response.version.clone(),
            capabilities: response.capabilities.clone(),
            min_wire_ver: u16_version("min_wire_version", response.min_wire_version)?,
            max_wire_ver: u16_version("max_wire_version", response.max_wire_version)?,
            feature_bits: response.feature_bits,
            node_version: response.node_version,
            min_cluster_version: response.min_cluster_version,
            max_cluster_version: response.max_cluster_version,
            node_roles: response.node_roles.clone(),
            min_schema_version: u16_version("min_schema_version", response.min_schema_version)?,
            max_schema_version: u16_version("max_schema_version", response.max_schema_version)?,
            node_name: response.node_name.clone(),
            cluster_uuid: response.cluster_uuid.clone(),
        })
    }

    /// Encodes these capabilities as a [`HelloRequest`].
    pub fn to_request(&self) -> QuorixResult<HelloRequest> {
        Ok(HelloRequest {
            node_id: self.node_id.as_str().to_owned(),
            cluster_name: self.cluster_name.clone(),
            version: self.version.clone(),
            capabilities: self.capabilities.clone(),
            min_wire_version: u32::from(self.min_wire_ver),
            max_wire_version: u32::from(self.max_wire_ver),
            min_schema_version: u32::from(self.min_schema_version),
            max_schema_version: u32::from(self.max_schema_version),
            feature_bits: self.feature_bits,
            node_version: self.node_version,
            min_cluster_version: self.min_cluster_version,
            max_cluster_version: self.max_cluster_version,
            node_roles: self.node_roles.clone(),
            node_name: self.node_name.clone(),
            cluster_uuid: self.cluster_uuid.clone(),
        })
    }

    /// Encodes these capabilities as a [`HelloResponse`].
    pub fn to_response(&self) -> QuorixResult<HelloResponse> {
        Ok(HelloResponse {
            node_id: self.node_id.as_str().to_owned(),
            cluster_name: self.cluster_name.clone(),
            version: self.version.clone(),
            capabilities: self.capabilities.clone(),
            min_wire_version: u32::from(self.min_wire_ver),
            max_wire_version: u32::from(self.max_wire_ver),
            min_schema_version: u32::from(self.min_schema_version),
            max_schema_version: u32::from(self.max_schema_version),
            feature_bits: self.feature_bits,
            node_version: self.node_version,
            min_cluster_version: self.min_cluster_version,
            max_cluster_version: self.max_cluster_version,
            node_roles: self.node_roles.clone(),
            node_name: self.node_name.clone(),
            cluster_uuid: self.cluster_uuid.clone(),
        })
    }
}

/// Negotiated link parameters produced by [`negotiate_link`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NegotiatedCapabilities {
    /// Highest wire protocol version supported by both peers.
    pub wire_version: u16,
    /// Intersection of local and remote feature bitmasks.
    pub feature_bits: u64,
    /// Remote node's binary cluster version.
    pub remote_node_version: u32,
    /// Active cluster version floor enforced during the handshake.
    pub active_cluster_version: u32,
}

impl NegotiatedCapabilities {
    /// Returns `true` when the negotiated link enables `feature_bit`.
    #[must_use]
    pub const fn supports_feature(&self, feature_bit: u64) -> bool {
        self.feature_bits & feature_bit != 0
    }
}

/// Computes the negotiated wire version for two advertised version ranges.
///
/// The negotiated version is `min(local_max, remote_max)` if it is at least
/// `max(local_min, remote_min)`; otherwise a version-mismatch error is returned.
pub fn negotiate_wire_version(
    local_min: u16,
    local_max: u16,
    remote_min: u16,
    remote_max: u16,
) -> QuorixResult<u16> {
    if local_min == 0 || remote_min == 0 || local_max < local_min || remote_max < remote_min {
        return Err(version_mismatch_error(format!(
            "invalid wire protocol version range: local [{local_min}, {local_max}], remote [{remote_min}, {remote_max}]"
        )));
    }
    let high = local_max.min(remote_max);
    let low = local_min.max(remote_min);
    if high < low {
        return Err(version_mismatch_error(format!(
            "incompatible wire protocol version ranges: local [{local_min}, {local_max}], remote [{remote_min}, {remote_max}] (no overlapping wire version)"
        )));
    }
    Ok(high)
}

/// Computes the feature intersection `local & remote`.
#[must_use]
pub const fn negotiate_feature_bits(local: u64, remote: u64) -> u64 {
    local & remote
}

/// Validates that `node_version` is not stale relative to `active_cluster_version`.
pub fn validate_cluster_version(
    node_id: Option<&NodeId>,
    local_node_version: u32,
    node_version: u32,
    active_cluster_version: u32,
) -> QuorixResult<()> {
    if node_version < active_cluster_version {
        let who = match node_id {
            Some(id) => format!("node {id}"),
            None => "peer".to_owned(),
        };
        return Err(version_mismatch_error(format!(
            "stale node {who}: node_version {node_version} < required active_cluster_version {active_cluster_version} (local node_version {local_node_version}, remote node_version {node_version}, required {active_cluster_version})"
        )));
    }
    Ok(())
}

/// Negotiates wire version, feature bits, cluster-version compatibility, and stale-join gating.
pub fn negotiate_link(
    local: &HelloCapabilities,
    remote: &HelloCapabilities,
    active_cluster_version: u32,
) -> QuorixResult<NegotiatedCapabilities> {
    validate_cluster_identity(
        &local.cluster_name,
        &local.cluster_uuid,
        remote.node_id.as_str(),
        &remote.cluster_name,
        &remote.cluster_uuid,
    )?;
    let wire_version = negotiate_wire_version(
        local.min_wire_ver,
        local.max_wire_ver,
        remote.min_wire_ver,
        remote.max_wire_ver,
    )?;

    if remote.max_cluster_version < local.min_cluster_version
        || local.max_cluster_version < remote.min_cluster_version
    {
        return Err(version_mismatch_error(format!(
            "incompatible cluster version support ranges: local [{}, {}], remote [{}, {}]",
            local.min_cluster_version,
            local.max_cluster_version,
            remote.min_cluster_version,
            remote.max_cluster_version
        )));
    }

    validate_cluster_version(
        Some(&remote.node_id),
        local.node_version,
        remote.node_version,
        active_cluster_version,
    )?;

    Ok(NegotiatedCapabilities {
        wire_version,
        feature_bits: negotiate_feature_bits(local.feature_bits, remote.feature_bits),
        remote_node_version: remote.node_version,
        active_cluster_version,
    })
}

/// Local node handshake identity carried by a transport server/client.
#[derive(Debug, Clone)]
pub struct HelloIdentity {
    /// Local node identifier.
    pub node_id: NodeId,
    /// Local cluster name.
    pub cluster_name: String,
    /// Local node name.
    pub node_name: String,
    /// Local cluster uuid, updated when the node learns it.
    pub cluster_uuid: ClusterUuidCell,
    /// Local build/version string.
    pub version: String,
    /// Local advertised capability names.
    pub capabilities: Vec<String>,
    /// Minimum supported wire version.
    pub min_wire_ver: u16,
    /// Maximum supported wire version.
    pub max_wire_ver: u16,
    /// Minimum supported schema version.
    pub min_schema_version: u16,
    /// Maximum supported schema version.
    pub max_schema_version: u16,
    /// Local feature bitmask.
    pub feature_bits: u64,
    /// Local binary cluster version.
    pub node_version: u32,
    /// Minimum cluster version this node can join.
    pub min_cluster_version: u32,
    /// Maximum cluster version this node supports.
    pub max_cluster_version: u32,
    /// Local node roles.
    pub node_roles: Vec<String>,
    /// Static active cluster version used when no upgrade barrier is attached.
    pub active_cluster_version: u32,
    /// Optional live upgrade barrier consulted for stale-join rejection.
    pub upgrade_barrier: Option<Arc<ClusterUpgradeBarrier>>,
}

impl HelloIdentity {
    /// Builds a handshake identity from transport configuration.
    #[must_use]
    pub fn from_config(config: &QuicConfig) -> Self {
        Self {
            node_id: config.node_id.clone(),
            cluster_name: config.cluster_name.clone(),
            node_name: config.node_name.clone(),
            cluster_uuid: config.cluster_uuid.clone(),
            version: config.version.clone(),
            capabilities: config.capabilities.clone(),
            min_wire_ver: config.min_wire_version,
            max_wire_ver: config.max_wire_version,
            min_schema_version: DEFAULT_SCHEMA_VERSION,
            max_schema_version: DEFAULT_SCHEMA_VERSION,
            feature_bits: config.feature_bits,
            node_version: config.node_version,
            min_cluster_version: config.min_cluster_version,
            max_cluster_version: config.max_cluster_version,
            node_roles: config.node_roles.clone(),
            active_cluster_version: config.active_cluster_version,
            upgrade_barrier: config.upgrade_barrier.clone(),
        }
    }

    /// Returns the live active cluster version (from the barrier if attached).
    #[must_use]
    pub fn active_cluster_version(&self) -> u32 {
        self.upgrade_barrier
            .as_ref()
            .map_or(self.active_cluster_version, |barrier| {
                barrier.active_cluster_version()
            })
    }

    /// Converts this identity into [`HelloCapabilities`].
    #[must_use]
    pub fn to_capabilities(&self) -> HelloCapabilities {
        HelloCapabilities {
            node_id: self.node_id.clone(),
            cluster_name: self.cluster_name.clone(),
            version: self.version.clone(),
            capabilities: self.capabilities.clone(),
            min_wire_ver: self.min_wire_ver,
            max_wire_ver: self.max_wire_ver,
            feature_bits: self.feature_bits,
            node_version: self.node_version,
            min_cluster_version: self.min_cluster_version,
            max_cluster_version: self.max_cluster_version,
            node_roles: self.node_roles.clone(),
            min_schema_version: self.min_schema_version,
            max_schema_version: self.max_schema_version,
            node_name: self.node_name.clone(),
            cluster_uuid: self.cluster_uuid.get(),
        }
    }
}

impl fmt::Display for NegotiatedCapabilities {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "wire v{}, feature_bits 0x{:016x}, remote node_version {}, active_cluster_version {}",
            self.wire_version,
            self.feature_bits,
            self.remote_node_version,
            self.active_cluster_version
        )
    }
}
