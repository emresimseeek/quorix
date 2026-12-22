//! OpenRaft 0.10.2 type configuration, node descriptor, and Protobuf-encodable commands.

use std::fmt;
use std::io;

use prost::Message;
use serde::{Deserialize, Serialize};

use crate::mapping_delta::CanonicalPutMappingDelta;
use crate::secrets::EncryptedSecretEnvelope;
use crate::secrets_store::SecretRotateDekCommand;

/// Node network metadata stored in Raft membership configurations.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuorixRaftNode {
    /// Logical Raft node identifier.
    pub node_id: u64,
    /// Data/search RPC endpoint (`host:port`).
    pub rpc_addr: String,
    /// Raft/control-plane endpoint (`host:port`).
    pub control_addr: String,
}

impl QuorixRaftNode {
    /// Creates a new [`QuorixRaftNode`].
    #[must_use]
    pub fn new(node_id: u64, rpc_addr: impl Into<String>, control_addr: impl Into<String>) -> Self {
        Self {
            node_id,
            rpc_addr: rpc_addr.into(),
            control_addr: control_addr.into(),
        }
    }
}

impl fmt::Display for QuorixRaftNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "node({}, rpc={}, ctrl={})",
            self.node_id, self.rpc_addr, self.control_addr
        )
    }
}

/// Wire Protobuf representation of [`RaftCommand`].
#[derive(Clone, PartialEq, Eq, Message)]
pub struct RaftCommandProto {
    /// Command discriminator (`1 = Put`, `2 = Delete`, `3 = RawMetadata`, `4 = PutMappingGroups`,
    /// `5 = PutSecretEnvelope`, `6 = RotateSecretDek`, `7 = DeleteSecret`).
    #[prost(uint32, tag = "1")]
    pub kind: u32,
    /// Target metadata key (or operation name for `RawMetadata`).
    #[prost(string, tag = "2")]
    pub key: String,
    /// Opaque payload bytes (empty for `Delete`).
    #[prost(bytes = "vec", tag = "3")]
    pub value: Vec<u8>,
}

/// Application command replicated through the OpenRaft consensus log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RaftCommand {
    /// Inserts or overwrites a metadata key with opaque bytes.
    Put {
        /// Metadata key.
        key: String,
        /// Value payload bytes.
        #[serde(with = "crate::codec::compact_bytes")]
        value: Vec<u8>,
    },
    /// Deletes a metadata key if present.
    Delete {
        /// Metadata key.
        key: String,
    },
    /// Generic metadata mutation payload reserved for higher-level cluster commands.
    RawMetadata {
        /// Logical operation identifier.
        op: String,
        /// Opaque command payload bytes.
        #[serde(with = "crate::codec::compact_bytes")]
        payload: Vec<u8>,
    },
    /// Canonical doc-group-atomic mapping delta replicated over Raft.
    PutMappingGroups(CanonicalPutMappingDelta),
    /// Stores a ciphertext-only envelope-encrypted secret (zero plaintext before Raft).
    PutSecretEnvelope(EncryptedSecretEnvelope),
    /// Re-wraps only a secret's 32-byte DEK under a new KEK without touching payload ciphertext.
    RotateSecretDek(SecretRotateDekCommand),
    /// Deletes a secret envelope by name.
    DeleteSecret {
        /// Logical secret identifier.
        secret_name: String,
    },
}

impl RaftCommand {
    /// Encodes this command to Protobuf bytes.
    #[must_use]
    pub fn encode_proto(&self) -> Vec<u8> {
        let msg = match self {
            Self::Put { key, value } => RaftCommandProto {
                kind: 1,
                key: key.clone(),
                value: value.clone(),
            },
            Self::Delete { key } => RaftCommandProto {
                kind: 2,
                key: key.clone(),
                value: Vec::new(),
            },
            Self::RawMetadata { op, payload } => RaftCommandProto {
                kind: 3,
                key: op.clone(),
                value: payload.clone(),
            },
            Self::PutMappingGroups(delta) => RaftCommandProto {
                kind: 4,
                key: delta.index_name.clone(),
                value: delta.encode_proto(),
            },
            Self::PutSecretEnvelope(env) => RaftCommandProto {
                kind: 5,
                key: env.secret_name.clone(),
                value: serde_json::to_vec(env).unwrap_or_default(),
            },
            Self::RotateSecretDek(cmd) => RaftCommandProto {
                kind: 6,
                key: cmd.secret_name.clone(),
                value: serde_json::to_vec(cmd).unwrap_or_default(),
            },
            Self::DeleteSecret { secret_name } => RaftCommandProto {
                kind: 7,
                key: secret_name.clone(),
                value: Vec::new(),
            },
        };
        msg.encode_to_vec()
    }

    /// Decodes a [`RaftCommand`] from Protobuf bytes.
    pub fn decode_proto(bytes: &[u8]) -> io::Result<Self> {
        let msg = RaftCommandProto::decode(bytes).map_err(|err| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid RaftCommand protobuf: {err}"),
            )
        })?;
        match msg.kind {
            1 => Ok(Self::Put {
                key: msg.key,
                value: msg.value,
            }),
            2 => Ok(Self::Delete { key: msg.key }),
            3 => Ok(Self::RawMetadata {
                op: msg.key,
                payload: msg.value,
            }),
            4 => Ok(Self::PutMappingGroups(
                CanonicalPutMappingDelta::decode_proto(&msg.value)?,
            )),
            5 => {
                let env: EncryptedSecretEnvelope =
                    serde_json::from_slice(&msg.value).map_err(|err| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("invalid PutSecretEnvelope payload: {err}"),
                        )
                    })?;
                Ok(Self::PutSecretEnvelope(env))
            }
            6 => {
                let cmd: SecretRotateDekCommand =
                    serde_json::from_slice(&msg.value).map_err(|err| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("invalid RotateSecretDek payload: {err}"),
                        )
                    })?;
                Ok(Self::RotateSecretDek(cmd))
            }
            7 => Ok(Self::DeleteSecret {
                secret_name: msg.key,
            }),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown RaftCommand kind discriminant: {other}"),
            )),
        }
    }
}

impl fmt::Display for RaftCommand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Put { key, value } => write!(f, "Put({key}, {}B)", value.len()),
            Self::Delete { key } => write!(f, "Delete({key})"),
            Self::RawMetadata { op, payload } => write!(f, "RawMetadata({op}, {}B)", payload.len()),
            Self::PutMappingGroups(delta) => write!(
                f,
                "PutMappingGroups({}, {} groups)",
                delta.index_name,
                delta.groups.len()
            ),
            Self::PutSecretEnvelope(env) => write!(
                f,
                "PutSecretEnvelope({}, roles={}, kek={}, v={})",
                env.secret_name, env.allowed_roles, env.kek_id, env.version
            ),
            Self::RotateSecretDek(cmd) => write!(
                f,
                "RotateSecretDek({}, new_kek={})",
                cmd.secret_name, cmd.new_kek_id
            ),
            Self::DeleteSecret { secret_name } => write!(f, "DeleteSecret({secret_name})"),
        }
    }
}

/// Deterministic response returned by [`crate::QuorixRaftStateMachine`] when applying a command.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RaftCommandResponse {
    /// Monotonic state-machine version after applying the entry.
    pub version: u64,
    /// Key affected by the command, if applicable.
    pub applied_key: Option<String>,
    /// Previous or stored value associated with the command, if applicable.
    pub value: Option<Vec<u8>>,
}

openraft::declare_raft_types!(
    /// Quorix OpenRaft 0.10.2 type configuration.
    ///
    /// Uses [`openraft::TokioRuntime`] so Tier-1 DST harnesses can run cleanly on a
    /// single-threaded deterministic Tokio runtime.
    pub QuorixRaftTypeConfig:
        D = RaftCommand,
        R = RaftCommandResponse,
        NodeId = u64,
        Node = QuorixRaftNode,
        AsyncRuntime = openraft::TokioRuntime,
);
