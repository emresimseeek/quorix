//! OpenRaft state-machine helpers for ciphertext-only secret envelopes and role-scoped delivery.

use std::collections::BTreeMap;
use std::io;

use serde::{Deserialize, Serialize};

use crate::liveness::NodeRoleSet;
use crate::secrets::{DEK_LEN, EncryptedSecretEnvelope, TAG_LEN, WrappedDek};

/// Reserved key prefix used to store serialized [`EncryptedSecretEnvelope`] entries inside the
/// durable OpenRaft state-machine map (persisted across both legacy and chunked streaming
/// snapshots with zero plaintext).
pub const SECRET_KEY_PREFIX: &str = "__quorix_secret__/";

/// Command payload for [`crate::RaftCommand::RotateSecretDek`].
///
/// Updates **only** `kek_id` and `wrapped_dek`, leaving payload `nonce` and `ciphertext_with_tag`
/// byte-identical.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretRotateDekCommand {
    /// Target secret name.
    pub secret_name: String,
    /// Optional optimistic version guard.
    pub expected_version: Option<u64>,
    /// New KEK identifier matching `new_wrapped_dek.kek_id`.
    pub new_kek_id: String,
    /// Re-wrapped 32-byte DEK under `new_kek_id`.
    pub new_wrapped_dek: WrappedDek,
}

/// Deterministic reply returned by the state machine for secret mutations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SecretStoreReply {
    /// Operation succeeded; carries the resulting envelope version (or `0` if absent on delete).
    Ok {
        /// Resulting secret version or `0`.
        version: u64,
        /// Whether an existing secret was modified or removed.
        existed: bool,
        /// Optional updated envelope (returned by `RotateSecretDek`).
        envelope: Option<EncryptedSecretEnvelope>,
    },
    /// Operation rejected deterministically.
    Err(String),
}

/// Returns the reserved state-machine storage key for `secret_name`.
#[must_use]
pub fn secret_storage_key(secret_name: &str) -> String {
    format!("{SECRET_KEY_PREFIX}{secret_name}")
}

/// Serializes an [`EncryptedSecretEnvelope`] for storage in the Raft state machine.
pub fn encode_secret_envelope(envelope: &EncryptedSecretEnvelope) -> io::Result<Vec<u8>> {
    serde_json::to_vec(envelope).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("failed to encode EncryptedSecretEnvelope: {err}"),
        )
    })
}

/// Deserializes an [`EncryptedSecretEnvelope`] from Raft state-machine bytes.
pub fn decode_secret_envelope(bytes: &[u8]) -> io::Result<EncryptedSecretEnvelope> {
    serde_json::from_slice(bytes).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("failed to decode EncryptedSecretEnvelope: {err}"),
        )
    })
}

/// Rebuilds the in-memory secret envelope index from durable state-machine key/value data.
pub(crate) fn extract_secrets_from_data(
    data: &BTreeMap<String, Vec<u8>>,
) -> io::Result<BTreeMap<String, EncryptedSecretEnvelope>> {
    let mut secrets = BTreeMap::new();
    for (key, value) in data {
        if let Some(secret_name) = key.strip_prefix(SECRET_KEY_PREFIX) {
            let envelope = decode_secret_envelope(value)?;
            secrets.insert(secret_name.to_owned(), envelope);
        }
    }
    Ok(secrets)
}

/// Applies `PutSecretEnvelope` deterministically to both the durable KV map and secret index.
pub(crate) fn apply_put_secret(
    data: &mut BTreeMap<String, Vec<u8>>,
    secrets: &mut BTreeMap<String, EncryptedSecretEnvelope>,
    envelope: EncryptedSecretEnvelope,
) -> io::Result<SecretStoreReply> {
    if let Err(err) = envelope.validate() {
        return Ok(SecretStoreReply::Err(err.to_string()));
    }
    let key = secret_storage_key(&envelope.secret_name);
    let encoded = encode_secret_envelope(&envelope)?;
    let existed = data.insert(key, encoded).is_some();
    let version = envelope.version;
    secrets.insert(envelope.secret_name.clone(), envelope);
    Ok(SecretStoreReply::Ok {
        version,
        existed,
        envelope: None,
    })
}

/// Applies `RotateSecretDek` deterministically, leaving `nonce` and `ciphertext_with_tag`
/// byte-identical.
pub(crate) fn apply_rotate_secret_dek(
    data: &mut BTreeMap<String, Vec<u8>>,
    secrets: &mut BTreeMap<String, EncryptedSecretEnvelope>,
    cmd: SecretRotateDekCommand,
) -> io::Result<SecretStoreReply> {
    if cmd.new_kek_id.trim().is_empty() || cmd.new_kek_id != cmd.new_wrapped_dek.kek_id {
        return Ok(SecretStoreReply::Err(
            "new_kek_id must be non-empty and match new_wrapped_dek.kek_id".to_owned(),
        ));
    }
    if cmd.new_wrapped_dek.ciphertext_with_tag.len() != DEK_LEN + TAG_LEN {
        return Ok(SecretStoreReply::Err(format!(
            "new_wrapped_dek length mismatch ({}B != {}B)",
            cmd.new_wrapped_dek.ciphertext_with_tag.len(),
            DEK_LEN + TAG_LEN
        )));
    }
    let Some(existing) = secrets.get(&cmd.secret_name) else {
        return Ok(SecretStoreReply::Err(format!(
            "secret [{}] not found",
            cmd.secret_name
        )));
    };
    if let Some(expected) = cmd.expected_version
        && existing.version != expected
    {
        return Ok(SecretStoreReply::Err(format!(
            "secret [{}] version mismatch (expected {expected}, actual {})",
            cmd.secret_name, existing.version
        )));
    }

    // Re-wrap metadata ONLY: payload nonce and ciphertext_with_tag stay byte-identical.
    let updated = EncryptedSecretEnvelope {
        secret_name: existing.secret_name.clone(),
        allowed_roles: existing.allowed_roles,
        algorithm: existing.algorithm,
        nonce: existing.nonce,
        ciphertext_with_tag: existing.ciphertext_with_tag.clone(),
        wrapped_dek: cmd.new_wrapped_dek,
        kek_id: cmd.new_kek_id,
        version: existing.version,
    };

    let key = secret_storage_key(&updated.secret_name);
    let encoded = encode_secret_envelope(&updated)?;
    data.insert(key, encoded);
    secrets.insert(updated.secret_name.clone(), updated.clone());
    Ok(SecretStoreReply::Ok {
        version: updated.version,
        existed: true,
        envelope: Some(updated),
    })
}

/// Applies `DeleteSecret` deterministically.
pub(crate) fn apply_delete_secret(
    data: &mut BTreeMap<String, Vec<u8>>,
    secrets: &mut BTreeMap<String, EncryptedSecretEnvelope>,
    secret_name: &str,
) -> SecretStoreReply {
    let key = secret_storage_key(secret_name);
    let removed_kv = data.remove(&key).is_some();
    let removed_idx = secrets.remove(secret_name).is_some();
    SecretStoreReply::Ok {
        version: 0,
        existed: removed_kv || removed_idx,
        envelope: None,
    }
}

/// Filters a secret map to return ONLY envelopes authorized for `caller_roles`.
#[must_use]
pub fn filter_secrets_for_role(
    secrets: &BTreeMap<String, EncryptedSecretEnvelope>,
    caller_roles: NodeRoleSet,
) -> Vec<EncryptedSecretEnvelope> {
    secrets
        .values()
        .filter(|env| env.allowed_roles.allows_node(caller_roles))
        .cloned()
        .collect()
}
