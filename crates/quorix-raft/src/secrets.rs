//! Envelope-encrypted cluster secrets using AEAD (`AES-256-GCM` / `ChaCha20-Poly1305`),
//! per-secret 256-bit DEKs, unique 96-bit random nonces, and KMS / local node keystore providers.
//!
//! # Zero-Plaintext-Before-Raft Invariant
//!
//! [`EncryptedSecretEnvelope`] holds strictly ciphertext, nonce, wrapped DEK, key version, and
//! authenticated role-scope metadata. Plaintext secret bytes never enter OpenRaft logs, snapshots,
//! or [`std::fmt::Debug`] output.
//!
//! # Zero-Downtime KEK Rotation
//!
//! [`EncryptedSecretEnvelope::rotate_kek`] unwraps only the 32-byte DEK under the previous KEK and
//! re-wraps it under the new `kek_id`. The payload `nonce` and `ciphertext_with_tag` remain
//! byte-identical.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::str::FromStr;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use quorix_common::{QuorixError, QuorixResult};
use quorix_storage::StorageIo;
use ring::aead::{self, Aad, LessSafeKey, Nonce, UnboundKey};
use ring::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use crate::codec::{read_optional_file, write_atomic_file};
use crate::liveness::NodeRoleSet;

/// Length in bytes of a per-secret Data Encryption Key (256 bits).
pub const DEK_LEN: usize = 32;
/// Length in bytes of an AEAD nonce (96 bits).
pub const NONCE_LEN: usize = 12;
/// Length in bytes of an AEAD authentication tag (128 bits).
pub const TAG_LEN: usize = 16;

/// Supported AEAD cipher suites for envelope encryption.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AeadAlgorithm {
    /// AES-256-GCM (NIST SP 800-38D).
    #[default]
    Aes256Gcm,
    /// ChaCha20-Poly1305 (RFC 8439).
    ChaCha20Poly1305,
}

impl AeadAlgorithm {
    /// Returns the canonical lowercase identifier for this algorithm.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Aes256Gcm => "aes-256-gcm",
            Self::ChaCha20Poly1305 => "chacha20-poly1305",
        }
    }

    fn ring_algorithm(self) -> &'static aead::Algorithm {
        match self {
            Self::Aes256Gcm => &aead::AES_256_GCM,
            Self::ChaCha20Poly1305 => &aead::CHACHA20_POLY1305,
        }
    }
}

impl fmt::Display for AeadAlgorithm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AeadAlgorithm {
    type Err = QuorixError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "aes-256-gcm" | "aes256gcm" | "aes_256_gcm" => Ok(Self::Aes256Gcm),
            "chacha20-poly1305" | "chacha20poly1305" | "chacha20_poly1305" => {
                Ok(Self::ChaCha20Poly1305)
            }
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unsupported AEAD algorithm [{other}]; expected aes-256-gcm or chacha20-poly1305"
                ),
            }),
        }
    }
}

/// Zeroizing wrapper around a 256-bit Data Encryption Key or Key Encryption Key.
///
/// Memory is wiped on drop and redacted from [`fmt::Debug`].
#[derive(Clone)]
pub struct ZeroizingDek(Zeroizing<[u8; DEK_LEN]>);

impl ZeroizingDek {
    /// Wraps raw 32-byte key material in a zeroizing buffer.
    #[must_use]
    pub fn from_bytes(bytes: [u8; DEK_LEN]) -> Self {
        Self(Zeroizing::new(bytes))
    }

    /// Generates a fresh 256-bit key using the OS CSPRNG.
    pub fn generate() -> QuorixResult<Self> {
        let mut bytes = [0u8; DEK_LEN];
        fill_random(&mut bytes)?;
        Ok(Self::from_bytes(bytes))
    }

    /// Returns a read-only view of the key bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; DEK_LEN] {
        &self.0
    }
}

impl fmt::Debug for ZeroizingDek {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ZeroizingDek([REDACTED])")
    }
}

/// Zeroizing wrapper around decrypted plaintext secret bytes.
///
/// Memory is wiped on drop and redacted from [`fmt::Debug`].
#[derive(Clone)]
pub struct ZeroizingSecret(Zeroizing<Vec<u8>>);

impl ZeroizingSecret {
    /// Wraps decrypted plaintext bytes in a zeroizing buffer.
    #[must_use]
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self(Zeroizing::new(bytes))
    }

    /// Returns a read-only slice view of the plaintext secret bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Attempts to interpret the decrypted bytes as UTF-8.
    pub fn as_str(&self) -> QuorixResult<&str> {
        std::str::from_utf8(&self.0).map_err(|err| QuorixError::Internal {
            reason: format!("decrypted secret is not valid UTF-8: {err}"),
            caused_by: None,
        })
    }
}

impl fmt::Debug for ZeroizingSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ZeroizingSecret([REDACTED; {}B])", self.0.len())
    }
}

/// Bitmask defining which node roles are authorized to receive and decrypt a secret envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SecretRoleScope(u8);

impl SecretRoleScope {
    /// Cluster Manager (OpenRaft voter) role bit.
    pub const CLUSTER_MANAGER: Self = Self(1 << 0);
    /// Data node role bit.
    pub const DATA: Self = Self(1 << 1);
    /// Ingest node role bit.
    pub const INGEST: Self = Self(1 << 2);
    /// ML / inference node role bit.
    pub const ML: Self = Self(1 << 3);

    /// Empty scope (permits no node roles).
    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Scope permitting every node role.
    #[must_use]
    pub const fn all() -> Self {
        Self(Self::CLUSTER_MANAGER.0 | Self::DATA.0 | Self::INGEST.0 | Self::ML.0)
    }

    /// Constructs a scope from explicit role flags.
    #[must_use]
    pub const fn from_roles(cluster_manager: bool, data: bool, ingest: bool, ml: bool) -> Self {
        let mut bits = 0u8;
        if cluster_manager {
            bits |= Self::CLUSTER_MANAGER.0;
        }
        if data {
            bits |= Self::DATA.0;
        }
        if ingest {
            bits |= Self::INGEST.0;
        }
        if ml {
            bits |= Self::ML.0;
        }
        Self(bits)
    }

    /// Returns the union of two scopes.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` when no roles are granted.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns the raw bitmask value.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` if `caller_roles` shares at least one role with this scope.
    #[must_use]
    pub const fn allows_node(self, caller_roles: NodeRoleSet) -> bool {
        let caller = Self::from_roles(
            caller_roles.is_cluster_manager_voter,
            caller_roles.is_data,
            caller_roles.is_ingest,
            caller_roles.is_ml,
        );
        (self.0 & caller.0) != 0
    }

    /// Returns the canonical ordered list of role names present in this scope.
    #[must_use]
    pub fn to_role_names(self) -> Vec<&'static str> {
        let mut names = Vec::with_capacity(4);
        if (self.0 & Self::CLUSTER_MANAGER.0) != 0 {
            names.push("cluster_manager");
        }
        if (self.0 & Self::DATA.0) != 0 {
            names.push("data");
        }
        if (self.0 & Self::INGEST.0) != 0 {
            names.push("ingest");
        }
        if (self.0 & Self::ML.0) != 0 {
            names.push("ml");
        }
        names
    }

    /// Returns the canonical string used inside AEAD Associated Data (AAD).
    #[must_use]
    pub fn canonical_aad_string(self) -> String {
        self.to_role_names().join(",")
    }

    /// Parses a comma-separated list of role names (e.g. `"ml,ingest"` or `"cluster_manager,data"`).
    pub fn from_role_names<I, S>(names: I) -> QuorixResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut scope = Self::empty();
        for raw in names {
            let role = raw.as_ref().trim().to_ascii_lowercase();
            match role.as_str() {
                "cluster_manager" | "cluster-manager" | "master" | "voter" => {
                    scope = scope.union(Self::CLUSTER_MANAGER);
                }
                "data" => {
                    scope = scope.union(Self::DATA);
                }
                "ingest" => {
                    scope = scope.union(Self::INGEST);
                }
                "ml" => {
                    scope = scope.union(Self::ML);
                }
                "all" | "*" => {
                    scope = Self::all();
                }
                "" => {}
                other => {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "unknown secret role scope [{other}]; expected cluster_manager, data, ingest, or ml"
                        ),
                    });
                }
            }
        }
        if scope.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "secret role scope must include at least one role".to_owned(),
            });
        }
        Ok(scope)
    }
}

impl fmt::Display for SecretRoleScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical_aad_string())
    }
}

/// Encrypted 32-byte Data Encryption Key wrapped under a KEK.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrappedDek {
    /// Identifier of the KEK used to wrap this DEK.
    pub kek_id: String,
    /// AEAD algorithm used for key wrapping.
    pub algorithm: AeadAlgorithm,
    /// Unique 96-bit wrapping nonce.
    pub nonce: [u8; NONCE_LEN],
    /// Encrypted DEK bytes followed by the 16-byte AEAD authentication tag.
    #[serde(with = "crate::codec::compact_bytes")]
    pub ciphertext_with_tag: Vec<u8>,
}

/// Ciphertext-only secret envelope replicated through OpenRaft logs and snapshots.
///
/// Contains **zero plaintext bytes**.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncryptedSecretEnvelope {
    /// Unique logical secret identifier (e.g. `"s3.client.default.secret_key"`).
    pub secret_name: String,
    /// Node roles permitted to receive and decrypt this secret.
    pub allowed_roles: SecretRoleScope,
    /// AEAD algorithm used for payload encryption.
    pub algorithm: AeadAlgorithm,
    /// Unique 96-bit payload encryption nonce.
    pub nonce: [u8; NONCE_LEN],
    /// Encrypted secret payload bytes followed by the 16-byte AEAD authentication tag.
    #[serde(with = "crate::codec::compact_bytes")]
    pub ciphertext_with_tag: Vec<u8>,
    /// Per-secret 256-bit DEK wrapped under `kek_id`.
    pub wrapped_dek: WrappedDek,
    /// Active KEK version identifier matching `wrapped_dek.kek_id`.
    pub kek_id: String,
    /// Monotonic secret version counter.
    pub version: u64,
}

impl EncryptedSecretEnvelope {
    /// Validates structural invariants before committing to Raft or decrypting.
    pub fn validate(&self) -> QuorixResult<()> {
        if self.secret_name.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "secret_name must not be empty".to_owned(),
            });
        }
        if self.allowed_roles.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("secret [{}] must grant at least one role", self.secret_name),
            });
        }
        if self.kek_id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("secret [{}] kek_id must not be empty", self.secret_name),
            });
        }
        if self.kek_id != self.wrapped_dek.kek_id {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "secret [{}] envelope kek_id [{}] does not match wrapped_dek.kek_id [{}]",
                    self.secret_name, self.kek_id, self.wrapped_dek.kek_id
                ),
            });
        }
        if self.ciphertext_with_tag.len() < TAG_LEN {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "secret [{}] ciphertext_with_tag too short ({}B < {TAG_LEN}B)",
                    self.secret_name,
                    self.ciphertext_with_tag.len()
                ),
            });
        }
        if self.wrapped_dek.ciphertext_with_tag.len() != DEK_LEN + TAG_LEN {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "secret [{}] wrapped DEK length mismatch ({}B != {}B)",
                    self.secret_name,
                    self.wrapped_dek.ciphertext_with_tag.len(),
                    DEK_LEN + TAG_LEN
                ),
            });
        }
        Ok(())
    }

    /// Encrypts `plaintext` with a fresh 256-bit DEK and unique 96-bit nonce, then wraps the DEK
    /// using `kms.active_kek_id()`.
    pub fn encrypt(
        secret_name: impl Into<String>,
        plaintext: &[u8],
        allowed_roles: SecretRoleScope,
        algorithm: AeadAlgorithm,
        version: u64,
        kms: &dyn KeyEncryptionProvider,
    ) -> QuorixResult<Self> {
        let secret_name = secret_name.into();
        if secret_name.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "secret_name must not be empty".to_owned(),
            });
        }
        if allowed_roles.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("secret [{secret_name}] must grant at least one role"),
            });
        }

        let dek = ZeroizingDek::generate()?;
        let mut nonce = [0u8; NONCE_LEN];
        fill_random(&mut nonce)?;

        let payload_aad = build_payload_aad(&secret_name, allowed_roles, version, algorithm);
        let ciphertext_with_tag =
            aead_seal(algorithm, dek.as_bytes(), nonce, &payload_aad, plaintext)?;

        let kek_id = kms.active_kek_id();
        let wrap_aad = build_wrap_aad(&secret_name, allowed_roles, version, &kek_id);
        let wrapped_dek = kms.wrap_dek(&kek_id, &dek, &wrap_aad)?;

        let envelope = Self {
            secret_name,
            allowed_roles,
            algorithm,
            nonce,
            ciphertext_with_tag,
            wrapped_dek,
            kek_id,
            version,
        };
        envelope.validate()?;
        Ok(envelope)
    }

    /// Authorizes `caller_roles` **before** unwrapping the DEK, then decrypts and authenticates
    /// the secret payload.
    ///
    /// Returns [`QuorixError::Forbidden`] if `caller_roles` does not intersect `allowed_roles` or
    /// if AEAD authentication fails.
    pub fn decrypt(
        &self,
        caller_roles: NodeRoleSet,
        kms: &dyn KeyEncryptionProvider,
    ) -> QuorixResult<ZeroizingSecret> {
        if !self.allowed_roles.allows_node(caller_roles) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "caller roles are not authorized to decrypt secret [{}] (allowed: {})",
                    self.secret_name, self.allowed_roles
                ),
            });
        }
        self.validate()?;

        let wrap_aad = build_wrap_aad(
            &self.secret_name,
            self.allowed_roles,
            self.version,
            &self.kek_id,
        );
        let dek = kms.unwrap_dek(&self.wrapped_dek, &wrap_aad)?;

        let payload_aad = build_payload_aad(
            &self.secret_name,
            self.allowed_roles,
            self.version,
            self.algorithm,
        );
        let plaintext = aead_open(
            self.algorithm,
            dek.as_bytes(),
            self.nonce,
            &payload_aad,
            &self.ciphertext_with_tag,
        )?;
        Ok(ZeroizingSecret::from_vec(plaintext))
    }

    /// Re-wraps **only** the 32-byte DEK under `new_kek_id` (or `kms.active_kek_id()` when `None`)
    /// **without** decrypting or re-encrypting the secret payload ciphertext.
    ///
    /// The returned envelope preserves byte-identical `nonce` and `ciphertext_with_tag`.
    pub fn rotate_kek(
        &self,
        new_kek_id: Option<&str>,
        kms: &dyn KeyEncryptionProvider,
    ) -> QuorixResult<Self> {
        self.validate()?;
        let old_wrap_aad = build_wrap_aad(
            &self.secret_name,
            self.allowed_roles,
            self.version,
            &self.kek_id,
        );
        let dek = kms.unwrap_dek(&self.wrapped_dek, &old_wrap_aad)?;

        let target_kek_id = new_kek_id
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| kms.active_kek_id());
        let new_wrap_aad = build_wrap_aad(
            &self.secret_name,
            self.allowed_roles,
            self.version,
            &target_kek_id,
        );
        let new_wrapped_dek = kms.wrap_dek(&target_kek_id, &dek, &new_wrap_aad)?;

        Ok(Self {
            secret_name: self.secret_name.clone(),
            allowed_roles: self.allowed_roles,
            algorithm: self.algorithm,
            nonce: self.nonce,
            ciphertext_with_tag: self.ciphertext_with_tag.clone(),
            wrapped_dek: new_wrapped_dek,
            kek_id: target_kek_id,
            version: self.version,
        })
    }
}

/// Non-secret metadata view returned when listing keystore entries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeystoreSecretInfo {
    /// Secret identifier.
    pub secret_name: String,
    /// Authorized node role scope.
    pub allowed_roles: SecretRoleScope,
    /// AEAD algorithm used for payload encryption.
    pub algorithm: AeadAlgorithm,
    /// Active KEK identifier wrapping this secret's DEK.
    pub kek_id: String,
    /// Secret version counter.
    pub version: u64,
}

impl From<&EncryptedSecretEnvelope> for KeystoreSecretInfo {
    fn from(env: &EncryptedSecretEnvelope) -> Self {
        Self {
            secret_name: env.secret_name.clone(),
            allowed_roles: env.allowed_roles,
            algorithm: env.algorithm,
            kek_id: env.kek_id.clone(),
            version: env.version,
        }
    }
}

/// Provider abstraction for wrapping and unwrapping per-secret DEKs using master KEKs.
pub trait KeyEncryptionProvider: Send + Sync {
    /// Wraps a 256-bit DEK under `kek_id`, authenticating `aad`.
    fn wrap_dek(&self, kek_id: &str, dek: &ZeroizingDek, aad: &[u8]) -> QuorixResult<WrappedDek>;

    /// Unwraps a previously wrapped DEK, authenticating `aad`.
    fn unwrap_dek(&self, wrapped: &WrappedDek, aad: &[u8]) -> QuorixResult<ZeroizingDek>;

    /// Returns the currently active KEK identifier used for newly created or rotated secrets.
    fn active_kek_id(&self) -> String;
}

/// Canonical AAD authenticating DEK wrapping (`secret_name | scope_roles | version | kek_id`).
#[must_use]
pub fn build_wrap_aad(
    secret_name: &str,
    allowed_roles: SecretRoleScope,
    version: u64,
    kek_id: &str,
) -> Vec<u8> {
    format!(
        "quorix-wrap-v1|{}|{}|{}|{}",
        secret_name,
        allowed_roles.canonical_aad_string(),
        version,
        kek_id
    )
    .into_bytes()
}

/// Canonical AAD authenticating payload encryption (`secret_name | scope_roles | version | alg`).
///
/// Intentionally omits `kek_id` so KEK rotation re-wraps only the DEK while leaving payload
/// ciphertext byte-identical.
#[must_use]
pub fn build_payload_aad(
    secret_name: &str,
    allowed_roles: SecretRoleScope,
    version: u64,
    algorithm: AeadAlgorithm,
) -> Vec<u8> {
    format!(
        "quorix-payload-v1|{}|{}|{}|{}",
        secret_name,
        allowed_roles.canonical_aad_string(),
        version,
        algorithm.as_str()
    )
    .into_bytes()
}

fn fill_random(buf: &mut [u8]) -> QuorixResult<()> {
    let rng = SystemRandom::new();
    rng.fill(buf).map_err(|_| QuorixError::Internal {
        reason: "OS CSPRNG failed to generate random bytes".to_owned(),
        caused_by: None,
    })
}

fn aead_seal(
    algorithm: AeadAlgorithm,
    key_bytes: &[u8; DEK_LEN],
    nonce_bytes: [u8; NONCE_LEN],
    aad: &[u8],
    plaintext: &[u8],
) -> QuorixResult<Vec<u8>> {
    let unbound = UnboundKey::new(algorithm.ring_algorithm(), key_bytes).map_err(|_| {
        QuorixError::Internal {
            reason: format!("failed to initialize {} encryption key", algorithm.as_str()),
            caused_by: None,
        }
    })?;
    let key = LessSafeKey::new(unbound);
    let nonce = Nonce::assume_unique_for_key(nonce_bytes);
    let mut in_out = Vec::with_capacity(plaintext.len() + TAG_LEN);
    in_out.extend_from_slice(plaintext);
    key.seal_in_place_append_tag(nonce, Aad::from(aad), &mut in_out)
        .map_err(|_| QuorixError::Internal {
            reason: format!("{} encryption failed", algorithm.as_str()),
            caused_by: None,
        })?;
    Ok(in_out)
}

fn aead_open(
    algorithm: AeadAlgorithm,
    key_bytes: &[u8; DEK_LEN],
    nonce_bytes: [u8; NONCE_LEN],
    aad: &[u8],
    ciphertext_with_tag: &[u8],
) -> QuorixResult<Vec<u8>> {
    let unbound = UnboundKey::new(algorithm.ring_algorithm(), key_bytes).map_err(|_| {
        QuorixError::Internal {
            reason: format!("failed to initialize {} decryption key", algorithm.as_str()),
            caused_by: None,
        }
    })?;
    let key = LessSafeKey::new(unbound);
    let nonce = Nonce::assume_unique_for_key(nonce_bytes);
    let mut in_out = ciphertext_with_tag.to_vec();
    let plaintext = key
        .open_in_place(nonce, Aad::from(aad), &mut in_out)
        .map_err(|_| QuorixError::Forbidden {
            reason: format!(
                "{} authentication failed (tampered envelope or wrong key/AAD)",
                algorithm.as_str()
            ),
        })?;
    Ok(plaintext.to_vec())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedKeystore {
    format_version: u32,
    algorithm: AeadAlgorithm,
    active_kek_id: String,
    keys: BTreeMap<String, [u8; DEK_LEN]>,
    #[serde(default)]
    entries: BTreeMap<String, EncryptedSecretEnvelope>,
}

struct KeystoreState {
    algorithm: AeadAlgorithm,
    active_kek_id: String,
    keys: BTreeMap<String, ZeroizingDek>,
    entries: BTreeMap<String, EncryptedSecretEnvelope>,
}

/// File-backed or in-memory local node keystore supporting multi-KEK rotation and encrypted
/// secret entry persistence.
///
/// Files are written atomically (temp file + sync + rename) with `0600` permissions on Unix.
pub struct LocalNodeKeystore {
    state: RwLock<KeystoreState>,
}

impl fmt::Debug for LocalNodeKeystore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let guard = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f.debug_struct("LocalNodeKeystore")
            .field("algorithm", &guard.algorithm)
            .field("active_kek_id", &guard.active_kek_id)
            .field("kek_count", &guard.keys.len())
            .field("entry_count", &guard.entries.len())
            .finish()
    }
}

impl LocalNodeKeystore {
    /// Creates an in-memory keystore initialized with a fresh CSPRNG master KEK.
    pub fn in_memory(
        initial_kek_id: impl Into<String>,
        algorithm: AeadAlgorithm,
    ) -> QuorixResult<Self> {
        let kek_id = initial_kek_id.into();
        if kek_id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "initial kek_id must not be empty".to_owned(),
            });
        }
        let dek = ZeroizingDek::generate()?;
        let mut keys = BTreeMap::new();
        keys.insert(kek_id.clone(), dek);
        Ok(Self {
            state: RwLock::new(KeystoreState {
                algorithm,
                active_kek_id: kek_id,
                keys,
                entries: BTreeMap::new(),
            }),
        })
    }

    /// Creates an in-memory keystore with an explicit master KEK (intended for deterministic tests).
    #[must_use]
    pub fn with_static_kek(
        kek_id: impl Into<String>,
        kek_bytes: [u8; DEK_LEN],
        algorithm: AeadAlgorithm,
    ) -> Self {
        let kek_id = kek_id.into();
        let mut keys = BTreeMap::new();
        keys.insert(kek_id.clone(), ZeroizingDek::from_bytes(kek_bytes));
        Self {
            state: RwLock::new(KeystoreState {
                algorithm,
                active_kek_id: kek_id,
                keys,
                entries: BTreeMap::new(),
            }),
        }
    }

    /// Creates a new keystore file atomically at `path` with `0600` permissions on Unix.
    pub fn create_file(
        path: &Path,
        initial_kek_id: impl Into<String>,
        algorithm: AeadAlgorithm,
    ) -> QuorixResult<Self> {
        let ks = Self::in_memory(initial_kek_id, algorithm)?;
        ks.save_file(path)?;
        Ok(ks)
    }

    /// Loads a keystore from a local filesystem path.
    pub fn load_file(path: &Path) -> QuorixResult<Self> {
        let bytes = fs::read(path).map_err(|err| QuorixError::Internal {
            reason: format!("failed to read keystore [{}]: {err}", path.display()),
            caused_by: None,
        })?;
        Self::from_json_bytes(&bytes)
    }

    /// Persists the keystore atomically to `path` with `0600` permissions on Unix.
    pub fn save_file(&self, path: &Path) -> QuorixResult<()> {
        let bytes = self.to_json_bytes()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| QuorixError::Internal {
                reason: format!(
                    "failed to create keystore directory [{}]: {err}",
                    parent.display()
                ),
                caused_by: None,
            })?;
        }

        let tmp_path = path.with_extension("tmp");
        let mut file = open_restricted_file(&tmp_path)?;
        file.write_all(&bytes)
            .map_err(|err| QuorixError::Internal {
                reason: format!(
                    "failed to write keystore temp file [{}]: {err}",
                    tmp_path.display()
                ),
                caused_by: None,
            })?;
        quorix_common::durability::sync_all(&file).map_err(|err| QuorixError::Internal {
            reason: format!(
                "failed to sync keystore temp file [{}]: {err}",
                tmp_path.display()
            ),
            caused_by: None,
        })?;
        drop(file);

        fs::rename(&tmp_path, path).map_err(|err| QuorixError::Internal {
            reason: format!(
                "failed to rename keystore [{}] -> [{}]: {err}",
                tmp_path.display(),
                path.display()
            ),
            caused_by: None,
        })?;
        Ok(())
    }

    /// Persists the keystore atomically through [`StorageIo`].
    pub async fn save_with_storage<S: StorageIo>(
        &self,
        storage: &S,
        dir: &Path,
        filename: &str,
    ) -> QuorixResult<()> {
        let bytes = self.to_json_bytes()?;
        let tmp_name = format!("{filename}.tmp");
        write_atomic_file(storage, dir, filename, &tmp_name, &bytes)
            .await
            .map(|_| ())
            .map_err(|err| QuorixError::Internal {
                reason: format!("failed to persist keystore via StorageIo: {err}"),
                caused_by: None,
            })
    }

    /// Loads a keystore through [`StorageIo`].
    pub async fn load_with_storage<S: StorageIo>(
        storage: &S,
        dir: &Path,
        filename: &str,
    ) -> QuorixResult<Self> {
        let bytes = read_optional_file(storage, dir, filename)
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("failed to read keystore via StorageIo: {err}"),
                caused_by: None,
            })?
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "keystore".to_owned(),
                resource_id: filename.to_owned(),
                reason: format!("keystore file [{filename}] not found"),
            })?;
        Self::from_json_bytes(&bytes)
    }

    /// Generates and activates a new master KEK while retaining previous KEKs for zero-downtime
    /// decryption and envelope rotation.
    pub fn rotate_master_key(&self, new_kek_id: impl Into<String>) -> QuorixResult<String> {
        let new_kek_id = new_kek_id.into();
        if new_kek_id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "new kek_id must not be empty".to_owned(),
            });
        }
        let new_dek = ZeroizingDek::generate()?;
        let mut guard = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.keys.insert(new_kek_id.clone(), new_dek);
        guard.active_kek_id = new_kek_id.clone();
        Ok(new_kek_id)
    }

    /// Returns the configured default AEAD algorithm.
    #[must_use]
    pub fn algorithm(&self) -> AeadAlgorithm {
        self.state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .algorithm
    }

    /// Returns all known KEK version identifiers.
    #[must_use]
    pub fn kek_ids(&self) -> Vec<String> {
        self.state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .keys
            .keys()
            .cloned()
            .collect()
    }

    /// Encrypts and stores a secret entry inside this keystore, bumping its version if it exists.
    pub fn put_secret(
        &self,
        secret_name: impl Into<String>,
        plaintext: &[u8],
        allowed_roles: SecretRoleScope,
    ) -> QuorixResult<EncryptedSecretEnvelope> {
        let secret_name = secret_name.into();
        let (algorithm, next_version) = {
            let guard = self
                .state
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let next_ver = guard
                .entries
                .get(&secret_name)
                .map_or(1, |e| e.version.saturating_add(1));
            (guard.algorithm, next_ver)
        };
        let envelope = EncryptedSecretEnvelope::encrypt(
            secret_name.clone(),
            plaintext,
            allowed_roles,
            algorithm,
            next_version,
            self,
        )?;
        let mut guard = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.entries.insert(secret_name, envelope.clone());
        Ok(envelope)
    }

    /// Retrieves a stored encrypted envelope without decrypting it.
    #[must_use]
    pub fn get_envelope(&self, secret_name: &str) -> Option<EncryptedSecretEnvelope> {
        self.state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .get(secret_name)
            .cloned()
    }

    /// Lists metadata for all stored secrets (zero plaintext).
    #[must_use]
    pub fn list_secret_metadata(&self) -> Vec<KeystoreSecretInfo> {
        self.state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .values()
            .map(KeystoreSecretInfo::from)
            .collect()
    }

    /// Removes a stored secret entry by name.
    pub fn remove_secret(&self, secret_name: &str) -> bool {
        self.state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .remove(secret_name)
            .is_some()
    }

    /// Rotates the active master KEK and re-wraps every stored entry's DEK without decrypting or
    /// re-encrypting payload ciphertexts.
    pub fn rotate_all_secrets(&self, new_kek_id: impl Into<String>) -> QuorixResult<usize> {
        let target_kek = self.rotate_master_key(new_kek_id)?;
        let snapshot: Vec<EncryptedSecretEnvelope> = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .values()
            .cloned()
            .collect();
        let mut rotated = Vec::with_capacity(snapshot.len());
        for env in &snapshot {
            rotated.push(env.rotate_kek(Some(&target_kek), self)?);
        }
        let count = rotated.len();
        let mut guard = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for env in rotated {
            guard.entries.insert(env.secret_name.clone(), env);
        }
        Ok(count)
    }

    fn to_json_bytes(&self) -> QuorixResult<Vec<u8>> {
        let guard = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let keys: BTreeMap<String, [u8; DEK_LEN]> = guard
            .keys
            .iter()
            .map(|(k, v)| (k.clone(), *v.as_bytes()))
            .collect();
        let persisted = PersistedKeystore {
            format_version: 1,
            algorithm: guard.algorithm,
            active_kek_id: guard.active_kek_id.clone(),
            keys,
            entries: guard.entries.clone(),
        };
        serde_json::to_vec_pretty(&persisted).map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize keystore: {err}"),
            caused_by: None,
        })
    }

    fn from_json_bytes(bytes: &[u8]) -> QuorixResult<Self> {
        let persisted: PersistedKeystore =
            serde_json::from_slice(bytes).map_err(|err| QuorixError::IllegalArgument {
                reason: format!("invalid keystore file format: {err}"),
            })?;
        if persisted.format_version != 1 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unsupported keystore format_version {}",
                    persisted.format_version
                ),
            });
        }
        if !persisted.keys.contains_key(&persisted.active_kek_id) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "keystore active_kek_id [{}] is missing from keys map",
                    persisted.active_kek_id
                ),
            });
        }
        let keys = persisted
            .keys
            .into_iter()
            .map(|(k, v)| (k, ZeroizingDek::from_bytes(v)))
            .collect();
        Ok(Self {
            state: RwLock::new(KeystoreState {
                algorithm: persisted.algorithm,
                active_kek_id: persisted.active_kek_id,
                keys,
                entries: persisted.entries,
            }),
        })
    }
}

impl KeyEncryptionProvider for LocalNodeKeystore {
    fn wrap_dek(&self, kek_id: &str, dek: &ZeroizingDek, aad: &[u8]) -> QuorixResult<WrappedDek> {
        let guard = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let kek = guard
            .keys
            .get(kek_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "kek".to_owned(),
                resource_id: kek_id.to_owned(),
                reason: format!("KEK [{kek_id}] not found in local keystore"),
            })?;
        let algorithm = guard.algorithm;
        let mut nonce = [0u8; NONCE_LEN];
        fill_random(&mut nonce)?;
        let ciphertext_with_tag = aead_seal(algorithm, kek.as_bytes(), nonce, aad, dek.as_bytes())?;
        Ok(WrappedDek {
            kek_id: kek_id.to_owned(),
            algorithm,
            nonce,
            ciphertext_with_tag,
        })
    }

    fn unwrap_dek(&self, wrapped: &WrappedDek, aad: &[u8]) -> QuorixResult<ZeroizingDek> {
        let guard = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let kek = guard
            .keys
            .get(&wrapped.kek_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "kek".to_owned(),
                resource_id: wrapped.kek_id.clone(),
                reason: format!("KEK [{}] not found in local keystore", wrapped.kek_id),
            })?;
        let bytes = aead_open(
            wrapped.algorithm,
            kek.as_bytes(),
            wrapped.nonce,
            aad,
            &wrapped.ciphertext_with_tag,
        )?;
        let arr: [u8; DEK_LEN] = bytes.try_into().map_err(|_| QuorixError::Forbidden {
            reason: "unwrapped DEK has invalid length".to_owned(),
        })?;
        Ok(ZeroizingDek::from_bytes(arr))
    }

    fn active_kek_id(&self) -> String {
        self.state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active_kek_id
            .clone()
    }
}

#[cfg(unix)]
fn open_restricted_file(path: &Path) -> QuorixResult<fs::File> {
    use std::os::unix::fs::OpenOptionsExt;

    fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
        .map_err(|err| QuorixError::Internal {
            reason: format!("failed to open keystore file [{}]: {err}", path.display()),
            caused_by: None,
        })
}

#[cfg(not(unix))]
fn open_restricted_file(path: &Path) -> QuorixResult<fs::File> {
    fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .map_err(|err| QuorixError::Internal {
            reason: format!("failed to open keystore file [{}]: {err}", path.display()),
            caused_by: None,
        })
}

/// Simulated external KMS provider supporting multi-KEK rotation and operation counters.
pub struct MockKmsProvider {
    inner: LocalNodeKeystore,
    wrap_count: AtomicU64,
    unwrap_count: AtomicU64,
}

impl fmt::Debug for MockKmsProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MockKmsProvider")
            .field("active_kek_id", &self.active_kek_id())
            .field("algorithm", &self.inner.algorithm())
            .field("wrap_count", &self.wrap_count())
            .field("unwrap_count", &self.unwrap_count())
            .finish()
    }
}

impl MockKmsProvider {
    /// Creates a new mock KMS provider with an initial CSPRNG master key.
    pub fn new(initial_kek_id: impl Into<String>, algorithm: AeadAlgorithm) -> QuorixResult<Self> {
        Ok(Self {
            inner: LocalNodeKeystore::in_memory(initial_kek_id, algorithm)?,
            wrap_count: AtomicU64::new(0),
            unwrap_count: AtomicU64::new(0),
        })
    }

    /// Creates a new mock KMS provider with a deterministic initial KEK.
    #[must_use]
    pub fn with_static_kek(
        kek_id: impl Into<String>,
        kek_bytes: [u8; DEK_LEN],
        algorithm: AeadAlgorithm,
    ) -> Self {
        Self {
            inner: LocalNodeKeystore::with_static_kek(kek_id, kek_bytes, algorithm),
            wrap_count: AtomicU64::new(0),
            unwrap_count: AtomicU64::new(0),
        }
    }

    /// Generates and activates a new KMS KEK version while keeping previous KEKs active for
    /// zero-downtime unwrap/rotation.
    pub fn rotate_kek(&self, new_kek_id: impl Into<String>) -> QuorixResult<String> {
        self.inner.rotate_master_key(new_kek_id)
    }

    /// Returns the number of `wrap_dek` calls served.
    #[must_use]
    pub fn wrap_count(&self) -> u64 {
        self.wrap_count.load(Ordering::Acquire)
    }

    /// Returns the number of `unwrap_dek` calls served.
    #[must_use]
    pub fn unwrap_count(&self) -> u64 {
        self.unwrap_count.load(Ordering::Acquire)
    }
}

impl KeyEncryptionProvider for MockKmsProvider {
    fn wrap_dek(&self, kek_id: &str, dek: &ZeroizingDek, aad: &[u8]) -> QuorixResult<WrappedDek> {
        self.wrap_count.fetch_add(1, Ordering::Relaxed);
        self.inner.wrap_dek(kek_id, dek, aad)
    }

    fn unwrap_dek(&self, wrapped: &WrappedDek, aad: &[u8]) -> QuorixResult<ZeroizingDek> {
        self.unwrap_count.fetch_add(1, Ordering::Relaxed);
        self.inner.unwrap_dek(wrapped, aad)
    }

    fn active_kek_id(&self) -> String {
        self.inner.active_kek_id()
    }
}
