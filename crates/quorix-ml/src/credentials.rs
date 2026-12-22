//! Envelope-encrypted connector credentials compatible with `quorix-raft`'s secret envelope
//! format (`AES-256-GCM` / `ChaCha20-Poly1305`, per-secret 256-bit DEKs, 96-bit random nonces,
//! and canonical `quorix-wrap-v1` / `quorix-payload-v1` AAD).
//!
//! Implemented without a direct `quorix-ml` -> `quorix-raft` dependency edge to preserve the
//! workspace DAG enforced by `cargo xtask check-dag`.
//!
//! # Role Scope Policy
//!
//! ML connector credentials are restricted strictly to [`SecretRoleScope::ML`] and
//! [`SecretRoleScope::INGEST`] node roles. Attempting to seal or decrypt credentials with
//! unauthorized roles (such as `data`-only or `cluster_manager`-only nodes) is rejected.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use quorix_common::{QuorixError, QuorixResult};
use ring::aead::{self, Aad, LessSafeKey, Nonce, UnboundKey};
use ring::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

/// Length in bytes of a per-secret Data Encryption Key (256 bits).
pub const DEK_LEN: usize = 32;
/// Length in bytes of an AEAD nonce (96 bits).
pub const NONCE_LEN: usize = 12;
/// Length in bytes of an AEAD authentication tag (128 bits).
pub const TAG_LEN: usize = 16;

/// Allowed role mask for ML connector secrets: strictly `ml` and `ingest`.
pub const ML_CONNECTOR_ALLOWED_ROLES: SecretRoleScope =
    SecretRoleScope::ML.union(SecretRoleScope::INGEST);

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

/// Caller node role bit-flags matching `quorix_raft::liveness::NodeRoleSet`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct NodeRoleSet {
    /// OpenRaft Cluster Manager voting member.
    pub is_cluster_manager_voter: bool,
    /// Data node hosting primary/replica shards.
    pub is_data: bool,
    /// Ingest pipeline node.
    pub is_ingest: bool,
    /// Machine learning / inference node.
    pub is_ml: bool,
}

impl NodeRoleSet {
    /// Role set for a dedicated Cluster Manager voting node.
    #[must_use]
    pub const fn voter_only() -> Self {
        Self {
            is_cluster_manager_voter: true,
            is_data: false,
            is_ingest: false,
            is_ml: false,
        }
    }

    /// Role set for a dedicated ML node.
    #[must_use]
    pub const fn ml_only() -> Self {
        Self {
            is_cluster_manager_voter: false,
            is_data: false,
            is_ingest: false,
            is_ml: true,
        }
    }

    /// Role set for a dedicated ingest node.
    #[must_use]
    pub const fn ingest_only() -> Self {
        Self {
            is_cluster_manager_voter: false,
            is_data: false,
            is_ingest: true,
            is_ml: false,
        }
    }

    /// Role set for a dedicated data node.
    #[must_use]
    pub const fn data_only() -> Self {
        Self {
            is_cluster_manager_voter: false,
            is_data: true,
            is_ingest: false,
            is_ml: false,
        }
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

    /// Returns the canonical string used inside AEAD Associated Data (AAD).
    #[must_use]
    pub fn canonical_aad_string(self) -> String {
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
        names.join(",")
    }
}

impl fmt::Display for SecretRoleScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical_aad_string())
    }
}

/// Zeroizing wrapper around a 256-bit Data Encryption Key or Key Encryption Key.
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
    pub ciphertext_with_tag: Vec<u8>,
}

/// Ciphertext-only secret envelope wire-compatible with `quorix_raft::secrets::EncryptedSecretEnvelope`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncryptedSecretEnvelope {
    /// Unique logical secret identifier.
    pub secret_name: String,
    /// Node roles permitted to receive and decrypt this secret.
    pub allowed_roles: SecretRoleScope,
    /// AEAD algorithm used for payload encryption.
    pub algorithm: AeadAlgorithm,
    /// Unique 96-bit payload encryption nonce.
    pub nonce: [u8; NONCE_LEN],
    /// Encrypted secret payload bytes followed by the 16-byte AEAD authentication tag.
    pub ciphertext_with_tag: Vec<u8>,
    /// Per-secret 256-bit DEK wrapped under `kek_id`.
    pub wrapped_dek: WrappedDek,
    /// Active KEK version identifier matching `wrapped_dek.kek_id`.
    pub kek_id: String,
    /// Monotonic secret version counter.
    pub version: u64,
}

impl EncryptedSecretEnvelope {
    /// Validates structural invariants before persisting or decrypting.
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
        if self.kek_id.trim().is_empty() || self.kek_id != self.wrapped_dek.kek_id {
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

    /// Encrypts `plaintext` with a fresh 256-bit DEK and unique 96-bit nonce, then wraps the DEK.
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

    /// Authorizes `caller_roles` before unwrapping the DEK, then decrypts the payload.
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

    /// Re-wraps only the 32-byte DEK under `new_kek_id` (leaving payload nonce & ciphertext intact).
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

/// Provider abstraction for wrapping and unwrapping per-secret DEKs using master KEKs.
pub trait KeyEncryptionProvider: Send + Sync {
    /// Wraps a 256-bit DEK under `kek_id`, authenticating `aad`.
    fn wrap_dek(&self, kek_id: &str, dek: &ZeroizingDek, aad: &[u8]) -> QuorixResult<WrappedDek>;

    /// Unwraps a previously wrapped DEK, authenticating `aad`.
    fn unwrap_dek(&self, wrapped: &WrappedDek, aad: &[u8]) -> QuorixResult<ZeroizingDek>;

    /// Returns the currently active KEK identifier used for newly created or rotated secrets.
    fn active_kek_id(&self) -> String;
}

/// In-memory KMS provider supporting multi-KEK rotation and operation counters for tests.
pub struct MockKmsProvider {
    algorithm: AeadAlgorithm,
    state: RwLock<(String, BTreeMap<String, ZeroizingDek>)>,
    wrap_count: AtomicU64,
    unwrap_count: AtomicU64,
}

impl MockKmsProvider {
    /// Creates a new mock KMS provider with an initial CSPRNG master key.
    pub fn new(initial_kek_id: impl Into<String>, algorithm: AeadAlgorithm) -> QuorixResult<Self> {
        let kek_id = initial_kek_id.into();
        if kek_id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "initial kek_id must not be empty".to_owned(),
            });
        }
        let mut keys = BTreeMap::new();
        keys.insert(kek_id.clone(), ZeroizingDek::generate()?);
        Ok(Self {
            algorithm,
            state: RwLock::new((kek_id, keys)),
            wrap_count: AtomicU64::new(0),
            unwrap_count: AtomicU64::new(0),
        })
    }

    /// Generates and activates a new KMS KEK version while retaining previous KEKs for unwrap.
    pub fn rotate_kek(&self, new_kek_id: impl Into<String>) -> QuorixResult<String> {
        let kek_id = new_kek_id.into();
        let new_dek = ZeroizingDek::generate()?;
        let mut guard = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.1.insert(kek_id.clone(), new_dek);
        guard.0 = kek_id.clone();
        Ok(kek_id)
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

impl fmt::Debug for MockKmsProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MockKmsProvider")
            .field("active_kek_id", &self.active_kek_id())
            .field("algorithm", &self.algorithm)
            .field("wrap_count", &self.wrap_count())
            .field("unwrap_count", &self.unwrap_count())
            .finish()
    }
}

impl KeyEncryptionProvider for MockKmsProvider {
    fn wrap_dek(&self, kek_id: &str, dek: &ZeroizingDek, aad: &[u8]) -> QuorixResult<WrappedDek> {
        self.wrap_count.fetch_add(1, Ordering::Relaxed);
        let guard = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let kek = guard.1.get(kek_id).ok_or_else(|| QuorixError::Forbidden {
            reason: format!("unknown KEK identifier [{kek_id}]"),
        })?;
        let mut nonce = [0u8; NONCE_LEN];
        fill_random(&mut nonce)?;
        let ciphertext_with_tag =
            aead_seal(self.algorithm, kek.as_bytes(), nonce, aad, dek.as_bytes())?;
        Ok(WrappedDek {
            kek_id: kek_id.to_owned(),
            algorithm: self.algorithm,
            nonce,
            ciphertext_with_tag,
        })
    }

    fn unwrap_dek(&self, wrapped: &WrappedDek, aad: &[u8]) -> QuorixResult<ZeroizingDek> {
        self.unwrap_count.fetch_add(1, Ordering::Relaxed);
        let guard = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let kek = guard
            .1
            .get(&wrapped.kek_id)
            .ok_or_else(|| QuorixError::Forbidden {
                reason: format!("unknown KEK identifier [{}]", wrapped.kek_id),
            })?;
        let plaintext = aead_open(
            wrapped.algorithm,
            kek.as_bytes(),
            wrapped.nonce,
            aad,
            &wrapped.ciphertext_with_tag,
        )?;
        let arr: [u8; DEK_LEN] = plaintext.try_into().map_err(|_| QuorixError::Forbidden {
            reason: "unwrapped DEK length mismatch".to_owned(),
        })?;
        Ok(ZeroizingDek::from_bytes(arr))
    }

    fn active_kek_id(&self) -> String {
        self.state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .0
            .clone()
    }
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
    SystemRandom::new()
        .fill(buf)
        .map_err(|_| QuorixError::Internal {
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

/// Validates that `scope` is non-empty and grants permissions exclusively to `ml` and/or `ingest`.
pub fn validate_connector_role_scope(scope: SecretRoleScope) -> QuorixResult<()> {
    if scope.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "connector secret role scope must include ml and/or ingest".to_owned(),
        });
    }
    let disallowed = scope.bits() & !ML_CONNECTOR_ALLOWED_ROLES.bits();
    if disallowed != 0 {
        return Err(QuorixError::Forbidden {
            reason: format!(
                "connector secret role scope [{}] contains unauthorized roles; only ml,ingest are permitted",
                scope.canonical_aad_string()
            ),
        });
    }
    Ok(())
}

/// Validates that a calling node holds at least one role in `ml` or `ingest`.
pub fn validate_caller_ml_or_ingest(caller_roles: NodeRoleSet) -> QuorixResult<()> {
    if !ML_CONNECTOR_ALLOWED_ROLES.allows_node(caller_roles) {
        return Err(QuorixError::Forbidden {
            reason: "caller node roles are not authorized to access ML connector credentials; ml or ingest role is required".to_owned(),
        });
    }
    Ok(())
}

/// Plaintext credential map used only transiently when creating or updating a connector.
#[derive(Clone, Default)]
pub struct ConnectorCredentials {
    entries: BTreeMap<String, Zeroizing<String>>,
}

impl ConnectorCredentials {
    /// Creates an empty credential bundle.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces a named credential value.
    pub fn insert(&mut self, key: impl Into<String>, value: impl Into<String>) -> &mut Self {
        self.entries
            .insert(key.into(), Zeroizing::new(value.into()));
        self
    }

    /// Builder-style helper to attach a named credential value.
    #[must_use]
    pub fn with(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.insert(key, value);
        self
    }

    /// Returns `true` when no credentials are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the number of credential entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Looks up a credential value by key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries.get(key).map(|v| v.as_str())
    }

    /// Returns the ordered list of credential key names (never values).
    #[must_use]
    pub fn keys(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }

    /// Encrypts all credentials into an [`EncryptedCredentialStore`] using envelope encryption.
    pub fn seal(
        &self,
        connector_id: &str,
        allowed_roles: SecretRoleScope,
        algorithm: AeadAlgorithm,
        version: u64,
        kms: &dyn KeyEncryptionProvider,
    ) -> QuorixResult<EncryptedCredentialStore> {
        if connector_id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "connector_id must not be empty when sealing credentials".to_owned(),
            });
        }
        validate_connector_role_scope(allowed_roles)?;

        let mut envelopes = BTreeMap::new();
        for (cred_key, secret_val) in &self.entries {
            if cred_key.trim().is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: "credential key must not be empty".to_owned(),
                });
            }
            let secret_name = credential_secret_name(connector_id, cred_key);
            let env = EncryptedSecretEnvelope::encrypt(
                secret_name,
                secret_val.as_bytes(),
                allowed_roles,
                algorithm,
                version,
                kms,
            )?;
            envelopes.insert(cred_key.clone(), env);
        }

        Ok(EncryptedCredentialStore { envelopes })
    }
}

impl fmt::Debug for ConnectorCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut map = f.debug_map();
        for key in self.entries.keys() {
            map.entry(key, &"[REDACTED]");
        }
        map.finish()
    }
}

/// Ciphertext-only store of connector credentials backed by [`EncryptedSecretEnvelope`].
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncryptedCredentialStore {
    envelopes: BTreeMap<String, EncryptedSecretEnvelope>,
}

impl EncryptedCredentialStore {
    /// Creates an empty encrypted credential store.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Returns `true` when no credential envelopes are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.envelopes.is_empty()
    }

    /// Returns the number of stored credential envelopes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.envelopes.len()
    }

    /// Returns the ordered list of credential key names (never secret values).
    #[must_use]
    pub fn key_names(&self) -> Vec<String> {
        self.envelopes.keys().cloned().collect()
    }

    /// Returns the redacted metadata map (`key -> secret_name/version/kek_id/roles`).
    #[must_use]
    pub fn metadata_view(&self) -> BTreeMap<String, CredentialMetadataView> {
        self.envelopes
            .iter()
            .map(|(k, env)| {
                (
                    k.clone(),
                    CredentialMetadataView {
                        secret_name: env.secret_name.clone(),
                        allowed_roles: env.allowed_roles.canonical_aad_string(),
                        algorithm: env.algorithm.as_str().to_owned(),
                        kek_id: env.kek_id.clone(),
                        version: env.version,
                        redacted: true,
                    },
                )
            })
            .collect()
    }

    /// Returns a read-only reference to the underlying envelope for `key`.
    #[must_use]
    pub fn envelope(&self, key: &str) -> Option<&EncryptedSecretEnvelope> {
        self.envelopes.get(key)
    }

    /// Validates all stored envelopes against the ML connector role-scope invariant.
    pub fn validate(&self) -> QuorixResult<()> {
        for (key, env) in &self.envelopes {
            env.validate()?;
            validate_connector_role_scope(env.allowed_roles).map_err(|err| {
                QuorixError::Forbidden {
                    reason: format!("credential [{key}] violates role policy: {err}"),
                }
            })?;
        }
        Ok(())
    }

    /// Decrypts all stored credentials for an authorized `ml` / `ingest` caller into zeroizing
    /// memory buffers.
    pub fn decrypt_all(
        &self,
        caller_roles: NodeRoleSet,
        kms: &dyn KeyEncryptionProvider,
    ) -> QuorixResult<ConnectorCredentials> {
        if self.envelopes.is_empty() {
            return Ok(ConnectorCredentials::new());
        }
        validate_caller_ml_or_ingest(caller_roles)?;

        let mut out = ConnectorCredentials::new();
        for (key, env) in &self.envelopes {
            validate_connector_role_scope(env.allowed_roles)?;
            let plaintext: ZeroizingSecret = env.decrypt(caller_roles, kms)?;
            let as_str = plaintext.as_str()?;
            out.insert(key.clone(), as_str);
        }
        Ok(out)
    }

    /// Re-wraps every stored DEK under `new_kek_id` (or `kms.active_kek_id()`) without decrypting
    /// or re-encrypting the secret payloads.
    pub fn rotate_kek(
        &self,
        new_kek_id: Option<&str>,
        kms: &dyn KeyEncryptionProvider,
    ) -> QuorixResult<Self> {
        let mut rotated = BTreeMap::new();
        for (key, env) in &self.envelopes {
            rotated.insert(key.clone(), env.rotate_kek(new_kek_id, kms)?);
        }
        Ok(Self { envelopes: rotated })
    }
}

impl fmt::Debug for EncryptedCredentialStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut map = f.debug_map();
        for (key, env) in &self.envelopes {
            map.entry(
                key,
                &format_args!(
                    "EncryptedEnvelope(kek={}, v={}, roles={}, [REDACTED])",
                    env.kek_id, env.version, env.allowed_roles
                ),
            );
        }
        map.finish()
    }
}

/// Non-secret metadata view returned in serialized connector `GET` responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CredentialMetadataView {
    /// Logical secret identifier.
    pub secret_name: String,
    /// Canonical comma-separated authorized roles (e.g. `"ingest,ml"`).
    pub allowed_roles: String,
    /// AEAD algorithm used for payload encryption.
    pub algorithm: String,
    /// Active KEK identifier wrapping the DEK.
    pub kek_id: String,
    /// Secret version counter.
    pub version: u64,
    /// Always `true`; plaintext values are never exposed.
    pub redacted: bool,
}

/// Builds the canonical secret name for a connector credential entry.
#[must_use]
pub fn credential_secret_name(connector_id: &str, cred_key: &str) -> String {
    format!("ml.connector.{connector_id}.credential.{cred_key}")
}
