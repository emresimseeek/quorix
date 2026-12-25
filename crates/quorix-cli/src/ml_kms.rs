//! Node-side KMS adapter connecting `quorix-raft`'s `LocalNodeKeystore` to
//! `quorix-ml`'s envelope-encryption [`KeyEncryptionProvider`] trait.
//!
//! Key loading precedence:
//! 1. Explicit keystore file (`plugins.ml_commons.keystore_path` or `QUORIX_ML_KEYSTORE_PATH`).
//! 2. Explicit master key env var (`QUORIX_ML_MASTER_KEY`, 32 bytes base64 or hex; optional
//!    `QUORIX_ML_MASTER_KEY_ID`, default `kek-v1`).
//! 3. Standalone nodes only: `<state_dir>/ml.keystore` (`0600` on Unix), loaded if present or
//!    created lazily on the first connector credential write.
//! 4. Clustered nodes without an explicit shared keystore/key: returns `None`, so creating a
//!    connector with credentials fails closed instead of storing plaintext or diverging keys.

#![deny(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use quorix_common::{QuorixError, QuorixResult};
use quorix_plugins::quorix_ml::{
    AeadAlgorithm as MlAlg, KeyEncryptionProvider as MlKms, NodeRoleSet as MlNodeRoleSet,
    WrappedDek as MlWrappedDek, ZeroizingDek as MlZeroizingDek,
};
use quorix_raft::{
    AeadAlgorithm as RaftAlg, KeyEncryptionProvider as RaftKms, LocalNodeKeystore,
    WrappedDek as RaftWrappedDek, ZeroizingDek as RaftZeroizingDek,
};
use zeroize::Zeroizing;

/// Default filename for standalone node ML connector encryption keys under `state_dir`.
pub const STANDALONE_ML_KEYSTORE_NAME: &str = "ml.keystore";
const DEFAULT_MASTER_KEK_ID: &str = "kek-v1";

/// Builds [`MlNodeRoleSet`] from `node.roles` strings in `NodeConfig`.
#[must_use]
pub fn ml_node_roles_from_config(roles: &[String]) -> MlNodeRoleSet {
    let mut out = MlNodeRoleSet::default();
    for role in roles {
        match role.trim().to_ascii_lowercase().as_str() {
            "cluster_manager" | "master" => out.is_cluster_manager_voter = true,
            "data" => out.is_data = true,
            "ingest" => out.is_ingest = true,
            "ml" => out.is_ml = true,
            _ => {}
        }
    }
    out
}

/// A key provider and where its key comes from.
pub struct LoadedMlKms {
    /// Wraps and unwraps the keys of connector credentials.
    pub kms: Arc<dyn MlKms>,
    /// The key file of a standalone node, when that is the source of the key and the file does not
    /// exist yet. `None` for a key from the settings or the environment.
    pub missing_file: Option<PathBuf>,
}

impl LoadedMlKms {
    fn ready(kms: impl MlKms + 'static) -> Self {
        Self {
            kms: Arc::new(kms),
            missing_file: None,
        }
    }
}

/// Loads the ML connector KMS provider according to node configuration and mode.
pub fn load_ml_kms(
    explicit_keystore_path: Option<&Path>,
    state_dir: &Path,
    is_clustered: bool,
) -> QuorixResult<Option<LoadedMlKms>> {
    let env_keystore = std::env::var_os("QUORIX_ML_KEYSTORE_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let keystore_path = explicit_keystore_path.or(env_keystore.as_deref());
    if let Some(path) = keystore_path {
        let ks = LocalNodeKeystore::load_file(path)?;
        return Ok(Some(LoadedMlKms::ready(RaftKeystoreMlKms(Arc::new(ks)))));
    }

    if let Ok(raw_key) = std::env::var("QUORIX_ML_MASTER_KEY") {
        let raw_key = Zeroizing::new(raw_key);
        let trimmed = raw_key.trim();
        if !trimmed.is_empty() {
            let key_bytes = Zeroizing::new(decode_32_byte_key(trimmed)?);
            let kek_id = std::env::var("QUORIX_ML_MASTER_KEY_ID")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| DEFAULT_MASTER_KEK_ID.to_owned());
            let ks = LocalNodeKeystore::with_static_kek(kek_id, *key_bytes, RaftAlg::Aes256Gcm);
            return Ok(Some(LoadedMlKms::ready(RaftKeystoreMlKms(Arc::new(ks)))));
        }
    }

    if !is_clustered {
        let path = state_dir.join(STANDALONE_ML_KEYSTORE_NAME);
        if path.exists() {
            let ks = LocalNodeKeystore::load_file(&path)?;
            return Ok(Some(LoadedMlKms::ready(RaftKeystoreMlKms(Arc::new(ks)))));
        }
        return Ok(Some(LoadedMlKms {
            missing_file: Some(path.clone()),
            kms: Arc::new(LazyFileKeystoreMlKms {
                path,
                loaded: Mutex::new(None),
            }),
        }));
    }

    Ok(None)
}

struct RaftKeystoreMlKms(Arc<LocalNodeKeystore>);

impl MlKms for RaftKeystoreMlKms {
    fn wrap_dek(
        &self,
        kek_id: &str,
        dek: &MlZeroizingDek,
        aad: &[u8],
    ) -> QuorixResult<MlWrappedDek> {
        let r_dek = RaftZeroizingDek::from_bytes(*dek.as_bytes());
        let wrapped = self.0.wrap_dek(kek_id, &r_dek, aad)?;
        Ok(to_ml_wrapped(wrapped))
    }

    fn unwrap_dek(&self, wrapped: &MlWrappedDek, aad: &[u8]) -> QuorixResult<MlZeroizingDek> {
        let r_wrapped = to_raft_wrapped(wrapped);
        let dek = self.0.unwrap_dek(&r_wrapped, aad)?;
        Ok(MlZeroizingDek::from_bytes(*dek.as_bytes()))
    }

    fn active_kek_id(&self) -> String {
        self.0.active_kek_id()
    }
}

struct LazyFileKeystoreMlKms {
    path: PathBuf,
    loaded: Mutex<Option<Arc<LocalNodeKeystore>>>,
}

impl LazyFileKeystoreMlKms {
    fn get_or_init(&self, create_if_missing: bool) -> QuorixResult<Arc<LocalNodeKeystore>> {
        let mut guard = self.loaded.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(ref ks) = *guard {
            return Ok(Arc::clone(ks));
        }
        let ks = if self.path.exists() {
            LocalNodeKeystore::load_file(&self.path)?
        } else if create_if_missing {
            LocalNodeKeystore::create_file(&self.path, DEFAULT_MASTER_KEK_ID, RaftAlg::Aes256Gcm)?
        } else {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "ML keystore [{}] does not exist; cannot decrypt connector credentials",
                    self.path.display()
                ),
            });
        };
        let ks = Arc::new(ks);
        *guard = Some(Arc::clone(&ks));
        Ok(ks)
    }
}

impl MlKms for LazyFileKeystoreMlKms {
    fn wrap_dek(
        &self,
        kek_id: &str,
        dek: &MlZeroizingDek,
        aad: &[u8],
    ) -> QuorixResult<MlWrappedDek> {
        let ks = self.get_or_init(true)?;
        let r_dek = RaftZeroizingDek::from_bytes(*dek.as_bytes());
        let wrapped = ks.wrap_dek(kek_id, &r_dek, aad)?;
        Ok(to_ml_wrapped(wrapped))
    }

    fn unwrap_dek(&self, wrapped: &MlWrappedDek, aad: &[u8]) -> QuorixResult<MlZeroizingDek> {
        let ks = self.get_or_init(false)?;
        let r_wrapped = to_raft_wrapped(wrapped);
        let dek = ks.unwrap_dek(&r_wrapped, aad)?;
        Ok(MlZeroizingDek::from_bytes(*dek.as_bytes()))
    }

    fn active_kek_id(&self) -> String {
        self.get_or_init(true)
            .map(|ks| ks.active_kek_id())
            .unwrap_or_else(|_| DEFAULT_MASTER_KEK_ID.to_owned())
    }
}

fn to_ml_wrapped(w: RaftWrappedDek) -> MlWrappedDek {
    MlWrappedDek {
        kek_id: w.kek_id,
        algorithm: match w.algorithm {
            RaftAlg::Aes256Gcm => MlAlg::Aes256Gcm,
            RaftAlg::ChaCha20Poly1305 => MlAlg::ChaCha20Poly1305,
        },
        nonce: w.nonce,
        ciphertext_with_tag: w.ciphertext_with_tag,
    }
}

fn to_raft_wrapped(w: &MlWrappedDek) -> RaftWrappedDek {
    RaftWrappedDek {
        kek_id: w.kek_id.clone(),
        algorithm: match w.algorithm {
            MlAlg::Aes256Gcm => RaftAlg::Aes256Gcm,
            MlAlg::ChaCha20Poly1305 => RaftAlg::ChaCha20Poly1305,
        },
        nonce: w.nonce,
        ciphertext_with_tag: w.ciphertext_with_tag.clone(),
    }
}

fn decode_32_byte_key(text: &str) -> QuorixResult<[u8; 32]> {
    let bytes = if text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit()) {
        decode_hex(text)?
    } else {
        decode_base64(text)?
    };
    bytes
        .try_into()
        .map_err(|v: Vec<u8>| QuorixError::IllegalArgument {
            reason: format!(
                "QUORIX_ML_MASTER_KEY must decode to exactly 32 bytes (got {})",
                v.len()
            ),
        })
}

fn decode_hex(s: &str) -> QuorixResult<Vec<u8>> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    for pair in b.as_chunks::<2>().0 {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> QuorixResult<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(QuorixError::IllegalArgument {
            reason: "invalid hex character in QUORIX_ML_MASTER_KEY".to_owned(),
        }),
    }
}

fn decode_base64(s: &str) -> QuorixResult<Vec<u8>> {
    let clean: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return Err(QuorixError::IllegalArgument {
            reason: "QUORIX_ML_MASTER_KEY is neither 64-char hex nor valid base64".to_owned(),
        });
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.as_chunks::<4>().0 {
        let v0 = b64_val(chunk[0])?;
        let v1 = b64_val(chunk[1])?;
        let p2 = chunk[2] == b'=';
        let p3 = chunk[3] == b'=';
        let v2 = if p2 { 0 } else { b64_val(chunk[2])? };
        let v3 = if p3 { 0 } else { b64_val(chunk[3])? };
        if p2 && !p3 {
            return Err(QuorixError::IllegalArgument {
                reason: "invalid base64 padding in QUORIX_ML_MASTER_KEY".to_owned(),
            });
        }
        out.push((v0 << 2) | (v1 >> 4));
        if !p2 {
            out.push((v1 << 4) | (v2 >> 2));
        }
        if !p3 {
            out.push((v2 << 6) | v3);
        }
    }
    Ok(out)
}

fn b64_val(b: u8) -> QuorixResult<u8> {
    match b {
        b'A'..=b'Z' => Ok(b - b'A'),
        b'a'..=b'z' => Ok(b - b'a' + 26),
        b'0'..=b'9' => Ok(b - b'0' + 52),
        b'+' | b'-' => Ok(62),
        b'/' | b'_' => Ok(63),
        _ => Err(QuorixError::IllegalArgument {
            reason: "invalid base64 character in QUORIX_ML_MASTER_KEY".to_owned(),
        }),
    }
}
