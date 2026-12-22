//! `quorix keystore` subcommand for managing local envelope-encrypted node keystores.
//!
//! Supported operations:
//! - `create`: create a new keystore file (`0600` permissions on Unix)
//! - `add`: encrypt and store a secret with role-scoped access
//! - `list`: list secret metadata only (zero plaintext printed)
//! - `remove`: remove a secret entry by name
//! - `rotate-key`: rotate the master KEK and re-wrap every DEK without re-encrypting payloads

use std::path::{Path, PathBuf};

use quorix_common::{QuorixError, QuorixResult};
use quorix_raft::{AeadAlgorithm, KeyEncryptionProvider, LocalNodeKeystore, SecretRoleScope};

/// Default keystore path when `--path` is omitted.
pub const DEFAULT_KEYSTORE_PATH: &str = "quorix.keystore";
/// Default initial KEK identifier.
pub const DEFAULT_KEK_ID: &str = "kek-v1";

/// Parsed `quorix keystore` subcommand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeystoreCommand {
    /// Create a new keystore file.
    Create {
        /// Destination keystore path.
        path: PathBuf,
        /// Initial master KEK version ID.
        kek_id: String,
        /// AEAD cipher suite (`aes-256-gcm` or `chacha20-poly1305`).
        algorithm: AeadAlgorithm,
    },
    /// Encrypt and add/update a secret entry.
    Add {
        /// Keystore path.
        path: PathBuf,
        /// Logical secret name.
        name: String,
        /// Plaintext secret value (stored encrypted, never printed).
        value: String,
        /// Allowed node roles.
        roles: SecretRoleScope,
    },
    /// List stored secret metadata (never prints plaintext).
    List {
        /// Keystore path.
        path: PathBuf,
    },
    /// Remove a secret entry.
    Remove {
        /// Keystore path.
        path: PathBuf,
        /// Logical secret name.
        name: String,
    },
    /// Rotate the active master KEK and re-wrap all stored DEKs without touching ciphertexts.
    RotateKey {
        /// Keystore path.
        path: PathBuf,
        /// Optional explicit new KEK version ID.
        new_kek_id: Option<String>,
    },
    /// Print keystore subcommand usage help.
    Help,
}

/// Returns formatted help text for `quorix keystore`.
#[must_use]
pub fn keystore_help_text() -> &'static str {
    "USAGE:\n\
       quorix keystore <SUBCOMMAND> [OPTIONS]\n\
     \n\
     SUBCOMMANDS:\n\
       create [--path <FILE>] [--kek-id <ID>] [--algorithm aes-256-gcm|chacha20-poly1305]\n\
       add <NAME> --value <SECRET> [--roles cluster_manager,data,ingest,ml] [--path <FILE>]\n\
       list [--path <FILE>]\n\
       remove <NAME> [--path <FILE>]\n\
       rotate-key [--kek-id <ID>] [--path <FILE>]\n\
       help\n"
}

/// Parses arguments following `quorix keystore`.
pub fn parse_keystore_args<I, S>(args: I) -> QuorixResult<KeystoreCommand>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut iter = args.into_iter().map(|s| s.as_ref().to_owned());
    let Some(sub) = iter.next() else {
        return Ok(KeystoreCommand::Help);
    };
    match sub.as_str() {
        "-h" | "--help" | "help" => Ok(KeystoreCommand::Help),
        "create" => {
            let mut path = PathBuf::from(DEFAULT_KEYSTORE_PATH);
            let mut kek_id = DEFAULT_KEK_ID.to_owned();
            let mut algorithm = AeadAlgorithm::Aes256Gcm;
            while let Some(arg) = iter.next() {
                match arg.as_str() {
                    "--path" | "-p" => {
                        path = PathBuf::from(next_required(&mut iter, &arg)?);
                    }
                    "--kek-id" => {
                        kek_id = next_required(&mut iter, &arg)?;
                    }
                    "--algorithm" | "--alg" => {
                        algorithm = next_required(&mut iter, &arg)?.parse()?;
                    }
                    other => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("unknown keystore create option [{other}]"),
                        });
                    }
                }
            }
            Ok(KeystoreCommand::Create {
                path,
                kek_id,
                algorithm,
            })
        }
        "add" => {
            let mut path = PathBuf::from(DEFAULT_KEYSTORE_PATH);
            let mut name: Option<String> = None;
            let mut value: Option<String> = None;
            let mut roles = SecretRoleScope::all();
            while let Some(arg) = iter.next() {
                match arg.as_str() {
                    "--path" | "-p" => {
                        path = PathBuf::from(next_required(&mut iter, &arg)?);
                    }
                    "--value" | "-v" => {
                        value = Some(next_required(&mut iter, &arg)?);
                    }
                    "--roles" => {
                        let raw = next_required(&mut iter, &arg)?;
                        roles = SecretRoleScope::from_role_names(raw.split(','))?;
                    }
                    other if other.starts_with('-') => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("unknown keystore add option [{other}]"),
                        });
                    }
                    positional if name.is_none() => {
                        name = Some(positional.to_owned());
                    }
                    other => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("unexpected keystore add argument [{other}]"),
                        });
                    }
                }
            }
            let name = name.ok_or_else(|| QuorixError::IllegalArgument {
                reason: "keystore add requires a secret <NAME>".to_owned(),
            })?;
            let value = value.ok_or_else(|| QuorixError::IllegalArgument {
                reason: "keystore add requires --value <SECRET>".to_owned(),
            })?;
            Ok(KeystoreCommand::Add {
                path,
                name,
                value,
                roles,
            })
        }
        "list" => {
            let mut path = PathBuf::from(DEFAULT_KEYSTORE_PATH);
            while let Some(arg) = iter.next() {
                match arg.as_str() {
                    "--path" | "-p" => {
                        path = PathBuf::from(next_required(&mut iter, &arg)?);
                    }
                    other => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("unknown keystore list option [{other}]"),
                        });
                    }
                }
            }
            Ok(KeystoreCommand::List { path })
        }
        "remove" | "rm" => {
            let mut path = PathBuf::from(DEFAULT_KEYSTORE_PATH);
            let mut name: Option<String> = None;
            while let Some(arg) = iter.next() {
                match arg.as_str() {
                    "--path" | "-p" => {
                        path = PathBuf::from(next_required(&mut iter, &arg)?);
                    }
                    other if other.starts_with('-') => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("unknown keystore remove option [{other}]"),
                        });
                    }
                    positional if name.is_none() => {
                        name = Some(positional.to_owned());
                    }
                    other => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("unexpected keystore remove argument [{other}]"),
                        });
                    }
                }
            }
            let name = name.ok_or_else(|| QuorixError::IllegalArgument {
                reason: "keystore remove requires a secret <NAME>".to_owned(),
            })?;
            Ok(KeystoreCommand::Remove { path, name })
        }
        "rotate-key" => {
            let mut path = PathBuf::from(DEFAULT_KEYSTORE_PATH);
            let mut new_kek_id: Option<String> = None;
            while let Some(arg) = iter.next() {
                match arg.as_str() {
                    "--path" | "-p" => {
                        path = PathBuf::from(next_required(&mut iter, &arg)?);
                    }
                    "--kek-id" => {
                        new_kek_id = Some(next_required(&mut iter, &arg)?);
                    }
                    other => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("unknown keystore rotate-key option [{other}]"),
                        });
                    }
                }
            }
            Ok(KeystoreCommand::RotateKey { path, new_kek_id })
        }
        other => Err(QuorixError::IllegalArgument {
            reason: format!(
                "unknown keystore subcommand [{other}]; run `quorix keystore help` for usage"
            ),
        }),
    }
}

/// Executes a [`KeystoreCommand`] and returns safe, non-secret human-readable output.
pub fn execute_keystore_command(cmd: KeystoreCommand) -> QuorixResult<String> {
    match cmd {
        KeystoreCommand::Help => Ok(keystore_help_text().to_owned()),
        KeystoreCommand::Create {
            path,
            kek_id,
            algorithm,
        } => {
            LocalNodeKeystore::create_file(&path, &kek_id, algorithm)?;
            Ok(format!(
                "created keystore {} (kek_id={kek_id}, algorithm={algorithm})\n",
                path.display()
            ))
        }
        KeystoreCommand::Add {
            path,
            name,
            value,
            roles,
        } => {
            let ks = LocalNodeKeystore::load_file(&path)?;
            let env = ks.put_secret(&name, value.as_bytes(), roles)?;
            ks.save_file(&path)?;
            Ok(format!(
                "stored secret [{}] (roles={}, kek_id={}, version={})\n",
                env.secret_name, env.allowed_roles, env.kek_id, env.version
            ))
        }
        KeystoreCommand::List { path } => {
            let ks = LocalNodeKeystore::load_file(&path)?;
            let entries = ks.list_secret_metadata();
            if entries.is_empty() {
                return Ok(format!(
                    "keystore {} has 0 secrets (active_kek_id={})\n",
                    path.display(),
                    ks.active_kek_id()
                ));
            }
            let mut out = String::new();
            for info in entries {
                out.push_str(&format!(
                    "{}\troles={}\talg={}\tkek_id={}\tv={}\n",
                    info.secret_name, info.allowed_roles, info.algorithm, info.kek_id, info.version
                ));
            }
            Ok(out)
        }
        KeystoreCommand::Remove { path, name } => {
            let ks = LocalNodeKeystore::load_file(&path)?;
            let removed = ks.remove_secret(&name);
            if !removed {
                return Err(QuorixError::ResourceNotFound {
                    resource_type: "secret".to_owned(),
                    resource_id: name.clone(),
                    reason: format!("secret [{name}] not found in keystore"),
                });
            }
            ks.save_file(&path)?;
            Ok(format!("removed secret [{name}]\n"))
        }
        KeystoreCommand::RotateKey { path, new_kek_id } => {
            let ks = LocalNodeKeystore::load_file(&path)?;
            let next_kek = new_kek_id.unwrap_or_else(|| next_kek_version_id(&ks));
            let count = ks.rotate_all_secrets(&next_kek)?;
            ks.save_file(&path)?;
            Ok(format!(
                "rotated master key to [{next_kek}] and re-wrapped {count} secret DEK(s)\n"
            ))
        }
    }
}

fn next_kek_version_id(ks: &LocalNodeKeystore) -> String {
    let next = ks.kek_ids().len().saturating_add(1);
    let candidate = format!("kek-v{next}");
    if !ks.kek_ids().contains(&candidate) {
        return candidate;
    }
    let mut i = next.saturating_add(1);
    loop {
        let id = format!("kek-v{i}");
        if !ks.kek_ids().contains(&id) {
            return id;
        }
        i = i.saturating_add(1);
    }
}

fn next_required(iter: &mut impl Iterator<Item = String>, flag: &str) -> QuorixResult<String> {
    iter.next().ok_or_else(|| QuorixError::IllegalArgument {
        reason: format!("option [{flag}] requires a value"),
    })
}

/// Convenience helper for checking keystore file path existence in tests/diagnostics.
#[must_use]
pub fn keystore_exists(path: &Path) -> bool {
    path.is_file()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_keystore_path(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "quorix-keystore-test-{label}-{}-{nanos}.json",
            std::process::id()
        ))
    }

    #[test]
    fn cli_create_add_list_rotate_remove_roundtrip() {
        let path = temp_keystore_path("lifecycle");
        let path_str = path.display().to_string();
        let secret_val = "sk-cli-super-secret-value-42";

        // create
        let cmd = parse_keystore_args([
            "create",
            "--path",
            &path_str,
            "--kek-id",
            "kek-v1",
            "--algorithm",
            "chacha20-poly1305",
        ])
        .expect("parse create");
        let out = execute_keystore_command(cmd).expect("execute create");
        assert!(out.contains("kek-v1"));
        assert!(keystore_exists(&path));

        // add
        let cmd = parse_keystore_args([
            "add",
            "ml.llm.api_key",
            "--value",
            secret_val,
            "--roles",
            "ml,ingest",
            "--path",
            &path_str,
        ])
        .expect("parse add");
        let out = execute_keystore_command(cmd).expect("execute add");
        assert!(!out.contains(secret_val));

        // Snapshot ciphertext before key rotation.
        let before = LocalNodeKeystore::load_file(&path)
            .expect("load before")
            .get_envelope("ml.llm.api_key")
            .expect("env before");

        // list (must never print plaintext)
        let cmd = parse_keystore_args(["list", "--path", &path_str]).expect("parse list");
        let out = execute_keystore_command(cmd).expect("execute list");
        assert!(out.contains("ml.llm.api_key"));
        assert!(out.contains("roles=ingest,ml"));
        assert!(out.contains("kek_id=kek-v1"));
        assert!(!out.contains(secret_val));

        // Raw file on disk must never contain plaintext.
        let raw_bytes = std::fs::read(&path).expect("read raw keystore");
        assert!(
            !raw_bytes
                .windows(secret_val.len())
                .any(|w| w == secret_val.as_bytes())
        );

        // rotate-key
        let cmd = parse_keystore_args(["rotate-key", "--kek-id", "kek-v2", "--path", &path_str])
            .expect("parse rotate-key");
        let out = execute_keystore_command(cmd).expect("execute rotate-key");
        assert!(out.contains("kek-v2"));

        let after_ks = LocalNodeKeystore::load_file(&path).expect("load after");
        let after = after_ks.get_envelope("ml.llm.api_key").expect("env after");
        assert_eq!(after.kek_id, "kek-v2");
        assert_eq!(after.ciphertext_with_tag, before.ciphertext_with_tag);
        assert_eq!(after.nonce, before.nonce);

        let decrypted = after
            .decrypt(quorix_raft::NodeRoleSet::ml_only(), &after_ks)
            .expect("decrypt after rotation");
        assert_eq!(decrypted.as_str().expect("utf8"), secret_val);

        // remove
        let cmd = parse_keystore_args(["remove", "ml.llm.api_key", "--path", &path_str])
            .expect("parse remove");
        let out = execute_keystore_command(cmd).expect("execute remove");
        assert!(out.contains("removed"));

        let cmd = parse_keystore_args(["list", "--path", &path_str]).expect("parse list empty");
        let out = execute_keystore_command(cmd).expect("execute list empty");
        assert!(out.contains("0 secrets"));

        let _ = std::fs::remove_file(&path);
    }
}
