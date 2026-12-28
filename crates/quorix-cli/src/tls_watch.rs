//! Periodic content-based TLS certificate watcher for HTTP and transport listeners.
//!
//! Kubernetes updates mounted Secrets by atomically swapping a `..data` symlink, so polling file
//! contents detects symlink rotations, atomic renames, and in-place overwrites alike. The watcher
//! initializes its baseline from the exact bytes loaded into the active resolver and passes the
//! checked bounded bytes directly to the reload callback, avoiding missed startup rotations,
//! unbounded re-reads, and torn cert/key pairs. Invalid or mismatched pairs leave the active
//! certificate untouched.

use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use quorix_common::{QuorixError, QuorixResult};
use quorix_security::ReloadCertsReport;
use tokio::task::JoinHandle;

use crate::logging::NodeLogger;

/// Default poll interval for checking mounted TLS files.
pub const CERT_POLL_INTERVAL: Duration = Duration::from_secs(30);

/// Maximum size accepted for a single PEM file during loading and hot-reload polling.
pub const MAX_PEM_BYTES: u64 = 4 * 1024 * 1024;

/// Reload callback invoked with the already-read bounded `(cert_pem, key_pem)` bytes.
pub type ReloadFn = Arc<dyn Fn(&[u8], &[u8]) -> QuorixResult<ReloadCertsReport> + Send + Sync>;

/// One listener's watched TLS files, initial loaded bytes, and reload callback.
pub struct WatchedCertFiles {
    /// Listener name for structured logs (`"http"` or `"transport"`).
    pub listener: &'static str,
    /// Certificate chain PEM path.
    pub cert_path: PathBuf,
    /// Private key PEM path.
    pub key_path: PathBuf,
    /// Optional CA bundle path; changes trigger a warning because trust roots require a restart.
    pub ca_path: Option<PathBuf>,
    /// Exact certificate PEM bytes loaded into the active resolver at startup.
    pub initial_cert: Vec<u8>,
    /// Exact private key PEM bytes loaded into the active resolver at startup.
    pub initial_key: Vec<u8>,
    /// Exact CA bundle PEM bytes loaded at startup, when configured.
    pub initial_ca: Option<Vec<u8>>,
    /// Returns the active resolver's current `(sha256_fingerprint, generation)` so reloads done
    /// outside this watcher (such as the SSL reload API) are detected even if disk reverts.
    pub active_state: Arc<dyn Fn() -> (String, u64) + Send + Sync>,
    /// Callback that validates and atomically swaps the provided `(cert_pem, key_pem)` bytes.
    pub reload: ReloadFn,
}

struct WatcherState {
    spec: WatchedCertFiles,
    last_cert: Vec<u8>,
    last_key: Vec<u8>,
    last_active: (String, u64),
    last_ca: Option<Vec<u8>>,
    warned_ca_change: bool,
}

impl WatcherState {
    fn new(spec: WatchedCertFiles) -> Self {
        let last_cert = spec.initial_cert.clone();
        let last_key = spec.initial_key.clone();
        let last_active = (spec.active_state)();
        let last_ca = spec.initial_ca.clone();
        Self {
            spec,
            last_cert,
            last_key,
            last_active,
            last_ca,
            warned_ca_change: false,
        }
    }

    fn poll_once(&mut self, logger: &NodeLogger) {
        if let Some(ca_path) = &self.spec.ca_path {
            match read_pem_bounded(ca_path) {
                Ok(ca_bytes) => {
                    if self.last_ca.as_deref() != Some(ca_bytes.as_slice()) {
                        self.last_ca = Some(ca_bytes);
                        if !self.warned_ca_change {
                            self.warned_ca_change = true;
                            logger.warn(
                                "tls",
                                "ca_bundle_changed_restart_required",
                                &[
                                    ("listener", self.spec.listener),
                                    ("path", &ca_path.display().to_string()),
                                ],
                            );
                        }
                    }
                }
                Err(err) => {
                    logger.warn(
                        "tls",
                        "ca_bundle_read_failed",
                        &[
                            ("listener", self.spec.listener),
                            ("path", &ca_path.display().to_string()),
                            ("error", &err.to_string()),
                        ],
                    );
                }
            }
        }

        let cert_bytes = match read_pem_bounded(&self.spec.cert_path) {
            Ok(bytes) => bytes,
            Err(err) => {
                logger.warn(
                    "tls",
                    "cert_reload_failed",
                    &[
                        ("listener", self.spec.listener),
                        ("path", &self.spec.cert_path.display().to_string()),
                        ("error", &err.to_string()),
                    ],
                );
                return;
            }
        };
        let key_bytes = match read_pem_bounded(&self.spec.key_path) {
            Ok(bytes) => bytes,
            Err(err) => {
                logger.warn(
                    "tls",
                    "cert_reload_failed",
                    &[
                        ("listener", self.spec.listener),
                        ("path", &self.spec.key_path.display().to_string()),
                        ("error", &err.to_string()),
                    ],
                );
                return;
            }
        };

        let current_active = (self.spec.active_state)();
        if self.last_cert == cert_bytes
            && self.last_key == key_bytes
            && self.last_active == current_active
        {
            return;
        }

        match (self.spec.reload)(&cert_bytes, &key_bytes) {
            Ok(report) => {
                self.last_cert = cert_bytes;
                self.last_key = key_bytes;
                self.last_active = (report.cert_sha256_fingerprint.clone(), report.generation);
                logger.info(
                    "tls",
                    "cert_reloaded",
                    &[
                        ("listener", self.spec.listener),
                        ("subject", &report.cert_subject),
                        ("fingerprint", &report.cert_sha256_fingerprint),
                        ("generation", &report.generation.to_string()),
                    ],
                );
            }
            Err(err) => {
                // Keep `last_cert`/`last_key` unchanged so the old certificate remains active
                // and a subsequent fix (or rollback to the prior bytes) is detected cleanly.
                logger.warn(
                    "tls",
                    "cert_reload_failed",
                    &[
                        ("listener", self.spec.listener),
                        ("error", &err.to_string()),
                    ],
                );
            }
        }
    }
}

/// Reads a PEM file from disk enforcing [`MAX_PEM_BYTES`].
pub fn read_pem_bounded(path: &Path) -> QuorixResult<Vec<u8>> {
    let file = std::fs::File::open(path).map_err(|err| QuorixError::Io {
        reason: format!("failed to open {}: {err}", path.display()),
        caused_by: None,
    })?;
    let mut buf = Vec::new();
    file.take(MAX_PEM_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|err| QuorixError::Io {
            reason: format!("failed to read {}: {err}", path.display()),
            caused_by: None,
        })?;
    if buf.len() as u64 > MAX_PEM_BYTES {
        return Err(QuorixError::IllegalArgument {
            reason: format!("PEM file {} exceeds {MAX_PEM_BYTES} bytes", path.display()),
        });
    }
    Ok(buf)
}

/// Spawns the background certificate watcher with [`CERT_POLL_INTERVAL`].
#[must_use]
pub fn spawn(targets: Vec<WatchedCertFiles>, logger: NodeLogger) -> Option<JoinHandle<()>> {
    spawn_with_interval(targets, CERT_POLL_INTERVAL, logger)
}

/// Spawns the background certificate watcher with an explicit poll interval.
#[must_use]
pub fn spawn_with_interval(
    targets: Vec<WatchedCertFiles>,
    interval_duration: Duration,
    logger: NodeLogger,
) -> Option<JoinHandle<()>> {
    if targets.is_empty() {
        return None;
    }
    Some(tokio::spawn(async move {
        let mut states: Vec<WatcherState> = targets.into_iter().map(WatcherState::new).collect();
        let mut interval = tokio::time::interval(interval_duration);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // Initial files were already loaded before binding listeners.
        interval.tick().await;
        loop {
            interval.tick().await;
            let poll_logger = logger.clone();
            states = tokio::task::spawn_blocking(move || {
                for state in &mut states {
                    state.poll_once(&poll_logger);
                }
                states
            })
            .await
            .unwrap_or_default();
            if states.is_empty() {
                break;
            }
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_security::HotReloadCertResolver;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn unique_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "quorix-tls-watch-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    fn generate_self_signed_pair(common_name: &str) -> (Vec<u8>, Vec<u8>) {
        let key_pair = rcgen::KeyPair::generate().expect("key pair");
        let params =
            rcgen::CertificateParams::new(vec![common_name.to_owned()]).expect("cert params");
        let cert = params.self_signed(&key_pair).expect("self-signed cert");
        (
            cert.pem().into_bytes(),
            key_pair.serialize_pem().into_bytes(),
        )
    }

    #[test]
    fn detects_symlink_rotation_uses_checked_bytes_and_keeps_old_cert_on_broken_file() {
        let dir = unique_dir("rotate");
        let v1_dir = dir.join("v1");
        let v2_dir = dir.join("v2");
        std::fs::create_dir_all(&v1_dir).unwrap();
        std::fs::create_dir_all(&v2_dir).unwrap();
        let tls_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/tls");
        let c1 = std::fs::read(tls_dir.join("tls.crt")).unwrap();
        let k1 = std::fs::read(tls_dir.join("tls.key")).unwrap();
        let (c2, k2) = generate_self_signed_pair("rotated.quorix.local");
        std::fs::write(v1_dir.join("tls.crt"), &c1).unwrap();
        std::fs::write(v1_dir.join("tls.key"), &k1).unwrap();
        std::fs::write(v2_dir.join("tls.crt"), &c2).unwrap();
        std::fs::write(v2_dir.join("tls.key"), &k2).unwrap();

        #[cfg(unix)]
        {
            let link = dir.join("current");
            std::os::unix::fs::symlink(&v1_dir, &link).unwrap();
            let cert_path = link.join("tls.crt");
            let key_path = link.join("tls.key");
            let resolver = Arc::new(
                HotReloadCertResolver::from_pem_with_paths(&c1, &k1, &cert_path, &key_path)
                    .unwrap(),
            );
            let initial_fp = resolver.current_fingerprint();
            let calls = Arc::new(AtomicUsize::new(0));
            let r_cb = Arc::clone(&resolver);
            let r_state = Arc::clone(&resolver);
            let calls_cb = Arc::clone(&calls);
            let mut state = WatcherState::new(WatchedCertFiles {
                listener: "http",
                cert_path: cert_path.clone(),
                key_path: key_path.clone(),
                ca_path: None,
                initial_cert: c1.clone(),
                initial_key: k1.clone(),
                initial_ca: None,
                active_state: Arc::new(move || {
                    (r_state.current_fingerprint(), r_state.generation())
                }),
                reload: Arc::new(move |cert_pem, key_pem| {
                    calls_cb.fetch_add(1, Ordering::Relaxed);
                    r_cb.reload_from_pem(cert_pem, key_pem)
                }),
            });
            let logger = NodeLogger::new("test");

            // Unchanged content must not reload.
            state.poll_once(&logger);
            assert_eq!(calls.load(Ordering::Relaxed), 0);

            // Broken cert leaves the active cert intact.
            std::fs::write(v1_dir.join("tls.crt"), b"not a pem").unwrap();
            state.poll_once(&logger);
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            assert_eq!(resolver.current_fingerprint(), initial_fp);
            assert_eq!(resolver.generation(), 1);

            // Mismatched cert/key (v2 cert with v1 key) leaves the active cert intact.
            std::fs::write(v1_dir.join("tls.crt"), &c2).unwrap();
            state.poll_once(&logger);
            assert_eq!(calls.load(Ordering::Relaxed), 2);
            assert_eq!(resolver.current_fingerprint(), initial_fp);
            assert_eq!(resolver.generation(), 1);

            // Atomic symlink swap to real second cert/key reloads with a new fingerprint.
            let next_link = dir.join("current.next");
            std::os::unix::fs::symlink(&v2_dir, &next_link).unwrap();
            std::fs::rename(&next_link, &link).unwrap();
            state.poll_once(&logger);
            assert_eq!(calls.load(Ordering::Relaxed), 3);
            assert_ne!(resolver.current_fingerprint(), initial_fp);
            assert_eq!(resolver.generation(), 2);

            // No further reload when symlink content stays unchanged.
            state.poll_once(&logger);
            assert_eq!(calls.load(Ordering::Relaxed), 3);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_rotation_between_resolver_load_and_watcher_start() {
        let dir = unique_dir("startup-race");
        let tls_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/tls");
        let c1 = std::fs::read(tls_dir.join("tls.crt")).unwrap();
        let k1 = std::fs::read(tls_dir.join("tls.key")).unwrap();
        let (c2, k2) = generate_self_signed_pair("startup-race.quorix.local");
        let cert_path = dir.join("tls.crt");
        let key_path = dir.join("tls.key");

        // Resolver loaded v1, then disk rotated to v2 before WatcherState::new ran.
        let resolver = Arc::new(
            HotReloadCertResolver::from_pem_with_paths(&c1, &k1, &cert_path, &key_path).unwrap(),
        );
        let initial_fp = resolver.current_fingerprint();
        std::fs::write(&cert_path, &c2).unwrap();
        std::fs::write(&key_path, &k2).unwrap();

        let r_cb = Arc::clone(&resolver);
        let r_state = Arc::clone(&resolver);
        let mut state = WatcherState::new(WatchedCertFiles {
            listener: "http",
            cert_path,
            key_path,
            ca_path: None,
            initial_cert: c1,
            initial_key: k1,
            initial_ca: None,
            active_state: Arc::new(move || (r_state.current_fingerprint(), r_state.generation())),
            reload: Arc::new(move |cert_pem, key_pem| r_cb.reload_from_pem(cert_pem, key_pem)),
        });
        state.poll_once(&NodeLogger::new("test"));
        assert_ne!(resolver.current_fingerprint(), initial_fp);
        assert_eq!(resolver.generation(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reloads_when_api_changed_active_cert_and_disk_holds_previous_cert() {
        let dir = unique_dir("api-override");
        let tls_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/tls");
        let c1 = std::fs::read(tls_dir.join("tls.crt")).unwrap();
        let k1 = std::fs::read(tls_dir.join("tls.key")).unwrap();
        let (c2, k2) = generate_self_signed_pair("api-loaded.quorix.local");
        let cert_path = dir.join("tls.crt");
        let key_path = dir.join("tls.key");
        std::fs::write(&cert_path, &c1).unwrap();
        std::fs::write(&key_path, &k1).unwrap();

        let resolver = Arc::new(
            HotReloadCertResolver::from_pem_with_paths(&c1, &k1, &cert_path, &key_path).unwrap(),
        );
        let fp_a = resolver.current_fingerprint();
        let r_cb = Arc::clone(&resolver);
        let r_state = Arc::clone(&resolver);
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cb = Arc::clone(&calls);
        let mut state = WatcherState::new(WatchedCertFiles {
            listener: "http",
            cert_path,
            key_path,
            ca_path: None,
            initial_cert: c1,
            initial_key: k1,
            initial_ca: None,
            active_state: Arc::new(move || (r_state.current_fingerprint(), r_state.generation())),
            reload: Arc::new(move |cert_pem, key_pem| {
                calls_cb.fetch_add(1, Ordering::Relaxed);
                r_cb.reload_from_pem(cert_pem, key_pem)
            }),
        });

        // Simulate an API reload to B while disk still holds A (or reverted back to A).
        resolver.reload_from_pem(&c2, &k2).unwrap();
        assert_ne!(resolver.current_fingerprint(), fp_a);
        assert_eq!(resolver.generation(), 2);

        let logger = NodeLogger::new("test");
        state.poll_once(&logger);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(resolver.current_fingerprint(), fp_a);
        assert_eq!(resolver.generation(), 3);

        // Once resolver and disk agree again, the next poll is a no-op.
        state.poll_once(&logger);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
