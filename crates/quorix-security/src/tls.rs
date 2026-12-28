//! TLS 1.3 policy, pure-Rust X.509 DN/SAN allowlist matching, and atomic hot-reload
//! certificate resolvers.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use quorix_common::{QuorixError, QuorixResult};
use ring::digest::{SHA256, digest};
use rustls::RootCertStore;
use rustls::client::ResolvesClientCert;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::{ClientHello, ResolvesServerCert, WebPkiClientVerifier};
use rustls::sign::CertifiedKey;
use serde::{Deserialize, Serialize};

/// OpenSearch `plugins.security.ssl.http.clientauth_mode` setting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ClientAuthMode {
    /// Do not request a client certificate.
    #[default]
    None,
    /// Request a client certificate; verify it if presented, allow anonymous otherwise.
    Optional,
    /// Require a valid client certificate matching the configured trust store.
    Require,
}

impl ClientAuthMode {
    /// Parses a case-insensitive `clientauth_mode` value (`NONE`, `OPTIONAL`, `REQUIRE`).
    pub fn parse(value: &str) -> QuorixResult<Self> {
        match value.trim().to_ascii_uppercase().as_str() {
            "NONE" => Ok(Self::None),
            "OPTIONAL" => Ok(Self::Optional),
            "REQUIRE" => Ok(Self::Require),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid clientauth_mode [{other}]: expected NONE, OPTIONAL, or REQUIRE"
                ),
            }),
        }
    }

    /// Returns the canonical OpenSearch configuration string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::Optional => "OPTIONAL",
            Self::Require => "REQUIRE",
        }
    }
}

/// Configuration for HTTP TLS 1.3 termination (`plugins.security.ssl.http.*`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HttpTlsConfig {
    /// Enables HTTPS TLS 1.3 termination on the HTTP listener.
    pub enabled: bool,
    /// Path to PEM-encoded server certificate chain.
    pub pemcert_filepath: Option<PathBuf>,
    /// Path to PEM-encoded server private key.
    pub pemkey_filepath: Option<PathBuf>,
    /// Path to PEM-encoded trusted CA certificate(s) for client auth (`OPTIONAL`/`REQUIRE`).
    pub pemtrustedcas_filepath: Option<PathBuf>,
    /// Client certificate authentication policy.
    pub clientauth_mode: ClientAuthMode,
    /// Admin certificate DN patterns (`plugins.security.authcz.admin_dn`).
    pub admin_dn: Vec<String>,
}

impl HttpTlsConfig {
    /// Builds a strict TLS 1.3 [`rustls::ServerConfig`] backed by `resolver`.
    ///
    /// When `clientauth_mode` is `Optional` or `Require`, `pemtrustedcas_filepath` must be
    /// configured (or trusted CA PEM supplied via [`Self::build_server_config_with_ca_pem`]).
    pub fn build_server_config(
        &self,
        resolver: Arc<HotReloadCertResolver>,
    ) -> QuorixResult<rustls::ServerConfig> {
        let ca_pem = match (&self.pemtrustedcas_filepath, self.clientauth_mode) {
            (Some(path), _) => Some(std::fs::read(path).map_err(|err| {
                tls_error(format!(
                    "failed to read trusted CA file {}: {err}",
                    path.display()
                ))
            })?),
            (None, ClientAuthMode::None) => None,
            (None, mode) => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "pemtrustedcas_filepath is required when clientauth_mode is {}",
                        mode.as_str()
                    ),
                });
            }
        };
        self.build_server_config_with_ca_pem(resolver, ca_pem.as_deref())
    }

    /// Builds a strict TLS 1.3 [`rustls::ServerConfig`] using in-memory CA PEM bytes.
    pub fn build_server_config_with_ca_pem(
        &self,
        resolver: Arc<HotReloadCertResolver>,
        trusted_ca_pem: Option<&[u8]>,
    ) -> QuorixResult<rustls::ServerConfig> {
        let provider = ring_crypto_provider();
        let builder = rustls::ServerConfig::builder_with_provider(Arc::clone(&provider))
            .with_protocol_versions(&[&rustls::version::TLS13])
            .map_err(|err| tls_error(format!("failed to enable TLS 1.3 only: {err}")))?;

        let mut config = match self.clientauth_mode {
            ClientAuthMode::None => builder.with_no_client_auth().with_cert_resolver(resolver),
            ClientAuthMode::Optional => {
                let ca_pem = trusted_ca_pem.ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "trusted CA PEM is required for clientauth_mode OPTIONAL".to_owned(),
                })?;
                let roots = load_root_store_from_pem(ca_pem)?;
                let verifier =
                    WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider)
                        .allow_unauthenticated()
                        .build()
                        .map_err(|err| {
                            tls_error(format!("failed to build optional client verifier: {err}"))
                        })?;
                builder
                    .with_client_cert_verifier(verifier)
                    .with_cert_resolver(resolver)
            }
            ClientAuthMode::Require => {
                let ca_pem = trusted_ca_pem.ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "trusted CA PEM is required for clientauth_mode REQUIRE".to_owned(),
                })?;
                let roots = load_root_store_from_pem(ca_pem)?;
                let verifier =
                    WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider)
                        .build()
                        .map_err(|err| {
                            tls_error(format!("failed to build required client verifier: {err}"))
                        })?;
                builder
                    .with_client_cert_verifier(verifier)
                    .with_cert_resolver(resolver)
            }
        };

        config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
        config.max_early_data_size = 0;
        Ok(config)
    }
}

/// Exact or wildcard (`*`) DN / SAN matching pattern.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DnPattern(String);

impl DnPattern {
    /// Creates a new DN / SAN pattern, rejecting empty or whitespace-only values.
    pub fn new(pattern: impl Into<String>) -> QuorixResult<Self> {
        let raw = pattern.into();
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "DN/SAN pattern cannot be empty".to_owned(),
            });
        }
        Ok(Self(trimmed.to_owned()))
    }

    /// Returns the raw pattern string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Matches a candidate Subject DN or SAN string against this pattern.
    #[must_use]
    pub fn matches(&self, candidate: &str) -> bool {
        wildcard_match(&self.0, candidate.trim())
    }
}

impl fmt::Display for DnPattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Allowlist of X.509 Subject DN and SAN patterns (`plugins.security.nodes_dn` / `admin_dn`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeDnAllowlist {
    patterns: Vec<DnPattern>,
}

impl NodeDnAllowlist {
    /// Builds an allowlist from raw pattern strings.
    pub fn from_patterns<I, S>(patterns: I) -> QuorixResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut parsed = Vec::new();
        for p in patterns {
            parsed.push(DnPattern::new(p)?);
        }
        Ok(Self { patterns: parsed })
    }

    /// Returns the configured patterns.
    #[must_use]
    pub fn patterns(&self) -> &[DnPattern] {
        &self.patterns
    }

    /// Returns `true` when the allowlist has no patterns.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    /// Returns `true` if any pattern matches `subject` or any entry in `sans`.
    #[must_use]
    pub fn matches_subject_or_san(&self, subject: &str, sans: &[String]) -> bool {
        if self.patterns.is_empty() {
            return false;
        }
        self.patterns
            .iter()
            .any(|pat| pat.matches(subject) || sans.iter().any(|san| pat.matches(san)))
    }

    /// Parses Subject DN and SANs from an X.509 DER certificate and checks the allowlist.
    #[must_use]
    pub fn matches_der(&self, cert_der: &[u8]) -> bool {
        let Ok(info) = parse_x509_subject_and_sans(cert_der) else {
            return false;
        };
        self.matches_subject_or_san(&info.subject_dn, &info.sans)
    }
}

/// Parsed metadata extracted from an X.509 leaf certificate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCertIdentity {
    /// RFC 2253-style Subject DN string (e.g. `CN=node-1,O=Quorix`).
    pub subject_dn: String,
    /// Subject Alternative Names (`dNSName`, `iPAddress`, `URI`).
    pub sans: Vec<String>,
}

/// Diagnostic report emitted after loading or reloading a certificate bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReloadCertsReport {
    /// Reload target (`"http"` or `"transport"`).
    pub reload_type: String,
    /// Unix epoch timestamp in milliseconds when the certificate became active.
    pub reloaded_at_ms: u64,
    /// Leaf certificate Subject DN.
    pub cert_subject: String,
    /// Lowercase hex SHA-256 fingerprint of the leaf certificate DER bytes.
    pub cert_sha256_fingerprint: String,
    /// Monotonically increasing reload generation counter (starts at `1`).
    pub generation: u64,
}

#[derive(Clone)]
struct CertBundle {
    certified_key: Arc<CertifiedKey>,
    subject: String,
    sans: Vec<String>,
    sha256_fingerprint: String,
    not_after_unix_secs: i64,
    reloaded_at_ms: u64,
    generation: u64,
}

/// Atomic hot-reload certificate resolver for both TLS server and client handshakes.
///
/// Validation (PEM parsing, private key loading, and leaf-cert/key match) completes before
/// swapping the active `ArcSwap<CertBundle>`, so invalid reloads never disrupt active TLS.
pub struct HotReloadCertResolver {
    bundle: ArcSwap<CertBundle>,
    generation: AtomicU64,
    source_paths: ArcSwap<Option<(PathBuf, PathBuf)>>,
}

impl fmt::Debug for HotReloadCertResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let current = self.bundle.load();
        f.debug_struct("HotReloadCertResolver")
            .field("subject", &current.subject)
            .field("sha256_fingerprint", &current.sha256_fingerprint)
            .field("generation", &current.generation)
            .finish_non_exhaustive()
    }
}

impl HotReloadCertResolver {
    /// Creates a resolver from PEM-encoded certificate chain and private key bytes.
    pub fn from_pem(cert_pem: &[u8], key_pem: &[u8]) -> QuorixResult<Self> {
        let bundle = build_cert_bundle(cert_pem, key_pem, 1)?;
        Ok(Self {
            bundle: ArcSwap::from_pointee(bundle),
            generation: AtomicU64::new(1),
            source_paths: ArcSwap::from_pointee(None),
        })
    }

    /// Creates a resolver from already-read PEM bytes and remembers `cert_path`/`key_path` for
    /// future [`Self::reload_from_configured_files`] calls.
    pub fn from_pem_with_paths(
        cert_pem: &[u8],
        key_pem: &[u8],
        cert_path: impl AsRef<Path>,
        key_path: impl AsRef<Path>,
    ) -> QuorixResult<Self> {
        let bundle = build_cert_bundle(cert_pem, key_pem, 1)?;
        Ok(Self {
            bundle: ArcSwap::from_pointee(bundle),
            generation: AtomicU64::new(1),
            source_paths: ArcSwap::from_pointee(Some((
                cert_path.as_ref().to_path_buf(),
                key_path.as_ref().to_path_buf(),
            ))),
        })
    }

    /// Creates a resolver by reading PEM files from disk and remembering their paths for
    /// future [`Self::reload_from_configured_files`] calls.
    pub fn from_files(
        cert_path: impl AsRef<Path>,
        key_path: impl AsRef<Path>,
    ) -> QuorixResult<Self> {
        let cert_path = cert_path.as_ref().to_path_buf();
        let key_path = key_path.as_ref().to_path_buf();
        let (cert_pem, key_pem) = read_cert_key_files(&cert_path, &key_path)?;
        Self::from_pem_with_paths(&cert_pem, &key_pem, cert_path, key_path)
    }

    /// Validates and atomically swaps in a new PEM certificate chain and private key.
    pub fn reload_from_pem(
        &self,
        cert_pem: &[u8],
        key_pem: &[u8],
    ) -> QuorixResult<ReloadCertsReport> {
        let next_gen = self.generation.load(Ordering::Acquire) + 1;
        let bundle = build_cert_bundle(cert_pem, key_pem, next_gen)?;
        let report = ReloadCertsReport {
            reload_type: "http".to_owned(),
            reloaded_at_ms: bundle.reloaded_at_ms,
            cert_subject: bundle.subject.clone(),
            cert_sha256_fingerprint: bundle.sha256_fingerprint.clone(),
            generation: bundle.generation,
        };
        self.generation.store(next_gen, Ordering::Release);
        self.bundle.store(Arc::new(bundle));
        Ok(report)
    }

    /// Reads, validates, and atomically swaps in certificate/key PEM files from disk.
    pub fn reload_from_files(
        &self,
        cert_path: impl AsRef<Path>,
        key_path: impl AsRef<Path>,
    ) -> QuorixResult<ReloadCertsReport> {
        let cert_path = cert_path.as_ref().to_path_buf();
        let key_path = key_path.as_ref().to_path_buf();
        let (cert_pem, key_pem) = read_cert_key_files(&cert_path, &key_path)?;
        let report = self.reload_from_pem(&cert_pem, &key_pem)?;
        self.source_paths
            .store(Arc::new(Some((cert_path, key_path))));
        Ok(report)
    }

    /// Reloads certificate and key PEM from the last configured file paths.
    pub fn reload_from_configured_files(&self) -> QuorixResult<ReloadCertsReport> {
        let paths = self.source_paths.load_full();
        let Some((cert_path, key_path)) = paths.as_ref() else {
            return Err(QuorixError::IllegalArgument {
                reason: "no certificate file paths configured for reload".to_owned(),
            });
        };
        self.reload_from_files(cert_path, key_path)
    }

    /// Returns a [`ReloadCertsReport`] describing the currently active certificate.
    #[must_use]
    pub fn current_report(&self, reload_type: impl Into<String>) -> ReloadCertsReport {
        let current = self.bundle.load();
        ReloadCertsReport {
            reload_type: reload_type.into(),
            reloaded_at_ms: current.reloaded_at_ms,
            cert_subject: current.subject.clone(),
            cert_sha256_fingerprint: current.sha256_fingerprint.clone(),
            generation: current.generation,
        }
    }

    /// Returns the SHA-256 hex fingerprint of the active leaf certificate.
    #[must_use]
    pub fn current_fingerprint(&self) -> String {
        self.bundle.load().sha256_fingerprint.clone()
    }

    /// Returns the Subject DN string of the active leaf certificate.
    #[must_use]
    pub fn current_subject(&self) -> String {
        self.bundle.load().subject.clone()
    }

    /// Returns the SAN entries extracted from the active leaf certificate.
    #[must_use]
    pub fn current_sans(&self) -> Vec<String> {
        self.bundle.load().sans.clone()
    }

    /// Returns the active reload generation (starts at `1`).
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.bundle.load().generation
    }

    /// Returns the leaf certificate `notAfter` timestamp as Unix epoch seconds.
    #[must_use]
    pub fn not_after_unix_secs(&self) -> i64 {
        self.bundle.load().not_after_unix_secs
    }
}

impl ResolvesServerCert for HotReloadCertResolver {
    fn resolve(&self, _client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(Arc::clone(&self.bundle.load().certified_key))
    }
}

impl ResolvesClientCert for HotReloadCertResolver {
    fn resolve(
        &self,
        _root_hint_subjects: &[&[u8]],
        _sigschemes: &[rustls::SignatureScheme],
    ) -> Option<Arc<CertifiedKey>> {
        Some(Arc::clone(&self.bundle.load().certified_key))
    }

    fn has_certs(&self) -> bool {
        true
    }
}

/// Computes the lowercase hex SHA-256 fingerprint of raw DER certificate bytes.
#[must_use]
pub fn sha256_fingerprint_hex(der: &[u8]) -> String {
    let hash = digest(&SHA256, der);
    let mut out = String::with_capacity(hash.as_ref().len() * 2);
    for byte in hash.as_ref() {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Loads a [`RootCertStore`] from PEM-encoded CA certificate(s).
pub fn load_root_store_from_pem(ca_pem: &[u8]) -> QuorixResult<RootCertStore> {
    let ca_certs = CertificateDer::pem_slice_iter(ca_pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|err| tls_error(format!("invalid trusted CA PEM: {err}")))?;
    let mut roots = RootCertStore::empty();
    let (valid, invalid) = roots.add_parsable_certificates(ca_certs);
    if valid == 0 {
        return Err(tls_error(format!(
            "trusted CA PEM contained no usable certificates ({invalid} invalid)"
        )));
    }
    Ok(roots)
}

/// Maximum size accepted when reading a PEM file from disk (4 MiB).
const MAX_PEM_BYTES: u64 = 4 * 1024 * 1024;

fn read_pem_bounded(path: &Path, label: &str) -> QuorixResult<Vec<u8>> {
    use std::io::Read as _;
    let file = std::fs::File::open(path)
        .map_err(|err| tls_error(format!("failed to read {label} {}: {err}", path.display())))?;
    let mut buf = Vec::new();
    file.take(MAX_PEM_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|err| tls_error(format!("failed to read {label} {}: {err}", path.display())))?;
    if buf.len() as u64 > MAX_PEM_BYTES {
        return Err(tls_error(format!(
            "{label} {} exceeds {MAX_PEM_BYTES} bytes",
            path.display()
        )));
    }
    Ok(buf)
}

fn read_cert_key_files(cert_path: &Path, key_path: &Path) -> QuorixResult<(Vec<u8>, Vec<u8>)> {
    let cert_pem = read_pem_bounded(cert_path, "certificate file")?;
    let key_pem = read_pem_bounded(key_path, "private key file")?;
    Ok((cert_pem, key_pem))
}

fn build_cert_bundle(cert_pem: &[u8], key_pem: &[u8], generation: u64) -> QuorixResult<CertBundle> {
    let cert_chain = CertificateDer::pem_slice_iter(cert_pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|err| tls_error(format!("invalid certificate PEM: {err}")))?;
    let Some(leaf) = cert_chain.first() else {
        return Err(tls_error(
            "certificate PEM contained no CERTIFICATE sections",
        ));
    };

    let private_key = PrivateKeyDer::from_pem_slice(key_pem)
        .map_err(|err| tls_error(format!("invalid private key PEM: {err}")))?;

    let provider = ring_crypto_provider();
    let signing_key = provider
        .key_provider
        .load_private_key(private_key)
        .map_err(|err| tls_error(format!("failed to load private key: {err}")))?;

    let certified_key = CertifiedKey::new(cert_chain.clone(), signing_key);
    certified_key
        .keys_match()
        .map_err(|err| tls_error(format!("certificate and private key do not match: {err}")))?;

    let identity = parse_x509_subject_and_sans(leaf.as_ref())
        .map_err(|err| tls_error(format!("failed to parse leaf X.509 certificate: {err}")))?;
    let not_after_unix_secs = parse_x509_not_after_unix_secs(leaf.as_ref())
        .map_err(|err| tls_error(format!("failed to parse leaf X.509 validity: {err}")))?;
    let sha256_fingerprint = sha256_fingerprint_hex(leaf.as_ref());

    Ok(CertBundle {
        certified_key: Arc::new(certified_key),
        subject: identity.subject_dn,
        sans: identity.sans,
        sha256_fingerprint,
        not_after_unix_secs,
        reloaded_at_ms: unix_now_ms(),
        generation,
    })
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn tls_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Internal {
        reason: reason.into(),
        caused_by: None,
    }
}

#[allow(deprecated)] // Workspace TLS stack uses the *ring* provider (no aws-lc-rs dependency).
fn ring_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_idx: Option<usize> = None;
    let mut match_idx = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == t[ti] || p[pi].eq_ignore_ascii_case(&t[ti])) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_idx = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(si) = star_idx {
            pi = si + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

// ---------------------------------------------------------------------------
// Minimal pure-Rust ASN.1 DER X.509 parser (Subject DN + SAN extension only)
// ---------------------------------------------------------------------------

const OID_SAN: &[u8] = &[0x55, 0x1d, 0x11]; // 2.5.29.17
const OID_CN: &[u8] = &[0x55, 0x04, 0x03]; // 2.5.4.3
const OID_C: &[u8] = &[0x55, 0x04, 0x06]; // 2.5.4.6
const OID_L: &[u8] = &[0x55, 0x04, 0x07]; // 2.5.4.7
const OID_ST: &[u8] = &[0x55, 0x04, 0x08]; // 2.5.4.8
const OID_O: &[u8] = &[0x55, 0x04, 0x0a]; // 2.5.4.10
const OID_OU: &[u8] = &[0x55, 0x04, 0x0b]; // 2.5.4.11
const OID_DC: &[u8] = &[0x09, 0x92, 0x26, 0x89, 0x93, 0xf2, 0x2c, 0x64, 0x01, 0x19];

struct DerTlv<'a> {
    tag: u8,
    value: &'a [u8],
    rest: &'a [u8],
}

fn read_der_tlv(input: &[u8]) -> Result<DerTlv<'_>, &'static str> {
    let (&tag, after_tag) = input
        .split_first()
        .ok_or("unexpected EOF reading DER tag")?;
    let (&first_len, after_len0) = after_tag
        .split_first()
        .ok_or("unexpected EOF reading DER length")?;

    let (len, content_start) = if first_len & 0x80 == 0 {
        (usize::from(first_len), after_len0)
    } else {
        let count = usize::from(first_len & 0x7f);
        if count == 0 || count > std::mem::size_of::<usize>() {
            return Err("unsupported DER length encoding");
        }
        let (len_bytes, rest) = after_len0
            .split_at_checked(count)
            .ok_or("truncated DER length bytes")?;
        let mut val = 0usize;
        for &b in len_bytes {
            val = val
                .checked_shl(8)
                .and_then(|v| v.checked_add(usize::from(b)))
                .ok_or("DER length overflow")?;
        }
        (val, rest)
    };

    let (value, rest) = content_start
        .split_at_checked(len)
        .ok_or("truncated DER value")?;
    Ok(DerTlv { tag, value, rest })
}

/// Parses the leaf certificate `notAfter` validity timestamp as Unix epoch seconds.
pub fn parse_x509_not_after_unix_secs(cert_der: &[u8]) -> Result<i64, &'static str> {
    let cert = read_der_tlv(cert_der)?;
    if cert.tag != 0x30 {
        return Err("certificate is not a DER SEQUENCE");
    }
    let tbs = read_der_tlv(cert.value)?;
    if tbs.tag != 0x30 {
        return Err("tbsCertificate is not a DER SEQUENCE");
    }
    let mut cur = tbs.value;
    let first = read_der_tlv(cur)?;
    cur = if first.tag == 0xa0 {
        first.rest
    } else {
        tbs.value
    };
    // serialNumber, signature, issuer
    for _ in 0..3 {
        cur = read_der_tlv(cur)?.rest;
    }
    let validity = read_der_tlv(cur)?;
    if validity.tag != 0x30 {
        return Err("validity is not a DER SEQUENCE");
    }
    let not_before = read_der_tlv(validity.value)?;
    let not_after = read_der_tlv(not_before.rest)?;
    quorix_common::outbound_tls::parse_asn1_time_utc(not_after.tag, not_after.value)
}

/// Parses Subject DN and Subject Alternative Names from a DER-encoded X.509 certificate.
pub fn parse_x509_subject_and_sans(cert_der: &[u8]) -> Result<ParsedCertIdentity, &'static str> {
    let cert = read_der_tlv(cert_der)?;
    if cert.tag != 0x30 {
        return Err("certificate is not a DER SEQUENCE");
    }
    let tbs = read_der_tlv(cert.value)?;
    if tbs.tag != 0x30 {
        return Err("tbsCertificate is not a DER SEQUENCE");
    }

    let mut cur = tbs.value;
    // Optional explicit [0] version.
    let first = read_der_tlv(cur)?;
    cur = if first.tag == 0xa0 {
        first.rest
    } else {
        tbs.value
    };

    // serialNumber, signature, issuer, validity
    for _ in 0..4 {
        cur = read_der_tlv(cur)?.rest;
    }

    // subject
    let subject_tlv = read_der_tlv(cur)?;
    if subject_tlv.tag != 0x30 {
        return Err("subject is not a DER SEQUENCE");
    }
    let subject_dn = parse_name_dn(subject_tlv.value)?;
    cur = subject_tlv.rest;

    // subjectPublicKeyInfo
    cur = read_der_tlv(cur)?.rest;

    let mut sans = Vec::new();
    // Optional fields: issuerUniqueID [1], subjectUniqueID [2], extensions [3]
    while !cur.is_empty() {
        let field = read_der_tlv(cur)?;
        cur = field.rest;
        if field.tag == 0xa3 {
            let exts_seq = read_der_tlv(field.value)?;
            if exts_seq.tag == 0x30 {
                parse_extensions_for_san(exts_seq.value, &mut sans)?;
            }
        }
    }

    Ok(ParsedCertIdentity { subject_dn, sans })
}

fn parse_name_dn(mut name_bytes: &[u8]) -> Result<String, &'static str> {
    let mut rdns = Vec::new();
    while !name_bytes.is_empty() {
        let rdn_set = read_der_tlv(name_bytes)?;
        name_bytes = rdn_set.rest;
        if rdn_set.tag != 0x31 {
            continue;
        }
        let mut set_cur = rdn_set.value;
        while !set_cur.is_empty() {
            let atv = read_der_tlv(set_cur)?;
            set_cur = atv.rest;
            if atv.tag != 0x30 {
                continue;
            }
            let oid = read_der_tlv(atv.value)?;
            if oid.tag != 0x06 {
                continue;
            }
            let val_tlv = read_der_tlv(oid.rest)?;
            let val =
                std::str::from_utf8(val_tlv.value).map_err(|_| "non-UTF8 RDN attribute value")?;
            let attr = match oid.value {
                OID_CN => "CN",
                OID_OU => "OU",
                OID_O => "O",
                OID_L => "L",
                OID_ST => "ST",
                OID_C => "C",
                OID_DC => "DC",
                _ => continue,
            };
            rdns.push(format!("{attr}={val}"));
        }
    }
    rdns.reverse();
    Ok(rdns.join(","))
}

fn parse_extensions_for_san(mut exts: &[u8], out: &mut Vec<String>) -> Result<(), &'static str> {
    while !exts.is_empty() {
        let ext = read_der_tlv(exts)?;
        exts = ext.rest;
        if ext.tag != 0x30 {
            continue;
        }
        let oid = read_der_tlv(ext.value)?;
        if oid.tag != 0x06 || oid.value != OID_SAN {
            continue;
        }
        let mut inner = oid.rest;
        let next = read_der_tlv(inner)?;
        // Optional critical BOOLEAN.
        if next.tag == 0x01 {
            inner = next.rest;
        }
        let octet_str = read_der_tlv(inner)?;
        if octet_str.tag != 0x04 {
            return Err("SAN extension value is not an OCTET STRING");
        }
        let gen_names = read_der_tlv(octet_str.value)?;
        if gen_names.tag != 0x30 {
            return Err("SubjectAltName is not a DER SEQUENCE");
        }
        let mut cur = gen_names.value;
        while !cur.is_empty() {
            let gn = read_der_tlv(cur)?;
            cur = gn.rest;
            match gn.tag {
                // dNSName [2] or uniformResourceIdentifier [6]
                0x82 | 0x86 => {
                    if let Ok(s) = std::str::from_utf8(gn.value) {
                        out.push(s.to_owned());
                    }
                }
                // iPAddress [7]
                0x87 => match gn.value.len() {
                    4 => out.push(
                        std::net::Ipv4Addr::new(gn.value[0], gn.value[1], gn.value[2], gn.value[3])
                            .to_string(),
                    ),
                    16 => {
                        let octets: [u8; 16] =
                            gn.value.try_into().map_err(|_| "bad IPv6 length")?;
                        out.push(std::net::Ipv6Addr::from(octets).to_string());
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn client_auth_mode_round_trips() {
        assert_eq!(ClientAuthMode::parse("none").unwrap(), ClientAuthMode::None);
        assert_eq!(
            ClientAuthMode::parse("Optional").unwrap(),
            ClientAuthMode::Optional
        );
        assert_eq!(
            ClientAuthMode::parse("REQUIRE").unwrap(),
            ClientAuthMode::Require
        );
        assert!(ClientAuthMode::parse("invalid").is_err());
    }

    #[test]
    fn dn_allowlist_matches_exact_and_wildcard() {
        let allowlist = NodeDnAllowlist::from_patterns([
            "CN=node-*.quorix.local,O=Quorix",
            "*.internal.cluster",
            "127.0.0.1",
        ])
        .unwrap();

        assert!(allowlist.matches_subject_or_san("CN=node-1.quorix.local,O=Quorix", &[]));
        assert!(
            allowlist.matches_subject_or_san("CN=other", &["data-1.internal.cluster".to_owned()])
        );
        assert!(allowlist.matches_subject_or_san("CN=other", &["127.0.0.1".to_owned()]));
        assert!(
            !allowlist
                .matches_subject_or_san("CN=rogue.evil.com,O=Evil", &["rogue.evil.com".to_owned()])
        );
    }
}
