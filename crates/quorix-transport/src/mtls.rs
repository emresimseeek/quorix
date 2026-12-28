//! Mandatory node-to-node mTLS verifiers with X.509 DN/SAN allowlist enforcement
//! and atomic `ArcSwap` hot certificate reload for QUIC and TCP+TLS transports.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use quorix_common::{QuorixError, QuorixResult};
use ring::digest::{SHA256, digest};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::client::{ResolvesClientCert, WebPkiServerVerifier};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime};
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::server::{ClientHello, ResolvesServerCert, WebPkiClientVerifier};
use rustls::sign::CertifiedKey;
use rustls::{
    CertificateError, DigitallySignedStruct, Error as TlsError, RootCertStore, SignatureScheme,
};

/// Allowlist of X.509 Subject DN and SAN patterns (`plugins.security.nodes_dn`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TransportDnAllowlist {
    patterns: Vec<String>,
}

impl TransportDnAllowlist {
    /// Constructs an allowlist from exact or wildcard (`*`) DN/SAN pattern strings.
    pub fn from_patterns<I, S>(patterns: I) -> QuorixResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut out = Vec::new();
        for p in patterns {
            let s = p.into();
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: "nodes_dn allowlist pattern cannot be empty".to_owned(),
                });
            }
            out.push(trimmed.to_owned());
        }
        Ok(Self { patterns: out })
    }

    /// Returns the configured patterns.
    #[must_use]
    pub fn patterns(&self) -> &[String] {
        &self.patterns
    }

    /// Returns `true` when no patterns are configured.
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
        self.patterns.iter().any(|pat| {
            wildcard_match(pat, subject.trim())
                || sans.iter().any(|san| wildcard_match(pat, san.trim()))
        })
    }

    /// Parses Subject DN and SANs from an X.509 DER certificate and checks the allowlist.
    #[must_use]
    pub fn matches_der(&self, cert_der: &[u8]) -> bool {
        let Ok((subject, sans)) = parse_x509_subject_and_sans(cert_der) else {
            return false;
        };
        self.matches_subject_or_san(&subject, &sans)
    }
}

/// Snapshot metadata for the active transport certificate bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransportCertReport {
    /// Unix epoch timestamp in milliseconds when the certificate became active.
    pub reloaded_at_ms: u64,
    /// Leaf certificate Subject DN.
    pub cert_subject: String,
    /// Lowercase hex SHA-256 fingerprint of the leaf certificate DER bytes.
    pub cert_sha256_fingerprint: String,
    /// Monotonically increasing reload generation (starts at `1`).
    pub generation: u64,
}

struct TransportCertBundle {
    certified_key: Arc<CertifiedKey>,
    subject: String,
    sha256_fingerprint: String,
    not_after_unix_secs: i64,
    reloaded_at_ms: u64,
    generation: u64,
}

/// Atomic hot-reload certificate resolver shared across all 3 transport planes
/// (`Plane 0` Control, `Plane 1` Search, `Plane 2` Bulk).
///
/// New TLS handshakes resolve the latest swapped [`CertifiedKey`], while already-established
/// connections remain open and unaffected.
pub struct HotReloadTransportCerts {
    bundle: ArcSwap<TransportCertBundle>,
    generation: AtomicU64,
    source_paths: ArcSwap<Option<(PathBuf, PathBuf)>>,
}

impl fmt::Debug for HotReloadTransportCerts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let current = self.bundle.load();
        f.debug_struct("HotReloadTransportCerts")
            .field("subject", &current.subject)
            .field("sha256_fingerprint", &current.sha256_fingerprint)
            .field("generation", &current.generation)
            .finish_non_exhaustive()
    }
}

impl HotReloadTransportCerts {
    /// Creates a resolver from already-parsed DER certificate chain and private key.
    pub fn from_der(
        cert_chain: Vec<CertificateDer<'static>>,
        private_key: PrivateKeyDer<'static>,
    ) -> QuorixResult<Self> {
        let bundle = build_bundle_from_der(cert_chain, private_key, 1)?;
        Ok(Self {
            bundle: ArcSwap::from_pointee(bundle),
            generation: AtomicU64::new(1),
            source_paths: ArcSwap::from_pointee(None),
        })
    }

    /// Creates a resolver from PEM-encoded certificate chain and private key bytes.
    pub fn from_pem(cert_pem: &[u8], key_pem: &[u8]) -> QuorixResult<Self> {
        let bundle = build_bundle_from_pem(cert_pem, key_pem, 1)?;
        Ok(Self {
            bundle: ArcSwap::from_pointee(bundle),
            generation: AtomicU64::new(1),
            source_paths: ArcSwap::from_pointee(None),
        })
    }

    /// Creates a resolver from PEM files on disk.
    pub fn from_files(
        cert_path: impl AsRef<Path>,
        key_path: impl AsRef<Path>,
    ) -> QuorixResult<Self> {
        let cert_path = cert_path.as_ref().to_path_buf();
        let key_path = key_path.as_ref().to_path_buf();
        let cert_pem = read_pem_bounded(&cert_path, "transport cert")?;
        let key_pem = read_pem_bounded(&key_path, "transport key")?;
        let bundle = build_bundle_from_pem(&cert_pem, &key_pem, 1)?;
        Ok(Self {
            bundle: ArcSwap::from_pointee(bundle),
            generation: AtomicU64::new(1),
            source_paths: ArcSwap::from_pointee(Some((cert_path, key_path))),
        })
    }

    /// Validates and atomically swaps in a new PEM certificate chain and private key.
    pub fn reload_from_pem(
        &self,
        cert_pem: &[u8],
        key_pem: &[u8],
    ) -> QuorixResult<TransportCertReport> {
        let next_gen = self.generation.load(Ordering::Acquire) + 1;
        let bundle = build_bundle_from_pem(cert_pem, key_pem, next_gen)?;
        let report = TransportCertReport {
            reloaded_at_ms: bundle.reloaded_at_ms,
            cert_subject: bundle.subject.clone(),
            cert_sha256_fingerprint: bundle.sha256_fingerprint.clone(),
            generation: bundle.generation,
        };
        self.generation.store(next_gen, Ordering::Release);
        self.bundle.store(Arc::new(bundle));
        Ok(report)
    }

    /// Reads, validates, and atomically swaps in new PEM certificate/key files from disk.
    pub fn reload_from_files(
        &self,
        cert_path: impl AsRef<Path>,
        key_path: impl AsRef<Path>,
    ) -> QuorixResult<TransportCertReport> {
        let cert_path = cert_path.as_ref().to_path_buf();
        let key_path = key_path.as_ref().to_path_buf();
        let cert_pem = read_pem_bounded(&cert_path, "transport cert")?;
        let key_pem = read_pem_bounded(&key_path, "transport key")?;
        let report = self.reload_from_pem(&cert_pem, &key_pem)?;
        self.source_paths
            .store(Arc::new(Some((cert_path, key_path))));
        Ok(report)
    }

    /// Returns a diagnostic snapshot of the active transport certificate.
    #[must_use]
    pub fn current_report(&self) -> TransportCertReport {
        let current = self.bundle.load();
        TransportCertReport {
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

    /// Returns the Subject DN of the active leaf certificate.
    #[must_use]
    pub fn current_subject(&self) -> String {
        self.bundle.load().subject.clone()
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

impl ResolvesServerCert for HotReloadTransportCerts {
    fn resolve(&self, _client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(Arc::clone(&self.bundle.load().certified_key))
    }
}

impl ResolvesClientCert for HotReloadTransportCerts {
    fn resolve(
        &self,
        _root_hint_subjects: &[&[u8]],
        _sigschemes: &[SignatureScheme],
    ) -> Option<Arc<CertifiedKey>> {
        Some(Arc::clone(&self.bundle.load().certified_key))
    }

    fn has_certs(&self) -> bool {
        true
    }
}

/// Mandatory mTLS client certificate verifier enforcing:
/// 1. Valid CA chain via [`WebPkiClientVerifier`].
/// 2. Mandatory client certificate presentation (`client_auth_mandatory == true`).
/// 3. Subject DN or SAN matches [`TransportDnAllowlist`].
#[derive(Debug)]
pub struct AllowlistClientCertVerifier {
    inner: Arc<dyn ClientCertVerifier>,
    allowlist: TransportDnAllowlist,
}

impl AllowlistClientCertVerifier {
    /// Builds a mandatory client verifier backed by `roots`, `provider`, and `allowlist`.
    pub fn build(
        roots: Arc<RootCertStore>,
        provider: Arc<rustls::crypto::CryptoProvider>,
        allowlist: TransportDnAllowlist,
    ) -> QuorixResult<Self> {
        let inner = WebPkiClientVerifier::builder_with_provider(roots, provider)
            .build()
            .map_err(|err| mtls_error(format!("failed to build WebPki client verifier: {err}")))?;
        Ok(Self { inner, allowlist })
    }
}

impl ClientCertVerifier for AllowlistClientCertVerifier {
    fn root_hint_subjects(&self) -> &[rustls::DistinguishedName] {
        self.inner.root_hint_subjects()
    }

    fn offer_client_auth(&self) -> bool {
        true
    }

    fn client_auth_mandatory(&self) -> bool {
        true
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        now: UnixTime,
    ) -> Result<ClientCertVerified, TlsError> {
        let verified = self
            .inner
            .verify_client_cert(end_entity, intermediates, now)?;
        if !self.allowlist.matches_der(end_entity.as_ref()) {
            return Err(TlsError::InvalidCertificate(
                CertificateError::ApplicationVerificationFailure,
            ));
        }
        Ok(verified)
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        self.inner.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        self.inner.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.inner.supported_verify_schemes()
    }
}

/// Server certificate verifier of the explicit "accept any peer" mode: the certificate is not
/// checked against any trust root, only the handshake signature is verified.
#[derive(Debug)]
pub struct AcceptAnyServerCertVerifier {
    provider: Arc<rustls::crypto::CryptoProvider>,
}

impl AcceptAnyServerCertVerifier {
    /// Creates the verifier using the signature algorithms of `provider`.
    #[must_use]
    pub fn new(provider: Arc<rustls::crypto::CryptoProvider>) -> Self {
        Self { provider }
    }
}

impl ServerCertVerifier for AcceptAnyServerCertVerifier {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, TlsError> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// Server certificate verifier enforcing:
/// 1. Valid CA chain and hostname/IP via [`WebPkiServerVerifier`].
/// 2. Subject DN or SAN matches [`TransportDnAllowlist`].
#[derive(Debug)]
pub struct AllowlistServerCertVerifier {
    inner: Arc<WebPkiServerVerifier>,
    allowlist: TransportDnAllowlist,
}

impl AllowlistServerCertVerifier {
    /// Builds a server verifier backed by `roots`, `provider`, and `allowlist`.
    pub fn build(
        roots: Arc<RootCertStore>,
        provider: Arc<rustls::crypto::CryptoProvider>,
        allowlist: TransportDnAllowlist,
    ) -> QuorixResult<Self> {
        let inner = WebPkiServerVerifier::builder_with_provider(roots, provider)
            .build()
            .map_err(|err| mtls_error(format!("failed to build WebPki server verifier: {err}")))?;
        Ok(Self { inner, allowlist })
    }
}

impl ServerCertVerifier for AllowlistServerCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &ServerName<'_>,
        ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, TlsError> {
        let verified = self.inner.verify_server_cert(
            end_entity,
            intermediates,
            server_name,
            ocsp_response,
            now,
        )?;
        if !self.allowlist.matches_der(end_entity.as_ref()) {
            return Err(TlsError::InvalidCertificate(
                CertificateError::ApplicationVerificationFailure,
            ));
        }
        Ok(verified)
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        self.inner.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        self.inner.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.inner.supported_verify_schemes()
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

fn build_bundle_from_pem(
    cert_pem: &[u8],
    key_pem: &[u8],
    generation: u64,
) -> QuorixResult<TransportCertBundle> {
    let cert_chain = CertificateDer::pem_slice_iter(cert_pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|err| mtls_error(format!("invalid certificate PEM: {err}")))?;
    if cert_chain.is_empty() {
        return Err(mtls_error(
            "certificate PEM contained no CERTIFICATE sections",
        ));
    }
    let private_key = PrivateKeyDer::from_pem_slice(key_pem)
        .map_err(|err| mtls_error(format!("invalid private key PEM: {err}")))?;
    build_bundle_from_der(cert_chain, private_key, generation)
}

#[allow(deprecated)] // Workspace transport stack uses the *ring* provider.
fn build_bundle_from_der(
    cert_chain: Vec<CertificateDer<'static>>,
    private_key: PrivateKeyDer<'static>,
    generation: u64,
) -> QuorixResult<TransportCertBundle> {
    let Some(leaf) = cert_chain.first() else {
        return Err(mtls_error("certificate chain is empty"));
    };
    let provider = rustls::crypto::ring::default_provider();
    let signing_key = provider
        .key_provider
        .load_private_key(private_key)
        .map_err(|err| mtls_error(format!("failed to load private key: {err}")))?;
    let certified_key = CertifiedKey::new(cert_chain.clone(), signing_key);
    certified_key
        .keys_match()
        .map_err(|err| mtls_error(format!("certificate and private key do not match: {err}")))?;
    let (subject, _) = parse_x509_subject_and_sans(leaf.as_ref())
        .map_err(|err| mtls_error(format!("failed to parse leaf X.509 certificate: {err}")))?;
    let not_after_unix_secs = parse_x509_not_after_unix_secs(leaf.as_ref())
        .map_err(|err| mtls_error(format!("failed to parse leaf X.509 validity: {err}")))?;
    let sha256_fingerprint = sha256_fingerprint_hex(leaf.as_ref());
    let reloaded_at_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    Ok(TransportCertBundle {
        certified_key: Arc::new(certified_key),
        subject,
        sha256_fingerprint,
        not_after_unix_secs,
        reloaded_at_ms,
        generation,
    })
}

/// Maximum size accepted when reading a PEM file from disk (4 MiB).
const MAX_PEM_BYTES: u64 = 4 * 1024 * 1024;

fn read_pem_bounded(path: &Path, label: &str) -> QuorixResult<Vec<u8>> {
    use std::io::Read as _;
    let file = std::fs::File::open(path)
        .map_err(|err| mtls_error(format!("failed to read {label} {}: {err}", path.display())))?;
    let mut buf = Vec::new();
    file.take(MAX_PEM_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|err| mtls_error(format!("failed to read {label} {}: {err}", path.display())))?;
    if buf.len() as u64 > MAX_PEM_BYTES {
        return Err(mtls_error(format!(
            "{label} {} exceeds {MAX_PEM_BYTES} bytes",
            path.display()
        )));
    }
    Ok(buf)
}

fn mtls_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Internal {
        reason: reason.into(),
        caused_by: None,
    }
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

// Minimal pure-Rust ASN.1 DER X.509 parser (Subject DN + SAN extension).
const OID_SAN: &[u8] = &[0x55, 0x1d, 0x11];
const OID_CN: &[u8] = &[0x55, 0x04, 0x03];
const OID_C: &[u8] = &[0x55, 0x04, 0x06];
const OID_L: &[u8] = &[0x55, 0x04, 0x07];
const OID_ST: &[u8] = &[0x55, 0x04, 0x08];
const OID_O: &[u8] = &[0x55, 0x04, 0x0a];
const OID_OU: &[u8] = &[0x55, 0x04, 0x0b];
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

/// Subject DN of a verified certificate, the identity a node id is bound to.
pub(crate) fn certificate_subject(cert_der: &[u8]) -> Option<String> {
    parse_x509_subject_and_sans(cert_der)
        .ok()
        .map(|(subject, _)| subject)
}

fn parse_x509_not_after_unix_secs(cert_der: &[u8]) -> Result<i64, &'static str> {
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

fn parse_x509_subject_and_sans(cert_der: &[u8]) -> Result<(String, Vec<String>), &'static str> {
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
    for _ in 0..4 {
        cur = read_der_tlv(cur)?.rest;
    }
    let subject_tlv = read_der_tlv(cur)?;
    if subject_tlv.tag != 0x30 {
        return Err("subject is not a DER SEQUENCE");
    }
    let subject_dn = parse_name_dn(subject_tlv.value)?;
    cur = subject_tlv.rest;
    cur = read_der_tlv(cur)?.rest;

    let mut sans = Vec::new();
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
    Ok((subject_dn, sans))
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
                0x82 | 0x86 => {
                    if let Ok(s) = std::str::from_utf8(gn.value) {
                        out.push(s.to_owned());
                    }
                }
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
