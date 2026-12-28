//! Shared client side of outgoing TLS: trusted roots, certificate and host name check, blocking
//! and async connect, and bounded reads.
//!
//! The trusted roots are the store of the operating system (`SSL_CERT_FILE`, `/etc/ssl/certs` and
//! the like on Linux, also with musl and distroless images) plus optional CA files. Verification is
//! on by default. Only the modes OpenSearch has for `reindex.ssl.verification_mode` loosen it.

pub mod settings;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;

use std::io::{self, Read};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use rustls::client::WebPkiServerVerifier;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{
    CertificateError, ClientConfig, ClientConnection, DigitallySignedStruct, DistinguishedName,
    Error as TlsError, RootCertStore, SignatureScheme, StreamOwned,
};

pub use settings::{OutboundSettings, install_settings, installed_settings};

use crate::{QuorixError, QuorixResult};

/// Largest CA file that is read.
const MAX_CA_FILE_BYTES: u64 = 8 * 1024 * 1024;

/// How much of the peer certificate is checked, named like `reindex.ssl.verification_mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VerificationMode {
    /// Chain, validity period and host name (default).
    #[default]
    Full,
    /// Chain and validity period, not the host name.
    Certificate,
    /// Nothing is checked.
    None,
}

impl FromStr for VerificationMode {
    type Err = QuorixError;

    fn from_str(value: &str) -> QuorixResult<Self> {
        match value.to_ascii_lowercase().as_str() {
            "full" => Ok(Self::Full),
            "certificate" => Ok(Self::Certificate),
            "none" => Ok(Self::None),
            _ => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "could not resolve ssl client verification mode, unknown value [{value}], recognised values are [none,certificate,full]"
                ),
            }),
        }
    }
}

/// Trust settings of one outgoing client.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OutboundTlsConfig {
    /// PEM files with additional certificate authorities.
    pub certificate_authorities: Vec<PathBuf>,
    /// When set, only the listed authorities are trusted (the OpenSearch rule); otherwise they
    /// are added to the roots of the operating system.
    pub replace_system_roots: bool,
    /// Verification mode.
    pub verification_mode: VerificationMode,
}

/// A ready TLS client configuration; cheap to clone.
#[derive(Clone)]
pub struct OutboundTls {
    config: Arc<ClientConfig>,
}

impl std::fmt::Debug for OutboundTls {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OutboundTls").finish_non_exhaustive()
    }
}

fn provider() -> Arc<CryptoProvider> {
    #[allow(deprecated)]
    Arc::new(rustls::crypto::ring::default_provider())
}

fn system_roots() -> &'static RootCertStore {
    static ROOTS: OnceLock<RootCertStore> = OnceLock::new();
    ROOTS.get_or_init(|| {
        let mut store = RootCertStore::empty();
        let loaded = rustls_native_certs::load_native_certs();
        store.add_parsable_certificates(loaded.certs);
        store
    })
}

fn read_pem_file(path: &Path) -> QuorixResult<Vec<CertificateDer<'static>>> {
    let io_err = |err: io::Error| QuorixError::IllegalArgument {
        reason: format!(
            "cannot read certificate authority file [{}]: {err}",
            path.display()
        ),
    };
    let file = std::fs::File::open(path).map_err(io_err)?;
    let mut bytes = Vec::new();
    file.take(MAX_CA_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(io_err)?;
    if bytes.len() as u64 > MAX_CA_FILE_BYTES {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "certificate authority file [{}] is too large",
                path.display()
            ),
        });
    }
    parse_pem(&bytes, &path.display().to_string())
}

fn parse_pem(pem: &[u8], origin: &str) -> QuorixResult<Vec<CertificateDer<'static>>> {
    let certs = CertificateDer::pem_slice_iter(pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|err| QuorixError::IllegalArgument {
            reason: format!("invalid certificate authority [{origin}]: {err}"),
        })?;
    if certs.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: format!("certificate authority [{origin}] holds no certificate"),
        });
    }
    Ok(certs)
}

impl OutboundTls {
    /// Builds a client from `config`; a missing or broken CA file is an error.
    pub fn new(config: &OutboundTlsConfig) -> QuorixResult<Self> {
        let mut roots = if config.replace_system_roots && !config.certificate_authorities.is_empty()
        {
            RootCertStore::empty()
        } else {
            system_roots().clone()
        };
        for path in &config.certificate_authorities {
            for cert in read_pem_file(path)? {
                roots
                    .add(cert)
                    .map_err(|err| QuorixError::IllegalArgument {
                        reason: format!(
                            "invalid certificate authority in [{}]: {err}",
                            path.display()
                        ),
                    })?;
            }
        }
        Self::from_roots(roots, config.verification_mode)
    }

    /// Builds a client that trusts only the certificates of `pem`.
    pub fn from_pem(pem: &[u8], mode: VerificationMode) -> QuorixResult<Self> {
        let mut roots = RootCertStore::empty();
        for cert in parse_pem(pem, "pem")? {
            roots
                .add(cert)
                .map_err(|err| QuorixError::IllegalArgument {
                    reason: format!("invalid certificate authority: {err}"),
                })?;
        }
        Self::from_roots(roots, mode)
    }

    /// The client of the node: system roots plus the configured authorities.
    pub fn shared() -> QuorixResult<Self> {
        static SHARED: OnceLock<OutboundTls> = OnceLock::new();
        if let Some(tls) = SHARED.get() {
            return Ok(tls.clone());
        }
        let tls = Self::new(&installed_settings().tls)?;
        Ok(SHARED.get_or_init(|| tls).clone())
    }

    /// The client of reindex from remote (`reindex.ssl.*`).
    pub fn for_reindex() -> QuorixResult<Self> {
        static REINDEX: OnceLock<OutboundTls> = OnceLock::new();
        if let Some(tls) = REINDEX.get() {
            return Ok(tls.clone());
        }
        let tls = Self::new(&installed_settings().reindex_tls)?;
        Ok(REINDEX.get_or_init(|| tls).clone())
    }

    /// The client of cross-cluster search (`cluster.remote.ssl.*`).
    pub fn for_remote_clusters() -> QuorixResult<Self> {
        static REMOTE: OnceLock<OutboundTls> = OnceLock::new();
        if let Some(tls) = REMOTE.get() {
            return Ok(tls.clone());
        }
        let tls = Self::new(&installed_settings().remote_cluster_tls)?;
        Ok(REMOTE.get_or_init(|| tls).clone())
    }

    fn from_roots(roots: RootCertStore, mode: VerificationMode) -> QuorixResult<Self> {
        if roots.is_empty() && mode != VerificationMode::None {
            return Err(QuorixError::IllegalArgument {
                reason: "no trusted certificate authorities found: the system store is empty; set a certificate authority file".to_owned(),
            });
        }
        let provider = provider();
        let webpki = |roots: RootCertStore| {
            WebPkiServerVerifier::builder_with_provider(Arc::new(roots), Arc::clone(&provider))
                .build()
                .map_err(|err| QuorixError::IllegalArgument {
                    reason: format!("cannot build the certificate verifier: {err}"),
                })
        };
        let builder = ClientConfig::builder_with_provider(Arc::clone(&provider))
            .with_safe_default_protocol_versions()
            .map_err(|err| QuorixError::IllegalArgument {
                reason: format!("TLS protocol versions: {err}"),
            })?;
        let config = match mode {
            VerificationMode::Full => builder
                .dangerous()
                .with_custom_certificate_verifier(webpki(roots)?)
                .with_no_client_auth(),
            VerificationMode::Certificate => builder
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(IgnoreHostName(webpki(roots)?)))
                .with_no_client_auth(),
            VerificationMode::None => builder
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(AcceptAll(Arc::clone(&provider))))
                .with_no_client_auth(),
        };
        Ok(Self {
            config: Arc::new(config),
        })
    }

    fn server_name(host: &str) -> io::Result<ServerName<'static>> {
        let bare = host.trim_start_matches('[').trim_end_matches(']');
        ServerName::try_from(bare.to_owned()).map_err(|err| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid host name [{bare}]: {err}"),
            )
        })
    }

    /// Completes the TLS handshake on `tcp` before `deadline`; the caller sets the socket
    /// timeouts, the deadline stops a peer that sends a few bytes at a time.
    pub fn connect_blocking(
        &self,
        mut tcp: TcpStream,
        host: &str,
        deadline: Instant,
    ) -> io::Result<StreamOwned<ClientConnection, TcpStream>> {
        let mut conn = ClientConnection::new(Arc::clone(&self.config), Self::server_name(host)?)
            .map_err(io::Error::other)?;
        while conn.is_handshaking() {
            if Instant::now() >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "TLS handshake deadline exceeded",
                ));
            }
            conn.complete_io(&mut tcp)?;
        }
        Ok(StreamOwned::new(conn, tcp))
    }

    /// Completes the TLS handshake on `io`; wrap the call in a timeout.
    pub async fn connect<IO>(
        &self,
        io: IO,
        host: &str,
    ) -> io::Result<tokio_rustls::client::TlsStream<IO>>
    where
        IO: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
    {
        tokio_rustls::TlsConnector::from(Arc::clone(&self.config))
            .connect(Self::server_name(host)?, io)
            .await
    }
}

/// Chain and validity are checked, the host name is not.
#[derive(Debug)]
struct IgnoreHostName(Arc<WebPkiServerVerifier>);

impl ServerCertVerifier for IgnoreHostName {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &ServerName<'_>,
        ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, TlsError> {
        match self
            .0
            .verify_server_cert(end_entity, intermediates, server_name, ocsp_response, now)
        {
            Err(TlsError::InvalidCertificate(
                CertificateError::NotValidForName | CertificateError::NotValidForNameContext { .. },
            )) => Ok(ServerCertVerified::assertion()),
            other => other,
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        self.0.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        self.0.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.supported_verify_schemes()
    }

    fn root_hint_subjects(&self) -> Option<&[DistinguishedName]> {
        self.0.root_hint_subjects()
    }
}

/// `verification_mode: none`.
#[derive(Debug)]
struct AcceptAll(Arc<CryptoProvider>);

impl ServerCertVerifier for AcceptAll {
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
            &self.0.signature_verification_algorithms,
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
            &self.0.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

/// Whether a failed connect was refused by the certificate check (no retry will help).
#[must_use]
pub fn is_certificate_error(err: &io::Error) -> bool {
    err.get_ref().is_some_and(|inner| inner.is::<TlsError>())
}

/// Parses an X.509 DER `UTCTime` (`0x17`) or `GeneralizedTime` (`0x18`) UTC value into Unix seconds.
pub fn parse_asn1_time_utc(tag: u8, bytes: &[u8]) -> Result<i64, &'static str> {
    let s = std::str::from_utf8(bytes).map_err(|_| "non-UTF8 ASN.1 time")?;
    if !s.ends_with('Z') {
        return Err("ASN.1 time must be UTC (ending in Z)");
    }
    let digits = |start: usize, end: usize| -> Result<u32, &'static str> {
        s.get(start..end)
            .ok_or("truncated ASN.1 time")?
            .parse::<u32>()
            .map_err(|_| "invalid digit in ASN.1 time")
    };
    let (year, off) = match tag {
        // RFC 5280 §4.1.2.5.1: UTCTime YY >= 50 means 19YY, otherwise 20YY.
        0x17 if s.len() == 13 => {
            let yy = digits(0, 2)?;
            (i64::from(if yy >= 50 { 1900 + yy } else { 2000 + yy }), 2)
        }
        0x18 if s.len() == 15 => (i64::from(digits(0, 4)?), 4),
        _ => return Err("unsupported ASN.1 time encoding"),
    };
    let month = digits(off, off + 2)?;
    let day = digits(off + 2, off + 4)?;
    let hour = digits(off + 4, off + 6)?;
    let minute = digits(off + 6, off + 8)?;
    let second = digits(off + 8, off + 10)?;
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return Err("ASN.1 time field out of range");
    }
    let days = crate::dates::days_from_civil(year, month, day);
    Ok(
        days * 86_400
            + i64::from(hour) * 3_600
            + i64::from(minute) * 60
            + i64::from(second.min(59)),
    )
}

/// Reads until a newline, `limit` bytes or the end of the stream, and never more than `limit`.
/// A peer that closes without `close_notify` after data is not an error.
pub fn read_line_bounded<R: Read>(
    reader: &mut R,
    limit: usize,
    deadline: Instant,
) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut byte = [0u8; 256];
    while out.len() < limit && !out.contains(&b'\n') {
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "response deadline exceeded",
            ));
        }
        let want = byte.len().min(limit - out.len());
        match reader.read(&mut byte[..want]) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&byte[..n]),
            Err(err) if err.kind() == io::ErrorKind::UnexpectedEof && !out.is_empty() => break,
            Err(err) => return Err(err),
        }
    }
    if let Some(end) = out.iter().position(|b| *b == b'\n') {
        out.truncate(end + 1);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_mode_names_follow_opensearch() {
        assert_eq!(
            "FULL".parse::<VerificationMode>().ok(),
            Some(VerificationMode::Full)
        );
        assert_eq!(
            "certificate".parse::<VerificationMode>().ok(),
            Some(VerificationMode::Certificate)
        );
        let err = "strict"
            .parse::<VerificationMode>()
            .expect_err("unknown mode");
        assert!(
            err.to_string()
                .contains("recognised values are [none,certificate,full]")
        );
    }

    #[test]
    fn broken_authority_files_are_refused() {
        let err = OutboundTls::from_pem(b"not a certificate", VerificationMode::Full)
            .expect_err("no certificate in text");
        assert!(err.to_string().contains("holds no certificate"), "{err}");
        let missing = OutboundTlsConfig {
            certificate_authorities: vec![PathBuf::from("/nonexistent/ca.pem")],
            ..OutboundTlsConfig::default()
        };
        assert!(OutboundTls::new(&missing).is_err());
    }

    #[test]
    fn line_reader_stops_at_the_limit() {
        let mut data: &[u8] = &[b'a'; 5000];
        let line = read_line_bounded(
            &mut data,
            1024,
            Instant::now() + std::time::Duration::from_secs(5),
        )
        .expect("read");
        assert_eq!(line.len(), 1024);
    }

    #[test]
    fn asn1_time_parses_utc_and_generalized_dates() {
        assert_eq!(parse_asn1_time_utc(0x17, b"700101000000Z").unwrap(), 0);
        assert_eq!(
            parse_asn1_time_utc(0x17, b"280229123045Z").unwrap(),
            1_835_440_245
        );
        assert_eq!(
            parse_asn1_time_utc(0x18, b"20500101000000Z").unwrap(),
            2_524_608_000
        );
        assert!(parse_asn1_time_utc(0x17, b"260101000000+0000").is_err());
    }
}

#[cfg(all(test, not(miri)))]
mod tls_tests {
    use std::io::Write;
    use std::sync::Mutex;
    use std::time::Duration;

    use super::test_support::{TestPki, TestTlsServer};
    use super::*;

    fn get(tls: &OutboundTls, server: &TestTlsServer, host: &str) -> io::Result<String> {
        let tcp = TcpStream::connect(server.addr)?;
        tcp.set_read_timeout(Some(Duration::from_secs(5)))?;
        tcp.set_write_timeout(Some(Duration::from_secs(5)))?;
        let mut stream =
            tls.connect_blocking(tcp, host, Instant::now() + Duration::from_secs(5))?;
        stream.write_all(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")?;
        let line = read_line_bounded(&mut stream, 1024, Instant::now() + Duration::from_secs(5))?;
        Ok(String::from_utf8_lossy(&line).trim().to_owned())
    }

    const OK: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n";

    fn server(pki: &TestPki, names: &[&str], expired: bool) -> TestTlsServer {
        let identity = pki.issue(names, expired);
        TestTlsServer::spawn_http(&identity, OK, Arc::new(Mutex::new(Vec::new())))
    }

    #[test]
    fn trusted_authority_and_matching_name_connect() {
        let pki = TestPki::new();
        let srv = server(&pki, &["127.0.0.1"], false);
        let tls =
            OutboundTls::from_pem(pki.ca_pem.as_bytes(), VerificationMode::Full).expect("tls");
        assert_eq!(
            get(&tls, &srv, "127.0.0.1").expect("get"),
            "HTTP/1.1 200 OK"
        );
    }

    #[test]
    fn unknown_authority_is_refused() {
        let pki = TestPki::new();
        let srv = server(&pki, &["127.0.0.1"], false);
        let other = TestPki::new();
        let tls =
            OutboundTls::from_pem(other.ca_pem.as_bytes(), VerificationMode::Full).expect("tls");
        let err = get(&tls, &srv, "127.0.0.1").expect_err("untrusted");
        assert!(err.to_string().contains("UnknownIssuer"), "{err}");
    }

    #[test]
    fn wrong_host_name_is_refused_unless_mode_is_certificate() {
        let pki = TestPki::new();
        let srv = server(&pki, &["other.example"], false);
        let full =
            OutboundTls::from_pem(pki.ca_pem.as_bytes(), VerificationMode::Full).expect("tls");
        let err = get(&full, &srv, "127.0.0.1").expect_err("wrong name");
        assert!(err.to_string().contains("not valid for name"), "{err}");
        let cert_only = OutboundTls::from_pem(pki.ca_pem.as_bytes(), VerificationMode::Certificate)
            .expect("tls");
        assert_eq!(
            get(&cert_only, &srv, "127.0.0.1").expect("get"),
            "HTTP/1.1 200 OK"
        );
    }

    #[test]
    fn expired_certificate_is_refused_even_without_host_check() {
        let pki = TestPki::new();
        let srv = server(&pki, &["127.0.0.1"], true);
        for mode in [VerificationMode::Full, VerificationMode::Certificate] {
            let tls = OutboundTls::from_pem(pki.ca_pem.as_bytes(), mode).expect("tls");
            let err = get(&tls, &srv, "127.0.0.1").expect_err("expired");
            assert!(err.to_string().contains("certificate expired"), "{err}");
        }
    }

    #[test]
    fn mode_none_accepts_an_unknown_authority() {
        let pki = TestPki::new();
        let srv = server(&pki, &["other.example"], true);
        let tls = OutboundTls::from_pem(TestPki::new().ca_pem.as_bytes(), VerificationMode::None)
            .expect("tls");
        assert_eq!(
            get(&tls, &srv, "127.0.0.1").expect("get"),
            "HTTP/1.1 200 OK"
        );
    }
}
