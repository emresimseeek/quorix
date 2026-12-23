//! Test certificate authority and a blocking TLS server on the loopback address.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, DnType, ExtendedKeyUsagePurpose, IsCa,
    Issuer, KeyPair, KeyUsagePurpose, date_time_ymd,
};
use rustls::ServerConfig;
use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};
pub use rustls::{ServerConnection, StreamOwned};

/// A server certificate and the authority that signed it.
pub struct TestPki {
    ca_params: CertificateParams,
    ca_key: KeyPair,
    /// PEM of the authority.
    pub ca_pem: String,
}

/// The certificate of a test server.
pub struct ServerIdentity {
    chain: Vec<rustls::pki_types::CertificateDer<'static>>,
    key: Vec<u8>,
}

impl ServerIdentity {
    /// Server configuration with this certificate.
    #[must_use]
    pub fn server_config(&self) -> Arc<ServerConfig> {
        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let config = ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .expect("versions")
            .with_no_client_auth()
            .with_single_cert(
                self.chain.clone(),
                PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(self.key.clone())),
            )
            .expect("server config");
        Arc::new(config)
    }
}

impl TestPki {
    /// Makes a new authority.
    #[must_use]
    pub fn new() -> Self {
        let ca_key = KeyPair::generate().expect("ca key");
        let mut ca_params = CertificateParams::new(Vec::new()).expect("ca params");
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        ca_params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
        let mut dn = DistinguishedName::new();
        static NEXT: AtomicU64 = AtomicU64::new(1);
        // Every authority has its own name, so a certificate of another one is an unknown issuer.
        dn.push(
            DnType::CommonName,
            format!(
                "quorix test authority {}",
                NEXT.fetch_add(1, Ordering::SeqCst)
            ),
        );
        ca_params.distinguished_name = dn;
        let ca_pem = ca_params
            .self_signed(&ca_key)
            .expect("ca certificate")
            .pem();
        Self {
            ca_params,
            ca_key,
            ca_pem,
        }
    }

    /// Issues a server certificate for `names` (host names or addresses); `expired` makes one
    /// whose validity ended long ago.
    #[must_use]
    pub fn issue(&self, names: &[&str], expired: bool) -> ServerIdentity {
        let key = KeyPair::generate().expect("leaf key");
        let mut params =
            CertificateParams::new(names.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>())
                .expect("leaf params");
        params.is_ca = IsCa::NoCa;
        params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
        params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
        if expired {
            params.not_before = date_time_ymd(2019, 1, 1);
            params.not_after = date_time_ymd(2020, 1, 1);
        }
        let issuer = Issuer::new(self.ca_params.clone(), &self.ca_key);
        let cert = params.signed_by(&key, &issuer).expect("signed leaf");
        ServerIdentity {
            chain: vec![cert.der().clone()],
            key: key.serialize_der(),
        }
    }
}

impl Default for TestPki {
    fn default() -> Self {
        Self::new()
    }
}

/// A connection after the handshake.
pub type ServerStream = StreamOwned<ServerConnection, TcpStream>;

/// Serves TLS on `127.0.0.1` until dropped; `handler` runs once per completed handshake.
pub struct TestTlsServer {
    /// Address the server listens on.
    pub addr: SocketAddr,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl TestTlsServer {
    /// Starts the server.
    #[must_use]
    pub fn spawn<F>(identity: &ServerIdentity, handler: F) -> Self
    where
        F: Fn(&mut ServerStream) + Send + Sync + 'static,
    {
        let config = identity.server_config();
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            for tcp in listener.incoming() {
                if stop_flag.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(mut tcp) = tcp else { continue };
                let _ = tcp.set_read_timeout(Some(Duration::from_secs(10)));
                let _ = tcp.set_write_timeout(Some(Duration::from_secs(10)));
                let Ok(mut conn) = ServerConnection::new(Arc::clone(&config)) else {
                    continue;
                };
                // A refused handshake (the client does not trust us) ends here.
                while conn.is_handshaking() {
                    if conn.complete_io(&mut tcp).is_err() {
                        break;
                    }
                }
                if conn.is_handshaking() {
                    continue;
                }
                let mut stream = StreamOwned::new(conn, tcp);
                handler(&mut stream);
                stream.conn.send_close_notify();
                let _ = stream.flush();
            }
        });
        Self {
            addr,
            stop,
            thread: Some(thread),
        }
    }

    /// Starts a server that records each request and answers it with `response`.
    #[must_use]
    pub fn spawn_http(
        identity: &ServerIdentity,
        response: &'static [u8],
        seen: Arc<Mutex<Vec<String>>>,
    ) -> Self {
        Self::spawn(identity, move |stream| {
            let mut raw = Vec::new();
            let mut chunk = [0u8; 2048];
            loop {
                let Ok(n) = stream.read(&mut chunk) else {
                    return;
                };
                if n == 0 {
                    return;
                }
                raw.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&raw).into_owned();
                if let Some((head, body)) = text.split_once("\r\n\r\n") {
                    let wanted = head
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .and_then(|v| v.trim().parse::<usize>().ok())
                        })
                        .unwrap_or(0);
                    if body.len() >= wanted {
                        seen.lock().expect("lock").push(text);
                        break;
                    }
                }
            }
            let _ = stream.write_all(response);
        })
    }
}

impl Drop for TestTlsServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
