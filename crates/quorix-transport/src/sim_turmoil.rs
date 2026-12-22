//! Deterministic `turmoil` simulated-socket adapter for framed transport exchanges.
//!
//! [`TurmoilSimLink`] sends and receives canonical 24-byte-header [`TransportFrame`] messages
//! over [`turmoil::net::UdpSocket`] inside a single-threaded `turmoil::Builder` simulation.
//! Combine it with `turmoil::Builder::rng_seed`, `Sim::partition` / `Sim::partition_oneway`,
//! `Sim::repair_oneway`, and `Sim::set_link_fail_rate` to drive Tier-1 deterministic DST suites.

use std::net::SocketAddr;

use quorix_common::{QuorixError, QuorixResult};

use crate::wire::{TransportFrame, decode_frame, encode_frame};

/// Maximum UDP payload size accepted by the simulated link.
pub const TURMOIL_MAX_UDP_FRAME_BYTES: usize = 65_507;

/// Framed UDP link over [`turmoil::net::UdpSocket`] carrying 24-byte wire-header frames.
pub struct TurmoilSimLink {
    socket: turmoil::net::UdpSocket,
    peer: SocketAddr,
}

impl std::fmt::Debug for TurmoilSimLink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TurmoilSimLink")
            .field("local_addr", &self.socket.local_addr().ok())
            .field("peer", &self.peer)
            .finish()
    }
}

impl TurmoilSimLink {
    /// Binds a simulated UDP socket to `local_addr` and fixes its default `peer_addr`.
    pub async fn bind(local_addr: SocketAddr, peer_addr: SocketAddr) -> QuorixResult<Self> {
        let socket = turmoil::net::UdpSocket::bind(local_addr)
            .await
            .map_err(|err| {
                io_error(format!(
                    "failed to bind turmoil UDP socket on {local_addr}: {err}"
                ))
            })?;
        Ok(Self {
            socket,
            peer: peer_addr,
        })
    }

    /// Returns the bound local simulated UDP address.
    pub fn local_addr(&self) -> QuorixResult<SocketAddr> {
        self.socket
            .local_addr()
            .map_err(|err| io_error(format!("failed to read turmoil local address: {err}")))
    }

    /// Returns the fixed default peer address.
    #[must_use]
    pub const fn peer_addr(&self) -> SocketAddr {
        self.peer
    }

    /// Encodes `frame` with the canonical 24-byte header and sends it to the fixed peer.
    pub async fn send_frame(&self, frame: &TransportFrame) -> QuorixResult<usize> {
        self.send_frame_to(frame, self.peer).await
    }

    /// Encodes `frame` with the canonical 24-byte header and sends it to `peer`.
    pub async fn send_frame_to(
        &self,
        frame: &TransportFrame,
        peer: SocketAddr,
    ) -> QuorixResult<usize> {
        let bytes = encode_frame(frame)?;
        if bytes.len() > TURMOIL_MAX_UDP_FRAME_BYTES {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "framed turmoil UDP datagram ({} bytes) exceeds maximum ({TURMOIL_MAX_UDP_FRAME_BYTES} bytes)",
                    bytes.len()
                ),
            });
        }
        self.socket
            .send_to(&bytes, peer)
            .await
            .map_err(|err| io_error(format!("failed to send turmoil frame to {peer}: {err}")))
    }

    /// Receives and validates one framed datagram from any peer.
    pub async fn recv_frame(&self) -> QuorixResult<TransportFrame> {
        self.recv_frame_from().await.map(|(frame, _)| frame)
    }

    /// Receives and validates one framed datagram, returning its origin address.
    pub async fn recv_frame_from(&self) -> QuorixResult<(TransportFrame, SocketAddr)> {
        let mut buf = vec![0u8; usize::from(u16::MAX)];
        let (len, from) = self
            .socket
            .recv_from(&mut buf)
            .await
            .map_err(|err| io_error(format!("failed to receive turmoil frame: {err}")))?;
        let frame = decode_frame(&buf[..len])?;
        Ok((frame, from))
    }

    /// Sends `frame` to the fixed peer and awaits one framed response.
    pub async fn exchange(&self, frame: &TransportFrame) -> QuorixResult<TransportFrame> {
        self.send_frame(frame).await?;
        self.recv_frame().await
    }
}

/// Binds a simulated socket, sends `request` to the fixed peer, and awaits its framed response.
pub async fn run_turmoil_frame_exchange(
    local_addr: SocketAddr,
    peer_addr: SocketAddr,
    request: &TransportFrame,
) -> QuorixResult<TransportFrame> {
    let link = TurmoilSimLink::bind(local_addr, peer_addr).await?;
    link.exchange(request).await
}

/// Binds a simulated UDP socket and responds to each received frame using `handler`.
///
/// Runs forever (or until the simulation ends) and is intended to be spawned inside a
/// `turmoil` host future.
pub async fn run_turmoil_frame_responder<F>(
    bind_addr: SocketAddr,
    mut handler: F,
) -> QuorixResult<()>
where
    F: FnMut(&TransportFrame, SocketAddr) -> QuorixResult<TransportFrame>,
{
    let socket = turmoil::net::UdpSocket::bind(bind_addr)
        .await
        .map_err(|err| {
            io_error(format!(
                "failed to bind turmoil responder on {bind_addr}: {err}"
            ))
        })?;
    let mut buf = vec![0u8; usize::from(u16::MAX)];
    loop {
        let (len, from) = socket
            .recv_from(&mut buf)
            .await
            .map_err(|err| io_error(format!("turmoil responder recv failed: {err}")))?;
        let frame = decode_frame(&buf[..len])?;
        let response = handler(&frame, from)?;
        let encoded = encode_frame(&response)?;
        if encoded.len() > TURMOIL_MAX_UDP_FRAME_BYTES {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "turmoil responder frame ({} bytes) exceeds maximum ({TURMOIL_MAX_UDP_FRAME_BYTES} bytes)",
                    encoded.len()
                ),
            });
        }
        socket
            .send_to(&encoded, from)
            .await
            .map_err(|err| io_error(format!("turmoil responder send to {from} failed: {err}")))?;
    }
}

fn io_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Io {
        reason: reason.into(),
        caused_by: None,
    }
}
