//! A UDP socket whose port can be freed while endpoints and connections still refer to it.
//!
//! A QUIC connection keeps the socket of its endpoint until its last handle is dropped, also when
//! it is closed. A node that shuts down has to free its ports at a defined moment, so the socket
//! is held here and dropped by [`PortSocket::release`].

use std::io::{self, IoSliceMut};
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError, RwLock, Weak};
use std::task::{Context, Poll};

use quinn::udp::{RecvMeta, Transmit};
use quinn::{AsyncUdpSocket, UdpPoller};

type PollerSlot = Mutex<Option<Pin<Box<dyn UdpPoller>>>>;

/// Socket of an endpoint that can be closed under its users.
///
/// After [`PortSocket::release`] datagrams to send are discarded and none is received.
#[derive(Debug)]
pub(crate) struct PortSocket {
    socket: RwLock<Option<Arc<dyn AsyncUdpSocket>>>,
    /// Each poller keeps the socket open as well.
    pollers: Mutex<Vec<Weak<PollerSlot>>>,
    addr: SocketAddr,
    max_transmit_segments: usize,
    max_receive_segments: usize,
    may_fragment: bool,
}

impl PortSocket {
    pub(crate) fn new(socket: Arc<dyn AsyncUdpSocket>) -> io::Result<Arc<Self>> {
        Ok(Arc::new(Self {
            addr: socket.local_addr()?,
            max_transmit_segments: socket.max_transmit_segments(),
            max_receive_segments: socket.max_receive_segments(),
            may_fragment: socket.may_fragment(),
            socket: RwLock::new(Some(socket)),
            pollers: Mutex::new(Vec::new()),
        }))
    }

    /// Closes the socket. The port is free when this returns.
    pub(crate) fn release(&self) {
        // The write lock is held to the end, so that no new poller of the socket appears.
        let mut socket = self.socket.write().unwrap_or_else(PoisonError::into_inner);
        let pollers =
            std::mem::take(&mut *self.pollers.lock().unwrap_or_else(PoisonError::into_inner));
        for poller in pollers.iter().filter_map(Weak::upgrade) {
            *poller.lock().unwrap_or_else(PoisonError::into_inner) = None;
        }
        *socket = None;
    }
}

impl AsyncUdpSocket for PortSocket {
    fn create_io_poller(self: Arc<Self>) -> Pin<Box<dyn UdpPoller>> {
        let socket = self.socket.read().unwrap_or_else(PoisonError::into_inner);
        let inner = socket.as_ref().map(|s| Arc::clone(s).create_io_poller());
        let slot = Arc::new(Mutex::new(inner));
        let mut pollers = self.pollers.lock().unwrap_or_else(PoisonError::into_inner);
        pollers.retain(|known| known.strong_count() > 0);
        pollers.push(Arc::downgrade(&slot));
        Box::pin(PortPoller(slot))
    }

    fn try_send(&self, transmit: &Transmit<'_>) -> io::Result<()> {
        match &*self.socket.read().unwrap_or_else(PoisonError::into_inner) {
            Some(socket) => socket.try_send(transmit),
            None => Ok(()),
        }
    }

    fn poll_recv(
        &self,
        cx: &mut Context<'_>,
        bufs: &mut [IoSliceMut<'_>],
        meta: &mut [RecvMeta],
    ) -> Poll<io::Result<usize>> {
        match &*self.socket.read().unwrap_or_else(PoisonError::into_inner) {
            Some(socket) => socket.poll_recv(cx, bufs, meta),
            None => Poll::Pending,
        }
    }

    fn local_addr(&self) -> io::Result<SocketAddr> {
        Ok(self.addr)
    }

    fn max_transmit_segments(&self) -> usize {
        self.max_transmit_segments
    }

    fn max_receive_segments(&self) -> usize {
        self.max_receive_segments
    }

    fn may_fragment(&self) -> bool {
        self.may_fragment
    }
}

#[derive(Debug)]
struct PortPoller(Arc<PollerSlot>);

impl UdpPoller for PortPoller {
    fn poll_writable(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match &mut *self.0.lock().unwrap_or_else(PoisonError::into_inner) {
            Some(poller) => poller.as_mut().poll_writable(cx),
            None => Poll::Ready(Ok(())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quinn::Runtime;

    #[tokio::test]
    async fn a_released_port_is_free_although_handles_and_pollers_exist() {
        let udp = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let addr = udp.local_addr().unwrap();
        let socket = PortSocket::new(quinn::TokioRuntime.wrap_udp_socket(udp).unwrap()).unwrap();
        let handle: Arc<dyn AsyncUdpSocket> = Arc::clone(&socket) as _;
        let mut poller = Arc::clone(&handle).create_io_poller();
        let mut cx = Context::from_waker(std::task::Waker::noop());
        let _ = poller.as_mut().poll_writable(&mut cx);

        socket.release();

        std::net::UdpSocket::bind(addr).expect("the port is free");
        assert!(poller.as_mut().poll_writable(&mut cx).is_ready());
        assert_eq!(handle.local_addr().unwrap(), addr);
    }
}
