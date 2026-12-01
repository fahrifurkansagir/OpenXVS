//! Host `std` UDP MAVLink 2.0 transport with fail-closed `127.0.0.1` bench loopback guard.

use std::io::ErrorKind;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::time::Duration;
use std::vec::Vec;

use crate::error::MavlinkError;
use crate::frame::{
    decode_frame, encode_frame_into, extract_next_frame, peek_header, FrameHeader, Mavlink2Frame,
    MAVLINK_V2_MAX_FRAME_LEN,
};
use crate::messages::MavlinkMessage;
use crate::safety::{FORBIDDEN_MSG_ID_84, SafetyPolicy};
use crate::sha256::{SigningParams, MAVLINK_SIGNING_KEY_LEN};

/// Maximum UDP datagram payload size accepted per `recv_from`.
pub const MAX_UDP_DATAGRAM_BYTES: usize = 4096;

/// Result of reading and decoding one UDP datagram from [`UdpMavlinkBridge`].
#[derive(Debug, Clone)]
pub struct RecvBatch {
    pub peer: SocketAddr,
    pub frames: Vec<Mavlink2Frame>,
    pub unsupported_msgids: Vec<u32>,
    pub decode_errors: usize,
    pub forbidden_msg84_seen: usize,
}

/// Strictly check whether `addr` targets IPv4 loopback `127.0.0.1`.
pub const fn is_strict_loopback(addr: &SocketAddr) -> bool {
    match addr.ip() {
        IpAddr::V4(v4) => SafetyPolicy::is_loopback_ipv4(v4.octets()),
        IpAddr::V6(_) => false,
    }
}

/// Host `std` MAVLink 2.0 UDP bridge with loopback safety lock and optional SHA-256 signing.
pub struct UdpMavlinkBridge {
    socket: UdpSocket,
    remote: Option<SocketAddr>,
    policy: SafetyPolicy,
    sysid: u8,
    compid: u8,
    tx_seq: u8,
    secret_key: Option<[u8; MAVLINK_SIGNING_KEY_LEN]>,
    link_id: u8,
    require_signature: bool,
    truncate_zeros: bool,
}

impl UdpMavlinkBridge {
    /// Bind strictly to `127.0.0.1:<bind_port>` with an optional `127.0.0.1:<remote_port>` peer.
    pub fn bind_loopback(
        bind_port: u16,
        remote_port: Option<u16>,
        policy: SafetyPolicy,
    ) -> Result<Self, MavlinkError> {
        let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), bind_port);
        let remote_addr =
            remote_port.map(|p| SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), p));
        Self::bind(bind_addr, remote_addr, policy)
    }

    /// Bind a UDP socket enforcing the `127.0.0.1` loopback guard whenever bench/non-flight policy is active.
    pub fn bind(
        bind_addr: SocketAddr,
        remote_addr: Option<SocketAddr>,
        policy: SafetyPolicy,
    ) -> Result<Self, MavlinkError> {
        let enforce_loopback =
            policy.non_flight_sim_only || policy.allow_local_bench_loopback || !policy.actuator_authority;
        if enforce_loopback && !is_strict_loopback(&bind_addr) {
            return Err(MavlinkError::NonLoopbackAddressRejected);
        }
        if let Some(rem) = remote_addr {
            if enforce_loopback && !is_strict_loopback(&rem) {
                return Err(MavlinkError::NonLoopbackAddressRejected);
            }
        }

        let socket = UdpSocket::bind(bind_addr)?;
        socket.set_read_timeout(Some(Duration::from_millis(50)))?;
        socket.set_write_timeout(Some(Duration::from_millis(200)))?;

        Ok(Self {
            socket,
            remote: remote_addr,
            policy,
            sysid: 255,
            compid: 191,
            tx_seq: 0,
            secret_key: None,
            link_id: 0,
            require_signature: false,
            truncate_zeros: true,
        })
    }

    /// Configure outbound `sysid` and `compid` (defaults: `sysid=255`, `compid=191`).
    pub fn set_identity(&mut self, sysid: u8, compid: u8) {
        self.sysid = sysid;
        self.compid = compid;
    }

    /// Configure optional MAVLink 2.0 SHA-256 signing key and RX verification policy.
    pub fn set_signing(
        &mut self,
        secret_key: Option<[u8; MAVLINK_SIGNING_KEY_LEN]>,
        link_id: u8,
        require_signature: bool,
    ) {
        self.secret_key = secret_key;
        self.link_id = link_id;
        self.require_signature = require_signature;
    }

    /// Toggle MAVLink 2.0 trailing-zero payload truncation (default: `true`).
    pub fn set_truncate_zeros(&mut self, truncate: bool) {
        self.truncate_zeros = truncate;
    }

    /// Update UDP read timeout (`None` blocks indefinitely).
    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> Result<(), MavlinkError> {
        self.socket.set_read_timeout(timeout)?;
        Ok(())
    }

    /// Toggle non-blocking socket mode.
    pub fn set_nonblocking(&self, nonblocking: bool) -> Result<(), MavlinkError> {
        self.socket.set_nonblocking(nonblocking)?;
        Ok(())
    }

    /// Local bound socket address.
    pub fn local_addr(&self) -> Result<SocketAddr, MavlinkError> {
        Ok(self.socket.local_addr()?)
    }

    /// Configured remote peer socket address (if set or learned).
    pub const fn remote_addr(&self) -> Option<SocketAddr> {
        self.remote
    }

    /// Update remote peer address (enforcing `127.0.0.1` loopback guard in bench mode).
    pub fn set_remote_addr(&mut self, remote: SocketAddr) -> Result<(), MavlinkError> {
        let enforce_loopback = self.policy.non_flight_sim_only
            || self.policy.allow_local_bench_loopback
            || !self.policy.actuator_authority;
        if enforce_loopback && !is_strict_loopback(&remote) {
            return Err(MavlinkError::NonLoopbackAddressRejected);
        }
        self.remote = Some(remote);
        Ok(())
    }

    /// Active safety policy.
    pub const fn policy(&self) -> SafetyPolicy {
        self.policy
    }

    /// Encode and send a MAVLink 2.0 message to the configured remote peer.
    ///
    /// Enforces `#84` ban, `SafetyPolicy` (`NON_FLIGHT_SIM_ONLY` / loopback guard), `#82` locks,
    /// NED/FRD invariants, X.25 CRC-16, and optional SHA-256 signing.
    pub fn send_message(
        &mut self,
        message: &MavlinkMessage,
        timestamp_48: u64,
    ) -> Result<usize, MavlinkError> {
        let remote = self
            .remote
            .ok_or(MavlinkError::TransportIo(ErrorKind::NotConnected))?;
        let target_is_loopback = is_strict_loopback(&remote);

        let header = FrameHeader {
            seq: self.tx_seq,
            sysid: self.sysid,
            compid: self.compid,
            compat_flags: 0,
        };
        let signing = self.secret_key.as_ref().map(|k| SigningParams {
            secret_key: k,
            link_id: self.link_id,
            timestamp_48,
        });

        let mut wire = [0u8; MAVLINK_V2_MAX_FRAME_LEN];
        let n = encode_frame_into(
            message,
            header,
            self.truncate_zeros,
            signing,
            &self.policy,
            target_is_loopback,
            &mut wire,
        )?;
        let sent = self.socket.send_to(&wire[..n], remote)?;
        self.tx_seq = self.tx_seq.wrapping_add(1);
        Ok(sent)
    }

    /// Receive one UDP datagram and decode all MAVLink 2.0 frames in it.
    ///
    /// Returns `Ok(None)` on timeout / `WouldBlock` / Windows UDP `ConnectionReset`.
    /// Unsupported telemetry message IDs (e.g., ArduPilot `SYS_STATUS`, `STATUSTEXT`) are
    /// recorded in `RecvBatch::unsupported_msgids` rather than aborting the stream.
    pub fn recv_batch(&mut self) -> Result<Option<RecvBatch>, MavlinkError> {
        let mut buf = [0u8; MAX_UDP_DATAGRAM_BYTES];
        let (n, peer) = match self.socket.recv_from(&mut buf) {
            Ok(pair) => pair,
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::ConnectionReset
                ) =>
            {
                return Ok(None);
            }
            Err(e) => return Err(MavlinkError::from(e)),
        };

        let mut frames = Vec::new();
        let mut unsupported_msgids = Vec::new();
        let mut decode_errors = 0usize;
        let mut forbidden_msg84_seen = 0usize;

        let datagram = &buf[..n];
        let mut idx = 0usize;
        while let Some((raw, next_idx)) = extract_next_frame(datagram, idx) {
            idx = next_idx;
            if let Ok(hdr) = peek_header(raw) {
                if hdr.msgid == FORBIDDEN_MSG_ID_84 {
                    forbidden_msg84_seen += 1;
                    decode_errors += 1;
                    continue;
                }
            }
            match decode_frame(raw, self.secret_key.as_ref(), self.require_signature) {
                Ok(frame) => frames.push(frame),
                Err(MavlinkError::UnsupportedMessageId(id)) => unsupported_msgids.push(id),
                Err(MavlinkError::ForbiddenMessageId(_)) => {
                    forbidden_msg84_seen += 1;
                    decode_errors += 1;
                }
                Err(_) => decode_errors += 1,
            }
        }

        Ok(Some(RecvBatch {
            peer,
            frames,
            unsupported_msgids,
            decode_errors,
            forbidden_msg84_seen,
        }))
    }

    /// Receive a single UDP datagram and return only decoded frames (strictly failing on decode error).
    pub fn recv_frames_strict(&mut self) -> Result<Option<(Vec<Mavlink2Frame>, SocketAddr)>, MavlinkError> {
        let mut buf = [0u8; MAX_UDP_DATAGRAM_BYTES];
        let (n, peer) = match self.socket.recv_from(&mut buf) {
            Ok(pair) => pair,
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::ConnectionReset
                ) =>
            {
                return Ok(None);
            }
            Err(e) => return Err(MavlinkError::from(e)),
        };

        let datagram = &buf[..n];
        let mut frames = Vec::new();
        let mut idx = 0usize;
        while let Some((raw, next_idx)) = extract_next_frame(datagram, idx) {
            idx = next_idx;
            let frame = decode_frame(raw, self.secret_key.as_ref(), self.require_signature)?;
            frames.push(frame);
        }
        Ok(Some((frames, peer)))
    }
}
