//! Error types for the `#![no_std]` zero-GPL `xvs-mavlink` wire codec and safety gates.

use core::fmt;

/// Fail-closed error type returned by MAVLink 2.0 encoding, decoding, safety, and transport gates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MavlinkError {
    /// MAVLink message ID `#84` (`SET_POSITION_TARGET_LOCAL_NED`) is unconditionally hard-banned.
    ForbiddenMessageId(u32),
    /// Outbound flight-control frame blocked under `SafetyPolicy` (`NON_FLIGHT_SIM_ONLY` / zero actuation).
    NonFlightSimOnlyLockout,
    /// Non-loopback destination address rejected under local bench / SITL loopback policy.
    NonLoopbackAddressRejected,
    /// Input buffer is shorter than the minimum MAVLink 2.0 frame size (12 bytes).
    FrameTooShort { got: usize, min: usize },
    /// Frame does not start with MAVLink 2.0 magic `0xFD`.
    InvalidMagic(u8),
    /// Unsupported MAVLink 2.0 incompatibility flags (only `0x00` unsigned and `0x01` signed supported).
    UnsupportedIncompatFlags(u8),
    /// Buffer length does not match declared header payload + checksum (+ optional signature) length.
    FrameLengthMismatch { got: usize, expected: usize },
    /// Payload length exceeds MAVLink 2.0 limit (255 B) or message wire schema maximum.
    PayloadTooLong { got: usize, max: usize },
    /// Caller-supplied output buffer is too small to hold the encoded MAVLink 2.0 wire frame.
    BufferTooSmall { needed: usize, available: usize },
    /// Message ID is not supported by this clean-room codec.
    UnsupportedMessageId(u32),
    /// MAVLink 2.0 X.25 CRC-16/MCRF4XX checksum verification failed.
    CrcMismatch { msgid: u32, rx: u16, expected: u16 },
    /// Signed MAVLink 2.0 frame required (`require_signature = true`), or signing key missing.
    SignatureRequired,
    /// MAVLink 2.0 signing timestamp exceeds 48-bit unsigned range (`0..2^48`).
    TimestampOutOfRange(u64),
    /// MAVLink 2.0 SHA-256 6-byte signature verification failed (tamper or wrong key).
    SignatureMismatch { msgid: u32 },
    /// Non-finite (`NaN`, `+Inf`, `-Inf`) floating-point value rejected fail-closed.
    NonFiniteField(&'static str),
    /// Forbidden or non-NED / non-FRD coordinate frame rejected fail-closed (e.g., ENU = 4).
    ForbiddenFrame {
        field: &'static str,
        got: u8,
        expected: u8,
    },
    /// Quaternion is not unit-norm within MAVLink/PX4 tolerance (`| ||q|| - 1 | > 1e-2`).
    NonUnitQuaternion,
    /// Negative diagonal variance in a 6x6 upper-triangular covariance array rejected fail-closed.
    NegativeVariance { field: &'static str, index: usize },
    /// `#82 SET_ATTITUDE_TARGET` `type_mask` violates ArduPlane fixed-wing lock (must be `0x07`).
    InvalidAttitudeTargetMask { got: u8, expected: u8 },
    /// `#82 SET_ATTITUDE_TARGET` roll magnitude exceeds `[-35 deg, +35 deg]` hard bank limit.
    RollLimitExceeded,
    /// `#82 SET_ATTITUDE_TARGET` thrust is below the `>= 0.65` fixed-wing stall-protection floor.
    ThrustBelowFloor,
    /// Numeric field violates physical or protocol bounds.
    InvalidFieldRange(&'static str),
    /// Non-monotonic timestamp rejected by hysteresis latch.
    NonMonotonicTimestamp,
    /// `Ekf3SourceSwitchLatch` did not authorize a `42007` switch on the supplied tick.
    LatchNotAuthorized,
    /// Underlying UDP transport I/O error (host `std` only).
    #[cfg(feature = "std")]
    TransportIo(std::io::ErrorKind),
}

impl fmt::Display for MavlinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForbiddenMessageId(id) => write!(
                f,
                "MAVLink message ID #{id} is unconditionally hard-banned (SET_POSITION_TARGET_LOCAL_NED forbidden)"
            ),
            Self::NonFlightSimOnlyLockout => write!(
                f,
                "outbound flight-control MAVLink frame blocked under NON_FLIGHT_SIM_ONLY / zero-actuation safety lock"
            ),
            Self::NonLoopbackAddressRejected => write!(
                f,
                "non-127.0.0.1 target address rejected under local bench/SITL loopback guard"
            ),
            Self::FrameTooShort { got, min } => {
                write!(f, "MAVLink v2 frame too short ({got} B < {min} B minimum)")
            }
            Self::InvalidMagic(b) => {
                write!(f, "invalid MAVLink v2 STX magic 0x{b:02x} (expected 0xFD)")
            }
            Self::UnsupportedIncompatFlags(fl) => write!(
                f,
                "unsupported MAVLink v2 incompat_flags 0x{fl:02x} (only 0x00 or 0x01 supported)"
            ),
            Self::FrameLengthMismatch { got, expected } => {
                write!(f, "MAVLink v2 frame length mismatch: got {got} B, expected {expected} B")
            }
            Self::PayloadTooLong { got, max } => {
                write!(f, "MAVLink v2 payload length {got} B exceeds maximum {max} B")
            }
            Self::BufferTooSmall { needed, available } => {
                write!(f, "output buffer too small: need {needed} B, have {available} B")
            }
            Self::UnsupportedMessageId(id) => {
                write!(f, "unsupported MAVLink v2 message ID #{id}")
            }
            Self::CrcMismatch {
                msgid,
                rx,
                expected,
            } => write!(
                f,
                "MAVLink v2 X.25 CRC-16 mismatch for msgid #{msgid}: rx=0x{rx:04x}, expected=0x{expected:04x}"
            ),
            Self::SignatureRequired => {
                write!(f, "MAVLink v2 SHA-256 signature and 32-byte key required")
            }
            Self::TimestampOutOfRange(ts) => {
                write!(f, "MAVLink v2 signing timestamp {ts} exceeds 48-bit range")
            }
            Self::SignatureMismatch { msgid } => {
                write!(f, "MAVLink v2 SHA-256 signature verification failed for msgid #{msgid}")
            }
            Self::NonFiniteField(name) => {
                write!(f, "non-finite floating-point value rejected for field '{name}'")
            }
            Self::ForbiddenFrame {
                field,
                got,
                expected,
            } => write!(
                f,
                "forbidden coordinate frame for '{field}': got {got}, strictly require {expected} (NED/FRD only; ENU forbidden)"
            ),
            Self::NonUnitQuaternion => {
                write!(f, "Hamilton quaternion is not unit-norm within tolerance 1e-2")
            }
            Self::NegativeVariance { field, index } => {
                write!(f, "negative diagonal variance rejected at {field}[{index}]")
            }
            Self::InvalidAttitudeTargetMask { got, expected } => write!(
                f,
                "SET_ATTITUDE_TARGET (#82) type_mask 0x{got:02x} rejected (must be 0x{expected:02x})"
            ),
            Self::RollLimitExceeded => {
                write!(f, "SET_ATTITUDE_TARGET (#82) roll exceeds [-35 deg, +35 deg] safety envelope")
            }
            Self::ThrustBelowFloor => {
                write!(f, "SET_ATTITUDE_TARGET (#82) thrust below 0.65 fixed-wing stall-protection floor")
            }
            Self::InvalidFieldRange(name) => {
                write!(f, "field '{name}' is outside valid physical/protocol bounds")
            }
            Self::NonMonotonicTimestamp => {
                write!(f, "non-monotonic timestamp rejected fail-closed")
            }
            Self::LatchNotAuthorized => {
                write!(f, "EKF3 42007 source switch not authorized by hysteresis latch on this tick")
            }
            #[cfg(feature = "std")]
            Self::TransportIo(kind) => write!(f, "UDP transport I/O error: {kind:?}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for MavlinkError {}

#[cfg(feature = "std")]
impl From<std::io::Error> for MavlinkError {
    fn from(err: std::io::Error) -> Self {
        Self::TransportIo(err.kind())
    }
}
