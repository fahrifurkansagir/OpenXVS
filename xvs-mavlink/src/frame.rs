//! Pure-`core` MAVLink 2.0 binary frame encoder, decoder, zero-truncation, and stream resync.

use crate::crc::{crc_extra_for_msgid, x25_crc16_frame};
use crate::error::MavlinkError;
use crate::messages::MavlinkMessage;
use crate::safety::{check_not_forbidden_msgid, SafetyPolicy};
use crate::sha256::{
    compute_mavlink_v2_signature, verify_mavlink_v2_signature, SigningParams,
    MAVLINK_SIGNATURE_LEN, MAVLINK_SIGNING_KEY_LEN,
};

/// MAVLink 2.0 Start-of-Frame magic byte (`0xFD`).
pub const MAVLINK_V2_STX: u8 = 0xFD;
/// MAVLink 2.0 incompatibility flag indicating a 13-byte SHA-256 signature trailer is present.
pub const MAVLINK_IFLAG_SIGNED: u8 = 0x01;
/// MAVLink 2.0 fixed header length (10 bytes: STX + 9 header body bytes).
pub const MAVLINK_V2_HEADER_LEN: usize = 10;
/// MAVLink 2.0 X.25 CRC-16 length (2 bytes).
pub const MAVLINK_V2_CHECKSUM_LEN: usize = 2;
/// Minimum unsigned MAVLink 2.0 frame overhead (`10 + 2 = 12 B`).
pub const MAVLINK_V2_OVERHEAD_LEN: usize = MAVLINK_V2_HEADER_LEN + MAVLINK_V2_CHECKSUM_LEN;
/// Minimum signed MAVLink 2.0 frame overhead (`12 + 13 = 25 B`).
pub const MAVLINK_V2_SIGNED_OVERHEAD_LEN: usize = MAVLINK_V2_OVERHEAD_LEN + MAVLINK_SIGNATURE_LEN;
/// Maximum MAVLink 2.0 payload length (255 bytes).
pub const MAVLINK_V2_MAX_PAYLOAD_LEN: usize = 255;
/// Maximum possible MAVLink 2.0 signed wire frame length (`10 + 255 + 2 + 13 = 280 B`).
pub const MAVLINK_V2_MAX_FRAME_LEN: usize =
    MAVLINK_V2_SIGNED_OVERHEAD_LEN + MAVLINK_V2_MAX_PAYLOAD_LEN;

/// Outbound MAVLink 2.0 header metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub seq: u8,
    pub sysid: u8,
    pub compid: u8,
    pub compat_flags: u8,
}

impl Default for FrameHeader {
    fn default() -> Self {
        Self {
            seq: 0,
            sysid: 255,
            compid: 191,
            compat_flags: 0,
        }
    }
}

/// Decoded 10-byte MAVLink 2.0 wire header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mavlink2Header {
    pub payload_len: u8,
    pub incompat_flags: u8,
    pub compat_flags: u8,
    pub seq: u8,
    pub sysid: u8,
    pub compid: u8,
    pub msgid: u32,
    pub signed: bool,
    pub total_len: usize,
}

/// Fully verified and decoded MAVLink 2.0 wire frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Mavlink2Frame {
    pub seq: u8,
    pub sysid: u8,
    pub compid: u8,
    pub msgid: u32,
    pub incompat_flags: u8,
    pub compat_flags: u8,
    pub payload_len: u8,
    pub crc16: u16,
    pub crc_extra: u8,
    pub message: MavlinkMessage,
    pub signed: bool,
    pub link_id: Option<u8>,
    pub timestamp_48: Option<u64>,
    pub signature_verified: bool,
}

/// MAVLink 2.0 trailing-zero payload truncation (always retains at least 1 byte if non-empty).
pub fn truncate_mavlink_v2_payload(payload: &[u8]) -> &[u8] {
    if payload.is_empty() {
        return payload;
    }
    let mut end = payload.len();
    while end > 1 && payload[end - 1] == 0 {
        end -= 1;
    }
    &payload[..end]
}

/// Inspect a MAVLink 2.0 frame header without decoding its payload.
pub fn peek_header(frame_bytes: &[u8]) -> Result<Mavlink2Header, MavlinkError> {
    if frame_bytes.len() < MAVLINK_V2_OVERHEAD_LEN {
        return Err(MavlinkError::FrameTooShort {
            got: frame_bytes.len(),
            min: MAVLINK_V2_OVERHEAD_LEN,
        });
    }
    if frame_bytes[0] != MAVLINK_V2_STX {
        return Err(MavlinkError::InvalidMagic(frame_bytes[0]));
    }
    let payload_len = frame_bytes[1];
    let incompat_flags = frame_bytes[2];
    let compat_flags = frame_bytes[3];
    let seq = frame_bytes[4];
    let sysid = frame_bytes[5];
    let compid = frame_bytes[6];
    let msgid =
        (frame_bytes[7] as u32) | ((frame_bytes[8] as u32) << 8) | ((frame_bytes[9] as u32) << 16);
    let signed = (incompat_flags & MAVLINK_IFLAG_SIGNED) != 0;
    let total_len = MAVLINK_V2_HEADER_LEN
        + (payload_len as usize)
        + MAVLINK_V2_CHECKSUM_LEN
        + if signed { MAVLINK_SIGNATURE_LEN } else { 0 };
    Ok(Mavlink2Header {
        payload_len,
        incompat_flags,
        compat_flags,
        seq,
        sysid,
        compid,
        msgid,
        signed,
        total_len,
    })
}

/// Encode a raw `(msgid, payload)` into a MAVLink 2.0 binary frame inside `out`.
///
/// Unconditionally rejects `#84 SET_POSITION_TARGET_LOCAL_NED` (`Err(ForbiddenMessageId(84))`)
/// and enforces [`SafetyPolicy`] fail-closed.
#[allow(clippy::too_many_arguments)]
pub fn encode_raw_frame_into(
    msgid: u32,
    full_payload: &[u8],
    header: FrameHeader,
    truncate_zeros: bool,
    signing: Option<SigningParams<'_>>,
    policy: &SafetyPolicy,
    target_is_loopback: bool,
    out: &mut [u8],
) -> Result<usize, MavlinkError> {
    check_not_forbidden_msgid(msgid)?;
    policy.check_outbound(msgid, target_is_loopback)?;

    let crc_extra = crc_extra_for_msgid(msgid).ok_or(MavlinkError::UnsupportedMessageId(msgid))?;
    let wire_payload = if truncate_zeros {
        truncate_mavlink_v2_payload(full_payload)
    } else {
        full_payload
    };
    if wire_payload.len() > MAVLINK_V2_MAX_PAYLOAD_LEN {
        return Err(MavlinkError::PayloadTooLong {
            got: wire_payload.len(),
            max: MAVLINK_V2_MAX_PAYLOAD_LEN,
        });
    }

    let incompat_flags = if signing.is_some() {
        MAVLINK_IFLAG_SIGNED
    } else {
        0x00
    };
    let unsigned_len = MAVLINK_V2_HEADER_LEN + wire_payload.len() + MAVLINK_V2_CHECKSUM_LEN;
    let total_len = unsigned_len
        + if signing.is_some() {
            MAVLINK_SIGNATURE_LEN
        } else {
            0
        };
    if out.len() < total_len {
        return Err(MavlinkError::BufferTooSmall {
            needed: total_len,
            available: out.len(),
        });
    }

    out[0] = MAVLINK_V2_STX;
    out[1] = wire_payload.len() as u8;
    out[2] = incompat_flags;
    out[3] = header.compat_flags;
    out[4] = header.seq;
    out[5] = header.sysid;
    out[6] = header.compid;
    out[7] = (msgid & 0xFF) as u8;
    out[8] = ((msgid >> 8) & 0xFF) as u8;
    out[9] = ((msgid >> 16) & 0xFF) as u8;

    let payload_end = MAVLINK_V2_HEADER_LEN + wire_payload.len();
    out[MAVLINK_V2_HEADER_LEN..payload_end].copy_from_slice(wire_payload);

    let crc = x25_crc16_frame(&out[1..MAVLINK_V2_HEADER_LEN], wire_payload, crc_extra);
    out[payload_end..unsigned_len].copy_from_slice(&crc.to_le_bytes());

    if let Some(sig) = signing {
        let trailer = compute_mavlink_v2_signature(
            sig.secret_key,
            &out[..unsigned_len],
            sig.link_id,
            sig.timestamp_48,
        )?;
        out[unsigned_len..total_len].copy_from_slice(&trailer);
    }

    Ok(total_len)
}

/// Encode a typed [`MavlinkMessage`] into a MAVLink 2.0 binary frame inside `out` (`#![no_std]`).
pub fn encode_frame_into(
    message: &MavlinkMessage,
    header: FrameHeader,
    truncate_zeros: bool,
    signing: Option<SigningParams<'_>>,
    policy: &SafetyPolicy,
    target_is_loopback: bool,
    out: &mut [u8],
) -> Result<usize, MavlinkError> {
    let msgid = message.msgid();
    check_not_forbidden_msgid(msgid)?;
    policy.check_outbound(msgid, target_is_loopback)?;

    let mut payload_buf = [0u8; MAVLINK_V2_MAX_PAYLOAD_LEN];
    let full_len = message.pack_payload(&mut payload_buf)?;
    encode_raw_frame_into(
        msgid,
        &payload_buf[..full_len],
        header,
        truncate_zeros,
        signing,
        policy,
        target_is_loopback,
        out,
    )
}

/// Host `std` convenience encoder returning an owned `Vec<u8>` MAVLink 2.0 wire frame.
#[cfg(feature = "std")]
pub fn encode_frame_vec(
    message: &MavlinkMessage,
    header: FrameHeader,
    truncate_zeros: bool,
    signing: Option<SigningParams<'_>>,
    policy: &SafetyPolicy,
    target_is_loopback: bool,
) -> Result<std::vec::Vec<u8>, MavlinkError> {
    let mut buf = [0u8; MAVLINK_V2_MAX_FRAME_LEN];
    let n = encode_frame_into(
        message,
        header,
        truncate_zeros,
        signing,
        policy,
        target_is_loopback,
        &mut buf,
    )?;
    Ok(buf[..n].to_vec())
}

/// Decode and strictly CRC/signature/schema-verify a single MAVLink 2.0 binary frame.
///
/// Unconditionally rejects `#84 SET_POSITION_TARGET_LOCAL_NED`, invalid CRC-16, tampered SHA-256
/// signatures, ENU frames, `NaN`/`Inf`, non-unit quaternions, negative variances, and unsafe `#82`.
pub fn decode_frame(
    frame_bytes: &[u8],
    secret_key: Option<&[u8; MAVLINK_SIGNING_KEY_LEN]>,
    require_signature: bool,
) -> Result<Mavlink2Frame, MavlinkError> {
    let hdr = peek_header(frame_bytes)?;

    if (hdr.incompat_flags & !MAVLINK_IFLAG_SIGNED) != 0 {
        return Err(MavlinkError::UnsupportedIncompatFlags(hdr.incompat_flags));
    }
    check_not_forbidden_msgid(hdr.msgid)?;

    if require_signature && !hdr.signed {
        return Err(MavlinkError::SignatureRequired);
    }
    if frame_bytes.len() != hdr.total_len {
        return Err(MavlinkError::FrameLengthMismatch {
            got: frame_bytes.len(),
            expected: hdr.total_len,
        });
    }

    let crc_extra =
        crc_extra_for_msgid(hdr.msgid).ok_or(MavlinkError::UnsupportedMessageId(hdr.msgid))?;
    let (base_wire_len, max_wire_len) = MavlinkMessage::wire_lengths_for_msgid(hdr.msgid)
        .ok_or(MavlinkError::UnsupportedMessageId(hdr.msgid))?;

    let payload_len = hdr.payload_len as usize;
    let payload_end = MAVLINK_V2_HEADER_LEN + payload_len;
    let wire_payload = &frame_bytes[MAVLINK_V2_HEADER_LEN..payload_end];

    let rx_crc = u16::from_le_bytes([frame_bytes[payload_end], frame_bytes[payload_end + 1]]);
    let expected_crc = x25_crc16_frame(
        &frame_bytes[1..MAVLINK_V2_HEADER_LEN],
        wire_payload,
        crc_extra,
    );
    if rx_crc != expected_crc {
        return Err(MavlinkError::CrcMismatch {
            msgid: hdr.msgid,
            rx: rx_crc,
            expected: expected_crc,
        });
    }

    let mut link_id: Option<u8> = None;
    let mut timestamp_48: Option<u64> = None;
    let mut signature_verified = false;
    if hdr.signed {
        let sig_start = payload_end + MAVLINK_V2_CHECKSUM_LEN;
        let mut trailer = [0u8; MAVLINK_SIGNATURE_LEN];
        trailer.copy_from_slice(&frame_bytes[sig_start..sig_start + MAVLINK_SIGNATURE_LEN]);
        if let Some(key) = secret_key {
            let (lid, ts48) =
                verify_mavlink_v2_signature(key, &frame_bytes[..sig_start], &trailer, hdr.msgid)?;
            link_id = Some(lid);
            timestamp_48 = Some(ts48);
            signature_verified = true;
        } else if require_signature {
            return Err(MavlinkError::SignatureRequired);
        } else {
            link_id = Some(trailer[0]);
            timestamp_48 = Some(u64::from_le_bytes([
                trailer[1], trailer[2], trailer[3], trailer[4], trailer[5], trailer[6], 0, 0,
            ]));
        }
    }

    if payload_len > max_wire_len {
        return Err(MavlinkError::PayloadTooLong {
            got: payload_len,
            max: max_wire_len,
        });
    }

    let mut padded = [0u8; MAVLINK_V2_MAX_PAYLOAD_LEN];
    let copy_len = payload_len.min(base_wire_len);
    padded[..copy_len].copy_from_slice(&wire_payload[..copy_len]);
    let message = MavlinkMessage::unpack_payload(hdr.msgid, &padded[..base_wire_len])?;

    Ok(Mavlink2Frame {
        seq: hdr.seq,
        sysid: hdr.sysid,
        compid: hdr.compid,
        msgid: hdr.msgid,
        incompat_flags: hdr.incompat_flags,
        compat_flags: hdr.compat_flags,
        payload_len: hdr.payload_len,
        crc16: rx_crc,
        crc_extra,
        message,
        signed: hdr.signed,
        link_id,
        timestamp_48,
        signature_verified,
    })
}

/// Extract the next complete MAVLink 2.0 (`0xFD`) raw frame slice from a byte buffer.
///
/// Returns `Some((frame_slice, next_offset))` when a complete frame is found, or `None` when
/// no complete frame remains (discarding non-`0xFD` garbage / invalid `incompat_flags` bytes).
pub fn extract_next_frame(buffer: &[u8], start_idx: usize) -> Option<(&[u8], usize)> {
    let mut idx = start_idx;
    let n = buffer.len();
    while idx < n {
        if buffer[idx] != MAVLINK_V2_STX {
            idx += 1;
            continue;
        }
        if n - idx < MAVLINK_V2_HEADER_LEN {
            return None;
        }
        let payload_len = buffer[idx + 1] as usize;
        let incompat_flags = buffer[idx + 2];
        if (incompat_flags & !MAVLINK_IFLAG_SIGNED) != 0 {
            idx += 1;
            continue;
        }
        let sig_len = if (incompat_flags & MAVLINK_IFLAG_SIGNED) != 0 {
            MAVLINK_SIGNATURE_LEN
        } else {
            0
        };
        let total_len = MAVLINK_V2_HEADER_LEN + payload_len + MAVLINK_V2_CHECKSUM_LEN + sig_len;
        if n - idx < total_len {
            return None;
        }
        let end = idx + total_len;
        return Some((&buffer[idx..end], end));
    }
    None
}
