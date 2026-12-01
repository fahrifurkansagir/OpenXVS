//! Pure-`core` MAVLink 2.0 X.25 CRC-16/MCRF4XX checksum and official `CRC_EXTRA` table.

use crate::messages::{
    MSGID_ATTITUDE, MSGID_COMMAND_ACK, MSGID_COMMAND_INT, MSGID_COMMAND_LONG,
    MSGID_GLOBAL_POSITION_INT, MSGID_GPS_RAW_INT, MSGID_HEARTBEAT, MSGID_ODOMETRY,
    MSGID_SET_ATTITUDE_TARGET, MSGID_VFR_HUD, MSGID_VISION_POSITION_ESTIMATE,
};

/// Initial X.25 CRC-16/MCRF4XX register seed.
pub const X25_INIT_CRC: u16 = 0xFFFF;

/// Canonical MAVLink `minimal.xml` / `common.xml` `CRC_EXTRA` bytes.
pub const CRC_EXTRA_HEARTBEAT: u8 = 50;
pub const CRC_EXTRA_GPS_RAW_INT: u8 = 24;
pub const CRC_EXTRA_ATTITUDE: u8 = 39;
pub const CRC_EXTRA_GLOBAL_POSITION_INT: u8 = 104;
pub const CRC_EXTRA_VFR_HUD: u8 = 20;
pub const CRC_EXTRA_COMMAND_INT: u8 = 158;
pub const CRC_EXTRA_COMMAND_LONG: u8 = 152;
pub const CRC_EXTRA_COMMAND_ACK: u8 = 143;
pub const CRC_EXTRA_SET_ATTITUDE_TARGET: u8 = 49;
pub const CRC_EXTRA_VISION_POSITION_ESTIMATE: u8 = 158;
pub const CRC_EXTRA_ODOMETRY: u8 = 91;

/// Accumulate one byte into a MAVLink X.25 CRC-16/MCRF4XX state.
#[inline]
pub const fn x25_crc16_accumulate_byte(byte: u8, crc: u16) -> u16 {
    let mut tmp = byte ^ ((crc & 0x00FF) as u8);
    tmp ^= tmp << 4;
    let tmp16 = tmp as u16;
    (crc >> 8) ^ (tmp16 << 8) ^ (tmp16 << 3) ^ (tmp16 >> 4)
}

/// Accumulate a byte slice into an existing MAVLink X.25 CRC-16/MCRF4XX state.
pub const fn x25_crc16_accumulate(data: &[u8], mut crc: u16) -> u16 {
    let mut i = 0;
    while i < data.len() {
        crc = x25_crc16_accumulate_byte(data[i], crc);
        i += 1;
    }
    crc
}

/// Compute MAVLink X.25 CRC-16/MCRF4XX over `data` starting from `0xFFFF`.
pub const fn x25_crc16(data: &[u8]) -> u16 {
    x25_crc16_accumulate(data, X25_INIT_CRC)
}

/// Compute MAVLink 2.0 frame CRC over `header_no_stx` (9 bytes), `wire_payload`, and `crc_extra`.
pub const fn x25_crc16_frame(header_no_stx: &[u8], wire_payload: &[u8], crc_extra: u8) -> u16 {
    let crc = x25_crc16_accumulate(header_no_stx, X25_INIT_CRC);
    let crc = x25_crc16_accumulate(wire_payload, crc);
    x25_crc16_accumulate_byte(crc_extra, crc)
}

/// Look up the canonical `CRC_EXTRA` byte for a supported MAVLink 2.0 message ID.
pub const fn crc_extra_for_msgid(msgid: u32) -> Option<u8> {
    match msgid {
        MSGID_HEARTBEAT => Some(CRC_EXTRA_HEARTBEAT),
        MSGID_GPS_RAW_INT => Some(CRC_EXTRA_GPS_RAW_INT),
        MSGID_ATTITUDE => Some(CRC_EXTRA_ATTITUDE),
        MSGID_GLOBAL_POSITION_INT => Some(CRC_EXTRA_GLOBAL_POSITION_INT),
        MSGID_VFR_HUD => Some(CRC_EXTRA_VFR_HUD),
        MSGID_COMMAND_INT => Some(CRC_EXTRA_COMMAND_INT),
        MSGID_COMMAND_LONG => Some(CRC_EXTRA_COMMAND_LONG),
        MSGID_COMMAND_ACK => Some(CRC_EXTRA_COMMAND_ACK),
        MSGID_SET_ATTITUDE_TARGET => Some(CRC_EXTRA_SET_ATTITUDE_TARGET),
        MSGID_VISION_POSITION_ESTIMATE => Some(CRC_EXTRA_VISION_POSITION_ESTIMATE),
        MSGID_ODOMETRY => Some(CRC_EXTRA_ODOMETRY),
        _ => None,
    }
}

/// Compute official MAVLink `CRC_EXTRA` from wire-ordered `(base_type, field_name, array_len)` specs.
///
/// The caller must supply `wire_ordered_fields` already sorted in canonical MAVLink wire order
/// (descending primitive byte width, preserving XML declaration order on ties, base fields only).
pub const fn compute_crc_extra_ordered(
    message_name: &str,
    wire_ordered_fields: &[(&str, &str, u8)],
) -> u8 {
    let mut crc = x25_crc16_accumulate(message_name.as_bytes(), X25_INIT_CRC);
    crc = x25_crc16_accumulate_byte(b' ', crc);
    let mut i = 0;
    while i < wire_ordered_fields.len() {
        let (base_type, field_name, array_len) = wire_ordered_fields[i];
        crc = x25_crc16_accumulate(base_type.as_bytes(), crc);
        crc = x25_crc16_accumulate_byte(b' ', crc);
        crc = x25_crc16_accumulate(field_name.as_bytes(), crc);
        crc = x25_crc16_accumulate_byte(b' ', crc);
        if array_len > 0 {
            crc = x25_crc16_accumulate_byte(array_len, crc);
        }
        i += 1;
    }
    ((crc & 0x00FF) ^ (crc >> 8)) as u8
}
