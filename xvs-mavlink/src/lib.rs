//! OpenXVS v1.1.3 Standalone Zero-GPL `#![no_std]` Pure-Rust MAVLink 2.0 Crate.
//!
//! Strictly civil/dual-use unmanned aviation wire codec (`Apache-2.0 OR MIT`):
//! - `#![forbid(unsafe_code)]`, ZERO external dependencies, ZERO GPL, ZERO 5D002 TLS/AES crates.
//! - Compiles cleanly on bare-metal ARM Cortex-M7 (`--no-default-features --target thumbv7em-none-eabi`)
//!   AND host `std` with UDP loopback transport.
//! - Byte-for-byte wire parity with OpenXVS Python `hil_bridge.py` (`pod_daa_codec.py`,
//!   `arduplane_bridge.py`) and `px4_mavlink.py` across ArduPilot (`#0`, `#24`, `#30`, `#33`, `#74`,
//!   `#75`, `#76`, `#77`, `#82`) and PX4 (`#102`, `#331`) messages, including MAVLink 2.0 trailing-zero
//!   truncation, X.25 CRC-16/MCRF4XX, and 13-byte FIPS 180-4 SHA-256 frame signing.
//! - Hard-bans `#84 SET_POSITION_TARGET_LOCAL_NED`, enforces `NON_FLIGHT_SIM_ONLY` default lockout,
//!   enforces `#82` (`type_mask = 0x07`, `|roll| <= 35 deg`, `thrust >= 0.65`), and strictly enforces
//!   NED / FRD (`0` internal ENU).

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

pub mod crc;
pub mod error;
pub mod frame;
pub mod math;
pub mod messages;
pub mod safety;
pub mod sha256;

#[cfg(feature = "std")]
pub mod transport;

pub use crc::{
    compute_crc_extra_ordered, crc_extra_for_msgid, x25_crc16, x25_crc16_accumulate,
    x25_crc16_frame, CRC_EXTRA_ATTITUDE, CRC_EXTRA_COMMAND_ACK, CRC_EXTRA_COMMAND_INT,
    CRC_EXTRA_COMMAND_LONG, CRC_EXTRA_GLOBAL_POSITION_INT, CRC_EXTRA_GPS_RAW_INT,
    CRC_EXTRA_HEARTBEAT, CRC_EXTRA_ODOMETRY, CRC_EXTRA_SET_ATTITUDE_TARGET, CRC_EXTRA_VFR_HUD,
    CRC_EXTRA_VISION_POSITION_ESTIMATE,
};
pub use error::MavlinkError;
pub use frame::{
    decode_frame, encode_frame_into, encode_raw_frame_into, extract_next_frame, peek_header,
    truncate_mavlink_v2_payload, FrameHeader, Mavlink2Frame, Mavlink2Header, MAVLINK_IFLAG_SIGNED,
    MAVLINK_V2_CHECKSUM_LEN, MAVLINK_V2_HEADER_LEN, MAVLINK_V2_MAX_FRAME_LEN,
    MAVLINK_V2_MAX_PAYLOAD_LEN, MAVLINK_V2_OVERHEAD_LEN, MAVLINK_V2_SIGNED_OVERHEAD_LEN,
    MAVLINK_V2_STX,
};
#[cfg(feature = "std")]
pub use frame::encode_frame_vec;
pub use math::{euler_frd_to_quaternion_ned, quaternion_ned_to_euler_frd};
pub use messages::{
    make_upper_tri_6x6_covariance, Attitude, CommandAck, CommandInt, CommandLong,
    GlobalPositionInt, GpsRawInt, Heartbeat, MavlinkMessage, Odometry, SetAttitudeTarget, VfrHud,
    VisionPositionEstimate, COV21_DIAG_INDICES, COV21_LEN, MAV_ESTIMATOR_TYPE_GPS,
    MAV_ESTIMATOR_TYPE_GPS_INS, MAV_ESTIMATOR_TYPE_NAIVE, MAV_ESTIMATOR_TYPE_UNKNOWN,
    MAV_ESTIMATOR_TYPE_VIO, MAV_ESTIMATOR_TYPE_VISION, MSGID_ATTITUDE, MSGID_COMMAND_ACK,
    MSGID_COMMAND_INT, MSGID_COMMAND_LONG, MSGID_GLOBAL_POSITION_INT, MSGID_GPS_RAW_INT,
    MSGID_HEARTBEAT, MSGID_ODOMETRY, MSGID_SET_ATTITUDE_TARGET, MSGID_VFR_HUD,
    MSGID_VISION_POSITION_ESTIMATE,
};
pub use safety::{
    check_not_forbidden_msgid, Ekf3SourceSwitchLatch, Ekf3SwitchState, SafetyPolicy,
    ATTITUDE_TARGET_TYPEMASK_IGNORE_RATES, ATTITUDE_TARGET_TYPEMASK_THROTTLE_IGNORE,
    EKF3_SOURCE_GNSS, EKF3_SOURCE_VISION_OPTICAL, FORBIDDEN_MSG_ID_84,
    MAV_CMD_COMPONENT_ARM_DISARM, MAV_CMD_DO_REPOSITION, MAV_CMD_DO_SET_MODE,
    MAV_CMD_GUIDED_CHANGE_HEADING, MAV_CMD_NAV_LOITER_UNLIM, MAV_CMD_SET_EKF_SOURCE_SET,
    MAV_CMD_SET_MESSAGE_INTERVAL, MAV_FRAME_BODY_FRD, MAV_FRAME_GLOBAL, MAV_FRAME_GLOBAL_INT,
    MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, MAV_FRAME_LOCAL_ENU, MAV_FRAME_LOCAL_NED,
    MAX_ATTITUDE_PITCH_DEG, MAX_ATTITUDE_PITCH_RAD, MAX_ATTITUDE_ROLL_DEG, MAX_ATTITUDE_ROLL_RAD,
    MIN_ATTITUDE_THRUST_FLOOR, MIN_EKF3_REVERT_DWELL_S, NON_FLIGHT_WATERMARK_ASCII,
};
pub use sha256::{
    compute_mavlink_v2_signature, verify_mavlink_v2_signature, Sha256, SigningParams,
    MAVLINK_MAX_TIMESTAMP_48, MAVLINK_SIGNATURE_LEN, MAVLINK_SIGNING_KEY_LEN,
};
#[cfg(feature = "std")]
pub use transport::UdpMavlinkBridge;
