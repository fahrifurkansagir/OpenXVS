//! ArduPilot & PX4 MAVLink 2.0 message definitions, wire codecs, and fail-closed validators.
//!
//! Strictly NED / FRD coordinates (`0` internal ENU). Zero heap allocations (`#![no_std]`).

use crate::error::MavlinkError;
use crate::math::{euler_frd_to_quaternion_ned, quaternion_ned_to_euler_frd, sqrt_f64};
use crate::safety::{
    ATTITUDE_TARGET_TYPEMASK_IGNORE_RATES, EKF3_SOURCE_GNSS, EKF3_SOURCE_VISION_OPTICAL,
    Ekf3SwitchState, MAV_CMD_COMPONENT_ARM_DISARM, MAV_CMD_DO_REPOSITION, MAV_CMD_DO_SET_MODE,
    MAV_CMD_GUIDED_CHANGE_HEADING, MAV_CMD_NAV_LOITER_UNLIM, MAV_CMD_SET_EKF_SOURCE_SET,
    MAV_CMD_SET_MESSAGE_INTERVAL, MAV_FRAME_BODY_FRD, MAV_FRAME_GLOBAL,
    MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, MAV_FRAME_LOCAL_ENU, MAV_FRAME_LOCAL_NED,
    MAX_ATTITUDE_PITCH_RAD, MAX_ATTITUDE_ROLL_RAD, MIN_ATTITUDE_THRUST_FLOOR,
};

/// Supported ArduPilot & PX4 MAVLink 2.0 message IDs.
pub const MSGID_HEARTBEAT: u32 = 0;
pub const MSGID_GPS_RAW_INT: u32 = 24;
pub const MSGID_ATTITUDE: u32 = 30;
pub const MSGID_GLOBAL_POSITION_INT: u32 = 33;
pub const MSGID_VFR_HUD: u32 = 74;
pub const MSGID_COMMAND_INT: u32 = 75;
pub const MSGID_COMMAND_LONG: u32 = 76;
pub const MSGID_COMMAND_ACK: u32 = 77;
pub const MSGID_SET_ATTITUDE_TARGET: u32 = 82;
pub const MSGID_VISION_POSITION_ESTIMATE: u32 = 102;
pub const MSGID_ODOMETRY: u32 = 331;

/// Exact full wire payload sizes (bytes).
pub const WIRE_LEN_HEARTBEAT: usize = 9;
pub const WIRE_LEN_GPS_RAW_INT_BASE: usize = 30;
pub const WIRE_LEN_GPS_RAW_INT_V2: usize = 52;
pub const WIRE_LEN_ATTITUDE: usize = 28;
pub const WIRE_LEN_GLOBAL_POSITION_INT: usize = 28;
pub const WIRE_LEN_VFR_HUD: usize = 20;
pub const WIRE_LEN_COMMAND_INT: usize = 35;
pub const WIRE_LEN_COMMAND_LONG: usize = 33;
pub const WIRE_LEN_COMMAND_ACK_V2: usize = 10;
pub const WIRE_LEN_SET_ATTITUDE_TARGET: usize = 39;
pub const WIRE_LEN_SET_ATTITUDE_TARGET_MAX: usize = 51;
pub const WIRE_LEN_VISION_POSITION_ESTIMATE: usize = 117;
pub const WIRE_LEN_ODOMETRY: usize = 233;

/// Upper-triangular 6x6 covariance array length and diagonal indices.
pub const COV21_LEN: usize = 21;
pub const COV21_DIAG_INDICES: [usize; 6] = [0, 6, 11, 15, 18, 20];
pub const QUATERNION_NORM_TOL: f64 = 1e-2;

/// PX4 `MAV_ESTIMATOR_TYPE` constants (`common.xml`).
pub const MAV_ESTIMATOR_TYPE_UNKNOWN: u8 = 0;
pub const MAV_ESTIMATOR_TYPE_NAIVE: u8 = 1;
pub const MAV_ESTIMATOR_TYPE_VISION: u8 = 3;
pub const MAV_ESTIMATOR_TYPE_VIO: u8 = 4;
pub const MAV_ESTIMATOR_TYPE_GPS: u8 = 5;
pub const MAV_ESTIMATOR_TYPE_GPS_INS: u8 = 6;

const MIN_GLOBAL_POSITION_ALT_MM: i32 = -1_000_000;
const MAX_GLOBAL_POSITION_ALT_MM: i32 = 100_000_000;
const MAV_HEADING_UNKNOWN_CDEG: u16 = 65_535;
const G_ACCEL_MPS2: f64 = 9.80665;

// ---- Byte-slice little-endian helpers (zero-unsafe, zero-panic) ----

#[inline]
fn put_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn put_i16(buf: &mut [u8], off: usize, v: i16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn put_i32(buf: &mut [u8], off: usize, v: i32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn put_f32(buf: &mut [u8], off: usize, v: f32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn get_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}
#[inline]
fn get_i16(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([buf[off], buf[off + 1]])
}
#[inline]
fn get_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}
#[inline]
fn get_i32(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}
#[inline]
fn get_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}
#[inline]
fn get_f32(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn require_finite_f32(name: &'static str, v: f32) -> Result<f32, MavlinkError> {
    if !v.is_finite() {
        return Err(MavlinkError::NonFiniteField(name));
    }
    Ok(v)
}

#[inline]
fn wrap_deg_360(deg: f32) -> f32 {
    let r = deg % 360.0;
    if r < 0.0 {
        let wrapped = r + 360.0;
        if wrapped >= 360.0 {
            0.0
        } else {
            wrapped
        }
    } else if r == 0.0 {
        0.0
    } else {
        r
    }
}

fn validate_cov21(name: &'static str, cov: &[f32; COV21_LEN]) -> Result<(), MavlinkError> {
    for (idx, &val) in cov.iter().enumerate() {
        if !val.is_finite() {
            return Err(MavlinkError::NonFiniteField(name));
        }
        if COV21_DIAG_INDICES.contains(&idx) && val < 0.0 {
            return Err(MavlinkError::NegativeVariance {
                field: name,
                index: idx,
            });
        }
    }
    Ok(())
}

fn validate_unit_quaternion(q: &[f32; 4]) -> Result<(), MavlinkError> {
    for &c in q {
        if !c.is_finite() {
            return Err(MavlinkError::NonFiniteField("q"));
        }
    }
    let w = q[0] as f64;
    let x = q[1] as f64;
    let y = q[2] as f64;
    let z = q[3] as f64;
    let norm = sqrt_f64(w * w + x * x + y * y + z * z);
    if !norm.is_finite() || (norm - 1.0).abs() > QUATERNION_NORM_TOL {
        return Err(MavlinkError::NonUnitQuaternion);
    }
    Ok(())
}

/// Build a diagonal 21-float upper-triangular 6x6 covariance array (all variances finite `>= 0.0`).
pub fn make_upper_tri_6x6_covariance(diags: [f32; 6]) -> Result<[f32; COV21_LEN], MavlinkError> {
    let mut out = [0.0f32; COV21_LEN];
    for (slot, &v) in diags.iter().enumerate() {
        if !v.is_finite() {
            return Err(MavlinkError::NonFiniteField("covariance_diag"));
        }
        if v < 0.0 {
            return Err(MavlinkError::NegativeVariance {
                field: "covariance",
                index: COV21_DIAG_INDICES[slot],
            });
        }
        out[COV21_DIAG_INDICES[slot]] = v;
    }
    Ok(out)
}

// ---- Message Definitions ----

/// MAVLink `#0 HEARTBEAT` (`CRC_EXTRA = 50`, 9 B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Heartbeat {
    pub custom_mode: u32,
    pub mav_type: u8,
    pub autopilot: u8,
    pub base_mode: u8,
    pub system_status: u8,
    pub mavlink_version: u8,
}

impl Default for Heartbeat {
    fn default() -> Self {
        Self {
            custom_mode: 0,
            mav_type: 18, // MAV_TYPE_ONBOARD_CONTROLLER
            autopilot: 8, // MAV_AUTOPILOT_INVALID (companion)
            base_mode: 0,
            system_status: 4, // MAV_STATE_ACTIVE
            mavlink_version: 3,
        }
    }
}

impl Heartbeat {
    pub fn pack_payload(&self, out: &mut [u8]) -> Result<usize, MavlinkError> {
        if out.len() < WIRE_LEN_HEARTBEAT {
            return Err(MavlinkError::BufferTooSmall {
                needed: WIRE_LEN_HEARTBEAT,
                available: out.len(),
            });
        }
        put_u32(out, 0, self.custom_mode);
        out[4] = self.mav_type;
        out[5] = self.autopilot;
        out[6] = self.base_mode;
        out[7] = self.system_status;
        out[8] = self.mavlink_version;
        Ok(WIRE_LEN_HEARTBEAT)
    }

    pub fn unpack_payload(raw_padded: &[u8]) -> Result<Self, MavlinkError> {
        if raw_padded.len() < WIRE_LEN_HEARTBEAT {
            return Err(MavlinkError::FrameLengthMismatch {
                got: raw_padded.len(),
                expected: WIRE_LEN_HEARTBEAT,
            });
        }
        Ok(Self {
            custom_mode: get_u32(raw_padded, 0),
            mav_type: raw_padded[4],
            autopilot: raw_padded[5],
            base_mode: raw_padded[6],
            system_status: raw_padded[7],
            mavlink_version: raw_padded[8],
        })
    }
}

/// MAVLink `#24 GPS_RAW_INT` (`CRC_EXTRA = 24`, 30 B base / 52 B v2 extensions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpsRawInt {
    pub time_usec: u64,
    pub lat: i32,
    pub lon: i32,
    pub alt: i32,
    pub eph: u16,
    pub epv: u16,
    pub vel: u16,
    pub cog: u16,
    pub fix_type: u8,
    pub satellites_visible: u8,
    pub alt_ellipsoid: i32,
    pub h_acc: u32,
    pub v_acc: u32,
    pub vel_acc: u32,
    pub hdg_acc: u32,
    pub yaw: u16,
}

impl GpsRawInt {
    pub fn validate(&self) -> Result<(), MavlinkError> {
        if !(-900_000_000..=900_000_000).contains(&self.lat) {
            return Err(MavlinkError::InvalidFieldRange("gps_raw_int.lat"));
        }
        if !(-1_800_000_000..=1_800_000_000).contains(&self.lon) {
            return Err(MavlinkError::InvalidFieldRange("gps_raw_int.lon"));
        }
        Ok(())
    }

    pub fn pack_payload(&self, out: &mut [u8]) -> Result<usize, MavlinkError> {
        self.validate()?;
        if out.len() < WIRE_LEN_GPS_RAW_INT_V2 {
            return Err(MavlinkError::BufferTooSmall {
                needed: WIRE_LEN_GPS_RAW_INT_V2,
                available: out.len(),
            });
        }
        put_u64(out, 0, self.time_usec);
        put_i32(out, 8, self.lat);
        put_i32(out, 12, self.lon);
        put_i32(out, 16, self.alt);
        put_u16(out, 20, self.eph);
        put_u16(out, 22, self.epv);
        put_u16(out, 24, self.vel);
        put_u16(out, 26, self.cog);
        out[28] = self.fix_type;
        out[29] = self.satellites_visible;
        put_i32(out, 30, self.alt_ellipsoid);
        put_u32(out, 34, self.h_acc);
        put_u32(out, 38, self.v_acc);
        put_u32(out, 42, self.vel_acc);
        put_u32(out, 46, self.hdg_acc);
        put_u16(out, 50, self.yaw);
        Ok(WIRE_LEN_GPS_RAW_INT_V2)
    }

    pub fn unpack_payload(raw_padded: &[u8]) -> Result<Self, MavlinkError> {
        if raw_padded.len() < WIRE_LEN_GPS_RAW_INT_V2 {
            return Err(MavlinkError::FrameLengthMismatch {
                got: raw_padded.len(),
                expected: WIRE_LEN_GPS_RAW_INT_V2,
            });
        }
        let msg = Self {
            time_usec: get_u64(raw_padded, 0),
            lat: get_i32(raw_padded, 8),
            lon: get_i32(raw_padded, 12),
            alt: get_i32(raw_padded, 16),
            eph: get_u16(raw_padded, 20),
            epv: get_u16(raw_padded, 22),
            vel: get_u16(raw_padded, 24),
            cog: get_u16(raw_padded, 26),
            fix_type: raw_padded[28],
            satellites_visible: raw_padded[29],
            alt_ellipsoid: get_i32(raw_padded, 30),
            h_acc: get_u32(raw_padded, 34),
            v_acc: get_u32(raw_padded, 38),
            vel_acc: get_u32(raw_padded, 42),
            hdg_acc: get_u32(raw_padded, 46),
            yaw: get_u16(raw_padded, 50),
        };
        msg.validate()?;
        Ok(msg)
    }
}

/// MAVLink `#30 ATTITUDE` (`CRC_EXTRA = 39`, 28 B, strictly NED/FRD Euler angles in rad).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Attitude {
    pub time_boot_ms: u32,
    pub roll: f32,
    pub pitch: f32,
    pub yaw: f32,
    pub rollspeed: f32,
    pub pitchspeed: f32,
    pub yawspeed: f32,
}

impl Attitude {
    pub fn validate(&self) -> Result<(), MavlinkError> {
        require_finite_f32("attitude.roll", self.roll)?;
        require_finite_f32("attitude.pitch", self.pitch)?;
        require_finite_f32("attitude.yaw", self.yaw)?;
        require_finite_f32("attitude.rollspeed", self.rollspeed)?;
        require_finite_f32("attitude.pitchspeed", self.pitchspeed)?;
        require_finite_f32("attitude.yawspeed", self.yawspeed)?;
        Ok(())
    }

    pub fn pack_payload(&self, out: &mut [u8]) -> Result<usize, MavlinkError> {
        self.validate()?;
        if out.len() < WIRE_LEN_ATTITUDE {
            return Err(MavlinkError::BufferTooSmall {
                needed: WIRE_LEN_ATTITUDE,
                available: out.len(),
            });
        }
        put_u32(out, 0, self.time_boot_ms);
        put_f32(out, 4, self.roll);
        put_f32(out, 8, self.pitch);
        put_f32(out, 12, self.yaw);
        put_f32(out, 16, self.rollspeed);
        put_f32(out, 20, self.pitchspeed);
        put_f32(out, 24, self.yawspeed);
        Ok(WIRE_LEN_ATTITUDE)
    }

    pub fn unpack_payload(raw_padded: &[u8]) -> Result<Self, MavlinkError> {
        if raw_padded.len() < WIRE_LEN_ATTITUDE {
            return Err(MavlinkError::FrameLengthMismatch {
                got: raw_padded.len(),
                expected: WIRE_LEN_ATTITUDE,
            });
        }
        let msg = Self {
            time_boot_ms: get_u32(raw_padded, 0),
            roll: get_f32(raw_padded, 4),
            pitch: get_f32(raw_padded, 8),
            yaw: get_f32(raw_padded, 12),
            rollspeed: get_f32(raw_padded, 16),
            pitchspeed: get_f32(raw_padded, 20),
            yawspeed: get_f32(raw_padded, 24),
        };
        msg.validate()?;
        Ok(msg)
    }
}

/// MAVLink `#33 GLOBAL_POSITION_INT` (`CRC_EXTRA = 104`, 28 B, strictly NED velocities).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalPositionInt {
    pub time_boot_ms: u32,
    pub lat_e7: i32,
    pub lon_e7: i32,
    pub alt_mm: i32,
    pub relative_alt_mm: i32,
    pub vx_cms: i16,
    pub vy_cms: i16,
    pub vz_cms: i16,
    pub hdg_cdeg: u16,
}

impl GlobalPositionInt {
    pub fn validate(&self) -> Result<(), MavlinkError> {
        if !(-900_000_000..=900_000_000).contains(&self.lat_e7) {
            return Err(MavlinkError::InvalidFieldRange("global_position_int.lat"));
        }
        if !(-1_800_000_000..=1_800_000_000).contains(&self.lon_e7) {
            return Err(MavlinkError::InvalidFieldRange("global_position_int.lon"));
        }
        if !(MIN_GLOBAL_POSITION_ALT_MM..=MAX_GLOBAL_POSITION_ALT_MM).contains(&self.alt_mm) {
            return Err(MavlinkError::InvalidFieldRange("global_position_int.alt"));
        }
        if !(MIN_GLOBAL_POSITION_ALT_MM..=MAX_GLOBAL_POSITION_ALT_MM)
            .contains(&self.relative_alt_mm)
        {
            return Err(MavlinkError::InvalidFieldRange(
                "global_position_int.relative_alt",
            ));
        }
        if !(self.hdg_cdeg <= 36_000 || self.hdg_cdeg == MAV_HEADING_UNKNOWN_CDEG) {
            return Err(MavlinkError::InvalidFieldRange("global_position_int.hdg"));
        }
        Ok(())
    }

    /// Latitude in degrees.
    pub fn lat_deg(&self) -> f64 {
        (self.lat_e7 as f64) * 1e-7
    }

    /// Longitude in degrees.
    pub fn lon_deg(&self) -> f64 {
        (self.lon_e7 as f64) * 1e-7
    }

    /// Altitude above MSL in meters (`NED down = -alt_msl_m`).
    pub fn alt_msl_m(&self) -> f64 {
        (self.alt_mm as f64) * 1e-3
    }

    /// Strictly NED Down coordinate in meters (`-alt_msl_m`).
    pub fn down_m(&self) -> f64 {
        -self.alt_msl_m()
    }

    pub fn pack_payload(&self, out: &mut [u8]) -> Result<usize, MavlinkError> {
        self.validate()?;
        if out.len() < WIRE_LEN_GLOBAL_POSITION_INT {
            return Err(MavlinkError::BufferTooSmall {
                needed: WIRE_LEN_GLOBAL_POSITION_INT,
                available: out.len(),
            });
        }
        put_u32(out, 0, self.time_boot_ms);
        put_i32(out, 4, self.lat_e7);
        put_i32(out, 8, self.lon_e7);
        put_i32(out, 12, self.alt_mm);
        put_i32(out, 16, self.relative_alt_mm);
        put_i16(out, 20, self.vx_cms);
        put_i16(out, 22, self.vy_cms);
        put_i16(out, 24, self.vz_cms);
        put_u16(out, 26, self.hdg_cdeg);
        Ok(WIRE_LEN_GLOBAL_POSITION_INT)
    }

    pub fn unpack_payload(raw_padded: &[u8]) -> Result<Self, MavlinkError> {
        if raw_padded.len() < WIRE_LEN_GLOBAL_POSITION_INT {
            return Err(MavlinkError::FrameLengthMismatch {
                got: raw_padded.len(),
                expected: WIRE_LEN_GLOBAL_POSITION_INT,
            });
        }
        let msg = Self {
            time_boot_ms: get_u32(raw_padded, 0),
            lat_e7: get_i32(raw_padded, 4),
            lon_e7: get_i32(raw_padded, 8),
            alt_mm: get_i32(raw_padded, 12),
            relative_alt_mm: get_i32(raw_padded, 16),
            vx_cms: get_i16(raw_padded, 20),
            vy_cms: get_i16(raw_padded, 22),
            vz_cms: get_i16(raw_padded, 24),
            hdg_cdeg: get_u16(raw_padded, 26),
        };
        msg.validate()?;
        Ok(msg)
    }
}

/// MAVLink `#74 VFR_HUD` (`CRC_EXTRA = 20`, 20 B).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VfrHud {
    pub airspeed: f32,
    pub groundspeed: f32,
    pub heading: i16,
    pub throttle: u16,
    pub alt: f32,
    pub climb: f32,
}

impl VfrHud {
    pub fn validate(&self) -> Result<(), MavlinkError> {
        let ias = require_finite_f32("vfr_hud.airspeed", self.airspeed)?;
        let gs = require_finite_f32("vfr_hud.groundspeed", self.groundspeed)?;
        require_finite_f32("vfr_hud.alt", self.alt)?;
        require_finite_f32("vfr_hud.climb", self.climb)?;
        if ias < 0.0 {
            return Err(MavlinkError::InvalidFieldRange("vfr_hud.airspeed"));
        }
        if gs < 0.0 {
            return Err(MavlinkError::InvalidFieldRange("vfr_hud.groundspeed"));
        }
        if !(0..=360).contains(&self.heading) {
            return Err(MavlinkError::InvalidFieldRange("vfr_hud.heading"));
        }
        if self.throttle > 100 {
            return Err(MavlinkError::InvalidFieldRange("vfr_hud.throttle"));
        }
        Ok(())
    }

    pub fn pack_payload(&self, out: &mut [u8]) -> Result<usize, MavlinkError> {
        self.validate()?;
        if out.len() < WIRE_LEN_VFR_HUD {
            return Err(MavlinkError::BufferTooSmall {
                needed: WIRE_LEN_VFR_HUD,
                available: out.len(),
            });
        }
        // Canonical wire order: 4 floats first (airspeed, groundspeed, alt, climb), then heading, throttle.
        put_f32(out, 0, self.airspeed);
        put_f32(out, 4, self.groundspeed);
        put_f32(out, 8, self.alt);
        put_f32(out, 12, self.climb);
        put_i16(out, 16, self.heading);
        put_u16(out, 18, self.throttle);
        Ok(WIRE_LEN_VFR_HUD)
    }

    pub fn unpack_payload(raw_padded: &[u8]) -> Result<Self, MavlinkError> {
        if raw_padded.len() < WIRE_LEN_VFR_HUD {
            return Err(MavlinkError::FrameLengthMismatch {
                got: raw_padded.len(),
                expected: WIRE_LEN_VFR_HUD,
            });
        }
        let msg = Self {
            airspeed: get_f32(raw_padded, 0),
            groundspeed: get_f32(raw_padded, 4),
            alt: get_f32(raw_padded, 8),
            climb: get_f32(raw_padded, 12),
            heading: get_i16(raw_padded, 16),
            throttle: get_u16(raw_padded, 18),
        };
        msg.validate()?;
        Ok(msg)
    }
}

/// MAVLink `#75 COMMAND_INT` (`CRC_EXTRA = 158`, 35 B) — guided reposition / heading / loiter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommandInt {
    pub command: u16,
    pub frame: u8,
    pub param1: f32,
    pub param2: f32,
    pub param3: f32,
    pub param4: f32,
    pub x: i32,
    pub y: i32,
    pub z: f32,
    pub target_system: u8,
    pub target_component: u8,
    pub current: u8,
    pub autocontinue: u8,
}

impl CommandInt {
    /// Construct a fixed-wing guided reposition `#75 COMMAND_INT` (`MAV_CMD_DO_REPOSITION = 192`).
    pub fn do_reposition(
        lat_e7: i32,
        lon_e7: i32,
        alt_m: f32,
        airspeed_mps: f32,
        loiter_radius_m: f32,
        target_system: u8,
        target_component: u8,
    ) -> Result<Self, MavlinkError> {
        if !(-900_000_000..=900_000_000).contains(&lat_e7) {
            return Err(MavlinkError::InvalidFieldRange("command_int.lat_e7"));
        }
        if !(-1_800_000_000..=1_800_000_000).contains(&lon_e7) {
            return Err(MavlinkError::InvalidFieldRange("command_int.lon_e7"));
        }
        let msg = Self {
            command: MAV_CMD_DO_REPOSITION,
            frame: MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
            param1: require_finite_f32("airspeed_mps", airspeed_mps)?,
            param2: 0.0,
            param3: require_finite_f32("loiter_radius_m", loiter_radius_m)?,
            param4: 0.0,
            x: lat_e7,
            y: lon_e7,
            z: require_finite_f32("alt_m", alt_m)?,
            target_system,
            target_component,
            current: 0,
            autocontinue: 0,
        };
        msg.validate()?;
        Ok(msg)
    }

    /// Construct a guided heading change `#75 COMMAND_INT` (`MAV_CMD_GUIDED_CHANGE_HEADING = 43002`).
    #[allow(clippy::too_many_arguments)]
    pub fn guided_change_heading(
        heading_type: u8,
        target_heading_deg: f32,
        bank_rad: f32,
        lat_e7: i32,
        lon_e7: i32,
        alt_m: f32,
        target_system: u8,
        target_component: u8,
    ) -> Result<Self, MavlinkError> {
        if heading_type > 1 {
            return Err(MavlinkError::InvalidFieldRange("heading_type"));
        }
        let hdg = wrap_deg_360(require_finite_f32("target_heading_deg", target_heading_deg)?);
        let bank = require_finite_f32("bank_rad", bank_rad)?
            .clamp(-MAX_ATTITUDE_ROLL_RAD, MAX_ATTITUDE_ROLL_RAD);
        let abs_bank = (bank as f64).abs();
        let (sb, cb) = crate::math::sin_cos_f64(abs_bank);
        let tan_bank = sb / cb;
        let centripetal = (G_ACCEL_MPS2 * tan_bank).max(0.5) as f32;
        let msg = Self {
            command: MAV_CMD_GUIDED_CHANGE_HEADING,
            frame: MAV_FRAME_GLOBAL,
            param1: heading_type as f32,
            param2: hdg,
            param3: centripetal,
            param4: 0.0,
            x: lat_e7,
            y: lon_e7,
            z: require_finite_f32("alt_m", alt_m)?,
            target_system,
            target_component,
            current: 0,
            autocontinue: 0,
        };
        msg.validate()?;
        Ok(msg)
    }

    /// Construct a guided unlimited loiter `#75 COMMAND_INT` (`MAV_CMD_NAV_LOITER_UNLIM = 17`).
    pub fn loiter_unlim(
        lat_e7: i32,
        lon_e7: i32,
        alt_m: f32,
        radius_m: f32,
        target_system: u8,
        target_component: u8,
    ) -> Result<Self, MavlinkError> {
        if !(-900_000_000..=900_000_000).contains(&lat_e7) {
            return Err(MavlinkError::InvalidFieldRange("command_int.lat_e7"));
        }
        if !(-1_800_000_000..=1_800_000_000).contains(&lon_e7) {
            return Err(MavlinkError::InvalidFieldRange("command_int.lon_e7"));
        }
        let msg = Self {
            command: MAV_CMD_NAV_LOITER_UNLIM,
            frame: MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
            param1: 0.0,
            param2: 0.0,
            param3: require_finite_f32("radius_m", radius_m)?,
            param4: 0.0,
            x: lat_e7,
            y: lon_e7,
            z: require_finite_f32("alt_m", alt_m)?,
            target_system,
            target_component,
            current: 0,
            autocontinue: 0,
        };
        msg.validate()?;
        Ok(msg)
    }

    pub fn validate(&self) -> Result<(), MavlinkError> {
        if self.frame == MAV_FRAME_LOCAL_ENU {
            return Err(MavlinkError::ForbiddenFrame {
                field: "command_int.frame",
                got: self.frame,
                expected: MAV_FRAME_LOCAL_NED,
            });
        }
        require_finite_f32("command_int.param1", self.param1)?;
        require_finite_f32("command_int.param2", self.param2)?;
        require_finite_f32("command_int.param3", self.param3)?;
        require_finite_f32("command_int.param4", self.param4)?;
        require_finite_f32("command_int.z", self.z)?;
        Ok(())
    }

    pub fn pack_payload(&self, out: &mut [u8]) -> Result<usize, MavlinkError> {
        self.validate()?;
        if out.len() < WIRE_LEN_COMMAND_INT {
            return Err(MavlinkError::BufferTooSmall {
                needed: WIRE_LEN_COMMAND_INT,
                available: out.len(),
            });
        }
        put_f32(out, 0, self.param1);
        put_f32(out, 4, self.param2);
        put_f32(out, 8, self.param3);
        put_f32(out, 12, self.param4);
        put_i32(out, 16, self.x);
        put_i32(out, 20, self.y);
        put_f32(out, 24, self.z);
        put_u16(out, 28, self.command);
        out[30] = self.target_system;
        out[31] = self.target_component;
        out[32] = self.frame;
        out[33] = self.current;
        out[34] = self.autocontinue;
        Ok(WIRE_LEN_COMMAND_INT)
    }

    pub fn unpack_payload(raw_padded: &[u8]) -> Result<Self, MavlinkError> {
        if raw_padded.len() < WIRE_LEN_COMMAND_INT {
            return Err(MavlinkError::FrameLengthMismatch {
                got: raw_padded.len(),
                expected: WIRE_LEN_COMMAND_INT,
            });
        }
        let msg = Self {
            param1: get_f32(raw_padded, 0),
            param2: get_f32(raw_padded, 4),
            param3: get_f32(raw_padded, 8),
            param4: get_f32(raw_padded, 12),
            x: get_i32(raw_padded, 16),
            y: get_i32(raw_padded, 20),
            z: get_f32(raw_padded, 24),
            command: get_u16(raw_padded, 28),
            target_system: raw_padded[30],
            target_component: raw_padded[31],
            frame: raw_padded[32],
            current: raw_padded[33],
            autocontinue: raw_padded[34],
        };
        msg.validate()?;
        Ok(msg)
    }
}

/// MAVLink `#76 COMMAND_LONG` (`CRC_EXTRA = 152`, 33 B).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommandLong {
    pub command: u16,
    pub param1: f32,
    pub param2: f32,
    pub param3: f32,
    pub param4: f32,
    pub param5: f32,
    pub param6: f32,
    pub param7: f32,
    pub target_system: u8,
    pub target_component: u8,
    pub confirmation: u8,
}

impl CommandLong {
    /// Construct `#76 COMMAND_LONG(42007)` EKF3 source-set switch (`1 = GNSS`, `2 = Vision`).
    pub fn ekf3_source_switch(
        source_set: u8,
        target_system: u8,
        target_component: u8,
        confirmation: u8,
    ) -> Result<Self, MavlinkError> {
        if source_set != EKF3_SOURCE_GNSS && source_set != EKF3_SOURCE_VISION_OPTICAL {
            return Err(MavlinkError::InvalidFieldRange("ekf3_source_set"));
        }
        Ok(Self {
            command: MAV_CMD_SET_EKF_SOURCE_SET,
            param1: source_set as f32,
            param2: 0.0,
            param3: 0.0,
            param4: 0.0,
            param5: 0.0,
            param6: 0.0,
            param7: 0.0,
            target_system,
            target_component,
            confirmation,
        })
    }

    /// Construct latch-gated `#76 COMMAND_LONG(42007)` strictly authorized by [`Ekf3SwitchState`].
    pub fn from_ekf3_latch(
        state: Ekf3SwitchState,
        target_system: u8,
        target_component: u8,
        confirmation: u8,
    ) -> Result<Self, MavlinkError> {
        if state.mav_cmd_id != Some(MAV_CMD_SET_EKF_SOURCE_SET) {
            return Err(MavlinkError::LatchNotAuthorized);
        }
        let src = state
            .commanded_source
            .ok_or(MavlinkError::LatchNotAuthorized)?;
        Self::ekf3_source_switch(src, target_system, target_component, confirmation)
    }

    /// Construct `#76 COMMAND_LONG(43002)` (`MAV_CMD_GUIDED_CHANGE_HEADING`).
    pub fn guided_change_heading(
        heading_type: u8,
        target_heading_deg: f32,
        centripetal_accel_mps2: f32,
        target_system: u8,
        target_component: u8,
    ) -> Result<Self, MavlinkError> {
        if heading_type > 1 {
            return Err(MavlinkError::InvalidFieldRange("heading_type"));
        }
        let msg = Self {
            command: MAV_CMD_GUIDED_CHANGE_HEADING,
            param1: heading_type as f32,
            param2: wrap_deg_360(require_finite_f32("target_heading_deg", target_heading_deg)?),
            param3: require_finite_f32("centripetal_accel_mps2", centripetal_accel_mps2)?,
            param4: 0.0,
            param5: 0.0,
            param6: 0.0,
            param7: 0.0,
            target_system,
            target_component,
            confirmation: 0,
        };
        msg.validate()?;
        Ok(msg)
    }

    /// Construct `#76 COMMAND_LONG(192)` (`MAV_CMD_DO_REPOSITION`).
    pub fn do_reposition(
        airspeed_mps: f32,
        lat_deg: f32,
        lon_deg: f32,
        alt_m: f32,
        target_system: u8,
        target_component: u8,
    ) -> Result<Self, MavlinkError> {
        let msg = Self {
            command: MAV_CMD_DO_REPOSITION,
            param1: require_finite_f32("airspeed_mps", airspeed_mps)?,
            param2: 0.0,
            param3: 0.0,
            param4: 0.0,
            param5: require_finite_f32("lat_deg", lat_deg)?,
            param6: require_finite_f32("lon_deg", lon_deg)?,
            param7: require_finite_f32("alt_m", alt_m)?,
            target_system,
            target_component,
            confirmation: 0,
        };
        msg.validate()?;
        Ok(msg)
    }

    /// Construct `#76 COMMAND_LONG(176)` (`MAV_CMD_DO_SET_MODE`).
    pub fn do_set_mode(
        base_mode: f32,
        custom_mode: f32,
        target_system: u8,
        target_component: u8,
    ) -> Result<Self, MavlinkError> {
        let msg = Self {
            command: MAV_CMD_DO_SET_MODE,
            param1: require_finite_f32("base_mode", base_mode)?,
            param2: require_finite_f32("custom_mode", custom_mode)?,
            param3: 0.0,
            param4: 0.0,
            param5: 0.0,
            param6: 0.0,
            param7: 0.0,
            target_system,
            target_component,
            confirmation: 0,
        };
        msg.validate()?;
        Ok(msg)
    }

    /// Construct `#76 COMMAND_LONG(400)` (`MAV_CMD_COMPONENT_ARM_DISARM`).
    pub fn arm_disarm(
        arm: bool,
        force_magic: f32,
        target_system: u8,
        target_component: u8,
    ) -> Result<Self, MavlinkError> {
        let msg = Self {
            command: MAV_CMD_COMPONENT_ARM_DISARM,
            param1: if arm { 1.0 } else { 0.0 },
            param2: require_finite_f32("force_magic", force_magic)?,
            param3: 0.0,
            param4: 0.0,
            param5: 0.0,
            param6: 0.0,
            param7: 0.0,
            target_system,
            target_component,
            confirmation: 0,
        };
        msg.validate()?;
        Ok(msg)
    }

    /// Construct `#76 COMMAND_LONG(511)` (`MAV_CMD_SET_MESSAGE_INTERVAL`).
    pub fn set_message_interval(
        msgid: u32,
        interval_us: f32,
        target_system: u8,
        target_component: u8,
    ) -> Result<Self, MavlinkError> {
        let msg = Self {
            command: MAV_CMD_SET_MESSAGE_INTERVAL,
            param1: msgid as f32,
            param2: require_finite_f32("interval_us", interval_us)?,
            param3: 0.0,
            param4: 0.0,
            param5: 0.0,
            param6: 0.0,
            param7: 0.0,
            target_system,
            target_component,
            confirmation: 0,
        };
        msg.validate()?;
        Ok(msg)
    }

    pub fn validate(&self) -> Result<(), MavlinkError> {
        require_finite_f32("command_long.param1", self.param1)?;
        require_finite_f32("command_long.param2", self.param2)?;
        require_finite_f32("command_long.param3", self.param3)?;
        require_finite_f32("command_long.param4", self.param4)?;
        require_finite_f32("command_long.param5", self.param5)?;
        require_finite_f32("command_long.param6", self.param6)?;
        require_finite_f32("command_long.param7", self.param7)?;
        Ok(())
    }

    pub fn pack_payload(&self, out: &mut [u8]) -> Result<usize, MavlinkError> {
        self.validate()?;
        if out.len() < WIRE_LEN_COMMAND_LONG {
            return Err(MavlinkError::BufferTooSmall {
                needed: WIRE_LEN_COMMAND_LONG,
                available: out.len(),
            });
        }
        put_f32(out, 0, self.param1);
        put_f32(out, 4, self.param2);
        put_f32(out, 8, self.param3);
        put_f32(out, 12, self.param4);
        put_f32(out, 16, self.param5);
        put_f32(out, 20, self.param6);
        put_f32(out, 24, self.param7);
        put_u16(out, 28, self.command);
        out[30] = self.target_system;
        out[31] = self.target_component;
        out[32] = self.confirmation;
        Ok(WIRE_LEN_COMMAND_LONG)
    }

    pub fn unpack_payload(raw_padded: &[u8]) -> Result<Self, MavlinkError> {
        if raw_padded.len() < WIRE_LEN_COMMAND_LONG {
            return Err(MavlinkError::FrameLengthMismatch {
                got: raw_padded.len(),
                expected: WIRE_LEN_COMMAND_LONG,
            });
        }
        let msg = Self {
            param1: get_f32(raw_padded, 0),
            param2: get_f32(raw_padded, 4),
            param3: get_f32(raw_padded, 8),
            param4: get_f32(raw_padded, 12),
            param5: get_f32(raw_padded, 16),
            param6: get_f32(raw_padded, 20),
            param7: get_f32(raw_padded, 24),
            command: get_u16(raw_padded, 28),
            target_system: raw_padded[30],
            target_component: raw_padded[31],
            confirmation: raw_padded[32],
        };
        msg.validate()?;
        Ok(msg)
    }
}

/// MAVLink `#77 COMMAND_ACK` (`CRC_EXTRA = 143`, 3 B base / 10 B v2 extensions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandAck {
    pub command: u16,
    pub result: u8,
    pub progress: u8,
    pub result_param2: i32,
    pub target_system: u8,
    pub target_component: u8,
}

impl CommandAck {
    pub fn pack_payload(&self, out: &mut [u8]) -> Result<usize, MavlinkError> {
        if out.len() < WIRE_LEN_COMMAND_ACK_V2 {
            return Err(MavlinkError::BufferTooSmall {
                needed: WIRE_LEN_COMMAND_ACK_V2,
                available: out.len(),
            });
        }
        put_u16(out, 0, self.command);
        out[2] = self.result;
        out[3] = self.progress;
        put_i32(out, 4, self.result_param2);
        out[8] = self.target_system;
        out[9] = self.target_component;
        Ok(WIRE_LEN_COMMAND_ACK_V2)
    }

    pub fn unpack_payload(raw_padded: &[u8]) -> Result<Self, MavlinkError> {
        if raw_padded.len() < WIRE_LEN_COMMAND_ACK_V2 {
            return Err(MavlinkError::FrameLengthMismatch {
                got: raw_padded.len(),
                expected: WIRE_LEN_COMMAND_ACK_V2,
            });
        }
        Ok(Self {
            command: get_u16(raw_padded, 0),
            result: raw_padded[2],
            progress: raw_padded[3],
            result_param2: get_i32(raw_padded, 4),
            target_system: raw_padded[8],
            target_component: raw_padded[9],
        })
    }
}

/// MAVLink `#82 SET_ATTITUDE_TARGET` (`CRC_EXTRA = 49`, 39 B base).
///
/// Strictly enforces fixed-wing safety locks:
/// - `type_mask == 0x07` (`ATTITUDE_TARGET_TYPEMASK_IGNORE_RATES`; never `0x40 THROTTLE_IGNORE`)
/// - roll clamped / validated within `[-35 deg, +35 deg]`
/// - thrust floor `>= 0.65` (`[0.65, 1.0]`)
/// - finite unit Hamilton quaternion `(w, x, y, z)` and finite body rates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SetAttitudeTarget {
    pub time_boot_ms: u32,
    pub q: [f32; 4],
    pub body_roll_rate: f32,
    pub body_pitch_rate: f32,
    pub body_yaw_rate: f32,
    pub thrust: f32,
    pub target_system: u8,
    pub target_component: u8,
    pub type_mask: u8,
}

impl SetAttitudeTarget {
    /// Construct a clamped fixed-wing `#82 SET_ATTITUDE_TARGET` from NED/FRD Euler angles (rad).
    ///
    /// Clamps roll to `[-35 deg, +35 deg]`, pitch to `[-20 deg, +20 deg]`, thrust to `[0.65, 1.0]`,
    /// forces `type_mask = 0x07`, and converts `(roll, pitch, yaw)` to canonical Hamilton `(w, x, y, z)`.
    pub fn from_euler_clamped(
        time_boot_ms: u32,
        roll_rad: f64,
        pitch_rad: f64,
        yaw_rad: f64,
        thrust: f32,
        target_system: u8,
        target_component: u8,
    ) -> Result<Self, MavlinkError> {
        if !roll_rad.is_finite() {
            return Err(MavlinkError::NonFiniteField("roll_rad"));
        }
        if !pitch_rad.is_finite() {
            return Err(MavlinkError::NonFiniteField("pitch_rad"));
        }
        if !yaw_rad.is_finite() {
            return Err(MavlinkError::NonFiniteField("yaw_rad"));
        }
        let thr_raw = require_finite_f32("thrust", thrust)?;

        let max_roll = MAX_ATTITUDE_ROLL_RAD as f64;
        let max_pitch = MAX_ATTITUDE_PITCH_RAD as f64;
        let clamped_roll = roll_rad.clamp(-max_roll, max_roll);
        let clamped_pitch = pitch_rad.clamp(-max_pitch, max_pitch);
        let clamped_thrust = thr_raw.clamp(MIN_ATTITUDE_THRUST_FLOOR, 1.0);

        let q = euler_frd_to_quaternion_ned(clamped_roll, clamped_pitch, yaw_rad)?;
        let msg = Self {
            time_boot_ms,
            q,
            body_roll_rate: 0.0,
            body_pitch_rate: 0.0,
            body_yaw_rate: 0.0,
            thrust: clamped_thrust,
            target_system,
            target_component,
            type_mask: ATTITUDE_TARGET_TYPEMASK_IGNORE_RATES,
        };
        msg.validate()?;
        Ok(msg)
    }

    /// Validate all fixed-wing safety invariants fail-closed.
    pub fn validate(&self) -> Result<(), MavlinkError> {
        if self.type_mask != ATTITUDE_TARGET_TYPEMASK_IGNORE_RATES {
            return Err(MavlinkError::InvalidAttitudeTargetMask {
                got: self.type_mask,
                expected: ATTITUDE_TARGET_TYPEMASK_IGNORE_RATES,
            });
        }
        validate_unit_quaternion(&self.q)?;
        require_finite_f32("set_attitude_target.body_roll_rate", self.body_roll_rate)?;
        require_finite_f32("set_attitude_target.body_pitch_rate", self.body_pitch_rate)?;
        require_finite_f32("set_attitude_target.body_yaw_rate", self.body_yaw_rate)?;
        let thr = require_finite_f32("set_attitude_target.thrust", self.thrust)?;
        if thr < MIN_ATTITUDE_THRUST_FLOOR - 1e-6 {
            return Err(MavlinkError::ThrustBelowFloor);
        }
        if thr > 1.0 + 1e-6 {
            return Err(MavlinkError::InvalidFieldRange(
                "set_attitude_target.thrust",
            ));
        }
        let (roll, _pitch, _yaw) = quaternion_ned_to_euler_frd(self.q)?;
        if roll.abs() > (MAX_ATTITUDE_ROLL_RAD as f64) + 1e-4 {
            return Err(MavlinkError::RollLimitExceeded);
        }
        Ok(())
    }

    pub fn pack_payload(&self, out: &mut [u8]) -> Result<usize, MavlinkError> {
        self.validate()?;
        if out.len() < WIRE_LEN_SET_ATTITUDE_TARGET {
            return Err(MavlinkError::BufferTooSmall {
                needed: WIRE_LEN_SET_ATTITUDE_TARGET,
                available: out.len(),
            });
        }
        put_u32(out, 0, self.time_boot_ms);
        put_f32(out, 4, self.q[0]);
        put_f32(out, 8, self.q[1]);
        put_f32(out, 12, self.q[2]);
        put_f32(out, 16, self.q[3]);
        put_f32(out, 20, self.body_roll_rate);
        put_f32(out, 24, self.body_pitch_rate);
        put_f32(out, 28, self.body_yaw_rate);
        put_f32(out, 32, self.thrust);
        out[36] = self.target_system;
        out[37] = self.target_component;
        out[38] = self.type_mask;
        Ok(WIRE_LEN_SET_ATTITUDE_TARGET)
    }

    pub fn unpack_payload(raw_padded: &[u8]) -> Result<Self, MavlinkError> {
        if raw_padded.len() < WIRE_LEN_SET_ATTITUDE_TARGET {
            return Err(MavlinkError::FrameLengthMismatch {
                got: raw_padded.len(),
                expected: WIRE_LEN_SET_ATTITUDE_TARGET,
            });
        }
        let msg = Self {
            time_boot_ms: get_u32(raw_padded, 0),
            q: [
                get_f32(raw_padded, 4),
                get_f32(raw_padded, 8),
                get_f32(raw_padded, 12),
                get_f32(raw_padded, 16),
            ],
            body_roll_rate: get_f32(raw_padded, 20),
            body_pitch_rate: get_f32(raw_padded, 24),
            body_yaw_rate: get_f32(raw_padded, 28),
            thrust: get_f32(raw_padded, 32),
            target_system: raw_padded[36],
            target_component: raw_padded[37],
            type_mask: raw_padded[38],
        };
        msg.validate()?;
        Ok(msg)
    }
}

/// PX4 MAVLink `#102 VISION_POSITION_ESTIMATE` (`CRC_EXTRA = 158`, 117 B, strictly Local NED + FRD).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionPositionEstimate {
    pub usec: u64,
    pub x_north_m: f32,
    pub y_east_m: f32,
    pub z_down_m: f32,
    pub roll_rad: f32,
    pub pitch_rad: f32,
    pub yaw_rad: f32,
    pub covariance: [f32; COV21_LEN],
    pub reset_counter: u8,
}

impl VisionPositionEstimate {
    pub fn validate(&self) -> Result<(), MavlinkError> {
        require_finite_f32("vpe.x_north_m", self.x_north_m)?;
        require_finite_f32("vpe.y_east_m", self.y_east_m)?;
        require_finite_f32("vpe.z_down_m", self.z_down_m)?;
        require_finite_f32("vpe.roll_rad", self.roll_rad)?;
        require_finite_f32("vpe.pitch_rad", self.pitch_rad)?;
        require_finite_f32("vpe.yaw_rad", self.yaw_rad)?;
        validate_cov21("vpe.covariance", &self.covariance)?;
        Ok(())
    }

    pub fn pack_payload(&self, out: &mut [u8]) -> Result<usize, MavlinkError> {
        self.validate()?;
        if out.len() < WIRE_LEN_VISION_POSITION_ESTIMATE {
            return Err(MavlinkError::BufferTooSmall {
                needed: WIRE_LEN_VISION_POSITION_ESTIMATE,
                available: out.len(),
            });
        }
        put_u64(out, 0, self.usec);
        put_f32(out, 8, self.x_north_m);
        put_f32(out, 12, self.y_east_m);
        put_f32(out, 16, self.z_down_m);
        put_f32(out, 20, self.roll_rad);
        put_f32(out, 24, self.pitch_rad);
        put_f32(out, 28, self.yaw_rad);
        for (i, &c) in self.covariance.iter().enumerate() {
            put_f32(out, 32 + i * 4, c);
        }
        out[116] = self.reset_counter;
        Ok(WIRE_LEN_VISION_POSITION_ESTIMATE)
    }

    pub fn unpack_payload(raw_padded: &[u8]) -> Result<Self, MavlinkError> {
        if raw_padded.len() < WIRE_LEN_VISION_POSITION_ESTIMATE {
            return Err(MavlinkError::FrameLengthMismatch {
                got: raw_padded.len(),
                expected: WIRE_LEN_VISION_POSITION_ESTIMATE,
            });
        }
        let mut covariance = [0.0f32; COV21_LEN];
        for (i, slot) in covariance.iter_mut().enumerate() {
            *slot = get_f32(raw_padded, 32 + i * 4);
        }
        let msg = Self {
            usec: get_u64(raw_padded, 0),
            x_north_m: get_f32(raw_padded, 8),
            y_east_m: get_f32(raw_padded, 12),
            z_down_m: get_f32(raw_padded, 16),
            roll_rad: get_f32(raw_padded, 20),
            pitch_rad: get_f32(raw_padded, 24),
            yaw_rad: get_f32(raw_padded, 28),
            covariance,
            reset_counter: raw_padded[116],
        };
        msg.validate()?;
        Ok(msg)
    }
}

/// PX4 MAVLink `#331 ODOMETRY` (`CRC_EXTRA = 91`, 233 B).
///
/// Strictly enforces `frame_id == MAV_FRAME_LOCAL_NED (1)` and
/// `child_frame_id == MAV_FRAME_BODY_FRD (12)`. Rejects ENU (`4`), FLU, or unknown frames,
/// `NaN`/`Inf`, non-unit quaternion, negative diagonal variances, and invalid `quality` fail-closed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Odometry {
    pub time_usec: u64,
    pub x_north_m: f32,
    pub y_east_m: f32,
    pub z_down_m: f32,
    pub q: [f32; 4],
    pub vx_mps: f32,
    pub vy_mps: f32,
    pub vz_mps: f32,
    pub rollspeed_rad_s: f32,
    pub pitchspeed_rad_s: f32,
    pub yawspeed_rad_s: f32,
    pub pose_covariance: [f32; COV21_LEN],
    pub velocity_covariance: [f32; COV21_LEN],
    pub frame_id: u8,
    pub child_frame_id: u8,
    pub reset_counter: u8,
    pub estimator_type: u8,
    pub quality: i8,
}

impl Odometry {
    pub fn validate(&self) -> Result<(), MavlinkError> {
        if self.frame_id != MAV_FRAME_LOCAL_NED {
            return Err(MavlinkError::ForbiddenFrame {
                field: "odometry.frame_id",
                got: self.frame_id,
                expected: MAV_FRAME_LOCAL_NED,
            });
        }
        if self.child_frame_id != MAV_FRAME_BODY_FRD {
            return Err(MavlinkError::ForbiddenFrame {
                field: "odometry.child_frame_id",
                got: self.child_frame_id,
                expected: MAV_FRAME_BODY_FRD,
            });
        }
        require_finite_f32("odometry.x_north_m", self.x_north_m)?;
        require_finite_f32("odometry.y_east_m", self.y_east_m)?;
        require_finite_f32("odometry.z_down_m", self.z_down_m)?;
        validate_unit_quaternion(&self.q)?;
        require_finite_f32("odometry.vx_mps", self.vx_mps)?;
        require_finite_f32("odometry.vy_mps", self.vy_mps)?;
        require_finite_f32("odometry.vz_mps", self.vz_mps)?;
        require_finite_f32("odometry.rollspeed_rad_s", self.rollspeed_rad_s)?;
        require_finite_f32("odometry.pitchspeed_rad_s", self.pitchspeed_rad_s)?;
        require_finite_f32("odometry.yawspeed_rad_s", self.yawspeed_rad_s)?;
        validate_cov21("odometry.pose_covariance", &self.pose_covariance)?;
        validate_cov21("odometry.velocity_covariance", &self.velocity_covariance)?;
        if !(-1..=100).contains(&self.quality) {
            return Err(MavlinkError::InvalidFieldRange("odometry.quality"));
        }
        Ok(())
    }

    pub fn pack_payload(&self, out: &mut [u8]) -> Result<usize, MavlinkError> {
        self.validate()?;
        if out.len() < WIRE_LEN_ODOMETRY {
            return Err(MavlinkError::BufferTooSmall {
                needed: WIRE_LEN_ODOMETRY,
                available: out.len(),
            });
        }
        put_u64(out, 0, self.time_usec);
        put_f32(out, 8, self.x_north_m);
        put_f32(out, 12, self.y_east_m);
        put_f32(out, 16, self.z_down_m);
        put_f32(out, 20, self.q[0]);
        put_f32(out, 24, self.q[1]);
        put_f32(out, 28, self.q[2]);
        put_f32(out, 32, self.q[3]);
        put_f32(out, 36, self.vx_mps);
        put_f32(out, 40, self.vy_mps);
        put_f32(out, 44, self.vz_mps);
        put_f32(out, 48, self.rollspeed_rad_s);
        put_f32(out, 52, self.pitchspeed_rad_s);
        put_f32(out, 56, self.yawspeed_rad_s);
        for (i, &c) in self.pose_covariance.iter().enumerate() {
            put_f32(out, 60 + i * 4, c);
        }
        for (i, &c) in self.velocity_covariance.iter().enumerate() {
            put_f32(out, 144 + i * 4, c);
        }
        out[228] = self.frame_id;
        out[229] = self.child_frame_id;
        out[230] = self.reset_counter;
        out[231] = self.estimator_type;
        out[232] = self.quality as u8;
        Ok(WIRE_LEN_ODOMETRY)
    }

    pub fn unpack_payload(raw_padded: &[u8]) -> Result<Self, MavlinkError> {
        if raw_padded.len() < WIRE_LEN_ODOMETRY {
            return Err(MavlinkError::FrameLengthMismatch {
                got: raw_padded.len(),
                expected: WIRE_LEN_ODOMETRY,
            });
        }
        let mut pose_covariance = [0.0f32; COV21_LEN];
        for (i, slot) in pose_covariance.iter_mut().enumerate() {
            *slot = get_f32(raw_padded, 60 + i * 4);
        }
        let mut velocity_covariance = [0.0f32; COV21_LEN];
        for (i, slot) in velocity_covariance.iter_mut().enumerate() {
            *slot = get_f32(raw_padded, 144 + i * 4);
        }
        let msg = Self {
            time_usec: get_u64(raw_padded, 0),
            x_north_m: get_f32(raw_padded, 8),
            y_east_m: get_f32(raw_padded, 12),
            z_down_m: get_f32(raw_padded, 16),
            q: [
                get_f32(raw_padded, 20),
                get_f32(raw_padded, 24),
                get_f32(raw_padded, 28),
                get_f32(raw_padded, 32),
            ],
            vx_mps: get_f32(raw_padded, 36),
            vy_mps: get_f32(raw_padded, 40),
            vz_mps: get_f32(raw_padded, 44),
            rollspeed_rad_s: get_f32(raw_padded, 48),
            pitchspeed_rad_s: get_f32(raw_padded, 52),
            yawspeed_rad_s: get_f32(raw_padded, 56),
            pose_covariance,
            velocity_covariance,
            frame_id: raw_padded[228],
            child_frame_id: raw_padded[229],
            reset_counter: raw_padded[230],
            estimator_type: raw_padded[231],
            quality: raw_padded[232] as i8,
        };
        msg.validate()?;
        Ok(msg)
    }
}

/// Tagged union of all supported ArduPilot & PX4 MAVLink 2.0 messages (`#84` excluded by construction).
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum MavlinkMessage {
    Heartbeat(Heartbeat),
    GpsRawInt(GpsRawInt),
    Attitude(Attitude),
    GlobalPositionInt(GlobalPositionInt),
    VfrHud(VfrHud),
    CommandInt(CommandInt),
    CommandLong(CommandLong),
    CommandAck(CommandAck),
    SetAttitudeTarget(SetAttitudeTarget),
    VisionPositionEstimate(VisionPositionEstimate),
    Odometry(Odometry),
}

impl MavlinkMessage {
    /// Canonical MAVLink 2.0 message ID.
    pub const fn msgid(&self) -> u32 {
        match self {
            Self::Heartbeat(_) => MSGID_HEARTBEAT,
            Self::GpsRawInt(_) => MSGID_GPS_RAW_INT,
            Self::Attitude(_) => MSGID_ATTITUDE,
            Self::GlobalPositionInt(_) => MSGID_GLOBAL_POSITION_INT,
            Self::VfrHud(_) => MSGID_VFR_HUD,
            Self::CommandInt(_) => MSGID_COMMAND_INT,
            Self::CommandLong(_) => MSGID_COMMAND_LONG,
            Self::CommandAck(_) => MSGID_COMMAND_ACK,
            Self::SetAttitudeTarget(_) => MSGID_SET_ATTITUDE_TARGET,
            Self::VisionPositionEstimate(_) => MSGID_VISION_POSITION_ESTIMATE,
            Self::Odometry(_) => MSGID_ODOMETRY,
        }
    }

    /// Pack the full untrimmed canonical payload into `out`, returning bytes written.
    pub fn pack_payload(&self, out: &mut [u8]) -> Result<usize, MavlinkError> {
        match self {
            Self::Heartbeat(m) => m.pack_payload(out),
            Self::GpsRawInt(m) => m.pack_payload(out),
            Self::Attitude(m) => m.pack_payload(out),
            Self::GlobalPositionInt(m) => m.pack_payload(out),
            Self::VfrHud(m) => m.pack_payload(out),
            Self::CommandInt(m) => m.pack_payload(out),
            Self::CommandLong(m) => m.pack_payload(out),
            Self::CommandAck(m) => m.pack_payload(out),
            Self::SetAttitudeTarget(m) => m.pack_payload(out),
            Self::VisionPositionEstimate(m) => m.pack_payload(out),
            Self::Odometry(m) => m.pack_payload(out),
        }
    }

    /// Wire schema lengths `(unpack_padded_len, max_accepted_wire_len)` for a supported message ID.
    pub const fn wire_lengths_for_msgid(msgid: u32) -> Option<(usize, usize)> {
        match msgid {
            MSGID_HEARTBEAT => Some((WIRE_LEN_HEARTBEAT, WIRE_LEN_HEARTBEAT)),
            MSGID_GPS_RAW_INT => Some((WIRE_LEN_GPS_RAW_INT_V2, WIRE_LEN_GPS_RAW_INT_V2)),
            MSGID_ATTITUDE => Some((WIRE_LEN_ATTITUDE, WIRE_LEN_ATTITUDE)),
            MSGID_GLOBAL_POSITION_INT => {
                Some((WIRE_LEN_GLOBAL_POSITION_INT, WIRE_LEN_GLOBAL_POSITION_INT))
            }
            MSGID_VFR_HUD => Some((WIRE_LEN_VFR_HUD, WIRE_LEN_VFR_HUD)),
            MSGID_COMMAND_INT => Some((WIRE_LEN_COMMAND_INT, WIRE_LEN_COMMAND_INT)),
            MSGID_COMMAND_LONG => Some((WIRE_LEN_COMMAND_LONG, WIRE_LEN_COMMAND_LONG)),
            MSGID_COMMAND_ACK => Some((WIRE_LEN_COMMAND_ACK_V2, WIRE_LEN_COMMAND_ACK_V2)),
            MSGID_SET_ATTITUDE_TARGET => Some((
                WIRE_LEN_SET_ATTITUDE_TARGET,
                WIRE_LEN_SET_ATTITUDE_TARGET_MAX,
            )),
            MSGID_VISION_POSITION_ESTIMATE => Some((
                WIRE_LEN_VISION_POSITION_ESTIMATE,
                WIRE_LEN_VISION_POSITION_ESTIMATE,
            )),
            MSGID_ODOMETRY => Some((WIRE_LEN_ODOMETRY, WIRE_LEN_ODOMETRY)),
            _ => None,
        }
    }

    /// Unpack a zero-padded payload buffer according to `msgid`.
    pub fn unpack_payload(msgid: u32, raw_padded: &[u8]) -> Result<Self, MavlinkError> {
        match msgid {
            MSGID_HEARTBEAT => Ok(Self::Heartbeat(Heartbeat::unpack_payload(raw_padded)?)),
            MSGID_GPS_RAW_INT => Ok(Self::GpsRawInt(GpsRawInt::unpack_payload(raw_padded)?)),
            MSGID_ATTITUDE => Ok(Self::Attitude(Attitude::unpack_payload(raw_padded)?)),
            MSGID_GLOBAL_POSITION_INT => Ok(Self::GlobalPositionInt(
                GlobalPositionInt::unpack_payload(raw_padded)?,
            )),
            MSGID_VFR_HUD => Ok(Self::VfrHud(VfrHud::unpack_payload(raw_padded)?)),
            MSGID_COMMAND_INT => Ok(Self::CommandInt(CommandInt::unpack_payload(raw_padded)?)),
            MSGID_COMMAND_LONG => Ok(Self::CommandLong(CommandLong::unpack_payload(raw_padded)?)),
            MSGID_COMMAND_ACK => Ok(Self::CommandAck(CommandAck::unpack_payload(raw_padded)?)),
            MSGID_SET_ATTITUDE_TARGET => Ok(Self::SetAttitudeTarget(
                SetAttitudeTarget::unpack_payload(raw_padded)?,
            )),
            MSGID_VISION_POSITION_ESTIMATE => Ok(Self::VisionPositionEstimate(
                VisionPositionEstimate::unpack_payload(raw_padded)?,
            )),
            MSGID_ODOMETRY => Ok(Self::Odometry(Odometry::unpack_payload(raw_padded)?)),
            _ => Err(MavlinkError::UnsupportedMessageId(msgid)),
        }
    }
}
