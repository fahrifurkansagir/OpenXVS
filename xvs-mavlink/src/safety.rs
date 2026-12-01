//! Civil/dual-use MAVLink 2.0 safety invariants, `#84` hard ban, `NON_FLIGHT_SIM_ONLY` lockout,
//! and ArduPilot EKF3 `42007` source-switch hysteresis latch.

use crate::error::MavlinkError;
use crate::messages::{
    MSGID_COMMAND_INT, MSGID_COMMAND_LONG, MSGID_ODOMETRY, MSGID_SET_ATTITUDE_TARGET,
    MSGID_VISION_POSITION_ESTIMATE,
};

/// MAVLink `#84 SET_POSITION_TARGET_LOCAL_NED` is unconditionally hard-banned on OpenXVS.
pub const FORBIDDEN_MSG_ID_84: u32 = 84;

/// Mandatory non-flight bench/simulation watermark.
pub const NON_FLIGHT_WATERMARK_ASCII: &str =
    "SIMULATION & BENCHMARK EVALUATION ONLY -- ZERO ACTUATION -- NOT FOR FLIGHT";

/// Canonical MAV_FRAME enum values (strictly NED / FRD permitted; ENU = 4 hard-banned).
pub const MAV_FRAME_GLOBAL: u8 = 0;
pub const MAV_FRAME_LOCAL_NED: u8 = 1;
pub const MAV_FRAME_LOCAL_ENU: u8 = 4; // STRICTLY FORBIDDEN!
pub const MAV_FRAME_GLOBAL_INT: u8 = 5;
pub const MAV_FRAME_GLOBAL_RELATIVE_ALT_INT: u8 = 6;
pub const MAV_FRAME_BODY_FRD: u8 = 12;

/// Canonical ArduPilot / common MAV_CMD constants.
pub const MAV_CMD_NAV_LOITER_UNLIM: u16 = 17;
pub const MAV_CMD_DO_SET_MODE: u16 = 176;
pub const MAV_CMD_DO_CHANGE_SPEED: u16 = 178;
pub const MAV_CMD_DO_REPOSITION: u16 = 192;
pub const MAV_CMD_COMPONENT_ARM_DISARM: u16 = 400;
pub const MAV_CMD_SET_MESSAGE_INTERVAL: u16 = 511;
pub const MAV_CMD_SET_EKF_SOURCE_SET: u16 = 42007;
pub const MAV_CMD_GUIDED_CHANGE_HEADING: u16 = 43002;

/// ArduPilot EKF3 source-set identifiers for `COMMAND_LONG(42007)`.
pub const EKF3_SOURCE_GNSS: u8 = 1;
pub const EKF3_SOURCE_VISION_OPTICAL: u8 = 2;
/// Minimum continuous healthy GNSS dwell before reverting from Vision (2) to GNSS (1).
pub const MIN_EKF3_REVERT_DWELL_S: f64 = 2.0;

/// `#82 SET_ATTITUDE_TARGET` fixed-wing safety locks (ArduPlane 4.7.3 verified).
pub const ATTITUDE_TARGET_TYPEMASK_IGNORE_RATES: u8 = 0x07;
pub const ATTITUDE_TARGET_TYPEMASK_THROTTLE_IGNORE: u8 = 0x40;
pub const MAX_ATTITUDE_ROLL_DEG: f32 = 35.0;
pub const MAX_ATTITUDE_ROLL_RAD: f32 = 35.0 * core::f32::consts::PI / 180.0;
pub const MAX_ATTITUDE_PITCH_DEG: f32 = 20.0;
pub const MAX_ATTITUDE_PITCH_RAD: f32 = 20.0 * core::f32::consts::PI / 180.0;
pub const MIN_ATTITUDE_THRUST_FLOOR: f32 = 0.65;

/// Fail-closed outbound MAVLink transmission and actuation safety policy.
///
/// Defaults strictly to `non_flight_sim_only = true`, `actuator_authority = false`,
/// and `allow_local_bench_loopback = false` so outbound flight-control frames (`#75`, `#76`, `#82`)
/// are blocked fail-closed unless explicitly permitted for local bench/SITL loopback (`127.0.0.1` only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SafetyPolicy {
    /// Non-flight evaluation lockout (default: `true`).
    pub non_flight_sim_only: bool,
    /// Real actuator authority flag (default: `false`; always `false` in simulation/bench).
    pub actuator_authority: bool,
    /// Explicit local bench / SITL loopback permission (`127.0.0.1` ONLY).
    pub allow_local_bench_loopback: bool,
}

impl Default for SafetyPolicy {
    fn default() -> Self {
        Self::default_locked()
    }
}

impl SafetyPolicy {
    /// Default fail-closed non-flight policy (`non_flight_sim_only: true`, `actuator_authority: false`).
    pub const fn default_locked() -> Self {
        Self {
            non_flight_sim_only: true,
            actuator_authority: false,
            allow_local_bench_loopback: false,
        }
    }

    /// Bench/SITL policy permitting outbound frames strictly on `127.0.0.1` loopback only.
    pub const fn local_bench_loopback() -> Self {
        Self {
            non_flight_sim_only: true,
            actuator_authority: false,
            allow_local_bench_loopback: true,
        }
    }

    /// Return `true` for outbound flight-control messages gated by `SafetyPolicy`.
    pub const fn is_flight_control_msgid(msgid: u32) -> bool {
        matches!(
            msgid,
            MSGID_COMMAND_INT | MSGID_COMMAND_LONG | MSGID_SET_ATTITUDE_TARGET
        )
    }

    /// Return `true` for external-vision pose/odometry injection messages (`#102`, `#331`).
    pub const fn is_external_vision_msgid(msgid: u32) -> bool {
        matches!(msgid, MSGID_VISION_POSITION_ESTIMATE | MSGID_ODOMETRY)
    }

    /// Enforce `#84` hard ban and `NON_FLIGHT_SIM_ONLY` / loopback lockout fail-closed.
    pub const fn check_outbound(
        &self,
        msgid: u32,
        target_is_loopback: bool,
    ) -> Result<(), MavlinkError> {
        if msgid == FORBIDDEN_MSG_ID_84 {
            return Err(MavlinkError::ForbiddenMessageId(FORBIDDEN_MSG_ID_84));
        }

        if (Self::is_flight_control_msgid(msgid) || Self::is_external_vision_msgid(msgid))
            && (self.non_flight_sim_only || !self.actuator_authority)
        {
            if !self.allow_local_bench_loopback {
                return Err(MavlinkError::NonFlightSimOnlyLockout);
            }
            if !target_is_loopback {
                return Err(MavlinkError::NonLoopbackAddressRejected);
            }
        }
        Ok(())
    }

    /// Check whether a target IPv4 address is strictly local loopback `127.0.0.1`.
    pub const fn is_loopback_ipv4(octets: [u8; 4]) -> bool {
        octets[0] == 127 && octets[1] == 0 && octets[2] == 0 && octets[3] == 1
    }
}

/// Unconditional `#84 SET_POSITION_TARGET_LOCAL_NED` hard-ban check.
#[inline]
pub const fn check_not_forbidden_msgid(msgid: u32) -> Result<(), MavlinkError> {
    if msgid == FORBIDDEN_MSG_ID_84 {
        Err(MavlinkError::ForbiddenMessageId(FORBIDDEN_MSG_ID_84))
    } else {
        Ok(())
    }
}

/// Output state of one tick of [`Ekf3SourceSwitchLatch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ekf3SwitchState {
    pub active_source: u8,
    pub mav_cmd_id: Option<u16>,
    pub commanded_source: Option<u8>,
    pub healthy_dwell_s: f64,
    pub timestamp_s: f64,
}

/// ArduPilot EKF3 `42007` source-switch hysteresis latch (`>= 2.0 s` GNSS healthy dwell).
#[derive(Debug, Clone, Copy)]
pub struct Ekf3SourceSwitchLatch {
    min_gnss_revert_dwell_s: f64,
    active_source: u8,
    last_ts_s: Option<f64>,
    healthy_since_s: Option<f64>,
}

impl Ekf3SourceSwitchLatch {
    /// Construct a new latch defaulting to `EKF3_SOURCE_GNSS (1)` with `min_dwell_s >= 2.0`.
    pub fn new(min_gnss_revert_dwell_s: f64) -> Result<Self, MavlinkError> {
        if !min_gnss_revert_dwell_s.is_finite() {
            return Err(MavlinkError::NonFiniteField("min_gnss_revert_dwell_s"));
        }
        if min_gnss_revert_dwell_s < MIN_EKF3_REVERT_DWELL_S {
            return Err(MavlinkError::InvalidFieldRange("min_gnss_revert_dwell_s"));
        }
        Ok(Self {
            min_gnss_revert_dwell_s,
            active_source: EKF3_SOURCE_GNSS,
            last_ts_s: None,
            healthy_since_s: None,
        })
    }

    /// Active EKF3 source set (`1 = GNSS`, `2 = Vision/Optical`).
    pub const fn active_source(&self) -> u8 {
        self.active_source
    }

    /// Advance the latch monotonically by one tick.
    pub fn step(
        &mut self,
        timestamp_s: f64,
        gnss_healthy: bool,
        spoof_alarm: bool,
    ) -> Result<Ekf3SwitchState, MavlinkError> {
        if !timestamp_s.is_finite() {
            return Err(MavlinkError::NonFiniteField("timestamp_s"));
        }
        if let Some(prev) = self.last_ts_s {
            if timestamp_s < prev {
                return Err(MavlinkError::NonMonotonicTimestamp);
            }
        }
        self.last_ts_s = Some(timestamp_s);

        if spoof_alarm || !gnss_healthy {
            self.healthy_since_s = None;
            let (mav_cmd_id, commanded_source) = if self.active_source != EKF3_SOURCE_VISION_OPTICAL
            {
                self.active_source = EKF3_SOURCE_VISION_OPTICAL;
                (
                    Some(MAV_CMD_SET_EKF_SOURCE_SET),
                    Some(EKF3_SOURCE_VISION_OPTICAL),
                )
            } else {
                (None, None)
            };
            return Ok(Ekf3SwitchState {
                active_source: self.active_source,
                mav_cmd_id,
                commanded_source,
                healthy_dwell_s: 0.0,
                timestamp_s,
            });
        }

        if self.active_source == EKF3_SOURCE_VISION_OPTICAL {
            let start = match self.healthy_since_s {
                Some(t) => t,
                None => {
                    self.healthy_since_s = Some(timestamp_s);
                    timestamp_s
                }
            };
            let dwell = timestamp_s - start;
            let (mav_cmd_id, commanded_source) = if dwell >= self.min_gnss_revert_dwell_s {
                self.active_source = EKF3_SOURCE_GNSS;
                self.healthy_since_s = None;
                (Some(MAV_CMD_SET_EKF_SOURCE_SET), Some(EKF3_SOURCE_GNSS))
            } else {
                (None, None)
            };
            return Ok(Ekf3SwitchState {
                active_source: self.active_source,
                mav_cmd_id,
                commanded_source,
                healthy_dwell_s: dwell,
                timestamp_s,
            });
        }

        Ok(Ekf3SwitchState {
            active_source: self.active_source,
            mav_cmd_id: None,
            commanded_source: None,
            healthy_dwell_s: 0.0,
            timestamp_s,
        })
    }
}
