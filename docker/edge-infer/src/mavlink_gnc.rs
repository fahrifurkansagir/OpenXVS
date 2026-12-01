// Copyright 2026 OpenXVS Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Pure-Rust `xvs-mavlink` + `xvs-gnc` self-test (`--mavlink-selftest`) and live loopback
//! `ArduPlane` SIL smoke runner (`--sil-smoke <port>`) for `openxvs-edge-infer`.
//!
//! Strictly civil/dual-use, zero-GPL, `#![forbid(unsafe_code)]`, strictly NED / FRD.
//! Enforces `NON_FLIGHT_SIM_ONLY` default lockout, `#84` hard ban, ENU frame rejection,
//! and strict `127.0.0.1` loopback guard for local bench SIL smoke.

use std::io::ErrorKind;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::time::{Duration, Instant};

use serde::Serialize;
use xvs_gnc::{
    apply_homography_point, build_ksfo_28l_reference_features, compensate_visual_pose_ned,
    compute_hesse_line_from_points, compute_horizon_tiles, compute_oblique_homography_ned,
    project_runway_points_ned, r_body_cam_nadir, solve_pnpl_4dof, ApproachEkf5Hz,
    BaroThermalDriftGuard, DatumAlignmentGuard, Mat3, PnplConfig, RectifyError,
    KSFO_28L_GEOID18_UNDULATION_M, KSFO_28L_THR_NAVD88_MSL_M, KSFO_28L_THR_WGS84_HAE_M,
    MIN_PROJECTIVE_W, R_BODY_CAM_FORWARD,
};
use xvs_mavlink::{
    crc_extra_for_msgid, decode_frame, encode_frame_vec, encode_raw_frame_into,
    euler_frd_to_quaternion_ned, make_upper_tri_6x6_covariance, Attitude, CommandInt, CommandLong,
    FrameHeader, GlobalPositionInt, Heartbeat, MavlinkError, MavlinkMessage, Odometry,
    SafetyPolicy, SetAttitudeTarget, SigningParams, UdpMavlinkBridge, VfrHud,
    VisionPositionEstimate, EKF3_SOURCE_VISION_OPTICAL, FORBIDDEN_MSG_ID_84,
    MAV_CMD_DO_REPOSITION, MAV_CMD_SET_EKF_SOURCE_SET, MAV_ESTIMATOR_TYPE_VIO, MAV_FRAME_BODY_FRD,
    MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, MAV_FRAME_LOCAL_ENU, MAV_FRAME_LOCAL_NED,
    MAVLINK_V2_MAX_FRAME_LEN, MAVLINK_V2_STX, MSGID_ATTITUDE, MSGID_GLOBAL_POSITION_INT,
    MSGID_GPS_RAW_INT, MSGID_VFR_HUD,
};

use crate::{ACTUATOR_AUTHORITY, EDGE_INFER_VERSION, NON_FLIGHT_SIM_ONLY, NON_FLIGHT_WATERMARK};

pub const MAVLINK_SELFTEST_SCHEMA: &str = "openxvs.edge_infer.mavlink_selftest/1";
pub const SIL_SMOKE_SCHEMA: &str = "openxvs.edge_infer.sil_smoke/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SilSmokeMode {
    Auto,
    Listen,
    Connect,
}

impl SilSmokeMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "listen" => Ok(Self::Listen),
            "connect" => Ok(Self::Connect),
            other => Err(format!(
                "Invalid --mode '{other}' for --sil-smoke (expected auto|listen|connect)"
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct MavlinkFrameRoundtripReport {
    pub name: &'static str,
    pub msgid: u32,
    pub crc_extra: u8,
    pub unsigned_len: usize,
    pub signed_len: usize,
    pub unsigned_roundtrip_ok: bool,
    pub signed_roundtrip_ok: bool,
    pub signature_verified: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct MavlinkSelfTestSection {
    pub pass: bool,
    pub frames_checked: usize,
    pub unsigned_verified: usize,
    pub signed_verified: usize,
    pub msg84_encode_banned_err: bool,
    pub msg84_decode_banned_err: bool,
    pub enu_rejected_err: bool,
    pub non_flight_sim_only_lockout_err: bool,
    pub non_loopback_rejected_err: bool,
    pub frames: Vec<MavlinkFrameRoundtripReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GncSelfTestSection {
    pub pass: bool,
    pub datum_alignment_ok: bool,
    pub datum_mismatch_inhibited_ok: bool,
    pub baro_thermal_drift_ok: bool,
    pub baro_spoof_freeze_ok: bool,
    pub lever_arm_delay_ok: bool,
    pub rectify_oblique_homography_ok: bool,
    pub rectify_behind_camera_rejected_ok: bool,
    pub pnpl_4dof_ok: bool,
    pub pnpl_pos_err_m: f64,
    pub approach_ekf_5hz_ok: bool,
    pub approach_ekf_v_hpl_m: f64,
    pub approach_ekf_v_vpl_m: f64,
    pub horizon_tiling_ok: bool,
    pub horizon_tile_count: usize,
    pub horizon_edge_pixels_dropped: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct MavlinkGncSelfTestReport {
    pub schema: &'static str,
    pub mode: &'static str,
    pub status: &'static str,
    pub pass: bool,
    pub version: &'static str,
    pub non_flight_sim_only: bool,
    pub actuator_authority: bool,
    pub watermark: &'static str,
    pub xvs_mavlink: MavlinkSelfTestSection,
    pub xvs_gnc: GncSelfTestSection,
}

fn canonical_selftest_key() -> [u8; 32] {
    let mut key = [0u8; 32];
    for (i, slot) in key.iter_mut().enumerate() {
        *slot = i as u8;
    }
    key
}

fn messages_semantically_equal(a: &MavlinkMessage, b: &MavlinkMessage) -> bool {
    match (a, b) {
        (MavlinkMessage::Heartbeat(x), MavlinkMessage::Heartbeat(y)) => x == y,
        (MavlinkMessage::CommandInt(x), MavlinkMessage::CommandInt(y)) => {
            x.command == y.command
                && x.frame == y.frame
                && x.x == y.x
                && x.y == y.y
                && (x.z - y.z).abs() < 1e-5
                && (x.param1 - y.param1).abs() < 1e-5
                && x.target_system == y.target_system
                && x.target_component == y.target_component
        }
        (MavlinkMessage::CommandLong(x), MavlinkMessage::CommandLong(y)) => {
            x.command == y.command
                && (x.param1 - y.param1).abs() < 1e-5
                && x.target_system == y.target_system
                && x.target_component == y.target_component
                && x.confirmation == y.confirmation
        }
        (MavlinkMessage::SetAttitudeTarget(x), MavlinkMessage::SetAttitudeTarget(y)) => {
            x.time_boot_ms == y.time_boot_ms
                && x.type_mask == y.type_mask
                && (x.thrust - y.thrust).abs() < 1e-6
                && x.q.iter().zip(y.q.iter()).all(|(u, v)| (u - v).abs() < 1e-6)
        }
        (MavlinkMessage::VisionPositionEstimate(x), MavlinkMessage::VisionPositionEstimate(y)) => {
            x.usec == y.usec
                && (x.x_north_m - y.x_north_m).abs() < 1e-5
                && (x.y_east_m - y.y_east_m).abs() < 1e-5
                && (x.z_down_m - y.z_down_m).abs() < 1e-5
                && (x.roll_rad - y.roll_rad).abs() < 1e-5
                && (x.pitch_rad - y.pitch_rad).abs() < 1e-5
                && (x.yaw_rad - y.yaw_rad).abs() < 1e-5
                && x.reset_counter == y.reset_counter
        }
        (MavlinkMessage::Odometry(x), MavlinkMessage::Odometry(y)) => {
            x.time_usec == y.time_usec
                && (x.x_north_m - y.x_north_m).abs() < 1e-5
                && (x.y_east_m - y.y_east_m).abs() < 1e-5
                && (x.z_down_m - y.z_down_m).abs() < 1e-5
                && x.frame_id == y.frame_id
                && x.child_frame_id == y.child_frame_id
                && x.reset_counter == y.reset_counter
                && x.estimator_type == y.estimator_type
                && x.quality == y.quality
        }
        _ => false,
    }
}

fn run_xvs_mavlink_selftest() -> MavlinkSelfTestSection {
    let policy = SafetyPolicy::local_bench_loopback();
    let key = canonical_selftest_key();
    let sig = SigningParams {
        secret_key: &key,
        link_id: 0,
        timestamp_48: 1_732_150_000_000,
    };

    let hb_hdr = FrameHeader {
        seq: 1,
        sysid: 255,
        compid: 191,
        compat_flags: 0,
    };
    let hb_msg = MavlinkMessage::Heartbeat(Heartbeat {
        custom_mode: 15,
        mav_type: 18,
        autopilot: 8,
        base_mode: 0x81,
        system_status: 4,
        mavlink_version: 3,
    });

    let cmd75_hdr = FrameHeader {
        seq: 2,
        sysid: 255,
        compid: 191,
        compat_flags: 0,
    };
    let cmd75_msg = MavlinkMessage::CommandInt(CommandInt {
        command: MAV_CMD_DO_REPOSITION,
        frame: MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
        param1: 24.0,
        param2: 0.0,
        param3: 0.0,
        param4: 0.0,
        x: 376_117_200,
        y: -1_223_583_670,
        z: 180.0,
        target_system: 1,
        target_component: 1,
        current: 0,
        autocontinue: 0,
    });

    let cmd76_hdr = FrameHeader {
        seq: 3,
        sysid: 255,
        compid: 191,
        compat_flags: 0,
    };
    let cmd76_res = CommandLong::ekf3_source_switch(EKF3_SOURCE_VISION_OPTICAL, 1, 1, 0);

    let cmd82_hdr = FrameHeader {
        seq: 4,
        sysid: 255,
        compid: 191,
        compat_flags: 0,
    };
    let cmd82_res = SetAttitudeTarget::from_euler_clamped(
        12_345,
        20.0_f64.to_radians(),
        5.0_f64.to_radians(),
        298.0_f64.to_radians(),
        0.65,
        1,
        1,
    );

    let vpe_hdr = FrameHeader {
        seq: 5,
        sysid: 1,
        compid: 197,
        compat_flags: 0,
    };
    let vpe_cov_res = make_upper_tri_6x6_covariance([0.25, 0.25, 0.50, 0.01, 0.01, 0.02]);

    let odom_hdr = FrameHeader {
        seq: 6,
        sysid: 1,
        compid: 197,
        compat_flags: 0,
    };
    let odom_q_res = euler_frd_to_quaternion_ned(0.1, -0.05, 1.57);
    let odom_pose_cov_res = make_upper_tri_6x6_covariance([0.20, 0.20, 0.40, 0.01, 0.01, 0.02]);
    let odom_vel_cov_res = make_upper_tri_6x6_covariance([0.10, 0.10, 0.15, 0.005, 0.005, 0.01]);

    let mut frames_report = Vec::with_capacity(6);
    let mut unsigned_verified = 0usize;
    let mut signed_verified = 0usize;

    let mut check_one = |name: &'static str, hdr: FrameHeader, msg: &MavlinkMessage| {
        let msgid = msg.msgid();
        let crc_extra = crc_extra_for_msgid(msgid).unwrap_or(0);
        let unsigned_res = encode_frame_vec(msg, hdr, true, None, &policy, true);
        let signed_res = encode_frame_vec(msg, hdr, true, Some(sig), &policy, true);

        let (unsigned_len, unsigned_ok) = match unsigned_res {
            Ok(wire) => {
                let ok = match decode_frame(&wire, None, false) {
                    Ok(dec) => {
                        dec.msgid == msgid
                            && !dec.signed
                            && messages_semantically_equal(&dec.message, msg)
                    }
                    Err(_) => false,
                };
                (wire.len(), ok)
            }
            Err(_) => (0, false),
        };
        let (signed_len, signed_ok, sig_ver) = match signed_res {
            Ok(wire) => match decode_frame(&wire, Some(&key), true) {
                Ok(dec) => (
                    wire.len(),
                    dec.msgid == msgid
                        && dec.signed
                        && dec.signature_verified
                        && messages_semantically_equal(&dec.message, msg),
                    dec.signature_verified,
                ),
                Err(_) => (wire.len(), false, false),
            },
            Err(_) => (0, false, false),
        };
        if unsigned_ok {
            unsigned_verified += 1;
        }
        if signed_ok && sig_ver {
            signed_verified += 1;
        }
        frames_report.push(MavlinkFrameRoundtripReport {
            name,
            msgid,
            crc_extra,
            unsigned_len,
            signed_len,
            unsigned_roundtrip_ok: unsigned_ok,
            signed_roundtrip_ok: signed_ok,
            signature_verified: sig_ver,
        });
    };

    check_one("heartbeat_0", hb_hdr, &hb_msg);
    check_one("command_int_75_reposition", cmd75_hdr, &cmd75_msg);

    let cmd76_msg_opt = cmd76_res.ok().map(MavlinkMessage::CommandLong);
    if let Some(ref m) = cmd76_msg_opt {
        check_one("command_long_76_ekf3_42007", cmd76_hdr, m);
    }

    if let Ok(cmd82_val) = cmd82_res {
        let m = MavlinkMessage::SetAttitudeTarget(cmd82_val);
        check_one("set_attitude_target_82", cmd82_hdr, &m);
    }

    if let Ok(vpe_cov) = vpe_cov_res {
        let m = MavlinkMessage::VisionPositionEstimate(VisionPositionEstimate {
            usec: 1_732_150_123_456,
            x_north_m: 120.5,
            y_east_m: -45.25,
            z_down_m: -80.0,
            roll_rad: 0.1,
            pitch_rad: -0.05,
            yaw_rad: 1.57,
            covariance: vpe_cov,
            reset_counter: 2,
        });
        check_one("vision_position_estimate_102", vpe_hdr, &m);
    }

    let mut enu_rejected_err = false;
    if let (Ok(q), Ok(p_cov), Ok(v_cov)) = (odom_q_res, odom_pose_cov_res, odom_vel_cov_res) {
        let valid_odom = Odometry {
            time_usec: 1_732_150_223_456,
            x_north_m: 120.5,
            y_east_m: -45.25,
            z_down_m: -80.0,
            q,
            vx_mps: 22.5,
            vy_mps: -3.25,
            vz_mps: 0.5,
            rollspeed_rad_s: 0.01,
            pitchspeed_rad_s: -0.02,
            yawspeed_rad_s: 0.05,
            pose_covariance: p_cov,
            velocity_covariance: v_cov,
            frame_id: MAV_FRAME_LOCAL_NED,
            child_frame_id: MAV_FRAME_BODY_FRD,
            reset_counter: 3,
            estimator_type: MAV_ESTIMATOR_TYPE_VIO,
            quality: 95,
        };
        let m = MavlinkMessage::Odometry(valid_odom);
        check_one("odometry_331_ned_frd", odom_hdr, &m);

        // Negative Gate: ENU frame_id=4 MUST fail closed with Err(ForbiddenFrame)
        let mut bad_enu_odom = valid_odom;
        bad_enu_odom.frame_id = MAV_FRAME_LOCAL_ENU;
        enu_rejected_err = matches!(
            encode_frame_vec(
                &MavlinkMessage::Odometry(bad_enu_odom),
                odom_hdr,
                true,
                None,
                &policy,
                true,
            ),
            Err(MavlinkError::ForbiddenFrame {
                got: MAV_FRAME_LOCAL_ENU,
                expected: MAV_FRAME_LOCAL_NED,
                ..
            })
        );
    }

    // Negative Gate: #84 hard ban on encode
    let mut raw_buf = [0u8; MAVLINK_V2_MAX_FRAME_LEN];
    let msg84_encode_banned_err = matches!(
        encode_raw_frame_into(
            FORBIDDEN_MSG_ID_84,
            &[0u8; 4],
            hb_hdr,
            true,
            None,
            &policy,
            true,
            &mut raw_buf,
        ),
        Err(MavlinkError::ForbiddenMessageId(84))
    );

    // Negative Gate: #84 hard ban on decode
    let synthetic_msg84_frame: [u8; 16] = [
        MAVLINK_V2_STX,
        4, // payload len
        0, // incompat_flags
        0, // compat_flags
        1, // seq
        1, // sysid
        1, // compid
        FORBIDDEN_MSG_ID_84 as u8,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    let msg84_decode_banned_err = matches!(
        decode_frame(&synthetic_msg84_frame, None, false),
        Err(MavlinkError::ForbiddenMessageId(84))
    );

    // Negative Gate: Default SafetyPolicy (NON_FLIGHT_SIM_ONLY) rejects outbound control frame
    let non_flight_sim_only_lockout_err = cmd76_msg_opt.as_ref().is_some_and(|m| {
        matches!(
            encode_frame_vec(m, cmd76_hdr, true, None, &SafetyPolicy::default(), false),
            Err(MavlinkError::NonFlightSimOnlyLockout)
        )
    });

    // Negative Gate: Non-loopback IP rejected by UdpMavlinkBridge
    let non_loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10)), 14550);
    let non_loopback_rejected_err = matches!(
        UdpMavlinkBridge::bind(non_loopback, None, policy),
        Err(MavlinkError::NonLoopbackAddressRejected)
    );

    let pass = frames_report.len() == 6
        && unsigned_verified == 6
        && signed_verified == 6
        && msg84_encode_banned_err
        && msg84_decode_banned_err
        && enu_rejected_err
        && non_flight_sim_only_lockout_err
        && non_loopback_rejected_err;

    MavlinkSelfTestSection {
        pass,
        frames_checked: frames_report.len(),
        unsigned_verified,
        signed_verified,
        msg84_encode_banned_err,
        msg84_decode_banned_err,
        enu_rejected_err,
        non_flight_sim_only_lockout_err,
        non_loopback_rejected_err,
        frames: frames_report,
    }
}

fn run_xvs_gnc_selftest() -> GncSelfTestSection {
    // 1. DatumAlignmentGuard (KSFO 28L aligned allow + uncompensated mismatch inhibit)
    let (datum_alignment_ok, datum_mismatch_inhibited_ok) =
        match DatumAlignmentGuard::with_geoid(Some(KSFO_28L_GEOID18_UNDULATION_M)) {
            Ok(guard) => {
                let aligned = guard.evaluate_ekf3_switch(
                    Some(KSFO_28L_THR_WGS84_HAE_M),
                    KSFO_28L_THR_NAVD88_MSL_M,
                    None,
                    None,
                    None,
                    true,
                );
                let mismatch = guard.evaluate_ekf3_switch(
                    Some(KSFO_28L_THR_WGS84_HAE_M),
                    KSFO_28L_THR_NAVD88_MSL_M,
                    None,
                    None,
                    None,
                    false,
                );
                let ok_align = aligned.allowed
                    && aligned
                        .abs_vertical_innovation_m
                        .is_some_and(|v| v.is_finite() && v < 0.05);
                let ok_inhibit = !mismatch.allowed;
                (ok_align, ok_inhibit)
            }
            Err(_) => (false, false),
        };

    // 2. BaroThermalDriftGuard (bounded drift tracking + spoof-alarm immediate freeze)
    let mut baro = BaroThermalDriftGuard::with_defaults();
    let baro_thermal_drift_ok = match baro.step(-180.0 + 0.015, Some(-180.0), 1.0, true, false, false, 0.2) {
        Ok(res) => {
            !res.frozen
                && res.corrected_baro_down_m.is_finite()
                && res.bias_rate_mps.abs() <= 0.02 + 1e-12
        }
        Err(_) => false,
    };
    let baro_spoof_freeze_ok = match baro.step(-180.0, Some(-205.0), 1.0, true, true, false, 0.2) {
        Ok(res) => res.frozen && res.bias_rate_mps == 0.0,
        Err(_) => false,
    };

    // 3. compensate_visual_pose_ned (3D Body-FRD lever-arm + VISO_DELAY_MS delay)
    let lever_arm_delay_ok = match compensate_visual_pose_ned(
        [1200.0, -450.0, -180.0],
        [24.5, -14.2, -0.4],
        0.18,
        -0.07,
        1.12,
        [0.42, -0.05, 0.18],
        85.0,
    ) {
        Ok(comp) => {
            let finite_all = comp.p_cg_ned_m.iter().all(|v| v.is_finite())
                && comp.p_cg_at_capture_ned_m.iter().all(|v| v.is_finite())
                && comp.delay_shift_ned_m.iter().all(|v| v.is_finite());
            let consistent = (0..3).all(|k| {
                (comp.p_cg_ned_m[k] - (comp.p_cg_at_capture_ned_m[k] + comp.delay_shift_ned_m[k]))
                    .abs()
                    < 1e-12
            });
            finite_all && consistent && comp.lever_arm_norm_m > 0.4
        }
        Err(_) => false,
    };

    // 4. compute_oblique_homography_ned (rectify round-trip + behind-camera w <= 1e-6 guard)
    let k_cam: Mat3 = [[180.0, 0.0, 128.0], [0.0, 180.0, 128.0], [0.0, 0.0, 1.0]];
    let rbc = r_body_cam_nadir();
    let (rectify_oblique_homography_ok, rectify_behind_camera_rejected_ok) =
        match compute_oblique_homography_ned(
            &k_cam,
            0.12,
            std::f64::consts::FRAC_PI_4,
            Some(&rbc),
            None,
        ) {
            Ok(hom) => {
                let pt = [128.0, 180.0];
                let rt_ok = match apply_homography_point(&hom.h_rect, pt, MIN_PROJECTIVE_W) {
                    Ok(warped) => match apply_homography_point(&hom.h_inv, warped, MIN_PROJECTIVE_W)
                    {
                        Ok(back) => (back[0] - pt[0]).hypot(back[1] - pt[1]) < 1e-10,
                        Err(_) => false,
                    },
                    Err(_) => false,
                };
                // Verify projective denominator w <= MIN_PROJECTIVE_W returns Err(BehindCameraOrHorizon)
                let horizon_h: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
                let behind_ok = matches!(
                    apply_homography_point(&horizon_h, [100.0, 100.0], MIN_PROJECTIVE_W),
                    Err(RectifyError::BehindCameraOrHorizon { .. })
                );
                (rt_ok, behind_ok)
            }
            Err(_) => (false, false),
        };

    // 5. solve_pnpl_4dof + 6. ApproachEkf5Hz (KSFO 28L 12-kp + 5-kl recovery + 5 Hz EKF + HPL/VPL)
    let (pts_ned, kl_pairs) = build_ksfo_28l_reference_features(61.0, 3471.0, 297.7);
    let true_pos = [-465.0, 886.0, -54.0];
    let true_yaw = 297.7_f64.to_radians();
    let pitch = (-3.8_f64).to_radians();
    let roll = 2.0_f64.to_radians();
    let mut obs_uv = [[0.0_f64; 2]; 12];
    let mut z_buf = [0.0_f64; 12];
    let proj_ok = project_runway_points_ned(
        &pts_ned,
        true_pos,
        true_yaw,
        pitch,
        roll,
        920.0,
        920.0,
        640.0,
        360.0,
        &R_BODY_CAM_FORWARD,
        &mut obs_uv,
        &mut z_buf,
    )
    .is_ok();

    let (pnpl_4dof_ok, pnpl_pos_err_m, approach_ekf_5hz_ok, approach_ekf_v_hpl_m, approach_ekf_v_vpl_m) =
        if proj_ok {
            let mut obs_kl = [[0.0_f64; 3]; 5];
            for (k, &(i0, i1)) in kl_pairs.iter().enumerate() {
                obs_kl[k] = compute_hesse_line_from_points(obs_uv[i0], obs_uv[i1]);
            }
            let obs_cov = [[[1.2, 0.15], [0.15, 1.4]]; 12];
            let cfg = PnplConfig::new(
                pitch,
                roll,
                [true_pos[0] + 12.0, true_pos[1] - 8.0, true_pos[2] + 3.0],
                true_yaw + 0.02,
                920.0,
                920.0,
                640.0,
                360.0,
            );
            match solve_pnpl_4dof(&pts_ned, &obs_uv, &obs_cov, &cfg, &kl_pairs, &obs_kl, None) {
                Ok(sol) => {
                    let dn = sol.pos_ned_m[0] - true_pos[0];
                    let de = sol.pos_ned_m[1] - true_pos[1];
                    let dd = sol.pos_ned_m[2] - true_pos[2];
                    let pos_err = (dn * dn + de * de + dd * dd).sqrt();
                    let p_ok = sol.converged && pos_err.is_finite() && pos_err < 1e-3;

                    let (ekf_ok, hpl, vpl) = match ApproachEkf5Hz::with_default_stds(
                        true_pos,
                        [30.0, -55.0, 3.0],
                        true_yaw,
                    ) {
                        Ok(mut ekf) => {
                            let pred_ok =
                                ekf.predict([0.05, -0.02, 0.01], 0.0, 0.2, 0.25, 0.005).is_ok();
                            let upd = ekf.update_pnpl(
                                ekf.pos_ned_m(),
                                ekf.yaw_rad(),
                                &sol.cov_4x4,
                                ApproachEkf5Hz::DEFAULT_GATE_CHI2,
                            );
                            let pl = ekf.compute_hpl_vpl(sol.jacobian_rows(), 1000.0, 4.0e-4);
                            let ok = pred_ok
                                && upd.accepted
                                && upd.mahalanobis_sq.is_finite()
                                && upd.mahalanobis_sq >= 0.0
                                && pl.v_hpl_m.is_finite()
                                && pl.v_vpl_m.is_finite()
                                && pl.v_hpl_m > 0.0
                                && pl.v_vpl_m > 0.0;
                            (ok, pl.v_hpl_m, pl.v_vpl_m)
                        }
                        Err(_) => (false, f64::NAN, f64::NAN),
                    };
                    (p_ok, pos_err, ekf_ok, hpl, vpl)
                }
                Err(_) => (false, f64::NAN, false, f64::NAN, f64::NAN),
            }
        } else {
            (false, f64::NAN, false, f64::NAN, f64::NAN)
        };

    // 7. compute_horizon_tiles (1920x1080 full-FOV coverage with 0 dropped edge pixels)
    let (horizon_tiling_ok, horizon_tile_count, horizon_edge_pixels_dropped) =
        match compute_horizon_tiles(1920, 1080, (640, 640), None, 0.10, None, true) {
            Ok(plan) => {
                let slice = plan.as_slice();
                if let (Some(first), Some(last)) = (slice.first(), slice.last()) {
                    let dropped = first.x0 + 1920usize.saturating_sub(last.x1);
                    (slice.len() == 4 && dropped == 0, slice.len(), dropped)
                } else {
                    (false, 0, 1920)
                }
            }
            Err(_) => (false, 0, 1920),
        };

    let pass = datum_alignment_ok
        && datum_mismatch_inhibited_ok
        && baro_thermal_drift_ok
        && baro_spoof_freeze_ok
        && lever_arm_delay_ok
        && rectify_oblique_homography_ok
        && rectify_behind_camera_rejected_ok
        && pnpl_4dof_ok
        && approach_ekf_5hz_ok
        && horizon_tiling_ok;

    GncSelfTestSection {
        pass,
        datum_alignment_ok,
        datum_mismatch_inhibited_ok,
        baro_thermal_drift_ok,
        baro_spoof_freeze_ok,
        lever_arm_delay_ok,
        rectify_oblique_homography_ok,
        rectify_behind_camera_rejected_ok,
        pnpl_4dof_ok,
        pnpl_pos_err_m: if pnpl_pos_err_m.is_finite() {
            pnpl_pos_err_m
        } else {
            -1.0
        },
        approach_ekf_5hz_ok,
        approach_ekf_v_hpl_m: if approach_ekf_v_hpl_m.is_finite() {
            approach_ekf_v_hpl_m
        } else {
            -1.0
        },
        approach_ekf_v_vpl_m: if approach_ekf_v_vpl_m.is_finite() {
            approach_ekf_v_vpl_m
        } else {
            -1.0
        },
        horizon_tiling_ok,
        horizon_tile_count,
        horizon_edge_pixels_dropped,
    }
}

pub fn run_mavlink_selftest() -> MavlinkGncSelfTestReport {
    let xvs_mavlink = run_xvs_mavlink_selftest();
    let xvs_gnc = run_xvs_gnc_selftest();
    let pass = xvs_mavlink.pass && xvs_gnc.pass;
    MavlinkGncSelfTestReport {
        schema: MAVLINK_SELFTEST_SCHEMA,
        mode: "mavlink-selftest",
        status: if pass { "PASS" } else { "FAIL" },
        pass,
        version: EDGE_INFER_VERSION,
        non_flight_sim_only: NON_FLIGHT_SIM_ONLY,
        actuator_authority: ACTUATOR_AUTHORITY,
        watermark: NON_FLIGHT_WATERMARK,
        xvs_mavlink,
        xvs_gnc,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SilSmokeCounts {
    pub heartbeat_0: u64,
    pub gps_raw_int_24: u64,
    pub attitude_30: u64,
    pub global_position_int_33: u64,
    pub vfr_hud_74: u64,
    pub command_ack_77: u64,
    pub ekf3_42007_tx: u64,
    pub unsupported_skipped: u64,
    pub decode_errors: u64,
    pub msg84_seen: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SilSmokeAckReport {
    pub command: u16,
    pub result: Option<u8>,
    pub accepted: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SilSmokeHeartbeatSummary {
    pub mav_type: u8,
    pub autopilot: u8,
    pub custom_mode: u32,
    pub base_mode: u8,
    pub system_status: u8,
}

#[derive(Debug, Clone, Serialize)]
pub struct SilSmokeAttitudeSummary {
    pub time_boot_ms: u32,
    pub roll_deg: f64,
    pub pitch_deg: f64,
    pub yaw_deg: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SilSmokeGlobalPosSummary {
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub alt_msl_m: f64,
    pub down_m: f64,
    pub hdg_cdeg: u16,
}

#[derive(Debug, Clone, Serialize)]
pub struct SilSmokeVfrHudSummary {
    pub airspeed_mps: f32,
    pub groundspeed_mps: f32,
    pub heading_deg: i16,
    pub throttle_pct: u16,
    pub alt_m: f32,
    pub climb_mps: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct SilSmokeReport {
    pub schema: &'static str,
    pub mode: &'static str,
    pub status: &'static str,
    pub pass: bool,
    pub version: &'static str,
    pub non_flight_sim_only: bool,
    pub actuator_authority: bool,
    pub loopback_only_guard: bool,
    pub watermark: &'static str,
    pub target: String,
    pub transport_mode: &'static str,
    pub elapsed_ms: u128,
    pub counts: SilSmokeCounts,
    pub ekf3_42007_ack: SilSmokeAckReport,
    pub last_heartbeat: Option<SilSmokeHeartbeatSummary>,
    pub last_attitude: Option<SilSmokeAttitudeSummary>,
    pub last_global_position_int: Option<SilSmokeGlobalPosSummary>,
    pub last_vfr_hud: Option<SilSmokeVfrHudSummary>,
}

pub fn run_sil_smoke(
    port: u16,
    timeout_secs: u64,
    mode: SilSmokeMode,
) -> Result<SilSmokeReport, String> {
    let policy = SafetyPolicy::local_bench_loopback();
    let (mut bridge, resolved_mode) = match mode {
        SilSmokeMode::Listen => (
            UdpMavlinkBridge::bind_loopback(port, None, policy)
                .map_err(|e| format!("Failed to bind 127.0.0.1:{port} in listen mode: {e}"))?,
            "listen",
        ),
        SilSmokeMode::Connect => (
            UdpMavlinkBridge::bind_loopback(0, Some(port), policy)
                .map_err(|e| format!("Failed to bind ephemeral loopback for 127.0.0.1:{port}: {e}"))?,
            "connect",
        ),
        SilSmokeMode::Auto => match UdpMavlinkBridge::bind_loopback(port, None, policy) {
            Ok(b) => (b, "listen"),
            Err(MavlinkError::TransportIo(ErrorKind::AddrInUse)) => (
                UdpMavlinkBridge::bind_loopback(0, Some(port), policy).map_err(|e| {
                    format!("Failed to bind ephemeral loopback for 127.0.0.1:{port}: {e}")
                })?,
                "connect",
            ),
            Err(e) => {
                return Err(format!("Failed to bind loopback socket on 127.0.0.1:{port}: {e}"));
            }
        },
    };
    bridge
        .set_read_timeout(Some(Duration::from_millis(50)))
        .map_err(|e| format!("Failed to set UDP read timeout: {e}"))?;

    let start = Instant::now();
    let deadline = start + Duration::from_secs(timeout_secs.max(1));
    let mut last_hb_tx = start.checked_sub(Duration::from_secs(5)).unwrap_or(start);
    let mut last_ekf_tx = start.checked_sub(Duration::from_secs(5)).unwrap_or(start);
    let mut stream_rates_requested = false;

    let mut heartbeat_count: u64 = 0;
    let mut gps_raw_count: u64 = 0;
    let mut attitude_count: u64 = 0;
    let mut global_pos_count: u64 = 0;
    let mut vfr_hud_count: u64 = 0;
    let mut command_ack_count: u64 = 0;
    let mut ekf_42007_sent_count: u64 = 0;
    let mut ack_42007_result: Option<u8> = None;
    let mut ack_42007_accepted = false;
    let mut unsupported_frames_skipped: u64 = 0;
    let mut decode_errors: u64 = 0;
    let mut msg84_seen: u64 = 0;

    let mut last_hb: Option<Heartbeat> = None;
    let mut last_att: Option<Attitude> = None;
    let mut last_gpi: Option<GlobalPositionInt> = None;
    let mut last_vfr: Option<VfrHud> = None;

    let hb_out = MavlinkMessage::Heartbeat(Heartbeat::default());
    let ekf_cmd = MavlinkMessage::CommandLong(
        CommandLong::ekf3_source_switch(EKF3_SOURCE_VISION_OPTICAL, 1, 1, 0)
            .map_err(|e| format!("Failed to construct COMMAND_LONG(42007): {e}"))?,
    );

    while Instant::now() < deadline {
        let now = Instant::now();
        let ts48 = (now.duration_since(start).as_micros() as u64) / 10;

        if bridge.remote_addr().is_some()
            && now.duration_since(last_hb_tx) >= Duration::from_millis(400)
        {
            let _ = bridge.send_message(&hb_out, ts48);
            last_hb_tx = now;
        }

        if heartbeat_count >= 1 && !stream_rates_requested && bridge.remote_addr().is_some() {
            for &mid in &[
                MSGID_GPS_RAW_INT,
                MSGID_ATTITUDE,
                MSGID_GLOBAL_POSITION_INT,
                MSGID_VFR_HUD,
            ] {
                if let Ok(cmd) = CommandLong::set_message_interval(mid, 100_000.0, 1, 1) {
                    let _ = bridge.send_message(&MavlinkMessage::CommandLong(cmd), ts48);
                }
            }
            stream_rates_requested = true;
        }

        if heartbeat_count >= 1
            && !ack_42007_accepted
            && bridge.remote_addr().is_some()
            && now.duration_since(last_ekf_tx) >= Duration::from_millis(600)
        {
            if bridge.send_message(&ekf_cmd, ts48).is_ok() {
                ekf_42007_sent_count += 1;
            }
            last_ekf_tx = now;
        }

        match bridge.recv_batch() {
            Ok(Some(batch)) => {
                if bridge.remote_addr().is_none() {
                    let _ = bridge.set_remote_addr(batch.peer);
                }
                unsupported_frames_skipped += batch.unsupported_msgids.len() as u64;
                decode_errors += batch.decode_errors as u64;
                msg84_seen += batch.forbidden_msg84_seen as u64;

                for frame in batch.frames {
                    match frame.message {
                        MavlinkMessage::Heartbeat(hb) => {
                            heartbeat_count += 1;
                            last_hb = Some(hb);
                        }
                        MavlinkMessage::GpsRawInt(_) => {
                            gps_raw_count += 1;
                        }
                        MavlinkMessage::Attitude(att) => {
                            attitude_count += 1;
                            last_att = Some(att);
                        }
                        MavlinkMessage::GlobalPositionInt(gpi) => {
                            global_pos_count += 1;
                            last_gpi = Some(gpi);
                        }
                        MavlinkMessage::VfrHud(vfr) => {
                            vfr_hud_count += 1;
                            last_vfr = Some(vfr);
                        }
                        MavlinkMessage::CommandAck(ack) => {
                            command_ack_count += 1;
                            if ack.command == MAV_CMD_SET_EKF_SOURCE_SET {
                                ack_42007_result = Some(ack.result);
                                if ack.result == 0 {
                                    ack_42007_accepted = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            Ok(None) => {}
            Err(e) => return Err(format!("UDP receive error on 127.0.0.1:{port}: {e}")),
        }

        if heartbeat_count >= 1
            && attitude_count >= 1
            && global_pos_count >= 1
            && vfr_hud_count >= 1
            && ack_42007_accepted
        {
            break;
        }
    }

    let elapsed_ms = start.elapsed().as_millis();
    let pass = heartbeat_count >= 1
        && attitude_count >= 1
        && global_pos_count >= 1
        && vfr_hud_count >= 1
        && ack_42007_accepted
        && msg84_seen == 0
        && decode_errors == 0;

    Ok(SilSmokeReport {
        schema: SIL_SMOKE_SCHEMA,
        mode: "sil-smoke",
        status: if pass { "PASS" } else { "FAIL" },
        pass,
        version: EDGE_INFER_VERSION,
        non_flight_sim_only: NON_FLIGHT_SIM_ONLY,
        actuator_authority: ACTUATOR_AUTHORITY,
        loopback_only_guard: true,
        watermark: NON_FLIGHT_WATERMARK,
        target: format!("127.0.0.1:{port}"),
        transport_mode: resolved_mode,
        elapsed_ms,
        counts: SilSmokeCounts {
            heartbeat_0: heartbeat_count,
            gps_raw_int_24: gps_raw_count,
            attitude_30: attitude_count,
            global_position_int_33: global_pos_count,
            vfr_hud_74: vfr_hud_count,
            command_ack_77: command_ack_count,
            ekf3_42007_tx: ekf_42007_sent_count,
            unsupported_skipped: unsupported_frames_skipped,
            decode_errors,
            msg84_seen,
        },
        ekf3_42007_ack: SilSmokeAckReport {
            command: MAV_CMD_SET_EKF_SOURCE_SET,
            result: ack_42007_result,
            accepted: ack_42007_accepted,
        },
        last_heartbeat: last_hb.map(|hb| SilSmokeHeartbeatSummary {
            mav_type: hb.mav_type,
            autopilot: hb.autopilot,
            custom_mode: hb.custom_mode,
            base_mode: hb.base_mode,
            system_status: hb.system_status,
        }),
        last_attitude: last_att.map(|att| SilSmokeAttitudeSummary {
            time_boot_ms: att.time_boot_ms,
            roll_deg: (att.roll as f64).to_degrees(),
            pitch_deg: (att.pitch as f64).to_degrees(),
            yaw_deg: (att.yaw as f64).to_degrees(),
        }),
        last_global_position_int: last_gpi.map(|gpi| SilSmokeGlobalPosSummary {
            lat_deg: gpi.lat_deg(),
            lon_deg: gpi.lon_deg(),
            alt_msl_m: gpi.alt_msl_m(),
            down_m: gpi.down_m(),
            hdg_cdeg: gpi.hdg_cdeg,
        }),
        last_vfr_hud: last_vfr.map(|vfr| SilSmokeVfrHudSummary {
            airspeed_mps: vfr.airspeed,
            groundspeed_mps: vfr.groundspeed,
            heading_deg: vfr.heading,
            throttle_pct: vfr.throttle,
            alt_m: vfr.alt,
            climb_mps: vfr.climb,
        }),
    })
}
