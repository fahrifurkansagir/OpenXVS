//! Comprehensive unit, safety-invariant, UDP loopback, and adversarial fuzz tests for `xvs-mavlink`.

#![forbid(unsafe_code)]

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

use xvs_mavlink::crc::{
    compute_crc_extra_ordered, x25_crc16_frame, CRC_EXTRA_ATTITUDE, CRC_EXTRA_COMMAND_ACK,
    CRC_EXTRA_COMMAND_INT, CRC_EXTRA_COMMAND_LONG, CRC_EXTRA_GLOBAL_POSITION_INT,
    CRC_EXTRA_GPS_RAW_INT, CRC_EXTRA_HEARTBEAT, CRC_EXTRA_ODOMETRY, CRC_EXTRA_SET_ATTITUDE_TARGET,
    CRC_EXTRA_VFR_HUD, CRC_EXTRA_VISION_POSITION_ESTIMATE,
};
use xvs_mavlink::math::{asin_f64, atan2_f64, cos_f64, sin_f64, sqrt_f64};
use xvs_mavlink::{
    decode_frame, encode_frame_into, encode_frame_vec, encode_raw_frame_into,
    euler_frd_to_quaternion_ned, extract_next_frame, make_upper_tri_6x6_covariance, peek_header,
    quaternion_ned_to_euler_frd, truncate_mavlink_v2_payload, Attitude, CommandAck, CommandInt,
    CommandLong, Ekf3SourceSwitchLatch, FrameHeader, GlobalPositionInt, GpsRawInt, Heartbeat,
    MavlinkError, MavlinkMessage, Odometry, SafetyPolicy, SetAttitudeTarget, Sha256, SigningParams,
    UdpMavlinkBridge, VfrHud, VisionPositionEstimate, ATTITUDE_TARGET_TYPEMASK_IGNORE_RATES,
    ATTITUDE_TARGET_TYPEMASK_THROTTLE_IGNORE, COV21_DIAG_INDICES, EKF3_SOURCE_GNSS,
    EKF3_SOURCE_VISION_OPTICAL, FORBIDDEN_MSG_ID_84, MAV_CMD_DO_REPOSITION,
    MAV_CMD_GUIDED_CHANGE_HEADING, MAV_CMD_NAV_LOITER_UNLIM, MAV_CMD_SET_EKF_SOURCE_SET,
    MAV_ESTIMATOR_TYPE_VIO, MAV_FRAME_BODY_FRD, MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
    MAV_FRAME_LOCAL_ENU, MAV_FRAME_LOCAL_NED, MAVLINK_MAX_TIMESTAMP_48, MAVLINK_V2_MAX_FRAME_LEN,
    MAVLINK_V2_STX, MAX_ATTITUDE_ROLL_RAD, MIN_ATTITUDE_THRUST_FLOOR, MSGID_ODOMETRY,
    MSGID_SET_ATTITUDE_TARGET,
};

fn test_key() -> [u8; 32] {
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = i as u8;
    }
    k
}

fn hex_str(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn test_01_crc_extra_official_values_computed_from_spec() {
    // Wire-ordered base fields (descending primitive size, declaration order on ties)
    assert_eq!(
        compute_crc_extra_ordered(
            "HEARTBEAT",
            &[
                ("uint32_t", "custom_mode", 0),
                ("uint8_t", "type", 0),
                ("uint8_t", "autopilot", 0),
                ("uint8_t", "base_mode", 0),
                ("uint8_t", "system_status", 0),
                ("uint8_t", "mavlink_version", 0),
            ],
        ),
        CRC_EXTRA_HEARTBEAT
    );
    assert_eq!(CRC_EXTRA_HEARTBEAT, 50);

    assert_eq!(
        compute_crc_extra_ordered(
            "GPS_RAW_INT",
            &[
                ("uint64_t", "time_usec", 0),
                ("int32_t", "lat", 0),
                ("int32_t", "lon", 0),
                ("int32_t", "alt", 0),
                ("uint16_t", "eph", 0),
                ("uint16_t", "epv", 0),
                ("uint16_t", "vel", 0),
                ("uint16_t", "cog", 0),
                ("uint8_t", "fix_type", 0),
                ("uint8_t", "satellites_visible", 0),
            ],
        ),
        CRC_EXTRA_GPS_RAW_INT
    );
    assert_eq!(CRC_EXTRA_GPS_RAW_INT, 24);

    assert_eq!(
        compute_crc_extra_ordered(
            "ATTITUDE",
            &[
                ("uint32_t", "time_boot_ms", 0),
                ("float", "roll", 0),
                ("float", "pitch", 0),
                ("float", "yaw", 0),
                ("float", "rollspeed", 0),
                ("float", "pitchspeed", 0),
                ("float", "yawspeed", 0),
            ],
        ),
        CRC_EXTRA_ATTITUDE
    );
    assert_eq!(CRC_EXTRA_ATTITUDE, 39);

    assert_eq!(
        compute_crc_extra_ordered(
            "GLOBAL_POSITION_INT",
            &[
                ("uint32_t", "time_boot_ms", 0),
                ("int32_t", "lat", 0),
                ("int32_t", "lon", 0),
                ("int32_t", "alt", 0),
                ("int32_t", "relative_alt", 0),
                ("int16_t", "vx", 0),
                ("int16_t", "vy", 0),
                ("int16_t", "vz", 0),
                ("uint16_t", "hdg", 0),
            ],
        ),
        CRC_EXTRA_GLOBAL_POSITION_INT
    );
    assert_eq!(CRC_EXTRA_GLOBAL_POSITION_INT, 104);

    assert_eq!(
        compute_crc_extra_ordered(
            "VFR_HUD",
            &[
                ("float", "airspeed", 0),
                ("float", "groundspeed", 0),
                ("float", "alt", 0),
                ("float", "climb", 0),
                ("int16_t", "heading", 0),
                ("uint16_t", "throttle", 0),
            ],
        ),
        CRC_EXTRA_VFR_HUD
    );
    assert_eq!(CRC_EXTRA_VFR_HUD, 20);

    assert_eq!(
        compute_crc_extra_ordered(
            "COMMAND_INT",
            &[
                ("float", "param1", 0),
                ("float", "param2", 0),
                ("float", "param3", 0),
                ("float", "param4", 0),
                ("int32_t", "x", 0),
                ("int32_t", "y", 0),
                ("float", "z", 0),
                ("uint16_t", "command", 0),
                ("uint8_t", "target_system", 0),
                ("uint8_t", "target_component", 0),
                ("uint8_t", "frame", 0),
                ("uint8_t", "current", 0),
                ("uint8_t", "autocontinue", 0),
            ],
        ),
        CRC_EXTRA_COMMAND_INT
    );
    assert_eq!(CRC_EXTRA_COMMAND_INT, 158);

    assert_eq!(
        compute_crc_extra_ordered(
            "COMMAND_LONG",
            &[
                ("float", "param1", 0),
                ("float", "param2", 0),
                ("float", "param3", 0),
                ("float", "param4", 0),
                ("float", "param5", 0),
                ("float", "param6", 0),
                ("float", "param7", 0),
                ("uint16_t", "command", 0),
                ("uint8_t", "target_system", 0),
                ("uint8_t", "target_component", 0),
                ("uint8_t", "confirmation", 0),
            ],
        ),
        CRC_EXTRA_COMMAND_LONG
    );
    assert_eq!(CRC_EXTRA_COMMAND_LONG, 152);

    assert_eq!(
        compute_crc_extra_ordered(
            "COMMAND_ACK",
            &[("uint16_t", "command", 0), ("uint8_t", "result", 0)],
        ),
        CRC_EXTRA_COMMAND_ACK
    );
    assert_eq!(CRC_EXTRA_COMMAND_ACK, 143);

    assert_eq!(
        compute_crc_extra_ordered(
            "SET_ATTITUDE_TARGET",
            &[
                ("uint32_t", "time_boot_ms", 0),
                ("float", "q", 4),
                ("float", "body_roll_rate", 0),
                ("float", "body_pitch_rate", 0),
                ("float", "body_yaw_rate", 0),
                ("float", "thrust", 0),
                ("uint8_t", "target_system", 0),
                ("uint8_t", "target_component", 0),
                ("uint8_t", "type_mask", 0),
            ],
        ),
        CRC_EXTRA_SET_ATTITUDE_TARGET
    );
    assert_eq!(CRC_EXTRA_SET_ATTITUDE_TARGET, 49);

    assert_eq!(
        compute_crc_extra_ordered(
            "VISION_POSITION_ESTIMATE",
            &[
                ("uint64_t", "usec", 0),
                ("float", "x", 0),
                ("float", "y", 0),
                ("float", "z", 0),
                ("float", "roll", 0),
                ("float", "pitch", 0),
                ("float", "yaw", 0),
            ],
        ),
        CRC_EXTRA_VISION_POSITION_ESTIMATE
    );
    assert_eq!(CRC_EXTRA_VISION_POSITION_ESTIMATE, 158);

    assert_eq!(
        compute_crc_extra_ordered(
            "ODOMETRY",
            &[
                ("uint64_t", "time_usec", 0),
                ("float", "x", 0),
                ("float", "y", 0),
                ("float", "z", 0),
                ("float", "q", 4),
                ("float", "vx", 0),
                ("float", "vy", 0),
                ("float", "vz", 0),
                ("float", "rollspeed", 0),
                ("float", "pitchspeed", 0),
                ("float", "yawspeed", 0),
                ("float", "pose_covariance", 21),
                ("float", "velocity_covariance", 21),
                ("uint8_t", "frame_id", 0),
                ("uint8_t", "child_frame_id", 0),
            ],
        ),
        CRC_EXTRA_ODOMETRY
    );
    assert_eq!(CRC_EXTRA_ODOMETRY, 91);
}

#[test]
fn test_02_sha256_fips180_4_nist_vectors_and_streaming() {
    assert_eq!(
        hex_str(&Sha256::digest(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex_str(&Sha256::digest(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex_str(&Sha256::digest(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        )),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert_eq!(
        hex_str(&Sha256::digest(
            b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
        )),
        "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
    );

    // Streaming split across every possible block boundary (55, 56, 63, 64, 65, 128)
    let payload: Vec<u8> = (0..195u8).collect();
    let expected = Sha256::digest(&payload);
    for chunk_size in [1usize, 3, 7, 16, 55, 56, 63, 64, 65, 128] {
        let mut h = Sha256::new();
        for chunk in payload.chunks(chunk_size) {
            h.update(chunk);
        }
        assert_eq!(h.finalize(), expected, "mismatch at chunk_size={chunk_size}");
    }
}

#[test]
fn test_03_no_std_math_agrees_with_std_f64() {
    for i in 0..400 {
        let x = (i as f64 - 200.0) * 0.05;
        assert!((sin_f64(x) - x.sin()).abs() < 1e-13, "sin({x})");
        assert!((cos_f64(x) - x.cos()).abs() < 1e-13, "cos({x})");
        let px = (i as f64) * 0.37 + 1e-9;
        assert!((sqrt_f64(px) - px.sqrt()).abs() <= 1e-13 * px.sqrt().max(1.0));
    }
    for yi in -20..=20 {
        for xi in -20..=20 {
            if xi == 0 && yi == 0 {
                continue;
            }
            let y = yi as f64 * 0.31;
            let x = xi as f64 * 0.29;
            assert!((atan2_f64(y, x) - y.atan2(x)).abs() < 1e-13);
        }
    }
    for i in -100..=100 {
        let x = (i as f64) / 100.0;
        assert!((asin_f64(x) - x.asin()).abs() < 1e-13);
    }
}

#[test]
fn test_04_zero_truncation_preserves_minimum_one_byte() {
    assert_eq!(truncate_mavlink_v2_payload(&[]), &[]);
    assert_eq!(truncate_mavlink_v2_payload(&[0, 0, 0, 0]), &[0]);
    assert_eq!(truncate_mavlink_v2_payload(&[0x42, 0, 0, 0]), &[0x42]);
    assert_eq!(truncate_mavlink_v2_payload(&[0, 0x01, 0, 0]), &[0, 0x01]);
    assert_eq!(truncate_mavlink_v2_payload(&[1, 2, 3]), &[1, 2, 3]);
}

#[test]
fn test_05_all_11_messages_unsigned_and_signed_roundtrip() {
    let policy = SafetyPolicy::local_bench_loopback();
    let key = test_key();
    let sig = SigningParams {
        secret_key: &key,
        link_id: 7,
        timestamp_48: 0x0000_1234_5678_9ABC,
    };
    let cov = make_upper_tri_6x6_covariance([0.25, 0.25, 0.5, 0.01, 0.01, 0.02]).unwrap();
    let q = euler_frd_to_quaternion_ned(0.2, -0.1, 1.2).unwrap();

    let messages: Vec<MavlinkMessage> = vec![
        MavlinkMessage::Heartbeat(Heartbeat {
            custom_mode: 15,
            mav_type: 1,
            autopilot: 3,
            base_mode: 0x81,
            system_status: 4,
            mavlink_version: 3,
        }),
        MavlinkMessage::GpsRawInt(GpsRawInt {
            time_usec: 1_732_150_000_000,
            lat: 376_117_200,
            lon: -1_223_583_670,
            alt: 4_000,
            eph: 110,
            epv: 150,
            vel: 2400,
            cog: 29_800,
            fix_type: 3,
            satellites_visible: 14,
            alt_ellipsoid: -28_634,
            h_acc: 500,
            v_acc: 800,
            vel_acc: 120,
            hdg_acc: 1000,
            yaw: 29_800,
        }),
        MavlinkMessage::Attitude(Attitude {
            time_boot_ms: 42_000,
            roll: 0.15,
            pitch: -0.04,
            yaw: -1.08,
            rollspeed: 0.02,
            pitchspeed: -0.01,
            yawspeed: 0.05,
        }),
        MavlinkMessage::GlobalPositionInt(GlobalPositionInt {
            time_boot_ms: 42_100,
            lat_e7: 376_117_200,
            lon_e7: -1_223_583_670,
            alt_mm: 120_000,
            relative_alt_mm: 116_000,
            vx_cms: 1120,
            vy_cms: -2110,
            vz_cms: -45,
            hdg_cdeg: 29_800,
        }),
        MavlinkMessage::VfrHud(VfrHud {
            airspeed: 24.5,
            groundspeed: 23.8,
            heading: 298,
            throttle: 65,
            alt: 120.25,
            climb: 0.75,
        }),
        MavlinkMessage::CommandInt(
            CommandInt::do_reposition(376_117_200, -1_223_583_670, 180.0, 24.0, 0.0, 1, 1).unwrap(),
        ),
        MavlinkMessage::CommandLong(
            CommandLong::ekf3_source_switch(EKF3_SOURCE_VISION_OPTICAL, 1, 1, 0).unwrap(),
        ),
        MavlinkMessage::CommandAck(CommandAck {
            command: MAV_CMD_SET_EKF_SOURCE_SET,
            result: 0,
            progress: 100,
            result_param2: 0,
            target_system: 255,
            target_component: 191,
        }),
        MavlinkMessage::SetAttitudeTarget(
            SetAttitudeTarget::from_euler_clamped(50_000, 0.35, 0.08, -1.0, 0.75, 1, 1).unwrap(),
        ),
        MavlinkMessage::VisionPositionEstimate(VisionPositionEstimate {
            usec: 1_732_150_555_000,
            x_north_m: 12.5,
            y_east_m: -4.25,
            z_down_m: -90.0,
            roll_rad: 0.1,
            pitch_rad: -0.05,
            yaw_rad: 1.2,
            covariance: cov,
            reset_counter: 4,
        }),
        MavlinkMessage::Odometry(Odometry {
            time_usec: 1_732_150_666_000,
            x_north_m: 12.5,
            y_east_m: -4.25,
            z_down_m: -90.0,
            q,
            vx_mps: 22.0,
            vy_mps: -3.5,
            vz_mps: 0.25,
            rollspeed_rad_s: 0.01,
            pitchspeed_rad_s: -0.02,
            yawspeed_rad_s: 0.03,
            pose_covariance: cov,
            velocity_covariance: cov,
            frame_id: MAV_FRAME_LOCAL_NED,
            child_frame_id: MAV_FRAME_BODY_FRD,
            reset_counter: 5,
            estimator_type: MAV_ESTIMATOR_TYPE_VIO,
            quality: 98,
        }),
    ];

    for (idx, msg) in messages.iter().enumerate() {
        let hdr = FrameHeader {
            seq: idx as u8,
            sysid: 1,
            compid: 197,
            compat_flags: 0,
        };

        let wire_u = encode_frame_vec(msg, hdr, true, None, &policy, true).unwrap();
        let dec_u = decode_frame(&wire_u, None, false).unwrap();
        assert_eq!(dec_u.msgid, msg.msgid());
        assert_eq!(dec_u.seq, hdr.seq);
        assert!(!dec_u.signed);
        assert!(!dec_u.signature_verified);
        assert_eq!(&dec_u.message, msg);

        let wire_s = encode_frame_vec(msg, hdr, true, Some(sig), &policy, true).unwrap();
        assert_eq!(wire_s.len(), wire_u.len() + 13);
        let dec_s = decode_frame(&wire_s, Some(&key), true).unwrap();
        assert_eq!(dec_s.msgid, msg.msgid());
        assert!(dec_s.signed);
        assert!(dec_s.signature_verified);
        assert_eq!(dec_s.link_id, Some(7));
        assert_eq!(dec_s.timestamp_48, Some(sig.timestamp_48));
        assert_eq!(&dec_s.message, msg);
    }
}

#[test]
fn test_06_msg84_unconditionally_hard_banned_encode_and_decode() {
    let permissive_policy = SafetyPolicy {
        non_flight_sim_only: false,
        actuator_authority: true,
        allow_local_bench_loopback: true,
    };
    let mut out = [0u8; MAVLINK_V2_MAX_FRAME_LEN];
    let err = encode_raw_frame_into(
        FORBIDDEN_MSG_ID_84,
        &[0u8; 4],
        FrameHeader::default(),
        true,
        None,
        &permissive_policy,
        true,
        &mut out,
    )
    .unwrap_err();
    assert_eq!(err, MavlinkError::ForbiddenMessageId(84));

    // Hand-craft a syntactically valid MAVLink 2.0 frame with msgid=84 and verify decoder rejects it
    let hdr_body = [1u8, 0, 0, 9, 1, 1, 84, 0, 0];
    let payload = [0u8];
    let crc = x25_crc16_frame(&hdr_body, &payload, 143);
    let mut raw = vec![MAVLINK_V2_STX];
    raw.extend_from_slice(&hdr_body);
    raw.extend_from_slice(&payload);
    raw.extend_from_slice(&crc.to_le_bytes());
    assert_eq!(
        decode_frame(&raw, None, false).unwrap_err(),
        MavlinkError::ForbiddenMessageId(84)
    );
}

#[test]
fn test_07_non_flight_sim_only_default_lockout_and_loopback_gate() {
    let default_policy = SafetyPolicy::default();
    assert!(default_policy.non_flight_sim_only);
    assert!(!default_policy.actuator_authority);
    assert!(!default_policy.allow_local_bench_loopback);

    let hb = MavlinkMessage::Heartbeat(Heartbeat::default());
    let cmd75 = MavlinkMessage::CommandInt(
        CommandInt::do_reposition(376_117_200, -1_223_583_670, 150.0, 24.0, 0.0, 1, 1).unwrap(),
    );
    let cmd76 = MavlinkMessage::CommandLong(
        CommandLong::ekf3_source_switch(EKF3_SOURCE_VISION_OPTICAL, 1, 1, 0).unwrap(),
    );
    let cmd82 = MavlinkMessage::SetAttitudeTarget(
        SetAttitudeTarget::from_euler_clamped(100, 0.1, 0.0, 0.0, 0.70, 1, 1).unwrap(),
    );

    // Passive heartbeat allowed even under default locked policy
    assert!(encode_frame_vec(&hb, FrameHeader::default(), true, None, &default_policy, false).is_ok());

    // Outbound flight-control frames (#75, #76, #82) blocked fail-closed under default policy
    for msg in [&cmd75, &cmd76, &cmd82] {
        assert_eq!(
            encode_frame_vec(msg, FrameHeader::default(), true, None, &default_policy, true)
                .unwrap_err(),
            MavlinkError::NonFlightSimOnlyLockout
        );
    }

    // Bench loopback policy allows loopback (127.0.0.1) ONLY, rejects non-loopback
    let bench = SafetyPolicy::local_bench_loopback();
    for msg in [&cmd75, &cmd76, &cmd82] {
        assert!(encode_frame_vec(msg, FrameHeader::default(), true, None, &bench, true).is_ok());
        assert_eq!(
            encode_frame_vec(msg, FrameHeader::default(), true, None, &bench, false).unwrap_err(),
            MavlinkError::NonLoopbackAddressRejected
        );
    }
}

#[test]
fn test_08_set_attitude_target_82_enforces_type_mask_0x07() {
    let base = SetAttitudeTarget::from_euler_clamped(1000, 0.2, 0.05, 0.5, 0.70, 1, 1).unwrap();
    assert_eq!(base.type_mask, ATTITUDE_TARGET_TYPEMASK_IGNORE_RATES);

    for bad_mask in [
        0x00u8,
        0x01,
        ATTITUDE_TARGET_TYPEMASK_THROTTLE_IGNORE,
        ATTITUDE_TARGET_TYPEMASK_IGNORE_RATES | ATTITUDE_TARGET_TYPEMASK_THROTTLE_IGNORE,
        0xFF,
    ] {
        let mut tampered = base;
        tampered.type_mask = bad_mask;
        assert_eq!(
            tampered.validate().unwrap_err(),
            MavlinkError::InvalidAttitudeTargetMask {
                got: bad_mask,
                expected: 0x07
            }
        );
    }
}

#[test]
fn test_09_set_attitude_target_82_roll_clamp_35_deg_and_rejection() {
    // 55 deg requested -> clamped cleanly to +35 deg; -60 deg -> -35 deg
    let pos = SetAttitudeTarget::from_euler_clamped(
        10,
        55.0_f64.to_radians(),
        0.0,
        0.0,
        0.75,
        1,
        1,
    )
    .unwrap();
    let (roll_pos, _, _) = quaternion_ned_to_euler_frd(pos.q).unwrap();
    assert!((roll_pos - MAX_ATTITUDE_ROLL_RAD as f64).abs() < 1e-5);

    let neg = SetAttitudeTarget::from_euler_clamped(
        10,
        -60.0_f64.to_radians(),
        0.0,
        0.0,
        0.75,
        1,
        1,
    )
    .unwrap();
    let (roll_neg, _, _) = quaternion_ned_to_euler_frd(neg.q).unwrap();
    assert!((roll_neg + MAX_ATTITUDE_ROLL_RAD as f64).abs() < 1e-5);

    // Manually constructing a 38 deg roll quaternion must be rejected fail-closed
    let q_38 = euler_frd_to_quaternion_ned(38.0_f64.to_radians(), 0.0, 0.0).unwrap();
    let unsafe_msg = SetAttitudeTarget {
        time_boot_ms: 10,
        q: q_38,
        body_roll_rate: 0.0,
        body_pitch_rate: 0.0,
        body_yaw_rate: 0.0,
        thrust: 0.75,
        target_system: 1,
        target_component: 1,
        type_mask: 0x07,
    };
    assert_eq!(
        unsafe_msg.validate().unwrap_err(),
        MavlinkError::RollLimitExceeded
    );
}

#[test]
fn test_10_set_attitude_target_82_thrust_floor_065_and_rejection() {
    // Low thrust clamped up to 0.65; >1.0 clamped down to 1.0
    let low = SetAttitudeTarget::from_euler_clamped(10, 0.1, 0.0, 0.0, 0.10, 1, 1).unwrap();
    assert!((low.thrust - MIN_ATTITUDE_THRUST_FLOOR).abs() < 1e-6);

    let high = SetAttitudeTarget::from_euler_clamped(10, 0.1, 0.0, 0.0, 1.8, 1, 1).unwrap();
    assert!((high.thrust - 1.0).abs() < 1e-6);

    // Manually bypassing constructor with thrust < 0.65 fails closed
    let mut bad = low;
    bad.thrust = 0.64;
    assert_eq!(bad.validate().unwrap_err(), MavlinkError::ThrustBelowFloor);

    bad.thrust = 0.0;
    assert_eq!(bad.validate().unwrap_err(), MavlinkError::ThrustBelowFloor);
}

#[test]
fn test_11_set_attitude_target_82_rejects_nan_inf_and_non_unit_quat() {
    assert_eq!(
        SetAttitudeTarget::from_euler_clamped(0, f64::NAN, 0.0, 0.0, 0.7, 1, 1).unwrap_err(),
        MavlinkError::NonFiniteField("roll_rad")
    );
    assert_eq!(
        SetAttitudeTarget::from_euler_clamped(0, 0.0, f64::INFINITY, 0.0, 0.7, 1, 1).unwrap_err(),
        MavlinkError::NonFiniteField("pitch_rad")
    );
    assert_eq!(
        SetAttitudeTarget::from_euler_clamped(0, 0.0, 0.0, 0.0, f32::NAN, 1, 1).unwrap_err(),
        MavlinkError::NonFiniteField("thrust")
    );

    let mut bad_q = SetAttitudeTarget::from_euler_clamped(0, 0.0, 0.0, 0.0, 0.7, 1, 1).unwrap();
    bad_q.q = [2.0, 0.0, 0.0, 0.0];
    assert_eq!(bad_q.validate().unwrap_err(), MavlinkError::NonUnitQuaternion);

    bad_q.q = [1.0, 0.0, 0.0, 0.0];
    bad_q.body_roll_rate = f32::NEG_INFINITY;
    assert_eq!(
        bad_q.validate().unwrap_err(),
        MavlinkError::NonFiniteField("set_attitude_target.body_roll_rate")
    );
}

#[test]
fn test_12_command_int_75_builders_and_enu_rejection() {
    let repo = CommandInt::do_reposition(376_117_200, -1_223_583_670, 180.0, 24.0, 50.0, 1, 1).unwrap();
    assert_eq!(repo.command, MAV_CMD_DO_REPOSITION);
    assert_eq!(repo.frame, MAV_FRAME_GLOBAL_RELATIVE_ALT_INT);

    let hdg = CommandInt::guided_change_heading(0, 385.0, 0.3, 376_117_200, -1_223_583_670, 180.0, 1, 1).unwrap();
    assert_eq!(hdg.command, MAV_CMD_GUIDED_CHANGE_HEADING);
    assert!((hdg.param2 - 25.0).abs() < 1e-4);

    let loiter = CommandInt::loiter_unlim(376_117_200, -1_223_583_670, 200.0, 120.0, 1, 1).unwrap();
    assert_eq!(loiter.command, MAV_CMD_NAV_LOITER_UNLIM);

    // ENU frame in COMMAND_INT rejected fail-closed
    let mut enu_cmd = repo;
    enu_cmd.frame = MAV_FRAME_LOCAL_ENU;
    assert_eq!(
        enu_cmd.validate().unwrap_err(),
        MavlinkError::ForbiddenFrame {
            field: "command_int.frame",
            got: MAV_FRAME_LOCAL_ENU,
            expected: MAV_FRAME_LOCAL_NED,
        }
    );
}

#[test]
fn test_13_ekf3_42007_hysteresis_latch_and_command_long() {
    assert_eq!(
        Ekf3SourceSwitchLatch::new(1.5).unwrap_err(),
        MavlinkError::InvalidFieldRange("min_gnss_revert_dwell_s")
    );

    let mut latch = Ekf3SourceSwitchLatch::new(2.0).unwrap();
    assert_eq!(latch.active_source(), EKF3_SOURCE_GNSS);

    // Spoof alarm immediately switches GNSS(1) -> Vision(2) and authorizes 42007
    let s1 = latch.step(10.0, true, true).unwrap();
    assert_eq!(s1.active_source, EKF3_SOURCE_VISION_OPTICAL);
    assert_eq!(s1.mav_cmd_id, Some(MAV_CMD_SET_EKF_SOURCE_SET));
    let cmd_vis = CommandLong::from_ekf3_latch(s1, 1, 1, 0).unwrap();
    assert_eq!(cmd_vis.command, 42007);
    assert_eq!(cmd_vis.param1, 2.0);

    // Healthy < 2.0s dwell stays latched on Vision(2) and blocks 42007
    let s2 = latch.step(11.0, true, false).unwrap();
    assert_eq!(s2.active_source, EKF3_SOURCE_VISION_OPTICAL);
    assert_eq!(
        CommandLong::from_ekf3_latch(s2, 1, 1, 0).unwrap_err(),
        MavlinkError::LatchNotAuthorized
    );

    // Non-monotonic timestamp rejected fail-closed
    assert_eq!(
        latch.step(10.5, true, false).unwrap_err(),
        MavlinkError::NonMonotonicTimestamp
    );

    // At 13.1s (2.1s healthy dwell >= 2.0s), reverts to GNSS(1) and authorizes 42007
    let s3 = latch.step(13.1, true, false).unwrap();
    assert_eq!(s3.active_source, EKF3_SOURCE_GNSS);
    let cmd_gnss = CommandLong::from_ekf3_latch(s3, 1, 1, 0).unwrap();
    assert_eq!(cmd_gnss.param1, 1.0);
}

#[test]
fn test_14_px4_102_vpe_rejects_nan_inf_and_negative_diag_variance() {
    let valid_cov = make_upper_tri_6x6_covariance([0.1, 0.1, 0.2, 0.01, 0.01, 0.02]).unwrap();
    let base = VisionPositionEstimate {
        usec: 123_456,
        x_north_m: 1.0,
        y_east_m: 2.0,
        z_down_m: -10.0,
        roll_rad: 0.0,
        pitch_rad: 0.0,
        yaw_rad: 0.0,
        covariance: valid_cov,
        reset_counter: 1,
    };
    assert!(base.validate().is_ok());

    // Negative off-diagonal cross-covariance IS mathematically valid (e.g. index 1)
    let mut cross = base;
    cross.covariance[1] = -0.02;
    assert!(cross.validate().is_ok());

    // Negative diagonal variance rejected at EVERY diagonal index
    for diag_idx in COV21_DIAG_INDICES {
        let mut neg = base;
        neg.covariance[diag_idx] = -1e-4;
        assert_eq!(
            neg.validate().unwrap_err(),
            MavlinkError::NegativeVariance {
                field: "vpe.covariance",
                index: diag_idx,
            }
        );
    }

    // NaN / Inf rejected fail-closed
    let mut nan_vpe = base;
    nan_vpe.z_down_m = f32::NAN;
    assert_eq!(
        nan_vpe.validate().unwrap_err(),
        MavlinkError::NonFiniteField("vpe.z_down_m")
    );
    let mut inf_cov = base;
    inf_cov.covariance[7] = f32::INFINITY;
    assert_eq!(
        inf_cov.validate().unwrap_err(),
        MavlinkError::NonFiniteField("vpe.covariance")
    );
}

#[test]
fn test_15_px4_331_odometry_strict_ned_frd_rejects_enu_and_unknown() {
    let cov = make_upper_tri_6x6_covariance([0.1, 0.1, 0.2, 0.01, 0.01, 0.02]).unwrap();
    let valid = Odometry {
        time_usec: 999_000,
        x_north_m: 5.0,
        y_east_m: -2.0,
        z_down_m: -50.0,
        q: [1.0, 0.0, 0.0, 0.0],
        vx_mps: 20.0,
        vy_mps: 0.0,
        vz_mps: 0.0,
        rollspeed_rad_s: 0.0,
        pitchspeed_rad_s: 0.0,
        yawspeed_rad_s: 0.0,
        pose_covariance: cov,
        velocity_covariance: cov,
        frame_id: MAV_FRAME_LOCAL_NED,
        child_frame_id: MAV_FRAME_BODY_FRD,
        reset_counter: 0,
        estimator_type: MAV_ESTIMATOR_TYPE_VIO,
        quality: 100,
    };
    assert!(valid.validate().is_ok());

    // Reject ENU (4) and arbitrary non-NED frame_id
    for bad_frame in [0u8, 2, 3, MAV_FRAME_LOCAL_ENU, 12, 20, 255] {
        let mut bad = valid;
        bad.frame_id = bad_frame;
        assert_eq!(
            bad.validate().unwrap_err(),
            MavlinkError::ForbiddenFrame {
                field: "odometry.frame_id",
                got: bad_frame,
                expected: MAV_FRAME_LOCAL_NED,
            }
        );
    }

    // Reject FLU / ENU / arbitrary non-FRD child_frame_id
    for bad_child in [0u8, 1, MAV_FRAME_LOCAL_ENU, 8, 11, 13, 255] {
        let mut bad = valid;
        bad.child_frame_id = bad_child;
        assert_eq!(
            bad.validate().unwrap_err(),
            MavlinkError::ForbiddenFrame {
                field: "odometry.child_frame_id",
                got: bad_child,
                expected: MAV_FRAME_BODY_FRD,
            }
        );
    }

    // Also test wire-level decode rejection when a valid-CRC #331 frame carries frame_id = 4 (ENU)
    let mut payload = [0u8; 233];
    valid.pack_payload(&mut payload).unwrap();
    payload[228] = MAV_FRAME_LOCAL_ENU; // mutate frame_id to ENU on wire
    let policy = SafetyPolicy::local_bench_loopback();
    let mut wire = [0u8; MAVLINK_V2_MAX_FRAME_LEN];
    let n = encode_raw_frame_into(
        MSGID_ODOMETRY,
        &payload,
        FrameHeader::default(),
        true,
        None,
        &policy,
        true,
        &mut wire,
    )
    .unwrap();
    assert_eq!(
        decode_frame(&wire[..n], None, false).unwrap_err(),
        MavlinkError::ForbiddenFrame {
            field: "odometry.frame_id",
            got: MAV_FRAME_LOCAL_ENU,
            expected: MAV_FRAME_LOCAL_NED,
        }
    );
}

#[test]
fn test_16_px4_331_odometry_rejects_nan_non_unit_quat_neg_cov_bad_quality() {
    let cov = make_upper_tri_6x6_covariance([0.1, 0.1, 0.2, 0.01, 0.01, 0.02]).unwrap();
    let base = Odometry {
        time_usec: 100,
        x_north_m: 0.0,
        y_east_m: 0.0,
        z_down_m: -10.0,
        q: [1.0, 0.0, 0.0, 0.0],
        vx_mps: 15.0,
        vy_mps: 0.0,
        vz_mps: 0.0,
        rollspeed_rad_s: 0.0,
        pitchspeed_rad_s: 0.0,
        yawspeed_rad_s: 0.0,
        pose_covariance: cov,
        velocity_covariance: cov,
        frame_id: MAV_FRAME_LOCAL_NED,
        child_frame_id: MAV_FRAME_BODY_FRD,
        reset_counter: 0,
        estimator_type: MAV_ESTIMATOR_TYPE_VIO,
        quality: 80,
    };

    let mut bad_q = base;
    bad_q.q = [0.5, 0.5, 0.5, 0.0]; // norm = 0.866 -> fail!
    assert_eq!(bad_q.validate().unwrap_err(), MavlinkError::NonUnitQuaternion);

    let mut bad_nan = base;
    bad_nan.vx_mps = f32::NAN;
    assert_eq!(
        bad_nan.validate().unwrap_err(),
        MavlinkError::NonFiniteField("odometry.vx_mps")
    );

    let mut bad_vcov = base;
    bad_vcov.velocity_covariance[11] = -0.001;
    assert_eq!(
        bad_vcov.validate().unwrap_err(),
        MavlinkError::NegativeVariance {
            field: "odometry.velocity_covariance",
            index: 11,
        }
    );

    let mut bad_qual = base;
    bad_qual.quality = -2;
    assert_eq!(
        bad_qual.validate().unwrap_err(),
        MavlinkError::InvalidFieldRange("odometry.quality")
    );
    bad_qual.quality = 101;
    assert_eq!(
        bad_qual.validate().unwrap_err(),
        MavlinkError::InvalidFieldRange("odometry.quality")
    );
}

#[test]
fn test_17_exhaustive_1bit_tamper_rejection_across_entire_signed_frame() {
    let policy = SafetyPolicy::local_bench_loopback();
    let key = test_key();
    let sig = SigningParams {
        secret_key: &key,
        link_id: 2,
        timestamp_48: 9_876_543,
    };
    let msg = MavlinkMessage::CommandLong(
        CommandLong::ekf3_source_switch(EKF3_SOURCE_VISION_OPTICAL, 1, 1, 0).unwrap(),
    );
    let wire = encode_frame_vec(&msg, FrameHeader::default(), true, Some(sig), &policy, true).unwrap();
    assert!(decode_frame(&wire, Some(&key), true).is_ok());

    // Flipping 1 bit at EVERY single byte offset in the signed frame must fail verification!
    for off in 0..wire.len() {
        let mut corrupted = wire.clone();
        corrupted[off] ^= 0x01;
        assert!(
            decode_frame(&corrupted, Some(&key), true).is_err(),
            "1-bit corruption at byte offset {off} was not rejected!"
        );
    }
}

#[test]
fn test_18_require_signature_wrong_key_and_timestamp48_bounds() {
    let policy = SafetyPolicy::local_bench_loopback();
    let key = test_key();
    let mut wrong_key = key;
    wrong_key[31] ^= 0x80;

    let msg = MavlinkMessage::Heartbeat(Heartbeat::default());
    let unsigned = encode_frame_vec(&msg, FrameHeader::default(), true, None, &policy, true).unwrap();
    assert_eq!(
        decode_frame(&unsigned, Some(&key), true).unwrap_err(),
        MavlinkError::SignatureRequired
    );

    let signed = encode_frame_vec(
        &msg,
        FrameHeader::default(),
        true,
        Some(SigningParams {
            secret_key: &key,
            link_id: 0,
            timestamp_48: 1234,
        }),
        &policy,
        true,
    )
    .unwrap();
    assert_eq!(
        decode_frame(&signed, Some(&wrong_key), true).unwrap_err(),
        MavlinkError::SignatureMismatch { msgid: 0 }
    );

    // 48-bit timestamp overflow rejected
    assert_eq!(
        encode_frame_vec(
            &msg,
            FrameHeader::default(),
            true,
            Some(SigningParams {
                secret_key: &key,
                link_id: 0,
                timestamp_48: MAVLINK_MAX_TIMESTAMP_48 + 1,
            }),
            &policy,
            true,
        )
        .unwrap_err(),
        MavlinkError::TimestampOutOfRange(MAVLINK_MAX_TIMESTAMP_48 + 1)
    );
}

#[test]
fn test_19_stream_resync_extract_next_frame_with_noise_and_concatenation() {
    let policy = SafetyPolicy::local_bench_loopback();
    let f1 = encode_frame_vec(
        &MavlinkMessage::Heartbeat(Heartbeat::default()),
        FrameHeader { seq: 1, ..FrameHeader::default() },
        true,
        None,
        &policy,
        true,
    )
    .unwrap();
    let f2 = encode_frame_vec(
        &MavlinkMessage::VfrHud(VfrHud {
            airspeed: 22.0,
            groundspeed: 21.5,
            heading: 90,
            throttle: 55,
            alt: 100.0,
            climb: 0.0,
        }),
        FrameHeader { seq: 2, ..FrameHeader::default() },
        true,
        None,
        &policy,
        true,
    )
    .unwrap();

    let mut stream = Vec::new();
    stream.extend_from_slice(&[0x00, 0xAA, 0xFD, 0x05, 0xFE]); // garbage + false STX with bad incompat_flags
    stream.extend_from_slice(&f1);
    stream.extend_from_slice(&[0x11, 0x22]);
    stream.extend_from_slice(&f2);
    stream.extend_from_slice(&f1[..5]); // trailing partial frame

    let mut decoded_seqs = Vec::new();
    let mut idx = 0;
    while let Some((raw, next)) = extract_next_frame(&stream, idx) {
        idx = next;
        let dec = decode_frame(raw, None, false).unwrap();
        decoded_seqs.push(dec.seq);
    }
    assert_eq!(decoded_seqs, vec![1, 2]);
}

#[test]
fn test_20_gps_raw_int_24_base_and_v2_extensions() {
    let policy = SafetyPolicy::local_bench_loopback();
    let base_only = GpsRawInt {
        time_usec: 555_000,
        lat: 376_117_200,
        lon: -1_223_583_670,
        alt: 4_000,
        eph: 100,
        epv: 140,
        vel: 0,
        cog: 0,
        fix_type: 3,
        satellites_visible: 10,
        alt_ellipsoid: 0,
        h_acc: 0,
        v_acc: 0,
        vel_acc: 0,
        hdg_acc: 0,
        yaw: 0,
    };
    let wire = encode_frame_vec(
        &MavlinkMessage::GpsRawInt(base_only),
        FrameHeader::default(),
        true,
        None,
        &policy,
        true,
    )
    .unwrap();
    // Trailing zero extensions must be stripped down to <= 30 bytes payload!
    let hdr = peek_header(&wire).unwrap();
    assert_eq!(hdr.payload_len, 30);
    let dec = decode_frame(&wire, None, false).unwrap();
    assert_eq!(dec.message, MavlinkMessage::GpsRawInt(base_only));
}

#[test]
fn test_21_global_position_int_33_and_vfr_hud_74_bounds() {
    let bad_gpi = GlobalPositionInt {
        time_boot_ms: 1,
        lat_e7: 950_000_000, // > 90 deg
        lon_e7: 0,
        alt_mm: 0,
        relative_alt_mm: 0,
        vx_cms: 0,
        vy_cms: 0,
        vz_cms: 0,
        hdg_cdeg: 0,
    };
    assert_eq!(
        bad_gpi.validate().unwrap_err(),
        MavlinkError::InvalidFieldRange("global_position_int.lat")
    );

    let bad_vfr = VfrHud {
        airspeed: -1.0,
        groundspeed: 10.0,
        heading: 100,
        throttle: 50,
        alt: 100.0,
        climb: 0.0,
    };
    assert_eq!(
        bad_vfr.validate().unwrap_err(),
        MavlinkError::InvalidFieldRange("vfr_hud.airspeed")
    );

    let bad_thr = VfrHud {
        airspeed: 20.0,
        groundspeed: 20.0,
        heading: 100,
        throttle: 101,
        alt: 100.0,
        climb: 0.0,
    };
    assert_eq!(
        bad_thr.validate().unwrap_err(),
        MavlinkError::InvalidFieldRange("vfr_hud.throttle")
    );
}

#[test]
fn test_22_udp_loopback_guard_rejects_non_loopback_addresses() {
    let bench = SafetyPolicy::local_bench_loopback();
    let non_loopbacks = [
        SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10)), 14550),
        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)), 14550),
        SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 0),
    ];
    for addr in non_loopbacks {
        assert!(
            matches!(
                UdpMavlinkBridge::bind(addr, None, bench),
                Err(MavlinkError::NonLoopbackAddressRejected)
            ),
            "expected NonLoopbackAddressRejected for bind {addr}"
        );
    }

    let lo = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let remote_lan = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 99)), 14550);
    assert!(matches!(
        UdpMavlinkBridge::bind(lo, Some(remote_lan), bench),
        Err(MavlinkError::NonLoopbackAddressRejected)
    ));
}

#[test]
fn test_23_udp_loopback_roundtrip_signed_and_lockout() {
    let bench = SafetyPolicy::local_bench_loopback();
    let key = test_key();

    let mut rx = UdpMavlinkBridge::bind_loopback(0, None, bench).unwrap();
    let rx_port = rx.local_addr().unwrap().port();
    rx.set_read_timeout(Some(Duration::from_millis(500))).unwrap();
    rx.set_signing(Some(key), 0, true);

    let mut tx = UdpMavlinkBridge::bind_loopback(0, Some(rx_port), bench).unwrap();
    tx.set_signing(Some(key), 0, true);

    let cmd = MavlinkMessage::CommandLong(
        CommandLong::ekf3_source_switch(EKF3_SOURCE_VISION_OPTICAL, 1, 1, 0).unwrap(),
    );
    let sent = tx.send_message(&cmd, 42_000).unwrap();
    assert!(sent > 25);

    let (frames, _peer) = rx.recv_frames_strict().unwrap().unwrap();
    assert_eq!(frames.len(), 1);
    assert!(frames[0].signature_verified);
    assert_eq!(frames[0].message, cmd);

    // Default locked bridge must refuse outbound #76 even over 127.0.0.1!
    let mut locked_tx =
        UdpMavlinkBridge::bind_loopback(0, Some(rx_port), SafetyPolicy::default()).unwrap();
    assert_eq!(
        locked_tx.send_message(&cmd, 42_001).unwrap_err(),
        MavlinkError::NonFlightSimOnlyLockout
    );
}

#[test]
fn test_24_adversarial_fuzz_decoder_never_panics_10k_inputs() {
    // Deterministic xorshift64 PRNG so CI is 100% reproducible
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        let mut x = state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        state = x;
        x
    };
    let key = test_key();
    let mut buf = [0u8; 300];

    for iter in 0..10_000u32 {
        let len = (next_u64() as usize) % buf.len();
        for b in &mut buf[..len] {
            *b = (next_u64() & 0xFF) as u8;
        }
        // Bias 50% of inputs toward valid MAVLink 2.0 STX and tricky msgids (#82, #84, #102, #331)
        if iter % 2 == 0 && len >= 12 {
            buf[0] = MAVLINK_V2_STX;
            buf[1] = (next_u64() % 256) as u8;
            buf[2] = (next_u64() % 4) as u8;
            let mid: u32 = match iter % 8 {
                0 => 84,
                2 => MSGID_SET_ATTITUDE_TARGET,
                4 => 102,
                _ => MSGID_ODOMETRY,
            };
            buf[7] = (mid & 0xFF) as u8;
            buf[8] = ((mid >> 8) & 0xFF) as u8;
            buf[9] = ((mid >> 16) & 0xFF) as u8;
        }
        let slice = &buf[..len];
        let _ = peek_header(slice);
        let _ = decode_frame(slice, None, false);
        let _ = decode_frame(slice, Some(&key), true);
        let mut idx = 0;
        let mut guard = 0;
        while let Some((raw, next)) = extract_next_frame(slice, idx) {
            assert!(next > idx);
            idx = next;
            let _ = decode_frame(raw, None, false);
            guard += 1;
            assert!(guard <= 64);
        }
    }
}

#[test]
fn test_25_buffer_too_small_never_panics() {
    let policy = SafetyPolicy::local_bench_loopback();
    let msg = MavlinkMessage::CommandInt(
        CommandInt::do_reposition(376_117_200, -1_223_583_670, 180.0, 24.0, 0.0, 1, 1).unwrap(),
    );
    let full = encode_frame_vec(&msg, FrameHeader::default(), true, None, &policy, true).unwrap();
    for cap in 0..full.len() {
        let mut small = vec![0u8; cap];
        assert_eq!(
            encode_frame_into(
                &msg,
                FrameHeader::default(),
                true,
                None,
                &policy,
                true,
                &mut small
            )
            .unwrap_err(),
            MavlinkError::BufferTooSmall {
                needed: full.len(),
                available: cap,
            }
        );
    }
}
