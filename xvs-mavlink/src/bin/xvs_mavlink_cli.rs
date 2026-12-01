//! Standalone Zero-GPL OpenXVS MAVLink 2.0 Parity & Live SITL Smoke CLI (`xvs-mavlink-cli`).
//!
//! Subcommands:
//!   - `--wire-vectors`: emits deterministic JSON hex wire vectors for `#0`, `#75`, `#76(42007)`,
//!     `#82`, `#102`, `#331` (both unsigned and SHA-256 signed) for byte-exact Python parity checks.
//!   - `--sitl-smoke <port> [--timeout-secs <n>] [--mode auto|listen|connect]`: connects to a live
//!     local UDP `ArduPlane 4.7.3` SITL on `127.0.0.1:<port>`, decodes live `#0 HEARTBEAT`,
//!     `#33 GLOBAL_POSITION_INT`, `#74 VFR_HUD`, sends `COMMAND_LONG(42007)`, and verifies live
//!     `#77 COMMAND_ACK(42007, 0)`.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::env;
use std::io::ErrorKind;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use xvs_mavlink::{
    crc_extra_for_msgid, encode_frame_vec, encode_raw_frame_into, euler_frd_to_quaternion_ned,
    make_upper_tri_6x6_covariance, CommandInt, CommandLong, FrameHeader, GlobalPositionInt,
    Heartbeat, MavlinkError, MavlinkMessage, Odometry, SafetyPolicy, SetAttitudeTarget,
    SigningParams, UdpMavlinkBridge, VfrHud, VisionPositionEstimate, EKF3_SOURCE_VISION_OPTICAL,
    FORBIDDEN_MSG_ID_84, MAV_CMD_DO_REPOSITION, MAV_CMD_SET_EKF_SOURCE_SET, MAV_ESTIMATOR_TYPE_VIO,
    MAV_FRAME_BODY_FRD, MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, MAV_FRAME_LOCAL_NED,
    MAVLINK_V2_MAX_FRAME_LEN, MSGID_ATTITUDE, MSGID_GLOBAL_POSITION_INT, MSGID_GPS_RAW_INT,
    MSGID_VFR_HUD, NON_FLIGHT_WATERMARK_ASCII,
};

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn canonical_secret_key() -> [u8; 32] {
    let mut key = [0u8; 32];
    for (i, slot) in key.iter_mut().enumerate() {
        *slot = i as u8;
    }
    key
}

fn emit_wire_vectors() -> Result<(), MavlinkError> {
    let policy = SafetyPolicy::local_bench_loopback();
    let key = canonical_secret_key();
    let key_hex = to_hex(&key);
    let link_id: u8 = 0;
    let timestamp_48: u64 = 1_732_150_000_000;

    // 1. #0 HEARTBEAT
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

    // 2. #75 COMMAND_INT (MAV_CMD_DO_REPOSITION = 192, KSFO 28L)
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

    // 3. #76 COMMAND_LONG (42007 EKF3 source switch -> Vision=2)
    let cmd76_hdr = FrameHeader {
        seq: 3,
        sysid: 255,
        compid: 191,
        compat_flags: 0,
    };
    let cmd76_msg = MavlinkMessage::CommandLong(CommandLong::ekf3_source_switch(
        EKF3_SOURCE_VISION_OPTICAL,
        1,
        1,
        0,
    )?);

    // 4. #82 SET_ATTITUDE_TARGET (type_mask=0x07, roll=20 deg <= 35 deg, pitch=5 deg, yaw=298 deg, thrust=0.65)
    let cmd82_hdr = FrameHeader {
        seq: 4,
        sysid: 255,
        compid: 191,
        compat_flags: 0,
    };
    let roll_rad = 20.0_f64.to_radians();
    let pitch_rad = 5.0_f64.to_radians();
    let yaw_rad = 298.0_f64.to_radians();
    let cmd82_val = SetAttitudeTarget::from_euler_clamped(
        12_345, roll_rad, pitch_rad, yaw_rad, 0.65, 1, 1,
    )?;
    let cmd82_msg = MavlinkMessage::SetAttitudeTarget(cmd82_val);

    // 5. #102 VISION_POSITION_ESTIMATE (PX4 Local NED + FRD + 21-float upper-tri cov)
    let vpe_hdr = FrameHeader {
        seq: 5,
        sysid: 1,
        compid: 197,
        compat_flags: 0,
    };
    let vpe_cov = make_upper_tri_6x6_covariance([0.25, 0.25, 0.50, 0.01, 0.01, 0.02])?;
    let vpe_msg = MavlinkMessage::VisionPositionEstimate(VisionPositionEstimate {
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

    // 6. #331 ODOMETRY (PX4 strictly MAV_FRAME_LOCAL_NED=1 + MAV_FRAME_BODY_FRD=12)
    let odom_hdr = FrameHeader {
        seq: 6,
        sysid: 1,
        compid: 197,
        compat_flags: 0,
    };
    let odom_q = euler_frd_to_quaternion_ned(0.1, -0.05, 1.57)?;
    let odom_pose_cov = make_upper_tri_6x6_covariance([0.20, 0.20, 0.40, 0.01, 0.01, 0.02])?;
    let odom_vel_cov = make_upper_tri_6x6_covariance([0.10, 0.10, 0.15, 0.005, 0.005, 0.01])?;
    let odom_msg = MavlinkMessage::Odometry(Odometry {
        time_usec: 1_732_150_223_456,
        x_north_m: 120.5,
        y_east_m: -45.25,
        z_down_m: -80.0,
        q: odom_q,
        vx_mps: 22.5,
        vy_mps: -3.25,
        vz_mps: 0.5,
        rollspeed_rad_s: 0.01,
        pitchspeed_rad_s: -0.02,
        yawspeed_rad_s: 0.05,
        pose_covariance: odom_pose_cov,
        velocity_covariance: odom_vel_cov,
        frame_id: MAV_FRAME_LOCAL_NED,
        child_frame_id: MAV_FRAME_BODY_FRD,
        reset_counter: 3,
        estimator_type: MAV_ESTIMATOR_TYPE_VIO,
        quality: 95,
    });

    // Verify negative safety gates live before emitting
    let mut tmp = [0u8; MAVLINK_V2_MAX_FRAME_LEN];
    let msg84_blocked = matches!(
        encode_raw_frame_into(
            FORBIDDEN_MSG_ID_84,
            &[0u8; 4],
            hb_hdr,
            true,
            None,
            &policy,
            true,
            &mut tmp,
        ),
        Err(MavlinkError::ForbiddenMessageId(84))
    );
    let default_lockout_blocked = matches!(
        encode_frame_vec(&cmd76_msg, cmd76_hdr, true, None, &SafetyPolicy::default(), false),
        Err(MavlinkError::NonFlightSimOnlyLockout)
    );

    let vectors: [(&str, FrameHeader, &MavlinkMessage); 6] = [
        ("heartbeat_0", hb_hdr, &hb_msg),
        ("command_int_75_reposition", cmd75_hdr, &cmd75_msg),
        ("command_long_76_ekf3_42007", cmd76_hdr, &cmd76_msg),
        ("set_attitude_target_82", cmd82_hdr, &cmd82_msg),
        ("vision_position_estimate_102", vpe_hdr, &vpe_msg),
        ("odometry_331_ned_frd", odom_hdr, &odom_msg),
    ];

    let sig = SigningParams {
        secret_key: &key,
        link_id,
        timestamp_48,
    };

    println!("{{");
    println!("  \"schema\": \"openxvs.xvs_mavlink.wire_vectors/1\",");
    println!("  \"watermark\": \"{NON_FLIGHT_WATERMARK_ASCII}\",");
    println!("  \"secret_key_hex\": \"{key_hex}\",");
    println!("  \"link_id\": {link_id},");
    println!("  \"timestamp_48\": {timestamp_48},");
    println!("  \"negative_gates\": {{");
    println!("    \"msg84_hard_banned\": {msg84_blocked},");
    println!("    \"non_flight_sim_only_default_locked\": {default_lockout_blocked}");
    println!("  }},");
    println!("  \"vectors\": [");

    for (idx, (name, hdr, msg)) in vectors.iter().enumerate() {
        let unsigned = encode_frame_vec(msg, *hdr, true, None, &policy, true)?;
        let signed = encode_frame_vec(msg, *hdr, true, Some(sig), &policy, true)?;
        let msgid = msg.msgid();
        let crc_extra = crc_extra_for_msgid(msgid).unwrap_or(0);
        let comma = if idx + 1 < vectors.len() { "," } else { "" };

        println!("    {{");
        println!("      \"name\": \"{name}\",");
        println!("      \"msgid\": {msgid},");
        println!("      \"crc_extra\": {crc_extra},");
        println!("      \"seq\": {},", hdr.seq);
        println!("      \"sysid\": {},", hdr.sysid);
        println!("      \"compid\": {},", hdr.compid);
        println!("      \"unsigned_len\": {},", unsigned.len());
        println!("      \"unsigned_hex\": \"{}\",", to_hex(&unsigned));
        println!("      \"signed_len\": {},", signed.len());
        println!("      \"signed_hex\": \"{}\"", to_hex(&signed));
        println!("    }}{comma}");
    }

    println!("  ]");
    println!("}}");
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SitlMode {
    Auto,
    Listen,
    Connect,
}

fn run_sitl_smoke(port: u16, timeout_secs: u64, mode: SitlMode) -> Result<bool, MavlinkError> {
    let policy = SafetyPolicy::local_bench_loopback();
    let (mut bridge, resolved_mode) = match mode {
        SitlMode::Listen => (UdpMavlinkBridge::bind_loopback(port, None, policy)?, "listen"),
        SitlMode::Connect => (
            UdpMavlinkBridge::bind_loopback(0, Some(port), policy)?,
            "connect",
        ),
        SitlMode::Auto => match UdpMavlinkBridge::bind_loopback(port, None, policy) {
            Ok(b) => (b, "listen"),
            Err(MavlinkError::TransportIo(ErrorKind::AddrInUse)) => (
                UdpMavlinkBridge::bind_loopback(0, Some(port), policy)?,
                "connect",
            ),
            Err(e) => return Err(e),
        },
    };
    bridge.set_read_timeout(Some(Duration::from_millis(50)))?;

    let start = Instant::now();
    let deadline = start + Duration::from_secs(timeout_secs);
    let mut last_hb_tx = Instant::now()
        .checked_sub(Duration::from_secs(5))
        .unwrap_or(start);
    let mut last_ekf_tx = Instant::now()
        .checked_sub(Duration::from_secs(5))
        .unwrap_or(start);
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
    let mut last_gpi: Option<GlobalPositionInt> = None;
    let mut last_vfr: Option<VfrHud> = None;

    let hb_out = MavlinkMessage::Heartbeat(Heartbeat::default());
    let ekf_cmd = MavlinkMessage::CommandLong(CommandLong::ekf3_source_switch(
        EKF3_SOURCE_VISION_OPTICAL,
        1,
        1,
        0,
    )?);

    while Instant::now() < deadline {
        let now = Instant::now();
        let ts48 = now.duration_since(start).as_micros() as u64 / 10;

        // Send GCS/companion heartbeat every 400 ms once peer is known
        if bridge.remote_addr().is_some() && now.duration_since(last_hb_tx) >= Duration::from_millis(400)
        {
            let _ = bridge.send_message(&hb_out, ts48);
            last_hb_tx = now;
        }

        // Once SITL heartbeat is locked, request explicit telemetry intervals (incl. #74 VFR_HUD)
        if heartbeat_count >= 1 && !stream_rates_requested && bridge.remote_addr().is_some() {
            for &mid in &[
                MSGID_GPS_RAW_INT,
                MSGID_ATTITUDE,
                MSGID_GLOBAL_POSITION_INT,
                MSGID_VFR_HUD,
            ] {
                let req = MavlinkMessage::CommandLong(CommandLong::set_message_interval(
                    mid, 100_000.0, 1, 1,
                )?);
                let _ = bridge.send_message(&req, ts48);
            }
            stream_rates_requested = true;
        }

        // Send COMMAND_LONG(42007) once heartbeat is received until COMMAND_ACK(42007, 0) arrives
        if heartbeat_count >= 1
            && !ack_42007_accepted
            && bridge.remote_addr().is_some()
            && now.duration_since(last_ekf_tx) >= Duration::from_millis(800)
        {
            if bridge.send_message(&ekf_cmd, ts48).is_ok() {
                ekf_42007_sent_count += 1;
            }
            last_ekf_tx = now;
        }

        if let Some(batch) = bridge.recv_batch()? {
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
                    MavlinkMessage::Attitude(_) => {
                        attitude_count += 1;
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

        if heartbeat_count >= 1
            && global_pos_count >= 1
            && vfr_hud_count >= 1
            && ack_42007_accepted
        {
            break;
        }
    }

    let elapsed_ms = start.elapsed().as_millis();
    let pass = heartbeat_count >= 1
        && global_pos_count >= 1
        && vfr_hud_count >= 1
        && ack_42007_accepted
        && msg84_seen == 0;

    println!("{{");
    println!("  \"schema\": \"openxvs.xvs_mavlink.sitl_smoke/1\",");
    println!("  \"watermark\": \"{NON_FLIGHT_WATERMARK_ASCII}\",");
    println!("  \"target\": \"127.0.0.1:{port}\",");
    println!("  \"mode\": \"{resolved_mode}\",");
    println!("  \"elapsed_ms\": {elapsed_ms},");
    println!("  \"pass\": {pass},");
    println!("  \"counts\": {{");
    println!("    \"heartbeat_0\": {heartbeat_count},");
    println!("    \"gps_raw_int_24\": {gps_raw_count},");
    println!("    \"attitude_30\": {attitude_count},");
    println!("    \"global_position_int_33\": {global_pos_count},");
    println!("    \"vfr_hud_74\": {vfr_hud_count},");
    println!("    \"command_ack_77\": {command_ack_count},");
    println!("    \"ekf3_42007_tx\": {ekf_42007_sent_count},");
    println!("    \"unsupported_skipped\": {unsupported_frames_skipped},");
    println!("    \"decode_errors\": {decode_errors},");
    println!("    \"msg84_seen\": {msg84_seen}");
    println!("  }},");
    println!("  \"ekf3_42007_ack\": {{");
    println!("    \"command\": {MAV_CMD_SET_EKF_SOURCE_SET},");
    match ack_42007_result {
        Some(r) => println!("    \"result\": {r},"),
        None => println!("    \"result\": null,"),
    }
    println!("    \"accepted\": {ack_42007_accepted}");
    println!("  }},");
    match last_hb {
        Some(hb) => println!(
            "  \"last_heartbeat\": {{\"mav_type\": {}, \"autopilot\": {}, \"custom_mode\": {}, \"base_mode\": {}, \"system_status\": {}}},",
            hb.mav_type, hb.autopilot, hb.custom_mode, hb.base_mode, hb.system_status
        ),
        None => println!("  \"last_heartbeat\": null,"),
    }
    match last_gpi {
        Some(gpi) => println!(
            "  \"last_global_position_int\": {{\"lat_deg\": {:.7}, \"lon_deg\": {:.7}, \"alt_msl_m\": {:.3}, \"down_m\": {:.3}, \"hdg_cdeg\": {}}},",
            gpi.lat_deg(),
            gpi.lon_deg(),
            gpi.alt_msl_m(),
            gpi.down_m(),
            gpi.hdg_cdeg
        ),
        None => println!("  \"last_global_position_int\": null,"),
    }
    match last_vfr {
        Some(vfr) => println!(
            "  \"last_vfr_hud\": {{\"airspeed_mps\": {:.3}, \"groundspeed_mps\": {:.3}, \"heading_deg\": {}, \"throttle_pct\": {}, \"alt_m\": {:.3}, \"climb_mps\": {:.3}}}",
            vfr.airspeed, vfr.groundspeed, vfr.heading, vfr.throttle, vfr.alt, vfr.climb
        ),
        None => println!("  \"last_vfr_hud\": null"),
    }
    println!("}}");

    Ok(pass)
}

fn print_usage() {
    eprintln!("xvs-mavlink-cli — Zero-GPL OpenXVS MAVLink 2.0 Parity & SITL Smoke Tool");
    eprintln!("Usage:");
    eprintln!("  xvs-mavlink-cli --wire-vectors");
    eprintln!("  xvs-mavlink-cli --sitl-smoke <port> [--timeout-secs <n>] [--mode auto|listen|connect]");
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return ExitCode::from(2);
    }

    match args[0].as_str() {
        "--wire-vectors" => match emit_wire_vectors() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "--sitl-smoke" => {
            if args.len() < 2 {
                eprintln!("error: --sitl-smoke requires a <port> argument");
                print_usage();
                return ExitCode::from(2);
            }
            let port: u16 = match args[1].parse() {
                Ok(p) if p >= 1024 => p,
                _ => {
                    eprintln!("error: invalid UDP port '{}' (expected 1024..=65535)", args[1]);
                    return ExitCode::from(2);
                }
            };
            let mut timeout_secs: u64 = 12;
            let mut mode = SitlMode::Auto;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--timeout-secs" if i + 1 < args.len() => {
                        match args[i + 1].parse::<u64>() {
                            Ok(v) if v >= 1 => timeout_secs = v,
                            _ => {
                                eprintln!("error: invalid --timeout-secs '{}'", args[i + 1]);
                                return ExitCode::from(2);
                            }
                        }
                        i += 2;
                    }
                    "--mode" if i + 1 < args.len() => {
                        mode = match args[i + 1].as_str() {
                            "auto" => SitlMode::Auto,
                            "listen" => SitlMode::Listen,
                            "connect" => SitlMode::Connect,
                            other => {
                                eprintln!("error: invalid --mode '{other}' (auto|listen|connect)");
                                return ExitCode::from(2);
                            }
                        };
                        i += 2;
                    }
                    other => {
                        eprintln!("error: unexpected argument '{other}'");
                        print_usage();
                        return ExitCode::from(2);
                    }
                }
            }
            match run_sitl_smoke(port, timeout_secs, mode) {
                Ok(true) => ExitCode::SUCCESS,
                Ok(false) => ExitCode::FAILURE,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "-h" | "--help" => {
            print_usage();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("error: unknown subcommand '{other}'");
            print_usage();
            ExitCode::from(2)
        }
    }
}
