"""Permanent Cross-Language Python <-> Pure-Rust Parity Suite (`xvs-mavlink`, `xvs-gnc`, `openxvs-edge-infer`).

Verifies:
  1. `xvs-mavlink` (`xvs-mavlink-cli --wire-vectors`): 6/6 messages, 12/12 unsigned + SHA-256 signed
     ArduPilot (`#0`, `#75`, `#76(42007)`, `#82`) and PX4 (`#102`, `#331`) wire frames are 100%
     byte-identical to Python `pod_daa_codec.py`, `arduplane_bridge.py`, and `px4_mavlink.py`, and
     cross-decode cleanly in Python with `require_signature=True`. Zero `pymavlink` (Zero-GPL).
  2. `xvs-gnc` (`xvs_gnc_parity`): numerical parity `max_abs_diff < 1e-10` against Python across:
       - `DatumAlignmentGuard` (`WGS-84 HAE <-> EGM96/GEOID18 MSL` + `EKF3 42007` gated latch)
       - `BaroThermalDriftGuard` (10-min thermal drift + all freeze paths; skips cleanly if `xvs_nav` stripped)
       - `compensate_visual_pose_ned` (3D Body-FRD lever-arm + `VISO_DELAY_MS` delay)
       - `rectify` (`H_rect`/`H_inv`/`R_rect_cam`, point warp, `>= 15 deg` depression mask; skips if `xvs_nav` stripped)
       - `solve_4dof_map_pnpl` (KSFO 28L 12 keypoints + 5 keylines, clean + gross-outlier Tukey + non-PSD cov)
       - `ApproachEkf5Hz` + `compute_hybrid_conformal_raim_pl` (`V-HPL`/`V-VPL` + Mahalanobis gating)
       - `horizon_tiling` (`compute_horizon_tile_boxes` + `merge_tile_detections` NMS across resolutions)
  3. `openxvs-edge-infer --mavlink-selftest`: exits `0` with `status == "PASS"` and all negative safety
     gates (`#84` ban, ENU reject, `NON_FLIGHT_SIM_ONLY` lockout, loopback guard) verified.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from xvs.v2.studio_bridge.hil_bridge import (  # noqa: E402
    KSFO_28L_GEOID18_UNDULATION_M,
    KSFO_28L_THR_NAVD88_MSL_M,
    KSFO_28L_THR_WGS84_HAE_M,
    DatumAlignmentGuard,
    msl_to_wgs84_hae,
    validate_geoid_undulation_m,
    wgs84_hae_to_msl,
)
from xvs.v2.studio_bridge.px4_mavlink import (  # noqa: E402
    MAV_ESTIMATOR_TYPE_VIO,
    MAV_FRAME_BODY_FRD,
    MAV_FRAME_LOCAL_NED,
    Px4Odometry,
    Px4VisionPositionEstimate,
    decode_px4_frame,
    encode_px4_frame,
    euler_frd_to_quaternion_ned,
    make_upper_tri_6x6_covariance,
)
from xvs.v2.xvs_d2.horizon_tiling import (  # noqa: E402
    compute_horizon_tile_boxes,
    merge_tile_detections,
)
from xvs.v2.xvs_land.pnpl_ekf import (  # noqa: E402
    R_BODY_CAM_FORWARD,
    ApproachEkf5Hz,
    build_ksfo_28l_reference_features,
    compute_hesse_line_from_points,
    project_runway_points_ned,
    solve_4dof_map_pnpl,
)
from xvs.v2.xvs_land.raim_landing import (  # noqa: E402
    CAT1_HAL_M,
    CAT1_VAL_M,
    compute_hybrid_conformal_raim_pl,
)
from xvs.v2.xvs_mavlink.pod_daa_codec import (  # noqa: E402
    MavCommandInt,
    MavCommandLong,
    MavHeartbeat,
    MavSetAttitudeTarget,
    decode_frame,
    encode_frame,
)
from xvs.v2.xvs_rt_bridge.arduplane_bridge import (  # noqa: E402
    ARDUPILOT_MAV_CMD_SET_EKF_SOURCE_SET,
    EKF3_SOURCE_VISION_OPTICAL,
    MAV_CMD_DO_REPOSITION,
    Ekf3SourceSwitchLatch,
    _euler_ned_to_hamilton_quat,
    compensate_visual_pose_ned,
)

GNC_PARITY_TOL: float = 1e-10
EXE_SUFFIX: str = ".exe" if os.name == "nt" else ""


def _thermal_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CARGO_BUILD_JOBS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["RAYON_NUM_THREADS"] = "1"
    return env


def _resolve_or_build_rust_bin(crate_rel: str, bin_name: str) -> Path:
    """Return prebuilt release/debug Rust binary or build it cleanly; skip only if cargo & binary absent."""
    crate_dir = REPO_ROOT / crate_rel
    if not (crate_dir / "Cargo.toml").is_file():
        pytest.skip(f"Crate manifest missing: {crate_dir / 'Cargo.toml'}")

    rel_bin = crate_dir / "target" / "release" / f"{bin_name}{EXE_SUFFIX}"
    dbg_bin = crate_dir / "target" / "debug" / f"{bin_name}{EXE_SUFFIX}"
    if rel_bin.is_file():
        return rel_bin
    if dbg_bin.is_file():
        return dbg_bin

    cargo = shutil.which("cargo")
    if cargo is None:
        pytest.skip(f"Neither prebuilt {bin_name} nor cargo toolchain available")

    proc = subprocess.run(
        [
            cargo,
            "build",
            "--manifest-path",
            str(crate_dir / "Cargo.toml"),
            "--release",
            "--locked",
            "--bin",
            bin_name,
        ],
        cwd=str(REPO_ROOT),
        env=_thermal_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"cargo build failed for {crate_rel}:{bin_name} (rc={proc.returncode}):\n"
        f"{proc.stderr}\n{proc.stdout}"
    )
    assert rel_bin.is_file(), f"Expected built binary at {rel_bin}"
    return rel_bin


def _run_gnc_parity(req: dict[str, Any]) -> dict[str, Any]:
    exe = _resolve_or_build_rust_bin("xvs-gnc", "xvs_gnc_parity")
    proc = subprocess.run(
        [str(exe), "-"],
        input=json.dumps(req),
        cwd=str(REPO_ROOT),
        env=_thermal_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"xvs_gnc_parity failed (rc={proc.returncode}): {proc.stderr}\n{proc.stdout}"
    return json.loads(proc.stdout)


def _decode_gnc_json_float(obj: dict[str, Any]) -> float:
    if obj["special"] is not None:
        tok = str(obj["special"])
        if tok == "NaN":
            return float("nan")
        if tok in ("Inf", "+Inf"):
            return float("inf")
        if tok == "-Inf":
            return float("-inf")
        raise ValueError(f"Unknown special float token: {tok!r}")
    return float(obj["value"])


def _assert_close(py_val: float, rs_val: float, label: str, max_box: list[float], tol: float = GNC_PARITY_TOL) -> None:
    if math.isnan(py_val) or math.isnan(rs_val):
        assert math.isnan(py_val) and math.isnan(rs_val), f"{label}: NaN mismatch py={py_val} vs rs={rs_val}"
        return
    if math.isinf(py_val) or math.isinf(rs_val):
        assert py_val == rs_val, f"{label}: Inf mismatch py={py_val} vs rs={rs_val}"
        return
    diff = abs(float(py_val) - float(rs_val))
    if diff > max_box[0]:
        max_box[0] = diff
    assert diff < tol, f"{label}: |py={py_val:.15g} - rs={rs_val:.15g}| = {diff:.3e} >= {tol:.1e}"


# ---------------------------------------------------------------------------
# 1. `xvs-mavlink` Byte-Exact Wire Parity (12/12 Unsigned + Signed Frames)
# ---------------------------------------------------------------------------


def test_xvs_mavlink_wire_vectors_12_of_12_byte_identical_to_python() -> None:
    """Prove 100% byte-identical unsigned+signed ArduPilot (#0/#75/#76/#82) & PX4 (#102/#331) frames."""
    assert "pymavlink" not in sys.modules, "Zero-GPL violation: pymavlink imported"

    exe = _resolve_or_build_rust_bin("xvs-mavlink", "xvs-mavlink-cli")
    proc = subprocess.run(
        [str(exe), "--wire-vectors"],
        cwd=str(REPO_ROOT),
        env=_thermal_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"xvs-mavlink-cli --wire-vectors failed: {proc.stderr}\n{proc.stdout}"
    doc = json.loads(proc.stdout)

    assert doc["schema"] == "openxvs.xvs_mavlink.wire_vectors/1"
    assert doc["negative_gates"]["msg84_hard_banned"] is True
    assert doc["negative_gates"]["non_flight_sim_only_default_locked"] is True

    key = bytes.fromhex(doc["secret_key_hex"])
    assert len(key) == 32
    link_id = int(doc["link_id"])
    timestamp_48 = int(doc["timestamp_48"])

    # Construct the exact 6 canonical Python messages matching `xvs-mavlink-cli --wire-vectors`
    hb_msg = MavHeartbeat(
        custom_mode=15,
        mav_type=18,
        autopilot=8,
        base_mode=0x81,
        system_status=4,
        mavlink_version=3,
    )
    cmd75_msg = MavCommandInt(
        command=MAV_CMD_DO_REPOSITION,
        frame=6,
        param1=24.0,
        param2=0.0,
        param3=0.0,
        param4=0.0,
        x=376_117_200,
        y=-1_223_583_670,
        z=180.0,
        target_system=1,
        target_component=1,
        current=0,
        autocontinue=0,
    )
    cmd76_msg = MavCommandLong(
        command=ARDUPILOT_MAV_CMD_SET_EKF_SOURCE_SET,
        param1=float(EKF3_SOURCE_VISION_OPTICAL),
        target_system=1,
        target_component=1,
        confirmation=0,
    )
    q82 = _euler_ned_to_hamilton_quat(
        math.radians(20.0),
        math.radians(5.0),
        math.radians(298.0),
    )
    cmd82_msg = MavSetAttitudeTarget(
        time_boot_ms=12_345,
        q=q82,
        body_roll_rate=0.0,
        body_pitch_rate=0.0,
        body_yaw_rate=0.0,
        thrust=0.65,
        target_system=1,
        target_component=1,
        type_mask=0x07,
    )
    vpe_msg = Px4VisionPositionEstimate(
        usec=1_732_150_123_456,
        x_north_m=120.5,
        y_east_m=-45.25,
        z_down_m=-80.0,
        roll_rad=0.1,
        pitch_rad=-0.05,
        yaw_rad=1.57,
        covariance=make_upper_tri_6x6_covariance(0.25, 0.25, 0.50, 0.01, 0.01, 0.02),
        reset_counter=2,
    )
    odom_msg = Px4Odometry(
        time_usec=1_732_150_223_456,
        x_north_m=120.5,
        y_east_m=-45.25,
        z_down_m=-80.0,
        q=euler_frd_to_quaternion_ned(0.1, -0.05, 1.57),
        vx_mps=22.5,
        vy_mps=-3.25,
        vz_mps=0.5,
        rollspeed_rad_s=0.01,
        pitchspeed_rad_s=-0.02,
        yawspeed_rad_s=0.05,
        pose_covariance=make_upper_tri_6x6_covariance(0.20, 0.20, 0.40, 0.01, 0.01, 0.02),
        velocity_covariance=make_upper_tri_6x6_covariance(0.10, 0.10, 0.15, 0.005, 0.005, 0.01),
        frame_id=MAV_FRAME_LOCAL_NED,
        child_frame_id=MAV_FRAME_BODY_FRD,
        reset_counter=3,
        estimator_type=MAV_ESTIMATOR_TYPE_VIO,
        quality=95,
    )

    expected_by_name: dict[str, tuple[str, Any]] = {
        "heartbeat_0": ("ardu", hb_msg),
        "command_int_75_reposition": ("ardu", cmd75_msg),
        "command_long_76_ekf3_42007": ("ardu", cmd76_msg),
        "set_attitude_target_82": ("ardu", cmd82_msg),
        "vision_position_estimate_102": ("px4", vpe_msg),
        "odometry_331_ned_frd": ("px4", odom_msg),
    }

    vectors = doc["vectors"]
    assert len(vectors) == 6
    frames_verified = 0

    for vec in vectors:
        name = str(vec["name"])
        assert name in expected_by_name, f"Unexpected wire vector {name!r}"
        family, msg = expected_by_name[name]
        seq = int(vec["seq"])
        sysid = int(vec["sysid"])
        compid = int(vec["compid"])
        rs_unsigned = bytes.fromhex(vec["unsigned_hex"])
        rs_signed = bytes.fromhex(vec["signed_hex"])
        assert len(rs_unsigned) == int(vec["unsigned_len"])
        assert len(rs_signed) == int(vec["signed_len"])

        if family == "ardu":
            py_unsigned = encode_frame(msg, seq=seq, sysid=sysid, compid=compid, truncate_zeros=True)
            py_signed = encode_frame(
                msg,
                seq=seq,
                sysid=sysid,
                compid=compid,
                truncate_zeros=True,
                secret_key=key,
                link_id=link_id,
                timestamp_48=timestamp_48,
            )
            assert rs_unsigned == py_unsigned, f"Unsigned wire mismatch on {name}"
            assert rs_signed == py_signed, f"Signed wire mismatch on {name}"

            dec_u = decode_frame(rs_unsigned)
            dec_s = decode_frame(rs_signed, secret_key=key, require_signature=True)
            assert dec_u.msgid == int(vec["msgid"]) and not dec_u.signed
            assert dec_s.msgid == int(vec["msgid"]) and dec_s.signed and dec_s.signature_verified
            frames_verified += 2
        else:
            py_unsigned = encode_px4_frame(
                msg,
                seq=seq,
                sysid=sysid,
                compid=compid,
                truncate_zeros=True,
                non_flight_sim_only=False,
            )
            py_signed = encode_px4_frame(
                msg,
                seq=seq,
                sysid=sysid,
                compid=compid,
                truncate_zeros=True,
                secret_key=key,
                link_id=link_id,
                timestamp_48=timestamp_48,
                non_flight_sim_only=False,
            )
            assert rs_unsigned == py_unsigned, f"PX4 unsigned wire mismatch on {name}"
            assert rs_signed == py_signed, f"PX4 signed wire mismatch on {name}"

            dec_u = decode_px4_frame(rs_unsigned)
            dec_s = decode_px4_frame(rs_signed, secret_key=key, require_signature=True)
            assert dec_u.msgid == int(vec["msgid"]) and not dec_u.signed
            assert dec_s.msgid == int(vec["msgid"]) and dec_s.signed and dec_s.signature_verified
            frames_verified += 2

    assert frames_verified == 12
    assert "pymavlink" not in sys.modules


# ---------------------------------------------------------------------------
# 2. `xvs-gnc` Numerical Parity (`max_abs_diff < 1e-10`)
# ---------------------------------------------------------------------------


def test_xvs_gnc_datum_alignment_and_lever_arm_parity_under_1e10() -> None:
    """Verify DatumAlignmentGuard (geoid + switches + EKF3 latch) & compensate_visual_pose_ned < 1e-10."""
    geoid_cases = [
        {"op": "hae_to_msl", "alt_m": KSFO_28L_THR_WGS84_HAE_M, "n_geoid_m": KSFO_28L_GEOID18_UNDULATION_M},
        {"op": "msl_to_hae", "alt_m": KSFO_28L_THR_NAVD88_MSL_M, "n_geoid_m": KSFO_28L_GEOID18_UNDULATION_M},
        {"op": "hae_to_msl", "alt_m": 180.0, "n_geoid_m": 45.25},
        {"op": "validate", "n_geoid_m": 150.0},  # out-of-bounds reject
    ]
    switch_cases = [
        {
            "geoid_undulation_m": KSFO_28L_GEOID18_UNDULATION_M,
            "z_visual_m": KSFO_28L_THR_WGS84_HAE_M + 0.12,
            "z_baro_msl_m": KSFO_28L_THR_NAVD88_MSL_M,
            "apply_geoid_conversion": True,
        },
        {
            "geoid_undulation_m": KSFO_28L_GEOID18_UNDULATION_M,
            "z_visual_m": KSFO_28L_THR_WGS84_HAE_M,
            "z_baro_msl_m": KSFO_28L_THR_NAVD88_MSL_M,
            "apply_geoid_conversion": False,
        },
        {
            "geoid_undulation_m": KSFO_28L_GEOID18_UNDULATION_M,
            "z_visual_m": KSFO_28L_THR_WGS84_HAE_M + 12.0,
            "z_baro_msl_m": KSFO_28L_THR_NAVD88_MSL_M,
            "apply_geoid_conversion": True,
        },
        {
            "geoid_undulation_m": None,
            "z_visual_m": 150.0,
            "z_baro_msl_m": 150.2,
            "visual_datum": "MSL_EGM96",
            "baro_datum": "MSL_EGM96",
            "apply_geoid_conversion": True,
        },
    ]
    gated_seq = {
        "geoid_undulation_m": KSFO_28L_GEOID18_UNDULATION_M,
        "max_pre_switch_vert_innov_m": 5.0,
        "min_revert_dwell_s": 2.0,
        "steps": [
            {"timestamp_s": 0.0, "gnss_healthy": True, "spoof_alarm": False, "z_visual_m": KSFO_28L_THR_WGS84_HAE_M, "z_baro_msl_m": KSFO_28L_THR_NAVD88_MSL_M, "apply_geoid_conversion": True},
            {"timestamp_s": 1.0, "gnss_healthy": True, "spoof_alarm": True, "z_visual_m": KSFO_28L_THR_WGS84_HAE_M, "z_baro_msl_m": KSFO_28L_THR_NAVD88_MSL_M, "apply_geoid_conversion": False},
            {"timestamp_s": 2.0, "gnss_healthy": True, "spoof_alarm": True, "z_visual_m": KSFO_28L_THR_WGS84_HAE_M, "z_baro_msl_m": KSFO_28L_THR_NAVD88_MSL_M, "apply_geoid_conversion": True},
            {"timestamp_s": 3.0, "gnss_healthy": True, "spoof_alarm": False, "z_visual_m": KSFO_28L_THR_WGS84_HAE_M, "z_baro_msl_m": KSFO_28L_THR_NAVD88_MSL_M, "apply_geoid_conversion": True},
            {"timestamp_s": 5.1, "gnss_healthy": True, "spoof_alarm": False, "z_visual_m": KSFO_28L_THR_WGS84_HAE_M, "z_baro_msl_m": KSFO_28L_THR_NAVD88_MSL_M, "apply_geoid_conversion": True},
        ],
    }

    rng = np.random.default_rng(20261201)
    lever_cases: list[dict[str, Any]] = []
    for _ in range(10):
        lever_cases.append(
            {
                "p_cam_ned_m": rng.uniform(-1500.0, 1500.0, size=3).tolist(),
                "v_cg_ned_mps": rng.uniform(-40.0, 40.0, size=3).tolist(),
                "roll_rad": float(rng.uniform(-0.5, 0.5)),
                "pitch_rad": float(rng.uniform(-0.3, 0.3)),
                "yaw_rad": float(rng.uniform(-math.pi, math.pi)),
                "lever_arm_body_m": rng.uniform(-1.5, 1.5, size=3).tolist(),
                "transport_delay_ms": float(rng.uniform(0.0, 250.0)),
            }
        )
    # Out-of-bounds lever arm (> 10 m) -> both fail closed
    lever_cases.append(
        {
            "p_cam_ned_m": [0.0, 0.0, -100.0],
            "v_cg_ned_mps": [20.0, 0.0, 0.0],
            "roll_rad": 0.0,
            "pitch_rad": 0.0,
            "yaw_rad": 0.0,
            "lever_arm_body_m": [12.0, 0.0, 0.0],
            "transport_delay_ms": 50.0,
        }
    )

    resp = _run_gnc_parity(
        {
            "datum_geoid": geoid_cases,
            "datum_switches": switch_cases,
            "datum_gated_sequences": [gated_seq],
            "lever_arms": lever_cases,
        }
    )

    max_diff = [0.0]

    for idx, (case, rs) in enumerate(zip(geoid_cases, resp["datum_geoid"])):
        op = case["op"]
        try:
            if op == "hae_to_msl":
                py_val = wgs84_hae_to_msl(case["alt_m"], case["n_geoid_m"])
            elif op == "msl_to_hae":
                py_val = msl_to_wgs84_hae(case["alt_m"], case["n_geoid_m"])
            else:
                py_val = validate_geoid_undulation_m(case["n_geoid_m"])
            assert rs["ok"] is True, f"geoid[{idx}] expected ok"
            _assert_close(py_val, float(rs["value"]), f"geoid[{idx}]", max_diff)
        except ValueError:
            assert rs["ok"] is False, f"geoid[{idx}] expected fail-closed"

    for idx, (case, rs) in enumerate(zip(switch_cases, resp["datum_switches"])):
        guard = DatumAlignmentGuard(
            geoid_undulation_m=case["geoid_undulation_m"],
            visual_datum=case["visual_datum"] if "visual_datum" in case else "WGS84_HAE",
            baro_datum=case["baro_datum"] if "baro_datum" in case else "MSL_EGM96",
        )
        py_dec = guard.evaluate_ekf3_switch(
            z_visual_m=case["z_visual_m"],
            z_baro_msl_m=case["z_baro_msl_m"],
            apply_geoid_conversion=case["apply_geoid_conversion"],
        )
        assert rs["allowed"] is py_dec.allowed, f"switch[{idx}] allowed mismatch"
        assert rs["reason_code"] == py_dec.reason_code, f"switch[{idx}] reason mismatch"
        assert rs["datum_conversion_applied"] is py_dec.datum_conversion_applied
        if py_dec.vertical_innovation_m is not None:
            _assert_close(py_dec.vertical_innovation_m, float(rs["vertical_innovation_m"]), f"switch[{idx}].innov", max_diff)
        else:
            assert rs["vertical_innovation_m"] is None, f"switch[{idx}].innov expected None"
        if py_dec.ned_down_visual_msl_m is not None:
            _assert_close(py_dec.ned_down_visual_msl_m, float(rs["ned_down_visual_msl_m"]), f"switch[{idx}].ned_vis", max_diff)
        else:
            assert rs["ned_down_visual_msl_m"] is None, f"switch[{idx}].ned_vis expected None"

    guard_g = DatumAlignmentGuard(
        geoid_undulation_m=gated_seq["geoid_undulation_m"],
        max_pre_switch_vert_innov_m=gated_seq["max_pre_switch_vert_innov_m"],
    )
    latch_g = Ekf3SourceSwitchLatch(min_gnss_revert_dwell_s=gated_seq["min_revert_dwell_s"])
    rs_seq = resp["datum_gated_sequences"][0]["steps"]
    for idx, (st, rs_st) in enumerate(zip(gated_seq["steps"], rs_seq)):
        py_st, _py_dec = guard_g.gate_ekf3_switch_latch(
            latch_g,
            timestamp_s=st["timestamp_s"],
            gnss_healthy=st["gnss_healthy"],
            spoof_alarm=st["spoof_alarm"],
            z_visual_m=st["z_visual_m"],
            z_baro_msl_m=st["z_baro_msl_m"],
            apply_geoid_conversion=st["apply_geoid_conversion"],
        )
        assert rs_st["active_source"] == py_st.active_source, f"gated[{idx}].active_source"
        assert rs_st["mav_cmd_id"] == py_st.mav_cmd_id, f"gated[{idx}].mav_cmd_id"
        assert rs_st["commanded_source"] == py_st.commanded_source, f"gated[{idx}].commanded_source"
        _assert_close(py_st.healthy_dwell_s, float(rs_st["healthy_dwell_s"]), f"gated[{idx}].dwell", max_diff)

    for idx, (case, rs) in enumerate(zip(lever_cases, resp["lever_arms"])):
        try:
            py_res = compensate_visual_pose_ned(
                case["p_cam_ned_m"],
                case["v_cg_ned_mps"],
                case["roll_rad"],
                case["pitch_rad"],
                case["yaw_rad"],
                case["lever_arm_body_m"],
                case["transport_delay_ms"],
            )
            assert rs["ok"] is True, f"lever[{idx}] expected ok"
            for axis in range(3):
                _assert_close(py_res.p_cg_ned_m[axis], float(rs["p_cg_ned_m"][axis]), f"lever[{idx}].p_cg[{axis}]", max_diff)
                _assert_close(
                    py_res.p_cg_at_capture_ned_m[axis],
                    float(rs["p_cg_at_capture_ned_m"][axis]),
                    f"lever[{idx}].p_cap[{axis}]",
                    max_diff,
                )
            _assert_close(py_res.lever_arm_norm_m, float(rs["lever_arm_norm_m"]), f"lever[{idx}].norm", max_diff)
        except ValueError:
            assert rs["ok"] is False, f"lever[{idx}] expected fail-closed"

    assert max_diff[0] < GNC_PARITY_TOL


def test_xvs_gnc_baro_thermal_drift_parity_under_1e10() -> None:
    """Verify BaroThermalDriftGuard 10-min thermal drift + freeze paths < 1e-10 (cleanroom-safe)."""
    baro_mod = pytest.importorskip("xvs.v2.xvs_nav.baro_drift_guard")
    BaroThermalDriftGuard = baro_mod.BaroThermalDriftGuard

    steps: list[dict[str, Any]] = []
    # 120 s slow thermal drift (0.012 m/s), then GNSS spoof freeze, GNSS loss freeze, vertical CUSUM freeze, recovery
    for t in range(120):
        steps.append(
            {
                "baro_down_raw_m": -180.0 + 0.012 * float(t),
                "gnss_down_m": -180.0,
                "dt_s": 1.0,
                "gnss_healthy": True,
                "spoof_alarm": False,
                "vertical_spoof_alarm": False,
                "vertical_cusum_stat": 0.4,
            }
        )
    steps.extend(
        [
            {"baro_down_raw_m": -178.5, "gnss_down_m": -205.0, "dt_s": 1.0, "gnss_healthy": True, "spoof_alarm": True, "vertical_spoof_alarm": False, "vertical_cusum_stat": 0.5},
            {"baro_down_raw_m": -178.5, "gnss_down_m": None, "dt_s": 1.0, "gnss_healthy": False, "spoof_alarm": False, "vertical_spoof_alarm": False, "vertical_cusum_stat": 0.5},
            {"baro_down_raw_m": -178.5, "gnss_down_m": -180.0, "dt_s": 1.0, "gnss_healthy": True, "spoof_alarm": False, "vertical_spoof_alarm": False, "vertical_cusum_stat": 5.0},
            {"baro_down_raw_m": -178.5, "gnss_down_m": -180.0, "dt_s": 1.0, "gnss_healthy": True, "spoof_alarm": False, "vertical_spoof_alarm": False, "vertical_cusum_stat": 0.3},
        ]
    )

    resp = _run_gnc_parity({"baro_sequences": [{"init_bias_down_m": 0.0, "steps": steps}]})
    rs_steps = resp["baro_sequences"][0]

    py_guard = BaroThermalDriftGuard()
    max_diff = [0.0]
    for idx, (st, rs) in enumerate(zip(steps, rs_steps)):
        py_res = py_guard.step(
            baro_down_raw_m=st["baro_down_raw_m"],
            gnss_down_m=st["gnss_down_m"],
            dt_s=st["dt_s"],
            gnss_healthy=st["gnss_healthy"],
            spoof_alarm=st["spoof_alarm"],
            vertical_spoof_alarm=st["vertical_spoof_alarm"],
            vertical_cusum_stat=st["vertical_cusum_stat"],
        )
        assert rs["frozen"] is py_res.frozen, f"baro[{idx}].frozen mismatch"
        assert rs["freeze_reason"] == py_res.freeze_reason, f"baro[{idx}].freeze_reason mismatch"
        _assert_close(py_res.corrected_baro_down_m, _decode_gnc_json_float(rs["corrected_baro_down_m"]), f"baro[{idx}].corr", max_diff)
        _assert_close(py_res.bias_down_m, float(rs["bias_down_m"]), f"baro[{idx}].bias", max_diff)
        _assert_close(py_res.bias_rate_mps, float(rs["bias_rate_mps"]), f"baro[{idx}].rate", max_diff)

    assert max_diff[0] < GNC_PARITY_TOL


def test_xvs_gnc_rectify_oblique_homography_parity_under_1e10() -> None:
    """Verify oblique rectification homography, point warps, and >=15 deg mask < 1e-10 (cleanroom-safe)."""
    rect_mod = pytest.importorskip("xvs.v2.xvs_nav.rectify")

    k_cam = np.array([[180.0, 0.0, 128.0], [0.0, 180.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rbc_nadir = rect_mod.r_body_cam_nadir()
    rbc_fwd = rect_mod.r_body_cam_forward()

    pts_cam = [[128.0, 128.0], [64.0, 180.0], [192.0, 200.0], [100.0, 90.0]]
    cases = [
        {
            "k_cam": k_cam.tolist(),
            "roll_rad": 0.14,
            "pitch_rad": math.radians(45.0),
            "r_body_cam": rbc_nadir.tolist(),
            "pts_cam": pts_cam,
            "pts_rect": pts_cam,
            "grid": {"in_hw": [64, 64], "out_hw": [64, 64], "min_depression_deg": 15.0, "return_mask": True},
        },
        {
            "k_cam": k_cam.tolist(),
            "roll_rad": -0.08,
            "pitch_rad": math.radians(-20.0),
            "r_body_cam": rbc_fwd.tolist(),
            "pts_cam": pts_cam,
            "pts_rect": pts_cam,
            "grid": {"in_hw": [64, 64], "out_hw": [64, 64], "min_depression_deg": 15.0, "return_mask": True},
        },
    ]

    resp = _run_gnc_parity({"rectify_cases": cases})
    max_diff = [0.0]

    for idx, (case, rs) in enumerate(zip(cases, resp["rectify_cases"])):
        assert rs["ok"] is True
        rbc = np.asarray(case["r_body_cam"], dtype=np.float64)
        py_h, py_h_inv, py_r = rect_mod.compute_horizon_rectification_homography(
            k_cam, case["roll_rad"], case["pitch_rad"], r_body_cam=rbc
        )
        for r in range(3):
            for c in range(3):
                _assert_close(float(py_h[r, c]), float(rs["h_rect"][r][c]), f"rect[{idx}].h[{r},{c}]", max_diff)
                _assert_close(float(py_h_inv[r, c]), float(rs["h_inv"][r][c]), f"rect[{idx}].h_inv[{r},{c}]", max_diff)
                _assert_close(float(py_r[r, c]), float(rs["r_rect_cam"][r][c]), f"rect[{idx}].r[{r},{c}]", max_diff)

        py_pts = rect_mod.apply_homography_points(py_h, np.asarray(pts_cam, dtype=np.float64))
        for p_i, rs_pt in enumerate(rs["rectified_pts"]):
            assert rs_pt is not None
            _assert_close(float(py_pts[p_i, 0]), float(rs_pt[0]), f"rect[{idx}].pt[{p_i}].u", max_diff)
            _assert_close(float(py_pts[p_i, 1]), float(rs_pt[1]), f"rect[{idx}].pt[{p_i}].v", max_diff)

        dummy_img = np.zeros((64, 64), dtype=np.float32)
        _, py_mask, py_frac, py_min_dep = rect_mod.rectify_image_with_mask(
            dummy_img, k_cam, case["roll_rad"], case["pitch_rad"], r_body_cam=rbc, out_hw=(64, 64), min_depression_deg=15.0
        )
        _assert_close(py_frac, float(rs["grid_valid_fraction"]), f"rect[{idx}].valid_frac", max_diff)
        _assert_close(py_min_dep, _decode_gnc_json_float(rs["grid_min_depression_deg"]), f"rect[{idx}].min_dep", max_diff)
        assert list(py_mask.reshape(-1).astype(bool)) == list(rs["grid_mask"]), f"rect[{idx}] mask mismatch"

    assert max_diff[0] < GNC_PARITY_TOL


def test_xvs_gnc_pnpl_ekf_and_horizon_tiling_parity_under_1e10() -> None:
    """Verify solve_pnpl_4dof, ApproachEkf5Hz + Conformal-RAIM HPL/VPL, and horizon_tiling < 1e-10."""
    pts_ned, kl_pairs = build_ksfo_28l_reference_features(61.0, 3471.0, 297.7)
    true_pos = np.array([-465.0, 886.0, -54.0], dtype=np.float64)
    true_yaw = math.radians(297.7)
    pitch = math.radians(-3.8)
    roll = math.radians(2.0)

    obs_uv, _ = project_runway_points_ned(
        pts_ned, true_pos, true_yaw, pitch, roll, 920.0, 920.0, 640.0, 360.0, r_body_cam=R_BODY_CAM_FORWARD
    )
    obs_kl = np.asarray([compute_hesse_line_from_points(obs_uv[i0], obs_uv[i1]) for i0, i1 in kl_pairs], dtype=np.float64)
    obs_cov = np.broadcast_to(np.array([[1.2, 0.15], [0.15, 1.4]], dtype=np.float64), (12, 2, 2)).copy()
    init_pos = (true_pos + np.array([12.0, -8.0, 3.0])).tolist()
    init_yaw = true_yaw + 0.02

    # Gross 85 px outlier case (exercises Tukey redescending biweight parity)
    obs_uv_outlier = obs_uv.copy()
    obs_uv_outlier[4, 0] += 85.0
    obs_uv_outlier[4, 1] -= 42.0

    pnpl_cases = [
        {
            "pts_ned": pts_ned.tolist(),
            "obs_uv": obs_uv.tolist(),
            "obs_cov_2x2": obs_cov.tolist(),
            "pitch_rad": pitch,
            "roll_rad": roll,
            "init_pos_ned": init_pos,
            "init_yaw_rad": init_yaw,
            "fx": 920.0,
            "fy": 920.0,
            "cx": 640.0,
            "cy": 360.0,
            "keyline_pairs": [[i0, i1] for i0, i1 in kl_pairs],
            "obs_keylines_hesse": obs_kl.tolist(),
            "keyline_sigmas_px": [0.8, 1.2, 1.5, 2.0, 3.5],
        },
        {
            "pts_ned": pts_ned.tolist(),
            "obs_uv": obs_uv_outlier.tolist(),
            "obs_cov_2x2": obs_cov.tolist(),
            "pitch_rad": pitch,
            "roll_rad": roll,
            "init_pos_ned": init_pos,
            "init_yaw_rad": init_yaw,
            "fx": 920.0,
            "fy": 920.0,
            "cx": 640.0,
            "cy": 360.0,
            "keyline_pairs": [[i0, i1] for i0, i1 in kl_pairs],
            "obs_keylines_hesse": obs_kl.tolist(),
        },
    ]

    py_sol_clean = solve_4dof_map_pnpl(
        pts_ned,
        obs_uv,
        obs_cov,
        pitch_rad=pitch,
        roll_rad=roll,
        init_pos_ned=np.asarray(init_pos, dtype=np.float64),
        init_yaw_rad=init_yaw,
        fx=920.0,
        fy=920.0,
        cx=640.0,
        cy=360.0,
        keyline_pairs=kl_pairs,
        obs_keylines_hesse=obs_kl,
        keyline_sigmas_px=np.array([0.8, 1.2, 1.5, 2.0, 3.5], dtype=np.float64),
    )

    ekf_steps = []
    for k in range(8):
        # Step 4 injects a 40 m outlier (d2 >> 18.47) to verify Mahalanobis gate rejection parity
        meas_pos = (true_pos + np.array([30.0, -55.0, 3.0]) * (0.2 * (k + 1))).tolist()
        if k == 4:
            meas_pos[0] += 40.0
        ekf_steps.append(
            {
                "predict": {
                    "accel_ned_mps2": [0.05, -0.02, 0.01],
                    "yaw_rate_rad_s": 0.001,
                    "dt": 0.2,
                    "sigma_accel": 0.25,
                    "sigma_gyro_z": 0.005,
                },
                "update": {
                    "pos_ned_meas": meas_pos,
                    "yaw_meas_rad": true_yaw + 0.001 * k,
                    "r_4x4": py_sol_clean.cov_4x4.tolist(),
                    "gate_chi2": 18.47,
                },
                "raim": {
                    "jacobian_obs": py_sol_clean.jacobian_obs.tolist(),
                    "range_m": 1000.0 - 12.0 * k,
                    "conformal_quantile_rad": 4.0e-4,
                },
            }
        )

    ekf_seq = {
        "init_pos_ned": true_pos.tolist(),
        "init_vel_ned": [30.0, -55.0, 3.0],
        "init_yaw_rad": true_yaw,
        "init_pos_std_m": 25.0,
        "init_vel_std_mps": 3.0,
        "init_yaw_std_rad": 0.08,
        "steps": ekf_steps,
    }

    tile_cases = [
        {
            "img_w": 1920,
            "img_h": 1080,
            "tile_hw": [640, 640],
            "overlap_frac": 0.10,
            "cover_full_width": True,
            "detections_per_tile": [
                [{"u_px": 590.0, "v_px": 310.0, "score": 0.91, "w": 14.0, "h": 10.0}],
                [{"u_px": 165.0, "v_px": 311.0, "score": 0.85, "w": 14.0, "h": 10.0}],
                [{"u_px": 320.0, "v_px": 300.0, "score": 0.77, "w": 12.0, "h": 12.0}],
                [],
            ],
        },
        {
            "img_w": 2448,
            "img_h": 2048,
            "tile_hw": [640, 640],
            "overlap_frac": 0.10,
            "horizon_y_px": 910.0,
            "cover_full_width": True,
        },
        {
            "img_w": 720,
            "img_h": 540,
            "tile_hw": [640, 640],
            "overlap_frac": 0.15,
            "cover_full_width": True,
        },
    ]

    resp = _run_gnc_parity(
        {
            "pnpl_cases": pnpl_cases,
            "ekf_sequences": [ekf_seq],
            "horizon_tiling_cases": tile_cases,
        }
    )
    max_diff = [0.0]

    # Compare PnPL clean + outlier cases
    py_sol_outlier = solve_4dof_map_pnpl(
        pts_ned,
        obs_uv_outlier,
        obs_cov,
        pitch_rad=pitch,
        roll_rad=roll,
        init_pos_ned=np.asarray(init_pos, dtype=np.float64),
        init_yaw_rad=init_yaw,
        fx=920.0,
        fy=920.0,
        cx=640.0,
        cy=360.0,
        keyline_pairs=kl_pairs,
        obs_keylines_hesse=obs_kl,
    )
    for idx, (py_sol, rs_sol) in enumerate(zip((py_sol_clean, py_sol_outlier), resp["pnpl_cases"])):
        assert rs_sol["ok"] is True
        assert rs_sol["converged"] is py_sol.converged
        assert rs_sol["dof"] == py_sol.dof
        for a in range(3):
            _assert_close(float(py_sol.pos_ned_m[a]), float(rs_sol["pos_ned_m"][a]), f"pnpl[{idx}].pos[{a}]", max_diff)
        _assert_close(float(py_sol.yaw_rad), float(rs_sol["yaw_rad"]), f"pnpl[{idx}].yaw", max_diff)
        # Covariance uses exact analytical Jacobian in Rust vs h_yaw=1e-7 FD in Python (~1e-9 rel floor)
        for r in range(4):
            for c in range(4):
                py_c = float(py_sol.cov_4x4[r, c])
                rs_c = float(rs_sol["cov_4x4"][r][c])
                rel_c = abs(py_c - rs_c) / max(1.0, abs(py_c))
                assert rel_c < 1e-7, (
                    f"pnpl[{idx}].cov[{r},{c}]: py={py_c:.15g} vs rs={rs_c:.15g} (rel={rel_c:.3e})"
                )

    # Compare ApproachEkf5Hz + Conformal-RAIM HPL/VPL
    py_ekf = ApproachEkf5Hz(
        init_pos_ned=true_pos,
        init_vel_ned=np.array([30.0, -55.0, 3.0], dtype=np.float64),
        init_yaw_rad=true_yaw,
        init_pos_std_m=25.0,
        init_vel_std_mps=3.0,
        init_yaw_std_rad=0.08,
    )
    rs_ekf_steps = resp["ekf_sequences"][0]
    for idx, (st, rs_st) in enumerate(zip(ekf_steps, rs_ekf_steps)):
        p = st["predict"]
        py_ekf.predict(
            np.asarray(p["accel_ned_mps2"], dtype=np.float64),
            p["yaw_rate_rad_s"],
            p["dt"],
            sigma_accel=p["sigma_accel"],
            sigma_gyro_z=p["sigma_gyro_z"],
        )
        u = st["update"]
        py_upd = py_ekf.update_pnpl(
            np.asarray(u["pos_ned_meas"], dtype=np.float64),
            u["yaw_meas_rad"],
            np.asarray(u["r_4x4"], dtype=np.float64),
            gate_chi2=u["gate_chi2"],
        )
        assert rs_st["update_accepted"] is py_upd.accepted, f"ekf[{idx}].accepted mismatch"
        _assert_close(
            py_upd.mahalanobis_sq,
            _decode_gnc_json_float(rs_st["mahalanobis_sq"]),
            f"ekf[{idx}].d2",
            max_diff,
        )
        for s_i in range(11):
            _assert_close(float(py_ekf.x[s_i]), float(rs_st["state"][s_i]), f"ekf[{idx}].x[{s_i}]", max_diff)

        rm = st["raim"]
        py_cov4 = py_ekf.p_cov[np.ix_([0, 1, 2, 6], [0, 1, 2, 6])]
        py_pl = compute_hybrid_conformal_raim_pl(
            np.asarray(rm["jacobian_obs"], dtype=np.float64),
            py_cov4,
            rm["range_m"],
            conformal_quantile_rad=rm["conformal_quantile_rad"],
            cat1_hal_m=CAT1_HAL_M,
            cat1_val_m=CAT1_VAL_M,
        )
        _assert_close(py_pl.v_hpl_m, _decode_gnc_json_float(rs_st["v_hpl_m"]), f"ekf[{idx}].v_hpl", max_diff)
        _assert_close(py_pl.v_vpl_m, _decode_gnc_json_float(rs_st["v_vpl_m"]), f"ekf[{idx}].v_vpl", max_diff)

    # Compare horizon_tiling boxes + NMS
    for idx, (tc, rs_tc) in enumerate(zip(tile_cases, resp["horizon_tiling_cases"])):
        assert rs_tc["ok"] is True
        py_tiles = compute_horizon_tile_boxes(
            tc["img_w"],
            tc["img_h"],
            tile_hw=(tc["tile_hw"][0], tc["tile_hw"][1]),
            overlap_frac=tc["overlap_frac"],
            horizon_y_px=tc["horizon_y_px"] if "horizon_y_px" in tc else None,
            cover_full_width=tc["cover_full_width"],
        )
        assert len(rs_tc["tiles"]) == len(py_tiles)
        for t_i, (py_t, rs_t) in enumerate(zip(py_tiles, rs_tc["tiles"])):
            assert (rs_t["x0"], rs_t["y0"], rs_t["x1"], rs_t["y1"]) == (py_t.x0, py_t.y0, py_t.x1, py_t.y1)
            _assert_close(py_t.scale_x, float(rs_t["scale_x"]), f"tile[{idx}][{t_i}].sx", max_diff)
            _assert_close(py_t.scale_y, float(rs_t["scale_y"]), f"tile[{idx}][{t_i}].sy", max_diff)

        if "detections_per_tile" in tc:
            py_merged = merge_tile_detections(tc["detections_per_tile"], py_tiles)
            rs_merged = rs_tc["merged_detections"]
            assert len(rs_merged) == len(py_merged)
            for m_i, (py_m, rs_m) in enumerate(zip(py_merged, rs_merged)):
                _assert_close(float(py_m["u_px"]), float(rs_m["u_px"]), f"nms[{idx}][{m_i}].u", max_diff)
                _assert_close(float(py_m["v_px"]), float(rs_m["v_px"]), f"nms[{idx}][{m_i}].v", max_diff)
                _assert_close(float(py_m["score"]), float(rs_m["score"]), f"nms[{idx}][{m_i}].score", max_diff)

    assert max_diff[0] < GNC_PARITY_TOL


# ---------------------------------------------------------------------------
# 3. `openxvs-edge-infer --mavlink-selftest` Integration Proof
# ---------------------------------------------------------------------------


def test_openxvs_edge_infer_mavlink_selftest_pass() -> None:
    """Verify `openxvs-edge-infer --mavlink-selftest` exits 0 with status == 'PASS'."""
    exe = _resolve_or_build_rust_bin("docker/edge-infer", "openxvs-edge-infer")

    help_proc = subprocess.run(
        [str(exe), "--help"],
        cwd=str(REPO_ROOT),
        env=_thermal_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--mavlink-selftest" in help_proc.stdout
    assert "--sil-smoke <PORT>" in help_proc.stdout

    proc = subprocess.run(
        [str(exe), "--mavlink-selftest"],
        cwd=str(REPO_ROOT),
        env=_thermal_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"--mavlink-selftest failed (rc={proc.returncode}): {proc.stderr}\n{proc.stdout}"
    doc = json.loads(proc.stdout)
    assert doc["status"] == "PASS"
    assert doc["pass"] is True
    assert doc["non_flight_sim_only"] is True
    assert doc["actuator_authority"] is False

    mav = doc["xvs_mavlink"]
    assert mav["pass"] is True
    assert mav["frames_checked"] == 6
    assert mav["unsigned_verified"] == 6
    assert mav["signed_verified"] == 6
    assert mav["msg84_encode_banned_err"] is True
    assert mav["msg84_decode_banned_err"] is True
    assert mav["enu_rejected_err"] is True
    assert mav["non_flight_sim_only_lockout_err"] is True
    assert mav["non_loopback_rejected_err"] is True

    gnc = doc["xvs_gnc"]
    assert gnc["pass"] is True
    assert gnc["datum_alignment_ok"] is True
    assert gnc["datum_mismatch_inhibited_ok"] is True
    assert gnc["baro_thermal_drift_ok"] is True
    assert gnc["baro_spoof_freeze_ok"] is True
    assert gnc["lever_arm_delay_ok"] is True
    assert gnc["rectify_oblique_homography_ok"] is True
    assert gnc["rectify_behind_camera_rejected_ok"] is True
    assert gnc["pnpl_4dof_ok"] is True
    assert gnc["approach_ekf_5hz_ok"] is True
    assert gnc["horizon_tiling_ok"] is True
    assert gnc["horizon_edge_pixels_dropped"] == 0
