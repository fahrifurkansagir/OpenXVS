#![forbid(unsafe_code)]

//! Comprehensive unit & adversarial tests for `xvs-gnc` (>= 25 tests covering all 4 modules,
//! NaN/Inf/singularity/non-PSD/BUG-07 latched EKF3=2/10-minute baro thermal drift/horizon tiling).

use xvs_gnc::{
    apply_homography_point, apply_homography_points, build_ksfo_28l_reference_features,
    check_runway_association, compensate_visual_pose_ned, compensate_visual_pose_ned_with_rates,
    compute_hesse_line_from_points, compute_horizon_rectification_homography,
    compute_horizon_tiles, compute_hybrid_conformal_raim_pl, compute_oblique_homography_ned,
    evaluate_rectify_grid_mask, invert_3x3_checked, merge_tile_detections, msl_to_wgs84_hae,
    project_runway_points_ned, r_body_cam_forward, r_body_cam_nadir, rectify_pixel,
    reproject_tile_detection, solve_pnpl_4dof, unrectify_pixel, validate_geoid_undulation_m,
    wgs84_hae_to_msl, wrap_angle_rad, ApproachEkf5Hz, BaroDriftConfig, BaroFreezeReason,
    BaroThermalDriftGuard, DatumAlignmentGuard, DatumError, DatumGatedEkf3Controller,
    DatumReasonCode, Ekf3SourceSwitchLatch, HorizonTilingError, MandatoryGoAroundLatch, Mat3,
    PnplConfig, PnplEkfError, RectifyError, RunwayAssociationReason, TileDetection, VerticalDatum,
    ARDUPILOT_MAV_CMD_SET_EKF_SOURCE_SET, CAT1_HAL_M, CAT1_VAL_M, DEFAULT_MAX_ABS_BARO_BIAS_M,
    DEFAULT_MAX_BARO_BIAS_RATE_MPS, DEFAULT_MAX_PRE_SWITCH_VERT_INNOV_M,
    DEFAULT_MIN_DEPRESSION_DEG, EKF3_SOURCE_GNSS, EKF3_SOURCE_VISION_OPTICAL,
    KSFO_28L_GEOID18_UNDULATION_M, KSFO_28L_THR_NAVD88_MSL_M, KSFO_28L_THR_WGS84_HAE_M,
    KSFO_28L_WIDTH_M, KSFO_28R_LATERAL_OFFSET_M, KSFO_TAXIWAY_C_WIDTH_M,
    MAX_ABS_GEOID_UNDULATION_M, MAX_LEVER_ARM_NORM_M, MAX_TRANSPORT_DELAY_MS, MIN_PROJECTIVE_W,
    R_BODY_CAM_FORWARD,
};

// ---- 1. DatumAlignmentGuard, EKF3 Latch & Geoid Math ----

#[test]
fn test_ksfo_geoid_roundtrip_and_bounds() {
    let h_hae = msl_to_wgs84_hae(KSFO_28L_THR_NAVD88_MSL_M, KSFO_28L_GEOID18_UNDULATION_M).unwrap();
    assert!((h_hae - KSFO_28L_THR_WGS84_HAE_M).abs() < 1e-12);
    let h_msl = wgs84_hae_to_msl(h_hae, KSFO_28L_GEOID18_UNDULATION_M).unwrap();
    assert!((h_msl - KSFO_28L_THR_NAVD88_MSL_M).abs() < 1e-12);

    assert!(validate_geoid_undulation_m(MAX_ABS_GEOID_UNDULATION_M).is_ok());
    assert!(validate_geoid_undulation_m(-MAX_ABS_GEOID_UNDULATION_M).is_ok());
    assert_eq!(
        validate_geoid_undulation_m(110.001),
        Err(DatumError::GeoidUndulationOutOfRange)
    );
    assert_eq!(
        validate_geoid_undulation_m(f64::NAN),
        Err(DatumError::NonFiniteInput)
    );
    assert_eq!(
        validate_geoid_undulation_m(f64::INFINITY),
        Err(DatumError::NonFiniteInput)
    );
}

#[test]
fn test_datum_guard_failure_mode_8_inhibit_and_allow() {
    // Missing geoid undulation inhibits fail-closed
    let guard_no_n = DatumAlignmentGuard::with_geoid(None).unwrap();
    let dec_missing = guard_no_n.evaluate_ekf3_switch(
        Some(KSFO_28L_THR_WGS84_HAE_M),
        KSFO_28L_THR_NAVD88_MSL_M,
        Some(VerticalDatum::Wgs84Hae),
        Some(VerticalDatum::MslEgm96),
        None,
        true,
    );
    assert!(!dec_missing.allowed);
    assert_eq!(
        dec_missing.reason_code,
        DatumReasonCode::DatumMismatchInhibited
    );

    // Raw unaligned mix (apply_geoid_conversion=false) catches ~32.63 m step
    let guard_ksfo = DatumAlignmentGuard::with_geoid(Some(KSFO_28L_GEOID18_UNDULATION_M)).unwrap();
    let dec_raw = guard_ksfo.evaluate_ekf3_switch(
        Some(KSFO_28L_THR_WGS84_HAE_M),
        KSFO_28L_THR_NAVD88_MSL_M,
        None,
        None,
        None,
        false,
    );
    assert!(!dec_raw.allowed);
    assert_eq!(dec_raw.reason_code, DatumReasonCode::DatumMismatchInhibited);
    assert!(
        (dec_raw.abs_vertical_innovation_m.unwrap() - KSFO_28L_GEOID18_UNDULATION_M.abs()).abs()
            < 1e-5
    );

    // Aligned switch at boundary: 3.00 m allowed, 3.01 m rejected
    let cruise_msl = 180.0;
    let cruise_hae = msl_to_wgs84_hae(cruise_msl, KSFO_28L_GEOID18_UNDULATION_M).unwrap();
    let dec_ok = guard_ksfo.evaluate_ekf3_switch(
        Some(cruise_hae + DEFAULT_MAX_PRE_SWITCH_VERT_INNOV_M),
        cruise_msl,
        None,
        None,
        None,
        true,
    );
    assert!(dec_ok.allowed);
    assert_eq!(dec_ok.reason_code, DatumReasonCode::Ok);
    assert!(dec_ok.datum_conversion_applied);

    let dec_over = guard_ksfo.evaluate_ekf3_switch(
        Some(cruise_hae + DEFAULT_MAX_PRE_SWITCH_VERT_INNOV_M + 0.01),
        cruise_msl,
        None,
        None,
        None,
        true,
    );
    assert!(!dec_over.allowed);
    assert_eq!(
        dec_over.reason_code,
        DatumReasonCode::PreSwitchVertInnovExceeded
    );
}

#[test]
fn test_datum_guard_rejects_nan_inf_and_enu_datum() {
    let guard = DatumAlignmentGuard::with_geoid(Some(KSFO_28L_GEOID18_UNDULATION_M)).unwrap();
    assert_eq!(
        guard
            .evaluate_ekf3_switch(Some(f64::NAN), 180.0, None, None, None, true)
            .reason_code,
        DatumReasonCode::DatumMismatchInhibited
    );
    assert_eq!(
        guard
            .evaluate_ekf3_switch(Some(147.0), f64::INFINITY, None, None, None, true)
            .reason_code,
        DatumReasonCode::DatumMismatchInhibited
    );
    assert_eq!(
        guard
            .evaluate_ekf3_switch(
                Some(180.0),
                180.0,
                Some(VerticalDatum::parse("ENU_UP")),
                None,
                None,
                true
            )
            .reason_code,
        DatumReasonCode::DatumMismatchInhibited
    );
    assert_eq!(
        DatumAlignmentGuard::new(None, 3.0, VerticalDatum::MslEgm96, VerticalDatum::Unsupported),
        Err(DatumError::UnsupportedDatum)
    );
}

#[test]
fn test_datum_gated_controller_honors_latched_ekf3_2_without_overwrite() {
    let guard = DatumAlignmentGuard::with_geoid(Some(KSFO_28L_GEOID18_UNDULATION_M)).unwrap();
    let latch = Ekf3SourceSwitchLatch::default_latch();
    let mut ctrl = DatumGatedEkf3Controller::new(guard, latch);

    let cruise_msl = 180.0;
    let cruise_hae = msl_to_wgs84_hae(cruise_msl, KSFO_28L_GEOID18_UNDULATION_M).unwrap();

    // 1. Transition EKF3: 1 -> 2 gated once and allowed
    let (st1, dec1) = ctrl
        .step(
            1.0,
            true,
            true,
            Some(cruise_hae + 0.25),
            cruise_msl,
            None,
            None,
            None,
            true,
        )
        .unwrap();
    assert_eq!(st1.active_source, EKF3_SOURCE_VISION_OPTICAL);
    assert_eq!(st1.mav_cmd_id, Some(ARDUPILOT_MAV_CMD_SET_EKF_SOURCE_SET));
    assert_eq!(st1.commanded_source, Some(EKF3_SOURCE_VISION_OPTICAL));
    assert!(dec1.unwrap().allowed);
    assert_eq!(ctrl.gate_evaluations(), 1);

    // 2. DAA climbs (+8 m, +15 m, +25 m MSL) while EKF3=2 already latched MUST NOT overwrite decision!
    for (idx, climb_msl) in [188.0, 195.0, 205.0].iter().enumerate() {
        let (st_c, dec_c) = ctrl
            .step(
                1.2 + (idx as f64) * 0.2,
                true,
                true,
                Some(cruise_hae + 0.25),
                *climb_msl,
                None,
                None,
                None,
                true,
            )
            .unwrap();
        assert_eq!(st_c.active_source, EKF3_SOURCE_VISION_OPTICAL);
        assert_eq!(dec_c.unwrap().reason_code, DatumReasonCode::Ok);
    }
    assert_eq!(ctrl.gate_evaluations(), 1);
    assert_eq!(ctrl.inhibited_switches(), 0);

    // 3. Clear spoof & verify >= 2.0 s dwell reversion 2 -> 1
    let (st_early, _) = ctrl
        .step(2.0, true, false, Some(cruise_hae + 0.25), 205.0, None, None, None, true)
        .unwrap();
    assert_eq!(st_early.active_source, EKF3_SOURCE_VISION_OPTICAL);
    let (st_mid, _) = ctrl
        .step(3.5, true, false, Some(cruise_hae + 0.25), 205.0, None, None, None, true)
        .unwrap();
    assert_eq!(st_mid.active_source, EKF3_SOURCE_VISION_OPTICAL);
    let (st_rev, _) = ctrl
        .step(4.1, true, false, Some(cruise_hae + 0.25), 205.0, None, None, None, true)
        .unwrap();
    assert_eq!(st_rev.active_source, EKF3_SOURCE_GNSS);
    assert_eq!(st_rev.commanded_source, Some(EKF3_SOURCE_GNSS));
    assert_eq!(ctrl.gate_evaluations(), 1);

    // 4. New spoof attempt from EKF3=1 with stale 180 m visual alt vs 205 m baro MUST inhibit!
    let (st_inh, dec_inh) = ctrl
        .step(4.3, true, true, Some(cruise_hae + 0.25), 205.0, None, None, None, true)
        .unwrap();
    assert_eq!(st_inh.active_source, EKF3_SOURCE_GNSS);
    assert_eq!(st_inh.mav_cmd_id, None);
    assert!(!dec_inh.unwrap().allowed);
    assert_eq!(
        dec_inh.unwrap().reason_code,
        DatumReasonCode::PreSwitchVertInnovExceeded
    );
    assert_eq!(ctrl.gate_evaluations(), 2);
    assert_eq!(ctrl.inhibited_switches(), 1);
}

#[test]
fn test_ekf3_latch_rejects_non_monotonic_and_short_dwell() {
    assert_eq!(
        Ekf3SourceSwitchLatch::new(1.5),
        Err(DatumError::RevertDwellTooShort)
    );
    let mut latch = Ekf3SourceSwitchLatch::default_latch();
    latch.step(10.0, true, false).unwrap();
    assert_eq!(
        latch.step(9.99, true, false),
        Err(DatumError::NonMonotonicTimestamp)
    );
    assert_eq!(
        latch.step(f64::NAN, true, false),
        Err(DatumError::NonFiniteInput)
    );
}

// ---- 2. BaroThermalDriftGuard ----

#[test]
fn test_baro_thermal_drift_10min_zero_false_alarms_and_rate_bound() {
    let mut guard = BaroThermalDriftGuard::with_defaults();
    let true_down = -180.0;
    let drift_rate = 0.012; // 0.012 m/s over 600 s = 7.2 m total thermal drift

    let mut max_rate = 0.0_f64;
    let mut final_resid = 0.0_f64;
    for sec in 1..=600 {
        let raw_baro = true_down + drift_rate * (sec as f64);
        let res = guard
            .step(raw_baro, Some(true_down), 1.0, true, false, false, 0.2)
            .unwrap();
        assert!(!res.frozen, "unexpected freeze at t={sec}s");
        assert_eq!(res.freeze_reason, BaroFreezeReason::None);
        max_rate = max_rate.max(res.bias_rate_mps.abs());
        assert!(res.bias_down_m.abs() <= DEFAULT_MAX_ABS_BARO_BIAS_M + 1e-12);
        final_resid = res.residual_down_m.unwrap().abs();
    }
    assert!(max_rate <= DEFAULT_MAX_BARO_BIAS_RATE_MPS + 1e-12);
    // Steady-state lag on 0.012 m/s ramp with tau=40+15s is ~0.66 m (well below spoof thresholds)
    assert!(final_resid < 1.0, "final residual too large: {final_resid}");
}

#[test]
fn test_baro_thermal_drift_freezes_on_spoof_step_cusum_and_nan() {
    let mut guard = BaroThermalDriftGuard::with_defaults();
    guard.reset(1.5).unwrap();

    // Non-finite baro -> pass-through + freeze
    let r_nan = guard
        .step(f64::NAN, Some(-100.0), 1.0, true, false, false, 0.0)
        .unwrap();
    assert!(r_nan.frozen);
    assert_eq!(r_nan.freeze_reason, BaroFreezeReason::NonFiniteBaro);
    assert!(r_nan.corrected_baro_down_m.is_nan());
    assert_eq!(r_nan.bias_down_m, 1.5);

    // Spoof alarm freeze
    let r_sp = guard
        .step(-98.0, Some(-100.0), 1.0, true, true, false, 0.0)
        .unwrap();
    assert!(r_sp.frozen);
    assert_eq!(r_sp.freeze_reason, BaroFreezeReason::SpoofAlarmActive);
    assert_eq!(r_sp.bias_down_m, 1.5);

    // Elevated vertical CUSUM freeze
    let r_cu = guard
        .step(-98.0, Some(-100.0), 1.0, true, false, false, 5.0)
        .unwrap();
    assert!(r_cu.frozen);
    assert_eq!(r_cu.freeze_reason, BaroFreezeReason::VerticalCusumElevated);

    // Sudden 15 m vertical step freeze
    let r_step = guard
        .step(-83.0, Some(-100.0), 1.0, true, false, false, 0.0)
        .unwrap();
    assert!(r_step.frozen);
    assert_eq!(
        r_step.freeze_reason,
        BaroFreezeReason::LargeVerticalInnovationStep
    );

    // Invalid dt rejected
    assert_eq!(
        guard.step(-100.0, Some(-100.0), 0.0, true, false, false, 0.0),
        Err(DatumError::InvalidPositiveParameter)
    );
    // Out-of-bounds config rejected
    let bad_cfg = BaroDriftConfig {
        max_bias_rate_mps: 0.05,
        ..BaroDriftConfig::default()
    };
    assert_eq!(
        BaroThermalDriftGuard::new(bad_cfg),
        Err(DatumError::InvalidBaroConfig)
    );
}

// ---- 3. compensate_visual_pose_ned ----

#[test]
fn test_compensate_visual_pose_ned_exact_and_adversarial() {
    // 90 deg yaw (facing East): body +X (Forward) maps to NED +E
    let res = compensate_visual_pose_ned(
        [100.0, 200.0, -50.0],
        [0.0, 20.0, 0.0],
        0.0,
        0.0,
        core::f64::consts::FRAC_PI_2,
        [1.0, 0.0, 0.0],
        100.0,
    )
    .unwrap();
    assert!((res.lever_arm_ned_m[0]).abs() < 1e-12);
    assert!((res.lever_arm_ned_m[1] - 1.0).abs() < 1e-12);
    assert!((res.p_cg_at_capture_ned_m[1] - 199.0).abs() < 1e-12);
    assert!((res.delay_shift_ned_m[1] - 2.0).abs() < 1e-12);
    assert!((res.p_cg_ned_m[1] - 201.0).abs() < 1e-12);

    // Zero omega collapses identically to compensate_visual_pose_ned
    let res_r0 = compensate_visual_pose_ned_with_rates(
        [100.0, 200.0, -50.0],
        [0.0, 20.0, 0.0],
        0.0,
        0.0,
        core::f64::consts::FRAC_PI_2,
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        100.0,
    )
    .unwrap();
    assert_eq!(res, res_r0);

    // Non-zero angular velocity shifts capture lever-arm on SO(3) while preserving exact norm
    let res_rot = compensate_visual_pose_ned_with_rates(
        [100.0, 200.0, -50.0],
        [25.0, 0.0, 0.0],
        0.1,
        -0.05,
        0.4,
        [0.5, -0.2, 0.3],
        [0.8, 0.2, -0.1],
        120.0,
    )
    .unwrap();
    let la_ned_norm = (res_rot.lever_arm_ned_m[0].powi(2)
        + res_rot.lever_arm_ned_m[1].powi(2)
        + res_rot.lever_arm_ned_m[2].powi(2))
    .sqrt();
    assert!((la_ned_norm - res_rot.lever_arm_norm_m).abs() < 1e-12);

    // Adversarial rejections
    assert_eq!(
        compensate_visual_pose_ned([0.0; 3], [0.0; 3], 0.0, 0.0, 0.0, [MAX_LEVER_ARM_NORM_M + 0.1, 0.0, 0.0], 10.0),
        Err(DatumError::LeverArmExceedsLimit)
    );
    assert_eq!(
        compensate_visual_pose_ned([0.0; 3], [0.0; 3], 0.0, 0.0, 0.0, [0.0; 3], MAX_TRANSPORT_DELAY_MS + 1.0),
        Err(DatumError::TransportDelayOutOfBounds)
    );
    assert_eq!(
        compensate_visual_pose_ned([0.0; 3], [0.0; 3], 0.0, 0.0, 0.0, [0.0; 3], -0.1),
        Err(DatumError::TransportDelayOutOfBounds)
    );
    assert_eq!(
        compensate_visual_pose_ned([f64::NAN, 0.0, 0.0], [0.0; 3], 0.0, 0.0, 0.0, [0.0; 3], 0.0),
        Err(DatumError::NonFiniteInput)
    );
}

// ---- 4. Oblique Rectification ----

#[test]
fn test_rectify_singular_k_cam_and_horizon_singularity_guards() {
    let k_singular: Mat3 = [[0.0, 0.0, 128.0], [0.0, 180.0, 128.0], [0.0, 0.0, 1.0]];
    assert_eq!(
        invert_3x3_checked(&k_singular),
        Err(RectifyError::SingularIntrinsicMatrix)
    );
    assert_eq!(
        compute_oblique_homography_ned(&k_singular, 0.1, 0.2, None, None),
        Err(RectifyError::SingularIntrinsicMatrix)
    );

    // w <= 1e-6 (negative w and tiny positive w) MUST fail closed
    let h_neg_w: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -0.25]];
    assert!(matches!(
        apply_homography_point(&h_neg_w, [100.0, 100.0], MIN_PROJECTIVE_W),
        Err(RectifyError::BehindCameraOrHorizon { .. })
    ));

    let h_tiny_w: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 5e-7]];
    assert!(matches!(
        apply_homography_point(&h_tiny_w, [100.0, 100.0], MIN_PROJECTIVE_W),
        Err(RectifyError::BehindCameraOrHorizon { .. })
    ));

    // NaN attitude rejected
    let k_ok: Mat3 = [[180.0, 0.0, 128.0], [0.0, 180.0, 128.0], [0.0, 0.0, 1.0]];
    assert_eq!(
        compute_horizon_rectification_homography(&k_ok, f64::NAN, 0.0, None, None),
        Err(RectifyError::NonFiniteInput)
    );
}

#[test]
fn test_rectify_roundtrip_and_depression_mask_oblique_60deg_and_forward() {
    let k_cam: Mat3 = [[180.0, 0.0, 128.0], [0.0, 180.0, 128.0], [0.0, 0.0, 1.0]];
    let roll = 12.0_f64.to_radians();
    let pitch = 45.0_f64.to_radians();

    // Roundtrip pixel rectification -> unrectification
    let uv = [140.0, 165.0];
    let rect = rectify_pixel(uv, &k_cam, roll, pitch, Some(&r_body_cam_nadir()), None, MIN_PROJECTIVE_W).unwrap();
    let back = unrectify_pixel(rect, &k_cam, roll, pitch, Some(&r_body_cam_nadir()), None, MIN_PROJECTIVE_W).unwrap();
    assert!((back[0] - uv[0]).abs() < 1e-11);
    assert!((back[1] - uv[1]).abs() < 1e-11);

    // Batch projection parity
    let pts = [[128.0, 128.0], [140.0, 165.0]];
    let mut out = [[0.0; 2]; 2];
    let hom = compute_horizon_rectification_homography(&k_cam, roll, pitch, Some(&r_body_cam_nadir()), None).unwrap();
    apply_homography_points(&hom.h_rect, &pts, &mut out, MIN_PROJECTIVE_W).unwrap();
    assert!((out[1][0] - rect[0]).abs() < 1e-14);
    assert!((out[1][1] - rect[1]).abs() < 1e-14);

    // Forward camera: upper half above horizon MUST be completely masked out!
    let mut mask = vec![false; 64 * 64];
    let k_small: Mat3 = [[45.0, 0.0, 32.0], [0.0, 45.0, 32.0], [0.0, 0.0, 1.0]];
    let stats = evaluate_rectify_grid_mask(
        &k_small,
        12.0_f64.to_radians(),
        (-10.0_f64).to_radians(),
        (64, 64),
        (64, 64),
        Some(&r_body_cam_forward()),
        None,
        DEFAULT_MIN_DEPRESSION_DEG,
        MIN_PROJECTIVE_W,
        Some(&mut mask),
    )
    .unwrap();
    assert!(stats.valid_fraction > 0.0 && stats.valid_fraction < 0.5);
    assert!(stats.actual_min_depression_deg >= DEFAULT_MIN_DEPRESSION_DEG - 1e-9);
    // Rows 0..32 (upper half above horizon) must all be false
    assert!(mask[..(32 * 64)].iter().all(|&v| !v));
}

// ---- 5. 4-DoF MAP-PnPL & 5 Hz Approach EKF ----

#[test]
fn test_wrap_angle_rad_matches_python_euclidean_modulo() {
    assert!((wrap_angle_rad(-4.0) - (2.0 * core::f64::consts::PI - 4.0)).abs() < 1e-15);
    assert!((wrap_angle_rad(4.0) - (4.0 - 2.0 * core::f64::consts::PI)).abs() < 1e-15);
    assert!((wrap_angle_rad(core::f64::consts::PI) - (-core::f64::consts::PI)).abs() < 1e-15);
    assert!((wrap_angle_rad(-core::f64::consts::PI) - (-core::f64::consts::PI)).abs() < 1e-15);
}

#[test]
fn test_pnpl_4dof_exact_recovery_and_tukey_gross_outlier_rejection() {
    let (pts_ned, kl_pairs) = build_ksfo_28l_reference_features(61.0, 3471.0, 297.7);
    let true_pos = [-465.0, 886.0, -54.0];
    let true_yaw = 297.7_f64.to_radians();
    let pitch = (-3.8_f64).to_radians();
    let roll = 1.5_f64.to_radians();

    let mut obs_uv = [[0.0_f64; 2]; 12];
    let mut z_buf = [0.0_f64; 12];
    project_runway_points_ned(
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
    .unwrap();
    let mut obs_kl = [[0.0_f64; 3]; 5];
    for (k, &(i0, i1)) in kl_pairs.iter().enumerate() {
        obs_kl[k] = compute_hesse_line_from_points(obs_uv[i0], obs_uv[i1]);
    }
    let obs_cov = [[[1.0, 0.2], [0.2, 1.5]]; 12];
    let cfg = PnplConfig::new(
        pitch,
        roll,
        [true_pos[0] + 15.0, true_pos[1] - 12.0, true_pos[2] + 4.0],
        true_yaw + 0.03,
        920.0,
        920.0,
        640.0,
        360.0,
    );

    // 1. Clean exact recovery
    let sol = solve_pnpl_4dof(&pts_ned, &obs_uv, &obs_cov, &cfg, &kl_pairs, &obs_kl, None).unwrap();
    assert!(sol.converged);
    assert!(sol.rms_reproj_px < 1e-6);
    for i in 0..3 {
        assert!((sol.pos_ned_m[i] - true_pos[i]).abs() < 1e-3);
    }
    assert!(wrap_angle_rad(sol.yaw_rad - true_yaw).abs() < 1e-6);

    // 2. Inject gross 80 px outlier on keypoint 4 -> Phase-2 Tukey redescending polish rejects it
    let mut obs_uv_fault = obs_uv;
    obs_uv_fault[4][0] += 80.0;
    obs_uv_fault[4][1] -= 65.0;
    let sol_rob =
        solve_pnpl_4dof(&pts_ned, &obs_uv_fault, &obs_cov, &cfg, &kl_pairs, &obs_kl, None).unwrap();
    for i in 0..3 {
        assert!(
            (sol_rob.pos_ned_m[i] - true_pos[i]).abs() < 0.05,
            "gross outlier hijacked pose axis {i}: got {} vs {}",
            sol_rob.pos_ned_m[i],
            true_pos[i]
        );
    }

    // 3. Non-PSD and NaN keypoint covariance is guarded without producing NaN solution
    let mut obs_cov_bad = obs_cov;
    obs_cov_bad[0] = [[-5.0, 10.0], [10.0, -3.0]];
    obs_cov_bad[1] = [[f64::NAN, 0.0], [0.0, 1.0]];
    let sol_bad_cov =
        solve_pnpl_4dof(&pts_ned, &obs_uv, &obs_cov_bad, &cfg, &kl_pairs, &obs_kl, None).unwrap();
    assert!(sol_bad_cov.pos_ned_m.iter().all(|v| v.is_finite()));
    assert!(sol_bad_cov.cov_4x4.iter().all(|r| r.iter().all(|v| v.is_finite())));
}

#[test]
fn test_pnpl_adversarial_errors() {
    let (pts_ned, _) = build_ksfo_28l_reference_features(61.0, 3471.0, 297.7);
    let obs_uv = [[640.0, 360.0]; 12];
    let obs_cov = [[[1.0, 0.0], [0.0, 1.0]]; 12];
    let mut cfg = PnplConfig::new(0.0, 0.0, [0.0, 0.0, -50.0], 0.0, 900.0, 900.0, 640.0, 360.0);
    cfg.pitch_rad = f64::NAN;
    assert_eq!(
        solve_pnpl_4dof(&pts_ned, &obs_uv, &obs_cov, &cfg, &[], &[], None),
        Err(PnplEkfError::NonFiniteInput)
    );
    cfg.pitch_rad = 0.0;
    assert_eq!(
        solve_pnpl_4dof(&pts_ned, &obs_uv[..10], &obs_cov, &cfg, &[], &[], None),
        Err(PnplEkfError::DimensionMismatch)
    );
}

#[test]
fn test_approach_ekf_5hz_guards_gating_joseph_psd_and_hpl_vpl() {
    let mut ekf = ApproachEkf5Hz::with_default_stds([-465.0, 886.0, -54.0], [28.0, -53.0, 2.8], -1.087).unwrap();

    // Strict dt > 0 and finite guards
    assert_eq!(
        ekf.predict([0.0; 3], 0.0, 0.0, 0.25, 0.005),
        Err(PnplEkfError::InvalidTimeOrNoise)
    );
    assert_eq!(
        ekf.predict([0.0; 3], 0.0, -0.2, 0.25, 0.005),
        Err(PnplEkfError::InvalidTimeOrNoise)
    );
    assert_eq!(
        ekf.predict([f64::NAN, 0.0, 0.0], 0.0, 0.2, 0.25, 0.005),
        Err(PnplEkfError::InvalidTimeOrNoise)
    );
    assert_eq!(
        ekf.predict([0.0; 3], 0.0, 0.2, -0.1, 0.005),
        Err(PnplEkfError::InvalidTimeOrNoise)
    );

    // Nominal predict + accepted update
    ekf.predict([0.0, 0.0, 0.0], 0.0, 0.2, 0.25, 0.005).unwrap();
    let r_ok = [
        [2.0, 0.1, 0.0, 0.0],
        [0.1, 2.0, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.0],
        [0.0, 0.0, 0.0, 1e-4],
    ];
    let pred_pos = ekf.pos_ned_m();
    let upd_ok = ekf.update_pnpl(
        [pred_pos[0] + 0.5, pred_pos[1] - 0.3, pred_pos[2] + 0.1],
        ekf.yaw_rad() + 0.002,
        &r_ok,
        ApproachEkf5Hz::DEFAULT_GATE_CHI2,
    );
    assert!(upd_ok.accepted);
    assert!(upd_ok.mahalanobis_sq >= 0.0 && upd_ok.mahalanobis_sq <= ApproachEkf5Hz::DEFAULT_GATE_CHI2);

    // Covariance remains strictly symmetric & positive diagonal
    let p = ekf.cov_11x11();
    for i in 0..11 {
        assert!(p[i][i] > 0.0 && p[i][i].is_finite());
        for j in 0..11 {
            assert!((p[i][j] - p[j][i]).abs() < 1e-14);
        }
    }

    // Gross measurement jump rejected by Mahalanobis gate
    let state_before = *ekf.state();
    let upd_rej = ekf.update_pnpl(
        [pred_pos[0] + 500.0, pred_pos[1], pred_pos[2]],
        ekf.yaw_rad(),
        &r_ok,
        ApproachEkf5Hz::DEFAULT_GATE_CHI2,
    );
    assert!(!upd_rej.accepted);
    assert!(upd_rej.mahalanobis_sq > ApproachEkf5Hz::DEFAULT_GATE_CHI2);
    assert_eq!(*ekf.state(), state_before);

    // Non-PSD R matrix rejected fail-closed
    let mut r_bad = r_ok;
    r_bad[0][0] = -2.0;
    let upd_non_psd = ekf.update_pnpl(pred_pos, ekf.yaw_rad(), &r_bad, ApproachEkf5Hz::DEFAULT_GATE_CHI2);
    assert!(!upd_non_psd.accepted);
    assert!(upd_non_psd.mahalanobis_sq.is_infinite());

    // NaN measurement rejected fail-closed
    let upd_nan = ekf.update_pnpl(
        [f64::NAN, pred_pos[1], pred_pos[2]],
        ekf.yaw_rad(),
        &r_ok,
        ApproachEkf5Hz::DEFAULT_GATE_CHI2,
    );
    assert!(!upd_nan.accepted);

    // HPL/VPL computation + NaN fail-closed
    let j_dummy = [[0.2, 0.0, 0.0, 0.0], [0.0, 0.2, 0.0, 0.0], [0.0, 0.0, 0.5, 0.0]];
    let pl = ekf.compute_hpl_vpl(&j_dummy, 800.0, 4.0e-4);
    assert!(pl.v_hpl_m.is_finite() && pl.v_hpl_m > 0.0);
    assert!(pl.v_vpl_m.is_finite() && pl.v_vpl_m > 0.0);
    let pl_nan = compute_hybrid_conformal_raim_pl(
        &j_dummy,
        &ekf.cov_4x4(),
        f64::NAN,
        4.0e-4,
        5.33,
        5.33,
        CAT1_HAL_M,
        CAT1_VAL_M,
    );
    assert!(!pl_nan.hpl_within_limit && !pl_nan.vpl_within_limit);
    assert!(pl_nan.v_hpl_m.is_infinite());
}

#[test]
fn test_runway_association_and_mandatory_go_around_latch() {
    let nom = check_runway_association(KSFO_28L_WIDTH_M, 4.0, KSFO_28L_WIDTH_M, 0.12, 35.0);
    assert!(nom.accepted);
    assert_eq!(nom.reason, RunwayAssociationReason::AssociatedNominal);

    let taxi = check_runway_association(KSFO_TAXIWAY_C_WIDTH_M, 2.0, KSFO_28L_WIDTH_M, 0.12, 35.0);
    assert!(!taxi.accepted);
    assert_eq!(taxi.reason, RunwayAssociationReason::TaxiwayOrWidthMismatch);

    let par = check_runway_association(KSFO_28L_WIDTH_M, KSFO_28R_LATERAL_OFFSET_M, KSFO_28L_WIDTH_M, 0.12, 35.0);
    assert!(!par.accepted);
    assert_eq!(par.reason, RunwayAssociationReason::ParallelRunwayLateralMismatch);

    let mut latch = MandatoryGoAroundLatch::default();
    assert!(!latch.step(true, 5.0, 15.0, true, false));
    // NaN VPL triggers latch; ack_reset ignored while approach_active == true
    assert!(latch.step(true, f64::NAN, 15.0, true, false));
    assert!(latch.step(true, 4.0, 12.0, true, true));
    // Only cleared when approach_active == false AND ack_reset == true
    assert!(!latch.step(false, 4.0, 12.0, true, true));
}

// ---- 6. Adaptive Horizon Tiling ----

#[test]
fn test_horizon_tiling_zero_edge_drop_1080p_2448_720_and_small() {
    // 1920x1080 -> 4x1 tiles covering [0, 1920] with 0 dropped edge pixels
    let t1080 = compute_horizon_tiles(1920, 1080, (640, 640), None, 0.10, None, true).unwrap();
    assert_eq!(t1080.len(), 4);
    assert_eq!(t1080[0].x0, 0);
    assert_eq!(t1080[t1080.len() - 1].x1, 1920);
    for t in t1080.as_slice() {
        assert_eq!(t.crop_w(), 640);
        assert_eq!(t.crop_h(), 640);
        assert_eq!(t.scale_x, 1.0);
        assert_eq!(t.scale_y, 1.0);
    }

    // 2448x2048 -> 5x1 tiles covering [0, 2448]
    let t2448 = compute_horizon_tiles(2448, 2048, (640, 640), None, 0.10, None, true).unwrap();
    assert_eq!(t2448.len(), 5);
    assert_eq!(t2448[0].x0, 0);
    assert_eq!(t2448[t2448.len() - 1].x1, 2448);

    // 720x540 -> 2x1 tiles covering [0, 720] with exact vertical scale 640/540
    let t720 = compute_horizon_tiles(720, 540, (640, 640), None, 0.10, None, true).unwrap();
    assert_eq!(t720.len(), 2);
    assert_eq!(t720[0].x0, 0);
    assert_eq!(t720[1].x1, 720);
    assert_eq!(t720[0].y0, 0);
    assert_eq!(t720[0].y1, 540);
    assert!((t720[0].scale_y - (640.0 / 540.0)).abs() < 1e-15);

    // Small frame 320x240 -> 1 tile with exact upscaling factors
    let t320 = compute_horizon_tiles(320, 240, (640, 640), None, 0.10, Some(f64::NAN), true).unwrap();
    assert_eq!(t320.len(), 1);
    assert_eq!(t320[0].x0, 0);
    assert_eq!(t320[0].x1, 320);
    assert!((t320[0].scale_x - 2.0).abs() < 1e-15);
}

#[test]
fn test_horizon_tiling_reproject_nms_and_adversarial() {
    assert_eq!(
        compute_horizon_tiles(0, 1080, (640, 640), None, 0.10, None, true),
        Err(HorizonTilingError::InvalidDimensions)
    );
    assert_eq!(
        compute_horizon_tiles(1920, 1080, (640, 640), None, f64::NAN, None, true),
        Err(HorizonTilingError::NonFiniteOverlap)
    );

    let plan = compute_horizon_tiles(1920, 1080, (640, 640), None, 0.10, None, true).unwrap();
    // Same physical target detected on seam of tile 0 (x0=0) and tile 1 (x0=427)
    let d0 = TileDetection::new(500.0, 320.0, 0.91);
    let d1 = TileDetection::new(75.0, 321.0, 0.85); // 427 + 75 = 502 (dist ~2.2 px <= 12 px)
    let d2 = TileDetection::new(300.0, 310.0, 0.78); // far target in tile 2
    let p0 = reproject_tile_detection(&d0, &plan[0]);
    assert_eq!(p0.u_px, 500.0);
    assert_eq!(p0.v_px, (plan[0].y0 as f64) + 320.0);

    let per_tile: [&[TileDetection]; 4] = [&[d0], &[d1], &[d2], &[]];
    let merged = merge_tile_detections(&per_tile, plan.as_slice(), 12.0, 0.35, 64).unwrap();
    assert_eq!(merged.len(), 2);
    assert!((merged[0].score - 0.91).abs() < 1e-15);
    assert!((merged[1].score - 0.78).abs() < 1e-15);
}

// ---- 7. Additional Adversarial, Singularity & Edge-Case Tests (>= 25 total) ----

#[test]
fn test_datum_guard_baro_hae_and_both_hae_conversion_paths() {
    let guard = DatumAlignmentGuard::with_geoid(Some(KSFO_28L_GEOID18_UNDULATION_M)).unwrap();
    let msl = 150.0;
    let hae = msl_to_wgs84_hae(msl, KSFO_28L_GEOID18_UNDULATION_M).unwrap();

    // visual=MSL, baro=WGS84_HAE with conversion enabled -> allowed
    let dec1 = guard.evaluate_ekf3_switch(
        Some(msl + 0.5),
        hae,
        Some(VerticalDatum::MslEgm96),
        Some(VerticalDatum::Wgs84Hae),
        None,
        true,
    );
    assert!(dec1.allowed);
    assert!(dec1.datum_conversion_applied);
    assert!((dec1.vertical_innovation_m.unwrap() - 0.5).abs() < 1e-6);

    // visual=MSL, baro=WGS84_HAE with conversion disabled -> inhibited fail-closed
    let dec2 = guard.evaluate_ekf3_switch(
        Some(msl + 0.5),
        hae,
        Some(VerticalDatum::MslEgm96),
        Some(VerticalDatum::Wgs84Hae),
        None,
        false,
    );
    assert!(!dec2.allowed);
    assert_eq!(dec2.reason_code, DatumReasonCode::DatumMismatchInhibited);

    // Both WGS84_HAE with geoid conversion -> converts both to MSL and checks innovation
    let dec3 = guard.evaluate_ekf3_switch(
        Some(hae + 1.0),
        hae,
        Some(VerticalDatum::Wgs84Hae),
        Some(VerticalDatum::Wgs84Hae),
        None,
        true,
    );
    assert!(dec3.allowed);
    assert!(dec3.datum_conversion_applied);
    assert!((dec3.z_visual_msl_m.unwrap() - (msl + 1.0)).abs() < 1e-6);

    // None visual altitude fails closed even when baro is healthy
    let dec4 = guard.evaluate_ekf3_switch(None, msl, None, None, None, true);
    assert!(!dec4.allowed);
    assert_eq!(dec4.reason_code, DatumReasonCode::DatumMismatchInhibited);
    assert_eq!(dec4.z_baro_msl_m, Some(msl));
    assert_eq!(dec4.ned_down_baro_msl_m, Some(-msl));
}

#[test]
fn test_baro_drift_saturation_clamp_and_gnss_unhealthy_freeze() {
    let mut guard = BaroThermalDriftGuard::with_defaults();
    guard.reset(11.9).unwrap();

    // Positive residual pushes bias against +12.0 m hard clamp
    for _ in 0..30 {
        let res = guard
            .step(-100.0 + 17.0, Some(-100.0), 1.0, true, false, false, 0.0)
            .unwrap();
        assert!(res.bias_down_m <= DEFAULT_MAX_ABS_BARO_BIAS_M + 1e-12);
        assert!(res.bias_rate_mps.abs() <= DEFAULT_MAX_BARO_BIAS_RATE_MPS + 1e-12);
    }
    assert!((guard.bias_down_m() - DEFAULT_MAX_ABS_BARO_BIAS_M).abs() < 1e-9);

    // Unhealthy GNSS freezes immediately
    let r_unh = guard
        .step(-100.0, Some(-100.0), 1.0, false, false, false, 0.0)
        .unwrap();
    assert!(r_unh.frozen);
    assert_eq!(r_unh.freeze_reason, BaroFreezeReason::GnssUnhealthy);

    // Missing GNSS down freezes immediately
    let r_none = guard
        .step(-100.0, None, 1.0, true, false, false, 0.0)
        .unwrap();
    assert!(r_none.frozen);
    assert_eq!(r_none.freeze_reason, BaroFreezeReason::GnssDownUnavailable);
    assert_eq!(r_none.residual_down_m, None);

    // Vertical spoof alarm freezes immediately
    let r_vsp = guard
        .step(-100.0, Some(-100.0), 1.0, true, false, true, 0.0)
        .unwrap();
    assert!(r_vsp.frozen);
    assert_eq!(r_vsp.freeze_reason, BaroFreezeReason::VerticalSpoofAlarmActive);

    // Reset beyond max_abs_bias_m rejected
    assert_eq!(guard.reset(12.5), Err(DatumError::InitBiasExceedsLimit));
}

#[test]
fn test_rectify_yaw_invariance_and_oblique_60deg_zero_sky_wrap() {
    let k_cam: Mat3 = [[180.0, 0.0, 128.0], [0.0, 180.0, 128.0], [0.0, 0.0, 1.0]];
    let rbc = r_body_cam_nadir();
    let hom = compute_horizon_rectification_homography(
        &k_cam,
        0.0,
        60.0_f64.to_radians(),
        Some(&rbc),
        None,
    )
    .unwrap();

    // H_rect @ H_inv == I_3 to machine precision
    for i in 0..3 {
        for j in 0..3 {
            let mut dot = 0.0;
            for k in 0..3 {
                dot += hom.h_rect[i][k] * hom.h_inv[k][j];
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((dot - expected).abs() < 1e-12);
        }
    }

    // 60 deg oblique grid mask must reject behind-camera/horizon pixels & enforce >= 15 deg depression
    let stats = evaluate_rectify_grid_mask(
        &k_cam,
        0.0,
        60.0_f64.to_radians(),
        (256, 256),
        (256, 256),
        Some(&rbc),
        None,
        DEFAULT_MIN_DEPRESSION_DEG,
        MIN_PROJECTIVE_W,
        None,
    )
    .unwrap();
    assert!(stats.valid_fraction > 0.0 && stats.valid_fraction < 1.0);
    assert!(stats.actual_min_depression_deg >= DEFAULT_MIN_DEPRESSION_DEG - 1e-9);

    // Adversarial invalid parameters
    assert_eq!(
        evaluate_rectify_grid_mask(
            &k_cam,
            0.0,
            0.0,
            (256, 256),
            (256, 256),
            None,
            None,
            95.0,
            MIN_PROJECTIVE_W,
            None
        ),
        Err(RectifyError::InvalidMinDepression)
    );
    assert_eq!(
        evaluate_rectify_grid_mask(
            &k_cam,
            0.0,
            0.0,
            (0, 256),
            (256, 256),
            None,
            None,
            15.0,
            MIN_PROJECTIVE_W,
            None
        ),
        Err(RectifyError::InvalidDimensions)
    );
    assert_eq!(
        apply_homography_point(&hom.h_rect, [128.0, 128.0], 0.0),
        Err(RectifyError::InvalidMinW)
    );
}

#[test]
fn test_pnpl_with_prior_per_keyline_sigmas_and_wls_mode() {
    let (pts_ned, kl_pairs) = build_ksfo_28l_reference_features(61.0, 3471.0, 297.7);
    let true_pos = [-900.0, 1715.0, -95.0];
    let true_yaw = 297.7_f64.to_radians();
    let pitch = (-3.8_f64).to_radians();
    let roll = (-3.0_f64).to_radians();

    let mut obs_uv = [[0.0_f64; 2]; 12];
    let mut z_buf = [0.0_f64; 12];
    project_runway_points_ned(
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
    .unwrap();
    let mut obs_kl = [[0.0_f64; 3]; 5];
    for (k, &(i0, i1)) in kl_pairs.iter().enumerate() {
        obs_kl[k] = compute_hesse_line_from_points(obs_uv[i0], obs_uv[i1]);
    }
    let obs_cov = [[[1.5, -0.25], [-0.25, 1.2]]; 12];
    let per_kl_sigmas = [1.0, 1.2, 0.8, f64::NAN, 2.0]; // NaN falls back to default sigma

    let mut cfg = PnplConfig::new(
        pitch,
        roll,
        [true_pos[0] + 20.0, true_pos[1] - 15.0, true_pos[2] + 5.0],
        true_yaw - 0.02,
        920.0,
        920.0,
        640.0,
        360.0,
    );
    cfg.prior_pos_ned = Some(true_pos);
    cfg.prior_yaw_rad = Some(true_yaw);
    cfg.huber_delta_sigma = 0.0; // Non-robust pure quadratic WLS mode

    let sol = solve_pnpl_4dof(
        &pts_ned,
        &obs_uv,
        &obs_cov,
        &cfg,
        &kl_pairs,
        &obs_kl,
        Some(&per_kl_sigmas),
    )
    .unwrap();
    assert!(sol.converged);
    assert_eq!(sol.obs_len, 34); // 2 * (12 + 5)
    assert_eq!(sol.dof, 30);
    for i in 0..3 {
        assert!((sol.pos_ned_m[i] - true_pos[i]).abs() < 1e-3);
    }
    assert!(wrap_angle_rad(sol.yaw_rad - true_yaw).abs() < 1e-6);
}

#[test]
fn test_pnpl_keyline_bounds_and_invalid_prior_rejected() {
    let (pts_ned, _) = build_ksfo_28l_reference_features(61.0, 3471.0, 297.7);
    let obs_uv = [[640.0, 360.0]; 12];
    let obs_cov = [[[1.0, 0.0], [0.0, 1.0]]; 12];
    let mut cfg = PnplConfig::new(0.0, 0.0, [0.0, 0.0, -50.0], 0.0, 900.0, 900.0, 640.0, 360.0);

    // Out-of-bounds keyline index rejected
    assert_eq!(
        solve_pnpl_4dof(&pts_ned, &obs_uv, &obs_cov, &cfg, &[(0, 99)], &[[1.0, 1.0, 0.0]], None),
        Err(PnplEkfError::KeylineIndexOutOfBounds)
    );
    // Too-short keyline_sigmas_px rejected
    assert_eq!(
        solve_pnpl_4dof(
            &pts_ned,
            &obs_uv,
            &obs_cov,
            &cfg,
            &[(0, 1), (1, 2)],
            &[[1.0, 1.0, 0.0], [2.0, 0.0, 1.0]],
            Some(&[1.0]),
        ),
        Err(PnplEkfError::KeylineSigmasTooShort)
    );
    // Zero prior std rejected when prior active
    cfg.prior_pos_ned = Some([0.0, 0.0, -50.0]);
    cfg.prior_std_4 = [0.0, 500.0, 200.0, 0.5];
    assert_eq!(
        solve_pnpl_4dof(&pts_ned, &obs_uv, &obs_cov, &cfg, &[], &[], None),
        Err(PnplEkfError::InvalidPriorStd)
    );
}

#[test]
fn test_ekf_yaw_wraparound_across_pi_boundary_and_zero_init_std_reject() {
    assert_eq!(
        ApproachEkf5Hz::new([0.0; 3], [0.0; 3], 0.0, 0.0, 1.0, 0.05),
        Err(PnplEkfError::InvalidInitialStd)
    );
    let mut ekf = ApproachEkf5Hz::with_default_stds(
        [0.0, 0.0, -60.0],
        [30.0, 0.0, 0.0],
        core::f64::consts::PI - 0.01,
    )
    .unwrap();
    // Positive yaw rate pushes yaw across +pi into -pi cleanly
    ekf.predict([0.0; 3], 0.2, 0.2, 0.1, 0.005).unwrap();
    assert!(ekf.yaw_rad() < 0.0);
    // Measurement on the other side of the -pi/+pi seam has tiny wrapped innovation -> accepted!
    let r = [
        [4.0, 0.0, 0.0, 0.0],
        [0.0, 4.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1e-3],
    ];
    let upd = ekf.update_pnpl(
        ekf.pos_ned_m(),
        core::f64::consts::PI - 0.005,
        &r,
        ApproachEkf5Hz::DEFAULT_GATE_CHI2,
    );
    assert!(upd.accepted);
    assert!(upd.mahalanobis_sq < 5.0);
}

#[test]
fn test_horizon_tiling_subband_and_half_even_rounding() {
    // Explicit sub-band mode (cover_full_width=false, num_tiles=2 on 1920x1080) centers 2 tiles
    let sub = compute_horizon_tiles(1920, 1080, (640, 640), Some(2), 0.10, Some(400.0), false).unwrap();
    assert_eq!(sub.len(), 2);
    assert!(sub[0].x0 > 0 && sub[1].x1 < 1920);
    assert_eq!(sub[0].y0, 80); // 400 - 320

    // Half-integer height (1081) checks IEEE-754 banker's rounding: 540.5 - 320.0 = 220.5 -> 220
    let odd = compute_horizon_tiles(1921, 1081, (640, 640), None, 0.10, None, true).unwrap();
    assert_eq!(odd[0].y0, 220);
    assert_eq!(odd[0].x0, 0);
    assert_eq!(odd[odd.len() - 1].x1, 1921);

    // Mismatched slice lengths in merge_tile_detections fail closed
    assert_eq!(
        merge_tile_detections(&[], odd.as_slice(), 12.0, 0.35, 64),
        Err(HorizonTilingError::TileCountMismatch)
    );
}

#[test]
fn test_hesse_line_degenerate_zero_length_segment_guard() {
    let line = compute_hesse_line_from_points([100.0, 200.0], [100.0, 200.0]);
    assert_eq!(line, [0.0, 1.0, 0.0]);
    let line2 = compute_hesse_line_from_points([10.0, 20.0], [50.0, 80.0]);
    let unit = line2[1] * line2[1] + line2[2] * line2[2];
    assert!((unit - 1.0).abs() < 1e-14);
    assert!(line2[0] >= 0.0);
}

