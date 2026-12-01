#![forbid(unsafe_code)]

//! JSON Parity & Micro-Benchmark CLI for `xvs-gnc`.
//!
//! Reads a JSON test-vector document from stdin (or from a file passed via positional arg /
//! `--input <path>`), executes all requested `xvs-gnc` modules (`datum_baro`, `rectify`,
//! `pnpl_ekf`, `horizon_tiling`) and optional micro-benchmarks, and writes exact JSON results
//! to stdout for automated `< 1e-10` Python↔Rust parity verification.

use serde::{Deserialize, Deserializer, Serialize};
use std::env;
use std::fs;
use std::hint::black_box;
use std::io::{self, Read};
use std::time::Instant;
use xvs_gnc::{
    apply_homography_point, build_ksfo_28l_reference_features, compensate_visual_pose_ned,
    compute_hesse_line_from_points, compute_horizon_rectification_homography,
    compute_horizon_tiles, compute_hybrid_conformal_raim_pl, evaluate_rectify_grid_mask,
    merge_tile_detections, msl_to_wgs84_hae, project_runway_points_ned, r_body_cam_nadir,
    solve_pnpl_4dof, validate_geoid_undulation_m, wgs84_hae_to_msl, ApproachEkf5Hz,
    BaroDriftConfig, BaroThermalDriftGuard, DatumAlignmentGuard, DatumGatedEkf3Controller,
    Ekf3SourceSwitchLatch, Mat3, PnplConfig, TileDetection, VerticalDatum, CAT1_HAL_M, CAT1_VAL_M,
    DEFAULT_MAX_PRE_SWITCH_VERT_INNOV_M, DEFAULT_MIN_DEPRESSION_DEG, KSFO_28L_GEOID18_UNDULATION_M,
    KSFO_28L_THR_NAVD88_MSL_M, KSFO_28L_THR_WGS84_HAE_M, MIN_PROJECTIVE_W, R_BODY_CAM_FORWARD,
};

#[derive(Copy, Clone, Debug)]
struct SpecialF64(f64);

impl<'de> Deserialize<'de> for SpecialF64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Num(f64),
            Str(String),
        }
        match Raw::deserialize(deserializer)? {
            Raw::Num(v) => Ok(Self(v)),
            Raw::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
                "nan" => Ok(Self(f64::NAN)),
                "inf" | "+inf" | "infinity" | "+infinity" => Ok(Self(f64::INFINITY)),
                "-inf" | "-infinity" => Ok(Self(f64::NEG_INFINITY)),
                other => other
                    .parse::<f64>()
                    .map(Self)
                    .map_err(|_| serde::de::Error::custom("invalid float string")),
            },
        }
    }
}

fn opt_special_to_opt_f64(v: Option<SpecialF64>) -> Option<f64> {
    v.map(|x| x.0)
}

#[derive(Serialize)]
struct JsonFloat {
    value: Option<f64>,
    special: Option<&'static str>,
}

fn encode_f64(v: f64) -> JsonFloat {
    if v.is_nan() {
        JsonFloat {
            value: None,
            special: Some("NaN"),
        }
    } else if v.is_infinite() {
        JsonFloat {
            value: None,
            special: Some(if v.is_sign_positive() { "Inf" } else { "-Inf" }),
        }
    } else {
        JsonFloat {
            value: Some(v),
            special: None,
        }
    }
}

// ---- Request Schema ----

#[derive(Deserialize, Default)]
struct ParityRequest {
    #[serde(default)]
    datum_geoid: Vec<DatumGeoidCase>,
    #[serde(default)]
    datum_switches: Vec<DatumSwitchCase>,
    #[serde(default)]
    datum_gated_sequences: Vec<DatumGatedSeq>,
    #[serde(default)]
    baro_sequences: Vec<BaroSeq>,
    #[serde(default)]
    lever_arms: Vec<LeverArmCase>,
    #[serde(default)]
    rectify_cases: Vec<RectifyCase>,
    #[serde(default)]
    pnpl_cases: Vec<PnplCase>,
    #[serde(default)]
    ekf_sequences: Vec<EkfSeq>,
    #[serde(default)]
    horizon_tiling_cases: Vec<HorizonTilingCase>,
    #[serde(default)]
    benchmark: Option<BenchmarkRequest>,
}

#[derive(Deserialize)]
struct DatumGeoidCase {
    op: String,
    #[serde(default)]
    alt_m: Option<SpecialF64>,
    n_geoid_m: SpecialF64,
}

#[derive(Deserialize)]
struct DatumSwitchCase {
    #[serde(default)]
    geoid_undulation_m: Option<SpecialF64>,
    #[serde(default = "default_max_innov")]
    max_pre_switch_vert_innov_m: f64,
    #[serde(default = "default_baro_datum")]
    baro_datum: String,
    #[serde(default = "default_visual_datum")]
    visual_datum: String,
    #[serde(default)]
    z_visual_m: Option<SpecialF64>,
    z_baro_msl_m: SpecialF64,
    #[serde(default)]
    call_visual_datum: Option<String>,
    #[serde(default)]
    call_baro_datum: Option<String>,
    #[serde(default)]
    call_geoid_undulation_m: Option<SpecialF64>,
    #[serde(default = "default_true")]
    apply_geoid_conversion: bool,
}

fn default_max_innov() -> f64 {
    DEFAULT_MAX_PRE_SWITCH_VERT_INNOV_M
}
fn default_baro_datum() -> String {
    "MSL_EGM96".to_string()
}
fn default_visual_datum() -> String {
    "WGS84_HAE".to_string()
}
fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct DatumGatedSeq {
    #[serde(default)]
    geoid_undulation_m: Option<SpecialF64>,
    #[serde(default = "default_max_innov")]
    max_pre_switch_vert_innov_m: f64,
    #[serde(default = "default_revert_dwell")]
    min_revert_dwell_s: f64,
    steps: Vec<DatumGatedStep>,
}

fn default_revert_dwell() -> f64 {
    2.0
}

#[derive(Deserialize)]
struct DatumGatedStep {
    timestamp_s: f64,
    gnss_healthy: bool,
    spoof_alarm: bool,
    #[serde(default)]
    z_visual_m: Option<SpecialF64>,
    z_baro_msl_m: SpecialF64,
    #[serde(default)]
    visual_datum: Option<String>,
    #[serde(default)]
    baro_datum: Option<String>,
    #[serde(default)]
    geoid_undulation_m: Option<SpecialF64>,
    #[serde(default = "default_true")]
    apply_geoid_conversion: bool,
}

#[derive(Deserialize)]
struct BaroSeq {
    #[serde(default)]
    init_bias_down_m: f64,
    steps: Vec<BaroStepInput>,
}

#[derive(Deserialize)]
struct BaroStepInput {
    baro_down_raw_m: SpecialF64,
    #[serde(default)]
    gnss_down_m: Option<SpecialF64>,
    dt_s: f64,
    gnss_healthy: bool,
    spoof_alarm: bool,
    vertical_spoof_alarm: bool,
    vertical_cusum_stat: SpecialF64,
}

#[derive(Deserialize)]
struct LeverArmCase {
    p_cam_ned_m: [SpecialF64; 3],
    v_cg_ned_mps: [SpecialF64; 3],
    roll_rad: SpecialF64,
    pitch_rad: SpecialF64,
    yaw_rad: SpecialF64,
    lever_arm_body_m: [SpecialF64; 3],
    transport_delay_ms: SpecialF64,
}

#[derive(Deserialize)]
struct RectifyCase {
    k_cam: Mat3,
    roll_rad: f64,
    pitch_rad: f64,
    #[serde(default)]
    r_body_cam: Option<Mat3>,
    #[serde(default)]
    k_rect: Option<Mat3>,
    #[serde(default)]
    pts_cam: Vec<[f64; 2]>,
    #[serde(default)]
    pts_rect: Vec<[f64; 2]>,
    #[serde(default = "default_min_w")]
    min_w: f64,
    #[serde(default)]
    grid: Option<RectifyGridReq>,
}

fn default_min_w() -> f64 {
    MIN_PROJECTIVE_W
}

#[derive(Deserialize)]
struct RectifyGridReq {
    in_hw: [usize; 2],
    out_hw: [usize; 2],
    #[serde(default = "default_min_dep")]
    min_depression_deg: f64,
    #[serde(default)]
    return_mask: bool,
}

fn default_min_dep() -> f64 {
    DEFAULT_MIN_DEPRESSION_DEG
}

#[derive(Deserialize)]
struct PnplCase {
    pts_ned: Vec<[f64; 3]>,
    obs_uv: Vec<[f64; 2]>,
    obs_cov_2x2: Vec<[[SpecialF64; 2]; 2]>,
    pitch_rad: f64,
    roll_rad: f64,
    init_pos_ned: [f64; 3],
    init_yaw_rad: f64,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    #[serde(default)]
    keyline_pairs: Vec<[usize; 2]>,
    #[serde(default)]
    obs_keylines_hesse: Vec<[f64; 3]>,
    #[serde(default = "default_kl_sigma")]
    keyline_sigma_px: f64,
    #[serde(default)]
    keyline_sigmas_px: Option<Vec<SpecialF64>>,
    #[serde(default = "default_huber")]
    huber_delta_sigma: SpecialF64,
    #[serde(default)]
    prior_pos_ned: Option<[f64; 3]>,
    #[serde(default)]
    prior_yaw_rad: Option<f64>,
    #[serde(default = "default_prior_std")]
    prior_std_4: [f64; 4],
    #[serde(default = "default_max_iters")]
    max_iters: usize,
    #[serde(default)]
    r_body_cam: Option<Mat3>,
}

fn default_kl_sigma() -> f64 {
    1.5
}
fn default_huber() -> SpecialF64 {
    SpecialF64(3.0)
}
fn default_prior_std() -> [f64; 4] {
    [500.0, 500.0, 200.0, 0.5]
}
fn default_max_iters() -> usize {
    25
}

#[derive(Deserialize)]
struct EkfSeq {
    init_pos_ned: [f64; 3],
    init_vel_ned: [f64; 3],
    init_yaw_rad: f64,
    init_pos_std_m: f64,
    init_vel_std_mps: f64,
    init_yaw_std_rad: f64,
    steps: Vec<EkfStepInput>,
}

#[derive(Deserialize)]
struct EkfStepInput {
    #[serde(default)]
    predict: Option<EkfPredictInput>,
    #[serde(default)]
    update: Option<EkfUpdateInput>,
    #[serde(default)]
    raim: Option<RaimInput>,
}

#[derive(Deserialize)]
struct EkfPredictInput {
    accel_ned_mps2: [f64; 3],
    yaw_rate_rad_s: f64,
    dt: f64,
    sigma_accel: f64,
    sigma_gyro_z: f64,
}

#[derive(Deserialize)]
struct EkfUpdateInput {
    pos_ned_meas: [SpecialF64; 3],
    yaw_meas_rad: SpecialF64,
    r_4x4: [[SpecialF64; 4]; 4],
    gate_chi2: f64,
}

#[derive(Deserialize)]
struct RaimInput {
    jacobian_obs: Vec<[f64; 4]>,
    range_m: f64,
    conformal_quantile_rad: f64,
}

#[derive(Deserialize)]
struct HorizonTilingCase {
    img_w: usize,
    img_h: usize,
    tile_hw: [usize; 2],
    #[serde(default)]
    num_tiles: Option<usize>,
    #[serde(default = "default_overlap")]
    overlap_frac: f64,
    #[serde(default)]
    horizon_y_px: Option<SpecialF64>,
    #[serde(default = "default_true")]
    cover_full_width: bool,
    #[serde(default)]
    detections_per_tile: Option<Vec<Vec<DetInput>>>,
    #[serde(default = "default_nms_rad")]
    nms_radius_px: f64,
    #[serde(default = "default_nms_iou")]
    nms_iou_thr: f64,
    #[serde(default = "default_max_k")]
    max_k: usize,
}

fn default_overlap() -> f64 {
    0.10
}
fn default_nms_rad() -> f64 {
    12.0
}
fn default_nms_iou() -> f64 {
    0.35
}
fn default_max_k() -> usize {
    64
}

#[derive(Deserialize)]
struct DetInput {
    u_px: f64,
    v_px: f64,
    score: f64,
    #[serde(default)]
    s_mom_px: Option<f64>,
    #[serde(default)]
    w: Option<f64>,
    #[serde(default)]
    h: Option<f64>,
    #[serde(default)]
    var_u: Option<f64>,
    #[serde(default)]
    var_v: Option<f64>,
}

#[derive(Deserialize)]
struct BenchmarkRequest {
    datum_baro_iters: usize,
    lever_arm_iters: usize,
    rectify_homog_iters: usize,
    pnpl_iters: usize,
    ekf_iters: usize,
    horizon_tiling_iters: usize,
}

// ---- Response Schema ----

#[derive(Serialize)]
struct ParityResponse {
    datum_geoid: Vec<DatumGeoidOut>,
    datum_switches: Vec<DatumSwitchOut>,
    datum_gated_sequences: Vec<DatumGatedSeqOut>,
    baro_sequences: Vec<Vec<BaroStepOut>>,
    lever_arms: Vec<LeverArmOut>,
    rectify_cases: Vec<RectifyOut>,
    pnpl_cases: Vec<PnplOut>,
    ekf_sequences: Vec<Vec<EkfStepOut>>,
    horizon_tiling_cases: Vec<HorizonTilingOut>,
    #[serde(skip_serializing_if = "Option::is_none")]
    benchmark: Option<BenchmarkOut>,
}

#[derive(Serialize)]
struct DatumGeoidOut {
    ok: bool,
    value: Option<f64>,
}

#[derive(Serialize)]
struct DatumSwitchOut {
    allowed: bool,
    reason_code: &'static str,
    visual_datum: &'static str,
    baro_datum: &'static str,
    geoid_undulation_m: Option<f64>,
    z_visual_input_m: Option<f64>,
    z_visual_msl_m: Option<f64>,
    z_baro_msl_m: Option<f64>,
    vertical_innovation_m: Option<f64>,
    abs_vertical_innovation_m: Option<f64>,
    ned_down_visual_msl_m: Option<f64>,
    ned_down_baro_msl_m: Option<f64>,
    datum_conversion_applied: bool,
}

#[derive(Serialize)]
struct DatumGatedSeqOut {
    gate_evaluations: u64,
    inhibited_switches: u64,
    steps: Vec<DatumGatedStepOut>,
}

#[derive(Serialize)]
struct DatumGatedStepOut {
    active_source: u8,
    mav_cmd_id: Option<u16>,
    commanded_source: Option<u8>,
    healthy_dwell_s: f64,
    last_allowed: Option<bool>,
    last_reason_code: Option<&'static str>,
}

#[derive(Serialize)]
struct BaroStepOut {
    corrected_baro_down_m: JsonFloat,
    bias_down_m: f64,
    bias_rate_mps: f64,
    frozen: bool,
    freeze_reason: &'static str,
    residual_down_m: Option<f64>,
}

#[derive(Serialize)]
struct LeverArmOut {
    ok: bool,
    p_cg_ned_m: Option<[f64; 3]>,
    p_cg_at_capture_ned_m: Option<[f64; 3]>,
    lever_arm_ned_m: Option<[f64; 3]>,
    delay_shift_ned_m: Option<[f64; 3]>,
    lever_arm_norm_m: Option<f64>,
}

#[derive(Serialize)]
struct RectifyOut {
    ok: bool,
    h_rect: Option<Mat3>,
    h_inv: Option<Mat3>,
    r_rect_cam: Option<Mat3>,
    rectified_pts: Vec<Option<[f64; 2]>>,
    unrectified_pts: Vec<Option<[f64; 2]>>,
    grid_valid_fraction: Option<f64>,
    grid_min_depression_deg: Option<JsonFloat>,
    grid_mask: Option<Vec<bool>>,
}

#[derive(Serialize)]
struct PnplOut {
    ok: bool,
    pos_ned_m: Option<[f64; 3]>,
    yaw_rad: Option<f64>,
    cov_4x4: Option<[[f64; 4]; 4]>,
    jacobian_obs: Vec<[f64; 4]>,
    weight_diag: Vec<f64>,
    rms_reproj_px: Option<f64>,
    chi2: Option<f64>,
    dof: Option<usize>,
    converged: Option<bool>,
    iterations: Option<usize>,
}

#[derive(Serialize)]
struct EkfStepOut {
    predict_ok: bool,
    update_accepted: Option<bool>,
    mahalanobis_sq: Option<JsonFloat>,
    state: [f64; 11],
    cov_4x4: [[f64; 4]; 4],
    v_hpl_m: Option<JsonFloat>,
    v_vpl_m: Option<JsonFloat>,
    g_max_h: Option<JsonFloat>,
    g_max_v: Option<JsonFloat>,
}

#[derive(Serialize)]
struct HorizonTileOut {
    tile_index: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    tile_w: usize,
    tile_h: usize,
    scale_x: f64,
    scale_y: f64,
}

#[derive(Serialize)]
struct MergedDetOut {
    u_px: f64,
    v_px: f64,
    score: f64,
    tile_index: usize,
    s_mom_px: Option<f64>,
    w: Option<f64>,
    h: Option<f64>,
    var_u: Option<f64>,
    var_v: Option<f64>,
}

#[derive(Serialize)]
struct HorizonTilingOut {
    ok: bool,
    tiles: Vec<HorizonTileOut>,
    merged_detections: Vec<MergedDetOut>,
}

#[derive(Serialize)]
struct BenchEntry {
    iters: usize,
    total_ns: u128,
    ns_per_call: f64,
}

#[derive(Serialize)]
struct BenchmarkOut {
    datum_baro: BenchEntry,
    lever_arm: BenchEntry,
    rectify_homog: BenchEntry,
    pnpl_4dof: BenchEntry,
    ekf_step: BenchEntry,
    horizon_tiling: BenchEntry,
}

fn run_benchmark(req: &BenchmarkRequest) -> BenchmarkOut {
    // 1. Datum + BaroThermalDriftGuard combined step
    let guard = DatumAlignmentGuard::with_geoid(Some(KSFO_28L_GEOID18_UNDULATION_M)).unwrap();
    let mut baro = BaroThermalDriftGuard::with_defaults();
    let t0 = Instant::now();
    let mut acc_db = 0.0_f64;
    for i in 0..req.datum_baro_iters {
        let alt_msl = 180.0 + ((i & 31) as f64) * 0.01;
        let dec = guard.evaluate_ekf3_switch(
            Some(black_box(alt_msl + KSFO_28L_GEOID18_UNDULATION_M + 0.15)),
            black_box(alt_msl),
            None,
            None,
            None,
            true,
        );
        let b = baro
            .step(
                black_box(-alt_msl + 0.012 * ((i % 600) as f64)),
                Some(black_box(-alt_msl)),
                1.0,
                true,
                false,
                false,
                0.5,
            )
            .unwrap();
        acc_db += b.corrected_baro_down_m + if dec.allowed { 1.0 } else { 0.0 };
    }
    black_box(acc_db);
    let dt_db = t0.elapsed().as_nanos();

    // 2. Lever-arm + VISO_DELAY_MS compensation
    let t1 = Instant::now();
    let mut acc_la = 0.0_f64;
    for i in 0..req.lever_arm_iters {
        let yaw = 0.001 * ((i & 1023) as f64);
        let c = compensate_visual_pose_ned(
            black_box([1200.0, -450.0, -180.0]),
            black_box([24.5, -14.2, -0.4]),
            black_box(0.18),
            black_box(-0.07),
            black_box(yaw),
            black_box([0.42, -0.05, 0.18]),
            black_box(85.0),
        )
        .unwrap();
        acc_la += c.p_cg_ned_m[0] + c.p_cg_ned_m[2];
    }
    black_box(acc_la);
    let dt_la = t1.elapsed().as_nanos();

    // 3. Oblique rectification homography + 16 point projections
    let k_cam: Mat3 = [[180.0, 0.0, 128.0], [0.0, 180.0, 128.0], [0.0, 0.0, 1.0]];
    let rbc = r_body_cam_nadir();
    let t2 = Instant::now();
    let mut acc_rect = 0.0_f64;
    for i in 0..req.rectify_homog_iters {
        let pitch = std::f64::consts::FRAC_PI_4 + 1e-4 * ((i & 63) as f64);
        let hom = compute_horizon_rectification_homography(
            black_box(&k_cam),
            black_box(0.12),
            black_box(pitch),
            Some(&rbc),
            None,
        )
        .unwrap();
        let pt = apply_homography_point(&hom.h_rect, black_box([128.0, 180.0]), MIN_PROJECTIVE_W)
            .unwrap();
        acc_rect += pt[0] + pt[1];
    }
    black_box(acc_rect);
    let dt_rect = t2.elapsed().as_nanos();

    // 4. 4-DoF Huber-IRLS MAP-PnPL solver (12 keypoints + 5 keylines)
    let (pts_ned, kl_pairs) = build_ksfo_28l_reference_features(61.0, 3471.0, 297.7);
    let true_pos = [-465.0, 886.0, -54.0];
    let true_yaw = 297.7_f64.to_radians();
    let pitch = (-3.8_f64).to_radians();
    let roll = 2.0_f64.to_radians();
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
    let t3 = Instant::now();
    let mut acc_pnpl = 0.0_f64;
    for _ in 0..req.pnpl_iters {
        let sol = solve_pnpl_4dof(
            black_box(&pts_ned),
            black_box(&obs_uv),
            black_box(&obs_cov),
            black_box(&cfg),
            black_box(&kl_pairs),
            black_box(&obs_kl),
            None,
        )
        .unwrap();
        acc_pnpl += sol.pos_ned_m[0] + sol.yaw_rad;
    }
    black_box(acc_pnpl);
    let dt_pnpl = t3.elapsed().as_nanos();

    // 5. 5 Hz Approach EKF predict + update + HPL/VPL
    let sol_ref =
        solve_pnpl_4dof(&pts_ned, &obs_uv, &obs_cov, &cfg, &kl_pairs, &obs_kl, None).unwrap();
    let mut ekf = ApproachEkf5Hz::with_default_stds(true_pos, [30.0, -55.0, 3.0], true_yaw).unwrap();
    let t4 = Instant::now();
    let mut acc_ekf = 0.0_f64;
    for _ in 0..req.ekf_iters {
        ekf.predict(black_box([0.05, -0.02, 0.01]), black_box(0.0), 0.2, 0.25, 0.005)
            .unwrap();
        let upd = ekf.update_pnpl(
            black_box(ekf.pos_ned_m()),
            black_box(ekf.yaw_rad()),
            black_box(&sol_ref.cov_4x4),
            ApproachEkf5Hz::DEFAULT_GATE_CHI2,
        );
        let pl = ekf.compute_hpl_vpl(sol_ref.jacobian_rows(), 1000.0, 4.0e-4);
        acc_ekf += upd.mahalanobis_sq + pl.v_hpl_m + pl.v_vpl_m;
    }
    black_box(acc_ekf);
    let dt_ekf = t4.elapsed().as_nanos();

    // 6. Adaptive horizon tiling geometry (1920x1080 + 2448x2048)
    let t5 = Instant::now();
    let mut acc_ht = 0usize;
    for i in 0..req.horizon_tiling_iters {
        let w = if (i & 1) == 0 { 1920 } else { 2448 };
        let h = if (i & 1) == 0 { 1080 } else { 2048 };
        let plan = compute_horizon_tiles(
            black_box(w),
            black_box(h),
            (640, 640),
            None,
            0.10,
            None,
            true,
        )
        .unwrap();
        acc_ht = acc_ht.wrapping_add(plan.len() + plan[plan.len() - 1].x1);
    }
    black_box(acc_ht);
    let dt_ht = t5.elapsed().as_nanos();

    let mk = |iters: usize, total_ns: u128| BenchEntry {
        iters,
        total_ns,
        ns_per_call: if iters > 0 {
            (total_ns as f64) / (iters as f64)
        } else {
            0.0
        },
    };

    BenchmarkOut {
        datum_baro: mk(req.datum_baro_iters, dt_db),
        lever_arm: mk(req.lever_arm_iters, dt_la),
        rectify_homog: mk(req.rectify_homog_iters, dt_rect),
        pnpl_4dof: mk(req.pnpl_iters, dt_pnpl),
        ekf_step: mk(req.ekf_iters, dt_ekf),
        horizon_tiling: mk(req.horizon_tiling_iters, dt_ht),
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let input_str = if args.len() >= 3 && args[1] == "--input" {
        fs::read_to_string(&args[2]).expect("failed to read --input file")
    } else if args.len() >= 2 && args[1] != "-" {
        fs::read_to_string(&args[1]).expect("failed to read input file")
    } else {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .expect("failed to read stdin");
        buf
    };

    let req: ParityRequest = serde_json::from_str(&input_str).expect("invalid JSON input");

    // Touch constants so clippy/unused checks stay clean
    let _ = (
        KSFO_28L_THR_NAVD88_MSL_M,
        KSFO_28L_THR_WGS84_HAE_M,
        DEFAULT_MIN_DEPRESSION_DEG,
    );

    // 1. datum_geoid
    let mut datum_geoid = Vec::with_capacity(req.datum_geoid.len());
    for c in &req.datum_geoid {
        let res = match c.op.as_str() {
            "hae_to_msl" => wgs84_hae_to_msl(c.alt_m.map_or(0.0, |v| v.0), c.n_geoid_m.0),
            "msl_to_hae" => msl_to_wgs84_hae(c.alt_m.map_or(0.0, |v| v.0), c.n_geoid_m.0),
            _ => validate_geoid_undulation_m(c.n_geoid_m.0),
        };
        match res {
            Ok(v) => datum_geoid.push(DatumGeoidOut {
                ok: true,
                value: Some(v),
            }),
            Err(_) => datum_geoid.push(DatumGeoidOut {
                ok: false,
                value: None,
            }),
        }
    }

    // 2. datum_switches
    let mut datum_switches = Vec::with_capacity(req.datum_switches.len());
    for c in &req.datum_switches {
        let guard = DatumAlignmentGuard::new(
            opt_special_to_opt_f64(c.geoid_undulation_m),
            c.max_pre_switch_vert_innov_m,
            VerticalDatum::parse(&c.baro_datum),
            VerticalDatum::parse(&c.visual_datum),
        )
        .expect("valid DatumAlignmentGuard config");
        let dec = guard.evaluate_ekf3_switch(
            opt_special_to_opt_f64(c.z_visual_m),
            c.z_baro_msl_m.0,
            c.call_visual_datum.as_deref().map(VerticalDatum::parse),
            c.call_baro_datum.as_deref().map(VerticalDatum::parse),
            opt_special_to_opt_f64(c.call_geoid_undulation_m),
            c.apply_geoid_conversion,
        );
        datum_switches.push(DatumSwitchOut {
            allowed: dec.allowed,
            reason_code: dec.reason_code.as_str(),
            visual_datum: dec.visual_datum.as_str(),
            baro_datum: dec.baro_datum.as_str(),
            geoid_undulation_m: dec.geoid_undulation_m,
            z_visual_input_m: dec.z_visual_input_m,
            z_visual_msl_m: dec.z_visual_msl_m,
            z_baro_msl_m: dec.z_baro_msl_m,
            vertical_innovation_m: dec.vertical_innovation_m,
            abs_vertical_innovation_m: dec.abs_vertical_innovation_m,
            ned_down_visual_msl_m: dec.ned_down_visual_msl_m,
            ned_down_baro_msl_m: dec.ned_down_baro_msl_m,
            datum_conversion_applied: dec.datum_conversion_applied,
        });
    }

    // 3. datum_gated_sequences
    let mut datum_gated_sequences = Vec::with_capacity(req.datum_gated_sequences.len());
    for seq in &req.datum_gated_sequences {
        let guard = DatumAlignmentGuard::new(
            opt_special_to_opt_f64(seq.geoid_undulation_m),
            seq.max_pre_switch_vert_innov_m,
            VerticalDatum::MslEgm96,
            VerticalDatum::Wgs84Hae,
        )
        .expect("valid guard");
        let latch = Ekf3SourceSwitchLatch::new(seq.min_revert_dwell_s).expect("valid latch");
        let mut ctrl = DatumGatedEkf3Controller::new(guard, latch);
        let mut steps_out = Vec::with_capacity(seq.steps.len());
        for st in &seq.steps {
            let (ekf_st, dec_opt) = ctrl
                .step(
                    st.timestamp_s,
                    st.gnss_healthy,
                    st.spoof_alarm,
                    opt_special_to_opt_f64(st.z_visual_m),
                    st.z_baro_msl_m.0,
                    st.visual_datum.as_deref().map(VerticalDatum::parse),
                    st.baro_datum.as_deref().map(VerticalDatum::parse),
                    opt_special_to_opt_f64(st.geoid_undulation_m),
                    st.apply_geoid_conversion,
                )
                .expect("valid gated latch step");
            steps_out.push(DatumGatedStepOut {
                active_source: ekf_st.active_source,
                mav_cmd_id: ekf_st.mav_cmd_id,
                commanded_source: ekf_st.commanded_source,
                healthy_dwell_s: ekf_st.healthy_dwell_s,
                last_allowed: dec_opt.map(|d| d.allowed),
                last_reason_code: dec_opt.map(|d| d.reason_code.as_str()),
            });
        }
        datum_gated_sequences.push(DatumGatedSeqOut {
            gate_evaluations: ctrl.gate_evaluations(),
            inhibited_switches: ctrl.inhibited_switches(),
            steps: steps_out,
        });
    }

    // 4. baro_sequences
    let mut baro_sequences = Vec::with_capacity(req.baro_sequences.len());
    for seq in &req.baro_sequences {
        let mut guard = BaroThermalDriftGuard::new(BaroDriftConfig::default()).unwrap();
        if seq.init_bias_down_m != 0.0 {
            guard.reset(seq.init_bias_down_m).expect("valid init bias");
        }
        let mut out_steps = Vec::with_capacity(seq.steps.len());
        for s in &seq.steps {
            let res = guard
                .step(
                    s.baro_down_raw_m.0,
                    opt_special_to_opt_f64(s.gnss_down_m),
                    s.dt_s,
                    s.gnss_healthy,
                    s.spoof_alarm,
                    s.vertical_spoof_alarm,
                    s.vertical_cusum_stat.0,
                )
                .expect("valid baro step");
            out_steps.push(BaroStepOut {
                corrected_baro_down_m: encode_f64(res.corrected_baro_down_m),
                bias_down_m: res.bias_down_m,
                bias_rate_mps: res.bias_rate_mps,
                frozen: res.frozen,
                freeze_reason: res.freeze_reason.as_str(),
                residual_down_m: res.residual_down_m,
            });
        }
        baro_sequences.push(out_steps);
    }

    // 5. lever_arms
    let mut lever_arms = Vec::with_capacity(req.lever_arms.len());
    for c in &req.lever_arms {
        match compensate_visual_pose_ned(
            [c.p_cam_ned_m[0].0, c.p_cam_ned_m[1].0, c.p_cam_ned_m[2].0],
            [c.v_cg_ned_mps[0].0, c.v_cg_ned_mps[1].0, c.v_cg_ned_mps[2].0],
            c.roll_rad.0,
            c.pitch_rad.0,
            c.yaw_rad.0,
            [
                c.lever_arm_body_m[0].0,
                c.lever_arm_body_m[1].0,
                c.lever_arm_body_m[2].0,
            ],
            c.transport_delay_ms.0,
        ) {
            Ok(res) => lever_arms.push(LeverArmOut {
                ok: true,
                p_cg_ned_m: Some(res.p_cg_ned_m),
                p_cg_at_capture_ned_m: Some(res.p_cg_at_capture_ned_m),
                lever_arm_ned_m: Some(res.lever_arm_ned_m),
                delay_shift_ned_m: Some(res.delay_shift_ned_m),
                lever_arm_norm_m: Some(res.lever_arm_norm_m),
            }),
            Err(_) => lever_arms.push(LeverArmOut {
                ok: false,
                p_cg_ned_m: None,
                p_cg_at_capture_ned_m: None,
                lever_arm_ned_m: None,
                delay_shift_ned_m: None,
                lever_arm_norm_m: None,
            }),
        }
    }

    // 6. rectify_cases
    let mut rectify_cases = Vec::with_capacity(req.rectify_cases.len());
    for c in &req.rectify_cases {
        let hom_res = compute_horizon_rectification_homography(
            &c.k_cam,
            c.roll_rad,
            c.pitch_rad,
            c.r_body_cam.as_ref(),
            c.k_rect.as_ref(),
        );
        match hom_res {
            Err(_) => rectify_cases.push(RectifyOut {
                ok: false,
                h_rect: None,
                h_inv: None,
                r_rect_cam: None,
                rectified_pts: Vec::new(),
                unrectified_pts: Vec::new(),
                grid_valid_fraction: None,
                grid_min_depression_deg: None,
                grid_mask: None,
            }),
            Ok(hom) => {
                let rectified_pts: Vec<Option<[f64; 2]>> = c
                    .pts_cam
                    .iter()
                    .map(|&pt| apply_homography_point(&hom.h_rect, pt, c.min_w).ok())
                    .collect();
                let unrectified_pts: Vec<Option<[f64; 2]>> = c
                    .pts_rect
                    .iter()
                    .map(|&pt| apply_homography_point(&hom.h_inv, pt, c.min_w).ok())
                    .collect();
                let (g_frac, g_dep, g_mask) = if let Some(ref g) = c.grid {
                    let total = g.out_hw[0] * g.out_hw[1];
                    let mut mask_vec = if g.return_mask {
                        vec![false; total]
                    } else {
                        Vec::new()
                    };
                    let stats = evaluate_rectify_grid_mask(
                        &c.k_cam,
                        c.roll_rad,
                        c.pitch_rad,
                        (g.in_hw[0], g.in_hw[1]),
                        (g.out_hw[0], g.out_hw[1]),
                        c.r_body_cam.as_ref(),
                        c.k_rect.as_ref(),
                        g.min_depression_deg,
                        c.min_w,
                        if g.return_mask {
                            Some(&mut mask_vec)
                        } else {
                            None
                        },
                    )
                    .expect("valid rectify grid");
                    (
                        Some(stats.valid_fraction),
                        Some(encode_f64(stats.actual_min_depression_deg)),
                        if g.return_mask { Some(mask_vec) } else { None },
                    )
                } else {
                    (None, None, None)
                };
                rectify_cases.push(RectifyOut {
                    ok: true,
                    h_rect: Some(hom.h_rect),
                    h_inv: Some(hom.h_inv),
                    r_rect_cam: Some(hom.r_rect_cam),
                    rectified_pts,
                    unrectified_pts,
                    grid_valid_fraction: g_frac,
                    grid_min_depression_deg: g_dep,
                    grid_mask: g_mask,
                });
            }
        }
    }

    // 7. pnpl_cases
    let mut pnpl_cases = Vec::with_capacity(req.pnpl_cases.len());
    for c in &req.pnpl_cases {
        let covs: Vec<[[f64; 2]; 2]> = c
            .obs_cov_2x2
            .iter()
            .map(|m| [[m[0][0].0, m[0][1].0], [m[1][0].0, m[1][1].0]])
            .collect();
        let pairs: Vec<(usize, usize)> = c.keyline_pairs.iter().map(|p| (p[0], p[1])).collect();
        let kl_sigs: Option<Vec<f64>> = c
            .keyline_sigmas_px
            .as_ref()
            .map(|v| v.iter().map(|s| s.0).collect());
        let cfg = PnplConfig {
            pitch_rad: c.pitch_rad,
            roll_rad: c.roll_rad,
            init_pos_ned: c.init_pos_ned,
            init_yaw_rad: c.init_yaw_rad,
            fx: c.fx,
            fy: c.fy,
            cx: c.cx,
            cy: c.cy,
            keyline_sigma_px: c.keyline_sigma_px,
            huber_delta_sigma: c.huber_delta_sigma.0,
            prior_pos_ned: c.prior_pos_ned,
            prior_yaw_rad: c.prior_yaw_rad,
            prior_std_4: c.prior_std_4,
            max_iters: c.max_iters,
            r_body_cam: c.r_body_cam.unwrap_or(R_BODY_CAM_FORWARD),
        };
        match solve_pnpl_4dof(
            &c.pts_ned,
            &c.obs_uv,
            &covs,
            &cfg,
            &pairs,
            &c.obs_keylines_hesse,
            kl_sigs.as_deref(),
        ) {
            Ok(sol) => pnpl_cases.push(PnplOut {
                ok: true,
                pos_ned_m: Some(sol.pos_ned_m),
                yaw_rad: Some(sol.yaw_rad),
                cov_4x4: Some(sol.cov_4x4),
                jacobian_obs: sol.jacobian_rows().to_vec(),
                weight_diag: sol.weights().to_vec(),
                rms_reproj_px: Some(sol.rms_reproj_px),
                chi2: Some(sol.chi2),
                dof: Some(sol.dof),
                converged: Some(sol.converged),
                iterations: Some(sol.iterations),
            }),
            Err(_) => pnpl_cases.push(PnplOut {
                ok: false,
                pos_ned_m: None,
                yaw_rad: None,
                cov_4x4: None,
                jacobian_obs: Vec::new(),
                weight_diag: Vec::new(),
                rms_reproj_px: None,
                chi2: None,
                dof: None,
                converged: None,
                iterations: None,
            }),
        }
    }

    // 8. ekf_sequences
    let mut ekf_sequences = Vec::with_capacity(req.ekf_sequences.len());
    for seq in &req.ekf_sequences {
        let mut ekf = ApproachEkf5Hz::new(
            seq.init_pos_ned,
            seq.init_vel_ned,
            seq.init_yaw_rad,
            seq.init_pos_std_m,
            seq.init_vel_std_mps,
            seq.init_yaw_std_rad,
        )
        .expect("valid ApproachEkf5Hz init");
        let mut steps_out = Vec::with_capacity(seq.steps.len());
        for st in &seq.steps {
            let predict_ok = if let Some(ref p) = st.predict {
                ekf.predict(
                    p.accel_ned_mps2,
                    p.yaw_rate_rad_s,
                    p.dt,
                    p.sigma_accel,
                    p.sigma_gyro_z,
                )
                .is_ok()
            } else {
                true
            };
            let (update_accepted, mahalanobis_sq) = if let Some(ref u) = st.update {
                let mut r = [[0.0_f64; 4]; 4];
                for i in 0..4 {
                    for j in 0..4 {
                        r[i][j] = u.r_4x4[i][j].0;
                    }
                }
                let res = ekf.update_pnpl(
                    [u.pos_ned_meas[0].0, u.pos_ned_meas[1].0, u.pos_ned_meas[2].0],
                    u.yaw_meas_rad.0,
                    &r,
                    u.gate_chi2,
                );
                (Some(res.accepted), Some(encode_f64(res.mahalanobis_sq)))
            } else {
                (None, None)
            };
            let (v_hpl_m, v_vpl_m, g_max_h, g_max_v) = if let Some(ref rm) = st.raim {
                let cov4 = ekf.cov_4x4();
                let pl = compute_hybrid_conformal_raim_pl(
                    &rm.jacobian_obs,
                    &cov4,
                    rm.range_m,
                    rm.conformal_quantile_rad,
                    5.33,
                    5.33,
                    CAT1_HAL_M,
                    CAT1_VAL_M,
                );
                (
                    Some(encode_f64(pl.v_hpl_m)),
                    Some(encode_f64(pl.v_vpl_m)),
                    Some(encode_f64(pl.g_max_h)),
                    Some(encode_f64(pl.g_max_v)),
                )
            } else {
                (None, None, None, None)
            };
            steps_out.push(EkfStepOut {
                predict_ok,
                update_accepted,
                mahalanobis_sq,
                state: *ekf.state(),
                cov_4x4: ekf.cov_4x4(),
                v_hpl_m,
                v_vpl_m,
                g_max_h,
                g_max_v,
            });
        }
        ekf_sequences.push(steps_out);
    }

    // 9. horizon_tiling_cases
    let mut horizon_tiling_cases = Vec::with_capacity(req.horizon_tiling_cases.len());
    for c in &req.horizon_tiling_cases {
        match compute_horizon_tiles(
            c.img_w,
            c.img_h,
            (c.tile_hw[0], c.tile_hw[1]),
            c.num_tiles,
            c.overlap_frac,
            opt_special_to_opt_f64(c.horizon_y_px),
            c.cover_full_width,
        ) {
            Err(_) => horizon_tiling_cases.push(HorizonTilingOut {
                ok: false,
                tiles: Vec::new(),
                merged_detections: Vec::new(),
            }),
            Ok(plan) => {
                let tiles: Vec<HorizonTileOut> = plan
                    .as_slice()
                    .iter()
                    .map(|t| HorizonTileOut {
                        tile_index: t.tile_index,
                        x0: t.x0,
                        y0: t.y0,
                        x1: t.x1,
                        y1: t.y1,
                        tile_w: t.tile_w,
                        tile_h: t.tile_h,
                        scale_x: t.scale_x,
                        scale_y: t.scale_y,
                    })
                    .collect();
                let merged_detections = if let Some(ref per_tile) = c.detections_per_tile {
                    let converted: Vec<Vec<TileDetection>> = per_tile
                        .iter()
                        .map(|dets| {
                            dets.iter()
                                .map(|d| TileDetection {
                                    u_px: d.u_px,
                                    v_px: d.v_px,
                                    score: d.score,
                                    tile_u_px: d.u_px,
                                    tile_v_px: d.v_px,
                                    tile_index: 0,
                                    s_mom_px: d.s_mom_px,
                                    w: d.w,
                                    h: d.h,
                                    var_u: d.var_u,
                                    var_v: d.var_v,
                                })
                                .collect()
                        })
                        .collect();
                    let slices: Vec<&[TileDetection]> =
                        converted.iter().map(Vec::as_slice).collect();
                    let merged = merge_tile_detections(
                        &slices,
                        plan.as_slice(),
                        c.nms_radius_px,
                        c.nms_iou_thr,
                        c.max_k,
                    )
                    .expect("valid merge_tile_detections");
                    merged
                        .as_slice()
                        .iter()
                        .map(|m| MergedDetOut {
                            u_px: m.u_px,
                            v_px: m.v_px,
                            score: m.score,
                            tile_index: m.tile_index,
                            s_mom_px: m.s_mom_px,
                            w: m.w,
                            h: m.h,
                            var_u: m.var_u,
                            var_v: m.var_v,
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                horizon_tiling_cases.push(HorizonTilingOut {
                    ok: true,
                    tiles,
                    merged_detections,
                });
            }
        }
    }

    let benchmark = req.benchmark.as_ref().map(run_benchmark);

    let resp = ParityResponse {
        datum_geoid,
        datum_switches,
        datum_gated_sequences,
        baro_sequences,
        lever_arms,
        rectify_cases,
        pnpl_cases,
        ekf_sequences,
        horizon_tiling_cases,
        benchmark,
    };

    let out_json = serde_json::to_string(&resp).expect("serialize JSON");
    println!("{out_json}");
}
