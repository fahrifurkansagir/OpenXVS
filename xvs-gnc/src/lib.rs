#![no_std]
#![forbid(unsafe_code)]

//! OpenXVS `xvs-gnc` — standalone, zero-GPL, `#![no_std]` + `#![forbid(unsafe_code)]`
//! Pure-Rust geometric Guidance, Navigation & Control (GNC) crate.
//!
//! Strictly obeys OpenXVS `CONVENTIONS.md` v1.0:
//! - Coordinate frames: NED (`[North, East, Down]`), BODY FRD (`[Forward, Right, Down]`),
//!   and OpenCV CAM RDF (`[Right, Down, Forward]`). Zero internal ENU coordinates anywhere.
//! - Intrinsic Z-Y-X Euler convention: `R_ned_body = Rz(yaw) @ Ry(pitch) @ Rx(roll)`.
//! - Deterministic `f64` projective/estimation math via `libm`, zero heap allocations in `no_std`
//!   core, compilable bare-metal on ARM Cortex-M7 (`thumbv7em-none-eabi`) as well as host CPUs.
//!
//! Modules:
//! - [`datum_baro`]: `DatumAlignmentGuard` (`WGS-84 HAE <-> EGM96/GEOID18 MSL` + EKF3 `42007`
//!   latch), `BaroThermalDriftGuard` (`|rate| <= 0.02 m/s`), and `compensate_visual_pose_ned`
//!   (3D NED lever-arm + `VISO_DELAY_MS` / angular-rate delay compensation).
//! - [`rectify`]: Yaw-invariant oblique camera-to-nadir projective rectification with `w <= 1e-6`
//!   horizon singularity rejection, `depression_deg >= 15 deg` mask, and singular `K_cam` guards.
//! - [`pnpl_ekf`]: 4-DoF Horizon-Constrained Huber/Tukey-IRLS Levenberg-Marquardt MAP-PnPL solver,
//!   11-state 5 Hz `ApproachEkf5Hz` with Joseph-form covariance & Mahalanobis `d2 >= 0` gating,
//!   and Hybrid Range-Conditioned Conformal-RAIM `V-HPL`/`V-VPL` computation.
//! - [`horizon_tiling`]: Adaptive full-FOV overlapping horizon-band tiling (`0` dropped edge
//!   pixels), tile-to-full-frame detection re-projection, and greedy centroid/IoU NMS.

pub mod datum_baro;
pub mod horizon_tiling;
pub mod pnpl_ekf;
pub mod rectify;

pub use datum_baro::{
    compensate_visual_pose_ned, compensate_visual_pose_ned_with_rates, msl_to_wgs84_hae,
    validate_geoid_undulation_m, wgs84_hae_to_msl, BaroDriftConfig, BaroDriftStepResult,
    BaroFreezeReason, BaroThermalDriftGuard, CompensatedVisualPoseNed, DatumAlignmentGuard,
    DatumError, DatumGatedEkf3Controller, DatumReasonCode, DatumSwitchDecision,
    Ekf3SourceSwitchLatch, Ekf3SwitchState, VerticalDatum, ARDUPILOT_MAV_CMD_SET_EKF_SOURCE_SET,
    CUSUM_H_LOCKED, DEFAULT_BARO_DRIFT_TAU_S, DEFAULT_FREEZE_CUSUM_FRAC,
    DEFAULT_MAX_ABS_BARO_BIAS_M, DEFAULT_MAX_BARO_BIAS_RATE_MPS,
    DEFAULT_MAX_PRE_SWITCH_VERT_INNOV_M, DEFAULT_MAX_UPDATE_INNOVATION_M,
    DEFAULT_RESIDUAL_LPF_TAU_S, EKF3_SOURCE_GNSS, EKF3_SOURCE_VISION_OPTICAL,
    KSFO_28L_GEOID18_UNDULATION_M, KSFO_28L_THR_NAVD88_MSL_M, KSFO_28L_THR_WGS84_HAE_M,
    MAX_ABS_GEOID_UNDULATION_M, MAX_LEVER_ARM_NORM_M, MAX_TRANSPORT_DELAY_MS,
    MIN_EKF3_REVERT_DWELL_S,
};
pub use horizon_tiling::{
    compute_horizon_tile_boxes, compute_horizon_tiles, merge_tile_detections,
    reproject_tile_detection, HorizonTilePlan, HorizonTileSpec, HorizonTilingError,
    MergedDetections, TileDetection, MAX_HORIZON_TILES, MAX_MERGED_DETECTIONS,
};
pub use pnpl_ekf::{
    build_ksfo_28l_reference_features, check_runway_association, compute_hesse_line_from_points,
    compute_hybrid_conformal_raim_pl, project_runway_points_ned, solve_4dof_map_pnpl,
    solve_pnpl_4dof, wrap_angle_rad, ApproachEkf5Hz, ConformalRaimResult, EkfUpdateResult,
    MandatoryGoAroundLatch, PnplConfig, PnplEkfError, PnplSolution, RunwayAssociationReason,
    RunwayAssociationResult, CAT1_HAL_M, CAT1_VAL_M, KSFO_28L_WIDTH_M, KSFO_28R_LATERAL_OFFSET_M,
    KSFO_TAXIWAY_C_WIDTH_M, MAX_PNPL_KEYLINES, MAX_PNPL_KEYPOINTS, MAX_PNPL_RESIDUALS,
    R_BODY_CAM_FORWARD,
};
pub use rectify::{
    apply_homography_point, apply_homography_points, compute_horizon_rectification_homography,
    compute_oblique_homography_ned, evaluate_rectify_grid_mask, evaluate_rectify_pixel,
    invert_3x3_checked, r_body_cam_forward, r_body_cam_nadir, r_ned_body_zyx, ray_depression_deg,
    rectify_pixel, unrectify_pixel, HorizonRectificationHomography, Mat3, RectifyError,
    RectifyGridStats, RectifyPixelEval, DEFAULT_MIN_DEPRESSION_DEG, MIN_INTRINSIC_DET,
    MIN_PROJECTIVE_W,
};
