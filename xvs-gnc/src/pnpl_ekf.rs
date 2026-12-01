//! 4-DoF Horizon-Constrained Huber/Tukey-IRLS MAP-PnPL Solver, 5 Hz 11-State Approach EKF,
//! and Hybrid Range-Conditioned Conformal-RAIM `V-HPL`/`V-VPL` Protection Levels.
//!
//! Strictly obeys `CONVENTIONS.md` v1.0:
//! - Local runway-threshold NED (`[North, East, Down]`), BODY FRD, OpenCV CAM RDF (`0` ENU).
//! - Known roll & pitch reduce runway PnPL to 4-DoF `[t_n, t_e, t_d, psi_rad]`.
//! - Anisotropic `2x2` keypoint covariances whitened via PSD/NaN-guarded Cholesky.
//! - 11-state `ApproachEkf5Hz` enforces `dt > 0`, finiteness, `R` PSD check, Cholesky innovation
//!   inversion, Mahalanobis `d2 >= 0` fail-closed gating, and Joseph-form covariance updates.

use crate::rectify::{mat3_mul, r_ned_body_zyx, Mat3};

/// Forward camera `R_body_cam` from nominal rig specification (`F` camera).
pub const R_BODY_CAM_FORWARD: Mat3 = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

/// Maximum number of runway 3D keypoints supported in stack-allocated `no_std` PnPL solver.
pub const MAX_PNPL_KEYPOINTS: usize = 32;
/// Maximum number of runway Hesse keylines supported in stack-allocated `no_std` PnPL solver.
pub const MAX_PNPL_KEYLINES: usize = 16;
/// Maximum number of grouped 2D observation pairs (`keypoints + keylines`).
pub const MAX_PNPL_GROUPS: usize = MAX_PNPL_KEYPOINTS + MAX_PNPL_KEYLINES;
/// Maximum number of scalar whitened observation rows (`2 * MAX_PNPL_GROUPS`).
pub const MAX_PNPL_RESIDUALS: usize = 2 * MAX_PNPL_GROUPS;

/// Cat I Vertical Alert Limit (meters).
pub const CAT1_VAL_M: f64 = 10.0;
/// Cat I Horizontal Alert Limit (meters).
pub const CAT1_HAL_M: f64 = 40.0;
/// KSFO Runway 28L canonical width (meters).
pub const KSFO_28L_WIDTH_M: f64 = 61.0;
/// KSFO Taxiway C canonical width (meters).
pub const KSFO_TAXIWAY_C_WIDTH_M: f64 = 22.86;
/// KSFO parallel Runway 28R lateral separation (meters, 750 ft).
pub const KSFO_28R_LATERAL_OFFSET_M: f64 = 228.6;

/// Fail-closed error type for 4-DoF MAP-PnPL and 5 Hz Approach EKF operations.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PnplEkfError {
    /// Non-finite (`NaN` / `+/-Inf`) value in required geometric or kinematic input.
    NonFiniteInput,
    /// `dt` is non-finite or `<= 0.0`, or noise std is negative.
    InvalidTimeOrNoise,
    /// Keypoint / observation / covariance slice lengths do not match.
    DimensionMismatch,
    /// Input count exceeds stack capacity (`MAX_PNPL_KEYPOINTS` / `MAX_PNPL_KEYLINES`).
    CapacityExceeded,
    /// Keyline endpoint index out of bounds of `pts_ned`.
    KeylineIndexOutOfBounds,
    /// `keyline_sigmas_px` slice shorter than `keyline_pairs`.
    KeylineSigmasTooShort,
    /// Prior std contains a non-finite or `<= 0.0` entry.
    InvalidPriorStd,
    /// Initial EKF standard deviation is non-finite or `<= 0.0`.
    InvalidInitialStd,
}

/// Configuration for [`solve_pnpl_4dof`] / [`solve_4dof_map_pnpl`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PnplConfig {
    pub pitch_rad: f64,
    pub roll_rad: f64,
    pub init_pos_ned: [f64; 3],
    pub init_yaw_rad: f64,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub keyline_sigma_px: f64,
    pub huber_delta_sigma: f64,
    pub prior_pos_ned: Option<[f64; 3]>,
    pub prior_yaw_rad: Option<f64>,
    pub prior_std_4: [f64; 4],
    pub max_iters: usize,
    pub r_body_cam: Mat3,
}

impl PnplConfig {
    /// Construct a `PnplConfig` with standard OpenXVS defaults (`keyline_sigma_px = 1.5`,
    /// `huber_delta_sigma = 3.0`, `prior_std_4 = [500, 500, 200, 0.5]`, `max_iters = 25`,
    /// `r_body_cam = R_BODY_CAM_FORWARD`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn new(
        pitch_rad: f64,
        roll_rad: f64,
        init_pos_ned: [f64; 3],
        init_yaw_rad: f64,
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
    ) -> Self {
        Self {
            pitch_rad,
            roll_rad,
            init_pos_ned,
            init_yaw_rad,
            fx,
            fy,
            cx,
            cy,
            keyline_sigma_px: 1.5,
            huber_delta_sigma: 3.0,
            prior_pos_ned: None,
            prior_yaw_rad: None,
            prior_std_4: [500.0, 500.0, 200.0, 0.5],
            max_iters: 25,
            r_body_cam: R_BODY_CAM_FORWARD,
        }
    }
}

/// Result of 4-DoF Horizon-Constrained MAP-PnPL solver.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PnplSolution {
    /// Camera position `[N, E, D]` in runway-threshold NED (meters).
    pub pos_ned_m: [f64; 3],
    /// True heading `psi` wrapped to `[-pi, pi)` (radians).
    pub yaw_rad: f64,
    /// `(4, 4)` posterior covariance `(J_eff^T J_eff + P_prior^-1 + 1e-9 I)^-1`.
    pub cov_4x4: [[f64; 4]; 4],
    /// Active rows `0..obs_len` contain the effective `(M, 4)` observation Jacobian for V-RAIM.
    pub jacobian_obs: [[f64; 4]; MAX_PNPL_RESIDUALS],
    /// Active entries `0..obs_len` contain inverse-variance IRLS-weighted observation weights.
    pub weight_diag: [f64; MAX_PNPL_RESIDUALS],
    /// Number of active scalar residual rows `M = 2 * (n_kp + n_kl)`.
    pub obs_len: usize,
    pub rms_reproj_px: f64,
    pub chi2: f64,
    pub dof: usize,
    pub converged: bool,
    pub iterations: usize,
}

impl PnplSolution {
    /// Active `(M, 4)` observation Jacobian slice for V-RAIM slope computation.
    #[must_use]
    pub fn jacobian_rows(&self) -> &[[f64; 4]] {
        &self.jacobian_obs[..self.obs_len]
    }

    /// Active `(M,)` inverse-variance weight slice.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weight_diag[..self.obs_len]
    }
}

/// Result of 5 Hz Approach EKF PnPL measurement update.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EkfUpdateResult {
    pub accepted: bool,
    pub mahalanobis_sq: f64,
    pub gate_chi2: f64,
    pub pos_ned_m: [f64; 3],
    pub vel_ned_mps: [f64; 3],
    pub yaw_rad: f64,
}

/// Hybrid Range-Conditioned Conformal-RAIM protection level output.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ConformalRaimResult {
    pub v_hpl_m: f64,
    pub v_vpl_m: f64,
    pub cat1_hal_m: f64,
    pub cat1_val_m: f64,
    pub hpl_within_limit: bool,
    pub vpl_within_limit: bool,
    pub g_max_h: f64,
    pub g_max_v: f64,
    pub range_m: f64,
}

/// Reason code for parallel-runway / taxiway anti-misassociation gate.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RunwayAssociationReason {
    AssociatedNominal,
    TaxiwayOrWidthMismatch,
    ParallelRunwayLateralMismatch,
    WidthAndLateralMismatch,
    NonFiniteRunwayObservation,
}

impl RunwayAssociationReason {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AssociatedNominal => "ASSOCIATED_NOMINAL",
            Self::TaxiwayOrWidthMismatch => "TAXIWAY_OR_WIDTH_MISMATCH",
            Self::ParallelRunwayLateralMismatch => "PARALLEL_RUNWAY_LATERAL_MISMATCH",
            Self::WidthAndLateralMismatch => "WIDTH_AND_LATERAL_MISMATCH",
            Self::NonFiniteRunwayObservation => "NON_FINITE_RUNWAY_OBSERVATION",
        }
    }
}

/// Parallel-runway / taxiway width & lateral-offset anti-misassociation verdict.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RunwayAssociationResult {
    pub accepted: bool,
    pub width_ok: bool,
    pub lateral_ok: bool,
    pub observed_width_m: f64,
    pub expected_width_m: f64,
    pub lateral_offset_m: f64,
    pub reason: RunwayAssociationReason,
}

/// Wrap angle in radians to `[-pi, +pi)` using Euclidean modulo matching Python's `%`.
#[inline]
#[must_use]
pub fn wrap_angle_rad(angle: f64) -> f64 {
    let two_pi = core::f64::consts::TAU;
    let shifted = angle + core::f64::consts::PI;
    let rem = libm::fmod(shifted, two_pi);
    let pos = if rem < 0.0 { rem + two_pi } else { rem };
    let pos = if pos >= two_pi { 0.0 } else { pos };
    pos - core::f64::consts::PI
}

/// Return `(inv_L, var_u, var_v)` for a `2x2` covariance matrix, guarding non-finite/non-PSD inputs.
///
/// Matches `pnpl_ekf.py:_safe_spd_inv_cholesky_2x2` via exact closed-form `2x2` symmetric
/// eigendecomposition clipping whenever `c00 <= min_eig`, `c11 <= min_eig`, or `det <= min_eig^2`.
#[must_use]
pub fn safe_spd_inv_cholesky_2x2(cov_2x2: [[f64; 2]; 2], min_eig: f64) -> ([[f64; 2]; 2], f64, f64) {
    if !cov_2x2[0][0].is_finite()
        || !cov_2x2[0][1].is_finite()
        || !cov_2x2[1][0].is_finite()
        || !cov_2x2[1][1].is_finite()
    {
        return ([[1e-3, 0.0], [0.0, 1e-3]], 1e6, 1e6);
    }

    let m00 = cov_2x2[0][0];
    let m01 = 0.5 * (cov_2x2[0][1] + cov_2x2[1][0]);
    let m11 = cov_2x2[1][1];

    let mut c00 = m00 + min_eig;
    let mut c01 = m01;
    let mut c11 = m11 + min_eig;
    let det = c00 * c11 - c01 * c01;

    if c00 <= min_eig || c11 <= min_eig || det <= min_eig * min_eig {
        if m01 == 0.0 {
            c00 = m00.max(min_eig);
            c01 = 0.0;
            c11 = m11.max(min_eig);
        } else {
            let half_tr = 0.5 * (m00 + m11);
            let half_diff = 0.5 * (m00 - m11);
            let rad = libm::hypot(half_diff, m01);
            let lam1 = (half_tr + rad).max(min_eig);
            let lam2 = (half_tr - rad).max(min_eig);
            let (vx, vy) = if m00 >= m11 {
                let u = half_diff + rad;
                let n = libm::hypot(u, m01);
                (u / n, m01 / n)
            } else {
                let u = -half_diff + rad;
                let n = libm::hypot(m01, u);
                (m01 / n, u / n)
            };
            c00 = lam1 * vx * vx + lam2 * vy * vy;
            c01 = (lam1 - lam2) * vx * vy;
            c11 = lam1 * vy * vy + lam2 * vx * vx;
        }
    }

    let l00 = libm::sqrt(c00.max(min_eig));
    let l10 = c01 / l00;
    let l11_sq = c11 - l10 * l10;
    let l11 = libm::sqrt(l11_sq.max(min_eig));
    let inv_l00 = 1.0 / l00;
    let inv_l11 = 1.0 / l11;
    let inv_l = [[inv_l00, 0.0], [-l10 * inv_l00 * inv_l11, inv_l11]];
    (inv_l, c00.max(min_eig), c11.max(min_eig))
}

/// Build 12 canonical 3D runway keypoints in runway-threshold NED + 5 keyline endpoint pairs.
#[must_use]
pub fn build_ksfo_28l_reference_features(
    runway_width_m: f64,
    runway_length_m: f64,
    true_heading_deg: f64,
) -> ([[f64; 3]; 12], [(usize, usize); 5]) {
    let hdg = true_heading_deg * (core::f64::consts::PI / 180.0);
    let fwd = [libm::cos(hdg), libm::sin(hdg), 0.0];
    let right = [-libm::sin(hdg), libm::cos(hdg), 0.0];
    let hw = 0.5 * runway_width_m;
    let stations = [0.0, 300.0, 900.0, runway_length_m];

    let mut pts = [[0.0; 3]; 12];
    for (si, &s) in stations.iter().enumerate() {
        let c = [fwd[0] * s, fwd[1] * s, 0.0];
        pts[3 * si] = [c[0] - right[0] * hw, c[1] - right[1] * hw, 0.0];
        pts[3 * si + 1] = c;
        pts[3 * si + 2] = [c[0] + right[0] * hw, c[1] + right[1] * hw, 0.0];
    }
    let pairs = [(0, 9), (2, 11), (1, 10), (0, 2), (3, 5)];
    (pts, pairs)
}

/// Project 3D runway-NED points into OpenCV CAM pinhole pixels `(u, v)` and camera depth `z`.
#[allow(clippy::too_many_arguments)]
pub fn project_runway_points_ned(
    pts_ned: &[[f64; 3]],
    cam_pos_ned: [f64; 3],
    yaw_rad: f64,
    pitch_rad: f64,
    roll_rad: f64,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    r_body_cam: &Mat3,
    uv_out: &mut [[f64; 2]],
    z_out: &mut [f64],
) -> Result<(), PnplEkfError> {
    if pts_ned.len() != uv_out.len() || pts_ned.len() != z_out.len() {
        return Err(PnplEkfError::DimensionMismatch);
    }
    let r_ned_body = r_ned_body_zyx(yaw_rad, pitch_rad, roll_rad);
    let r_ned_cam = mat3_mul(&r_ned_body, r_body_cam);
    for (i, pt) in pts_ned.iter().enumerate() {
        let rel = [
            pt[0] - cam_pos_ned[0],
            pt[1] - cam_pos_ned[1],
            pt[2] - cam_pos_ned[2],
        ];
        let px = rel[0] * r_ned_cam[0][0] + rel[1] * r_ned_cam[1][0] + rel[2] * r_ned_cam[2][0];
        let py = rel[0] * r_ned_cam[0][1] + rel[1] * r_ned_cam[1][1] + rel[2] * r_ned_cam[2][1];
        let pz = rel[0] * r_ned_cam[0][2] + rel[1] * r_ned_cam[1][2] + rel[2] * r_ned_cam[2][2];
        let z_safe = if pz > 1e-6 { pz } else { 1e-6 };
        uv_out[i] = [fx * (px / z_safe) + cx, fy * (py / z_safe) + cy];
        z_out[i] = pz;
    }
    Ok(())
}

/// Compute canonical Hesse line `[rho, cos_theta, sin_theta]` passing through two 2D image points.
#[must_use]
pub fn compute_hesse_line_from_points(p0_uv: [f64; 2], p1_uv: [f64; 2]) -> [f64; 3] {
    let du = p1_uv[0] - p0_uv[0];
    let dv = p1_uv[1] - p0_uv[1];
    let norm = libm::hypot(du, dv);
    if norm < 1e-12 {
        return [0.0, 1.0, 0.0];
    }
    let mut nx = -dv / norm;
    let mut ny = du / norm;
    let mut rho = nx * p0_uv[0] + ny * p0_uv[1];
    if rho < 0.0 {
        rho = -rho;
        nx = -nx;
        ny = -ny;
    }
    [rho, nx, ny]
}

// ---- Exact 4x4 Linear Algebra Primitives (zero alloc, no_std, zero unsafe) ----

fn solve_4x4(a_in: &[[f64; 4]; 4], b_in: &[f64; 4]) -> Option<[f64; 4]> {
    let mut aug = [[0.0_f64; 5]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let v = a_in[i][j];
            if !v.is_finite() {
                return None;
            }
            aug[i][j] = v;
        }
        if !b_in[i].is_finite() {
            return None;
        }
        aug[i][4] = b_in[i];
    }

    for col in 0..4 {
        let mut pivot_row = col;
        let mut max_abs = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = r;
            }
        }
        if !max_abs.is_finite() || max_abs <= 1e-30 {
            return None;
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }
        let pivot = aug[col][col];
        for r in (col + 1)..4 {
            let factor = aug[r][col] / pivot;
            aug[r][col] = 0.0;
            for c in (col + 1)..5 {
                aug[r][c] -= factor * aug[col][c];
            }
        }
    }

    let mut x = [0.0_f64; 4];
    for i in (0..4).rev() {
        let mut sum = aug[i][4];
        for j in (i + 1)..4 {
            sum -= aug[i][j] * x[j];
        }
        let xi = sum / aug[i][i];
        if !xi.is_finite() {
            return None;
        }
        x[i] = xi;
    }
    Some(x)
}

fn invert_4x4(a_in: &[[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut aug = [[0.0_f64; 8]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let v = a_in[i][j];
            if !v.is_finite() {
                return None;
            }
            aug[i][j] = v;
        }
        aug[i][4 + i] = 1.0;
    }

    for col in 0..4 {
        let mut pivot_row = col;
        let mut max_abs = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = r;
            }
        }
        if !max_abs.is_finite() || max_abs <= 1e-30 {
            return None;
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }
        let diag = aug[col][col];
        for v in &mut aug[col][col..8] {
            *v /= diag;
        }
        for r in 0..4 {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            if factor != 0.0 {
                for c in col..8 {
                    aug[r][c] -= factor * aug[col][c];
                }
            }
        }
    }

    let mut inv = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let v = aug[i][4 + j];
            if !v.is_finite() {
                return None;
            }
            inv[i][j] = v;
        }
    }
    Some(inv)
}

/// Cyclic Jacobi symmetric `4x4` eigendecomposition (`A = V * diag(evals) * V^T`).
fn sym_eigen_4x4(a_sym: &[[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut a = *a_sym;
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    for _sweep in 0..64 {
        let mut max_off = 0.0_f64;
        let mut p_best = 0usize;
        let mut q_best = 1usize;
        for (p, row) in a.iter().enumerate() {
            for (q, &val) in row.iter().enumerate().skip(p + 1) {
                let ab = val.abs();
                if ab > max_off {
                    max_off = ab;
                    p_best = p;
                    q_best = q;
                }
            }
        }
        let diag_scale = a[0][0]
            .abs()
            .max(a[1][1].abs())
            .max(a[2][2].abs())
            .max(a[3][3].abs())
            .max(1.0);
        if max_off <= 1e-15 * diag_scale {
            break;
        }

        let p = p_best;
        let q = q_best;
        let apq = a[p][q];
        let app = a[p][p];
        let aqq = a[q][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + libm::hypot(1.0, tau))
        } else {
            -1.0 / (-tau + libm::hypot(1.0, tau))
        };
        let c = 1.0 / libm::hypot(1.0, t);
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for r in 0..4 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                let new_rp = c * arp - s * arq;
                let new_rq = s * arp + c * arq;
                a[r][p] = new_rp;
                a[p][r] = new_rp;
                a[r][q] = new_rq;
                a[q][r] = new_rq;
            }
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }

    ([a[0][0], a[1][1], a[2][2], a[3][3]], v)
}

fn pinv_sym_4x4(a_sym: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let (evals, v) = sym_eigen_4x4(a_sym);
    let max_eval = evals
        .iter()
        .map(|e| e.abs())
        .fold(0.0_f64, f64::max);
    let cutoff = 1e-15 * max_eval;
    let mut inv_e = [0.0_f64; 4];
    for i in 0..4 {
        if evals[i].abs() > cutoff {
            inv_e[i] = 1.0 / evals[i];
        }
    }
    let mut out = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += v[i][k] * inv_e[k] * v[j][k];
            }
            out[i][j] = s;
        }
    }
    out
}

fn cholesky_4x4(a: &[[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut l = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return None;
                }
                l[i][j] = libm::sqrt(sum);
            } else {
                let val = sum / l[j][j];
                if !val.is_finite() {
                    return None;
                }
                l[i][j] = val;
            }
        }
    }
    Some(l)
}

fn solve_lower_4x4(l: &[[f64; 4]; 4], b: &[f64; 4]) -> Option<[f64; 4]> {
    let mut y = [0.0_f64; 4];
    for i in 0..4 {
        let mut sum = b[i];
        for j in 0..i {
            sum -= l[i][j] * y[j];
        }
        let val = sum / l[i][i];
        if !val.is_finite() {
            return None;
        }
        y[i] = val;
    }
    Some(y)
}

fn solve_upper_lt_4x4(l: &[[f64; 4]; 4], y: &[f64; 4]) -> Option<[f64; 4]> {
    let mut x = [0.0_f64; 4];
    for i in (0..4).rev() {
        let mut sum = y[i];
        for j in (i + 1)..4 {
            sum -= l[j][i] * x[j];
        }
        let val = sum / l[i][i];
        if !val.is_finite() {
            return None;
        }
        x[i] = val;
    }
    Some(x)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum IrlsMode {
    Huber,
    Tukey,
}

fn median_slice(vals: &[f64]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    let mut buf = [0.0_f64; MAX_PNPL_GROUPS];
    buf[..n].copy_from_slice(vals);
    for i in 1..n {
        let key = buf[i];
        let mut j = i;
        while j > 0 && buf[j - 1] > key {
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = key;
    }
    if n % 2 == 1 {
        buf[n / 2]
    } else {
        0.5 * (buf[n / 2 - 1] + buf[n / 2])
    }
}

/// Solve 4-DoF Horizon-Constrained MAP-PnPL `[t_n, t_e, t_d, psi]` via Huber/Tukey-IRLS LM.
///
/// Exact port of `pnpl_ekf.py:solve_4dof_map_pnpl` with zero heap allocations.
pub fn solve_pnpl_4dof(
    pts_ned: &[[f64; 3]],
    obs_uv: &[[f64; 2]],
    obs_cov_2x2: &[[[f64; 2]; 2]],
    config: &PnplConfig,
    keyline_pairs: &[(usize, usize)],
    obs_keylines_hesse: &[[f64; 3]],
    keyline_sigmas_px: Option<&[f64]>,
) -> Result<PnplSolution, PnplEkfError> {
    let n_kp = pts_ned.len();
    if obs_uv.len() != n_kp || obs_cov_2x2.len() != n_kp {
        return Err(PnplEkfError::DimensionMismatch);
    }
    if n_kp > MAX_PNPL_KEYPOINTS {
        return Err(PnplEkfError::CapacityExceeded);
    }
    let has_lines = !keyline_pairs.is_empty() && !obs_keylines_hesse.is_empty();
    let n_kl = if has_lines { keyline_pairs.len() } else { 0 };
    if n_kl > MAX_PNPL_KEYLINES {
        return Err(PnplEkfError::CapacityExceeded);
    }
    if has_lines && obs_keylines_hesse.len() < n_kl {
        return Err(PnplEkfError::DimensionMismatch);
    }

    if !config.pitch_rad.is_finite()
        || !config.roll_rad.is_finite()
        || !config.init_yaw_rad.is_finite()
        || !config.init_pos_ned.iter().all(|v| v.is_finite())
        || !config.fx.is_finite()
        || !config.fy.is_finite()
        || !config.cx.is_finite()
        || !config.cy.is_finite()
        || !config.r_body_cam.iter().all(|r| r.iter().all(|v| v.is_finite()))
    {
        return Err(PnplEkfError::NonFiniteInput);
    }
    for pt in pts_ned {
        if !pt.iter().all(|v| v.is_finite()) {
            return Err(PnplEkfError::NonFiniteInput);
        }
    }
    for uv in obs_uv {
        if !uv[0].is_finite() || !uv[1].is_finite() {
            return Err(PnplEkfError::NonFiniteInput);
        }
    }

    // Precompute Cholesky inverse factors for anisotropic 2x2 keypoint covariances (PSD/NaN guarded)
    let mut inv_l_arr = [[[0.0_f64; 2]; 2]; MAX_PNPL_KEYPOINTS];
    let mut kp_w_diag = [0.0_f64; 2 * MAX_PNPL_KEYPOINTS];
    for i in 0..n_kp {
        let (inv_l, var_u, var_v) = safe_spd_inv_cholesky_2x2(obs_cov_2x2[i], 1e-6);
        inv_l_arr[i] = inv_l;
        kp_w_diag[2 * i] = 1.0 / var_u;
        kp_w_diag[2 * i + 1] = 1.0 / var_v;
    }

    let default_line_sig = if config.keyline_sigma_px.is_finite() {
        config.keyline_sigma_px.max(1e-3)
    } else {
        1.5
    };
    let mut inv_line_sigs = [0.0_f64; MAX_PNPL_KEYLINES];
    if has_lines {
        if let Some(sigs) = keyline_sigmas_px {
            if sigs.len() < n_kl {
                return Err(PnplEkfError::KeylineSigmasTooShort);
            }
            for k in 0..n_kl {
                let s = if sigs[k].is_finite() {
                    sigs[k].max(1e-3)
                } else {
                    default_line_sig
                };
                inv_line_sigs[k] = 1.0 / s;
            }
        } else {
            for sig in inv_line_sigs.iter_mut().take(n_kl) {
                *sig = 1.0 / default_line_sig;
            }
        }
        for k in 0..n_kl {
            let (i0, i1) = keyline_pairs[k];
            if i0 >= n_kp || i1 >= n_kp {
                return Err(PnplEkfError::KeylineIndexOutOfBounds);
            }
            if !obs_keylines_hesse[k].iter().all(|v| v.is_finite()) {
                return Err(PnplEkfError::NonFiniteInput);
            }
        }
    }

    let use_robust = config.huber_delta_sigma.is_finite() && config.huber_delta_sigma > 0.0;
    let delta = if use_robust {
        config.huber_delta_sigma
    } else {
        f64::INFINITY
    };

    let use_prior = config.prior_pos_ned.is_some() || config.prior_yaw_rad.is_some();
    let p_pos = config.prior_pos_ned.unwrap_or(config.init_pos_ned);
    let p_yaw = config.prior_yaw_rad.unwrap_or(config.init_yaw_rad);
    if use_prior
        && (!p_pos.iter().all(|v| v.is_finite())
            || !p_yaw.is_finite()
            || !config.prior_std_4.iter().all(|s| s.is_finite() && *s > 0.0))
    {
        return Err(PnplEkfError::InvalidPriorStd);
    }
    let x_prior = [p_pos[0], p_pos[1], p_pos[2], p_yaw];
    let mut inv_p_prior = [[0.0_f64; 4]; 4];
    if use_prior {
        for i in 0..4 {
            inv_p_prior[i][i] = 1.0 / (config.prior_std_4[i] * config.prior_std_4[i]);
        }
    }

    let r_pr_cam = mat3_mul(
        &r_ned_body_zyx(0.0, config.pitch_rad, config.roll_rad),
        &config.r_body_cam,
    );
    let n_groups = n_kp + n_kl;
    let n_res = 2 * n_groups;

    let eval_whitened = |state: &[f64; 4],
                         res_white: &mut [f64; MAX_PNPL_RESIDUALS],
                         raw_px: &mut [f64; 2 * MAX_PNPL_KEYPOINTS]| {
        let cy_y = libm::cos(state[3]);
        let sy_y = libm::sin(state[3]);
        let mut r_ned_cam = [[0.0_f64; 3]; 3];
        for j in 0..3 {
            r_ned_cam[0][j] = cy_y * r_pr_cam[0][j] - sy_y * r_pr_cam[1][j];
            r_ned_cam[1][j] = sy_y * r_pr_cam[0][j] + cy_y * r_pr_cam[1][j];
            r_ned_cam[2][j] = r_pr_cam[2][j];
        }

        let mut uv_pred = [[0.0_f64; 2]; MAX_PNPL_KEYPOINTS];
        for i in 0..n_kp {
            let rel0 = pts_ned[i][0] - state[0];
            let rel1 = pts_ned[i][1] - state[1];
            let rel2 = pts_ned[i][2] - state[2];
            let px = rel0 * r_ned_cam[0][0] + rel1 * r_ned_cam[1][0] + rel2 * r_ned_cam[2][0];
            let py = rel0 * r_ned_cam[0][1] + rel1 * r_ned_cam[1][1] + rel2 * r_ned_cam[2][1];
            let pz = rel0 * r_ned_cam[0][2] + rel1 * r_ned_cam[1][2] + rel2 * r_ned_cam[2][2];
            let inv_z = 1.0 / pz.max(1e-6);
            let u = config.fx * (px * inv_z) + config.cx;
            let v = config.fy * (py * inv_z) + config.cy;
            uv_pred[i] = [u, v];

            let du = u - obs_uv[i][0];
            let dv = v - obs_uv[i][1];
            raw_px[2 * i] = du;
            raw_px[2 * i + 1] = dv;

            let l = &inv_l_arr[i];
            res_white[2 * i] = l[0][0] * du + l[0][1] * dv;
            res_white[2 * i + 1] = l[1][0] * du + l[1][1] * dv;
        }

        if has_lines {
            for k in 0..n_kl {
                let (i0, i1) = keyline_pairs[k];
                let rho = obs_keylines_hesse[k][0];
                let ct = obs_keylines_hesse[k][1];
                let st = obs_keylines_hesse[k][2];
                let inv_s = inv_line_sigs[k];
                let d0 = (ct * uv_pred[i0][0] + st * uv_pred[i0][1] - rho) * inv_s;
                let d1 = (ct * uv_pred[i1][0] + st * uv_pred[i1][1] - rho) * inv_s;
                res_white[2 * n_kp + 2 * k] = d0;
                res_white[2 * n_kp + 2 * k + 1] = d1;
            }
        }
    };

    let group_norms_and_irls = |r_vec: &[f64; MAX_PNPL_RESIDUALS],
                                mode: IrlsMode,
                                w_elem: &mut [f64; MAX_PNPL_RESIDUALS],
                                norms_out: &mut [f64; MAX_PNPL_GROUPS]|
     -> f64 {
        if !use_robust || n_groups == 0 {
            let mut sq = 0.0;
            for i in 0..n_res {
                w_elem[i] = 1.0;
                sq += r_vec[i] * r_vec[i];
            }
            for n in norms_out.iter_mut().take(n_groups) {
                *n = 0.0;
            }
            return 0.5 * sq;
        }

        let mut obj_sum = 0.0;
        let c_cut = 2.5 * delta;
        let span = c_cut - delta;
        for g in 0..n_groups {
            let m = libm::hypot(r_vec[2 * g], r_vec[2 * g + 1]);
            norms_out[g] = m;
            let inlier = m <= delta;
            let (wg, obj) = if inlier {
                (1.0, 0.5 * m * m)
            } else {
                let m_safe = m.max(1e-12);
                match mode {
                    IrlsMode::Tukey => {
                        if m < c_cut {
                            let t = (m - delta) / span;
                            let one_m_t2 = 1.0 - t * t;
                            let w = (delta / m_safe) * (one_m_t2 * one_m_t2);
                            let t3 = t * t * t;
                            let o = 0.5 * delta * delta
                                + delta * span * (t - (2.0 / 3.0) * t3 + 0.2 * t3 * t * t);
                            (w, o)
                        } else {
                            (0.0, 0.5 * delta * delta + (8.0 / 15.0) * delta * span)
                        }
                    }
                    IrlsMode::Huber => (delta / m_safe, delta * (m - 0.5 * delta)),
                }
            };
            w_elem[2 * g] = wg;
            w_elem[2 * g + 1] = wg;
            obj_sum += obj;
        }
        obj_sum
    };

    // Exact analytical Jacobian d(res_white)/d([t_n, t_e, t_d, psi]) — zero FD cancellation noise
    let eval_jacobian = |state: &[f64; 4], j_mat: &mut [[f64; 4]; MAX_PNPL_RESIDUALS]| {
        let cy_y = libm::cos(state[3]);
        let sy_y = libm::sin(state[3]);
        let mut r_ned_cam = [[0.0_f64; 3]; 3];
        for j in 0..3 {
            r_ned_cam[0][j] = cy_y * r_pr_cam[0][j] - sy_y * r_pr_cam[1][j];
            r_ned_cam[1][j] = sy_y * r_pr_cam[0][j] + cy_y * r_pr_cam[1][j];
            r_ned_cam[2][j] = r_pr_cam[2][j];
        }

        // Per-keypoint pixel Jacobian du/dstate and dv/dstate (reused for keylines)
        let mut du_dstate = [[0.0_f64; 4]; MAX_PNPL_KEYPOINTS];
        let mut dv_dstate = [[0.0_f64; 4]; MAX_PNPL_KEYPOINTS];

        for i in 0..n_kp {
            let rel0 = pts_ned[i][0] - state[0];
            let rel1 = pts_ned[i][1] - state[1];
            let rel2 = pts_ned[i][2] - state[2];
            let px = rel0 * r_ned_cam[0][0] + rel1 * r_ned_cam[1][0] + rel2 * r_ned_cam[2][0];
            let py = rel0 * r_ned_cam[0][1] + rel1 * r_ned_cam[1][1] + rel2 * r_ned_cam[2][1];
            let pz = rel0 * r_ned_cam[0][2] + rel1 * r_ned_cam[1][2] + rel2 * r_ned_cam[2][2];

            let z_clamped = pz <= 1e-6;
            let inv_z = 1.0 / pz.max(1e-6);
            let inv_z2 = inv_z * inv_z;

            // d(p_cam)/d(t_n, t_e, t_d, psi):
            //   d(r_ned_cam[0])/dpsi = -r_ned_cam[1], d(r_ned_cam[1])/dpsi = +r_ned_cam[0]
            let dp_dpsi = [
                -rel0 * r_ned_cam[1][0] + rel1 * r_ned_cam[0][0],
                -rel0 * r_ned_cam[1][1] + rel1 * r_ned_cam[0][1],
                -rel0 * r_ned_cam[1][2] + rel1 * r_ned_cam[0][2],
            ];
            let dp_cols: [[f64; 3]; 4] = [
                [-r_ned_cam[0][0], -r_ned_cam[0][1], -r_ned_cam[0][2]],
                [-r_ned_cam[1][0], -r_ned_cam[1][1], -r_ned_cam[1][2]],
                [-r_ned_cam[2][0], -r_ned_cam[2][1], -r_ned_cam[2][2]],
                dp_dpsi,
            ];

            let l = &inv_l_arr[i];
            for col in 0..4 {
                let dpx = dp_cols[col][0];
                let dpy = dp_cols[col][1];
                let dpz = if z_clamped { 0.0 } else { dp_cols[col][2] };
                let du = config.fx * (dpx * inv_z - px * dpz * inv_z2);
                let dv = config.fy * (dpy * inv_z - py * dpz * inv_z2);
                du_dstate[i][col] = du;
                dv_dstate[i][col] = dv;
                j_mat[2 * i][col] = l[0][0] * du + l[0][1] * dv;
                j_mat[2 * i + 1][col] = l[1][0] * du + l[1][1] * dv;
            }
        }

        if has_lines {
            for k in 0..n_kl {
                let (i0, i1) = keyline_pairs[k];
                let ct = obs_keylines_hesse[k][1];
                let st = obs_keylines_hesse[k][2];
                let inv_s = inv_line_sigs[k];
                let r0 = 2 * n_kp + 2 * k;
                let r1 = r0 + 1;
                for col in 0..4 {
                    j_mat[r0][col] = (ct * du_dstate[i0][col] + st * dv_dstate[i0][col]) * inv_s;
                    j_mat[r1][col] = (ct * du_dstate[i1][col] + st * dv_dstate[i1][col]) * inv_s;
                }
            }
        }
    };

    let run_lm_phase = |x_init: [f64; 4], n_iters: usize, mode: IrlsMode| -> ([f64; 4], bool, usize) {
        let mut x_cur = x_init;
        let mut lam = 1e-3_f64;
        let mut conv = false;
        let mut used_iters = 0usize;

        let mut r_vec = [0.0_f64; MAX_PNPL_RESIDUALS];
        let mut r_cand = [0.0_f64; MAX_PNPL_RESIDUALS];
        let mut dummy_raw = [0.0_f64; 2 * MAX_PNPL_KEYPOINTS];
        let mut w_elem = [0.0_f64; MAX_PNPL_RESIDUALS];
        let mut w_dummy = [0.0_f64; MAX_PNPL_RESIDUALS];
        let mut norms_dummy = [0.0_f64; MAX_PNPL_GROUPS];
        let mut j_mat = [[0.0_f64; 4]; MAX_PNPL_RESIDUALS];

        for it in 1..=n_iters {
            used_iters = it;
            eval_whitened(&x_cur, &mut r_vec, &mut dummy_raw);
            let obj_obs = group_norms_and_irls(&r_vec, mode, &mut w_elem, &mut norms_dummy);
            eval_jacobian(&x_cur, &mut j_mat);

            let dx_prior = [
                x_cur[0] - x_prior[0],
                x_cur[1] - x_prior[1],
                x_cur[2] - x_prior[2],
                wrap_angle_rad(x_cur[3] - x_prior[3]),
            ];

            let mut h_mat = inv_p_prior;
            let mut g_vec = [0.0_f64; 4];
            for i in 0..4 {
                g_vec[i] = inv_p_prior[i][i] * dx_prior[i];
            }
            for row in 0..n_res {
                let w = w_elem[row];
                let jr = &j_mat[row];
                let rr = r_vec[row];
                for c1 in 0..4 {
                    let jw_c1 = jr[c1] * w;
                    g_vec[c1] += jw_c1 * rr;
                    for c2 in 0..4 {
                        h_mat[c1][c2] += jw_c1 * jr[c2];
                    }
                }
            }

            let mut prior_quad = 0.0;
            for i in 0..4 {
                prior_quad += dx_prior[i] * inv_p_prior[i][i] * dx_prior[i];
            }
            let cost_cur = obj_obs + 0.5 * prior_quad;

            let mut h_damped = h_mat;
            for i in 0..4 {
                h_damped[i][i] += lam * h_mat[i][i].max(1e-6);
            }
            let neg_g = [-g_vec[0], -g_vec[1], -g_vec[2], -g_vec[3]];
            let Some(step) = solve_4x4(&h_damped, &neg_g) else {
                lam *= 10.0;
                continue;
            };

            let x_cand = [
                x_cur[0] + step[0],
                x_cur[1] + step[1],
                x_cur[2] + step[2],
                wrap_angle_rad(x_cur[3] + step[3]),
            ];
            eval_whitened(&x_cand, &mut r_cand, &mut dummy_raw);
            let obj_cand = group_norms_and_irls(&r_cand, mode, &mut w_dummy, &mut norms_dummy);
            let dx_p_cand = [
                x_cand[0] - x_prior[0],
                x_cand[1] - x_prior[1],
                x_cand[2] - x_prior[2],
                wrap_angle_rad(x_cand[3] - x_prior[3]),
            ];
            let mut prior_quad_cand = 0.0;
            for i in 0..4 {
                prior_quad_cand += dx_p_cand[i] * inv_p_prior[i][i] * dx_p_cand[i];
            }
            let cost_cand = obj_cand + 0.5 * prior_quad_cand;

            if cost_cand <= cost_cur {
                x_cur = x_cand;
                lam = (lam * 0.3).max(1e-7);
                let pos_step_norm =
                    libm::sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2]);
                if pos_step_norm < 1e-5 && step[3].abs() < 1e-7 {
                    conv = true;
                    break;
                }
            } else {
                lam = (lam * 5.0).min(1e6);
            }
        }
        (x_cur, conv, used_iters)
    };

    let init_state = [
        config.init_pos_ned[0],
        config.init_pos_ned[1],
        config.init_pos_ned[2],
        config.init_yaw_rad,
    ];
    let (mut x, mut converged, mut iters) = run_lm_phase(init_state, config.max_iters, IrlsMode::Huber);

    let mut final_mode = IrlsMode::Huber;
    if use_robust {
        let mut r_mid = [0.0_f64; MAX_PNPL_RESIDUALS];
        let mut dummy_raw = [0.0_f64; 2 * MAX_PNPL_KEYPOINTS];
        let mut w_dummy = [0.0_f64; MAX_PNPL_RESIDUALS];
        let mut grp_norms = [0.0_f64; MAX_PNPL_GROUPS];
        eval_whitened(&x, &mut r_mid, &mut dummy_raw);
        let _ = group_norms_and_irls(&r_mid, IrlsMode::Huber, &mut w_dummy, &mut grp_norms);
        if n_groups >= 4 {
            let max_norm = grp_norms[..n_groups]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            let med_norm = median_slice(&grp_norms[..n_groups]);
            if max_norm > 2.5 * delta && med_norm <= 2.0 * delta {
                let p2_iters = (config.max_iters / 2).max(10);
                let (x_p2, conv_p2, iters_p2) = run_lm_phase(x, p2_iters, IrlsMode::Tukey);
                x = x_p2;
                converged = converged || conv_p2;
                iters += iters_p2;
                final_mode = IrlsMode::Tukey;
            }
        }
    }

    let mut r_final = [0.0_f64; MAX_PNPL_RESIDUALS];
    let mut raw_px = [0.0_f64; 2 * MAX_PNPL_KEYPOINTS];
    let mut w_irls = [0.0_f64; MAX_PNPL_RESIDUALS];
    let mut norms_final = [0.0_f64; MAX_PNPL_GROUPS];
    let mut j_raw = [[0.0_f64; 4]; MAX_PNPL_RESIDUALS];

    eval_whitened(&x, &mut r_final, &mut raw_px);
    let _ = group_norms_and_irls(&r_final, final_mode, &mut w_irls, &mut norms_final);
    eval_jacobian(&x, &mut j_raw);

    let mut j_eff = [[0.0_f64; 4]; MAX_PNPL_RESIDUALS];
    let mut h_final = inv_p_prior;
    let mut chi2 = 0.0_f64;
    for row in 0..n_res {
        let sw = libm::sqrt(w_irls[row].max(0.0));
        let r_eff = r_final[row] * sw;
        chi2 += r_eff * r_eff;
        for c in 0..4 {
            j_eff[row][c] = j_raw[row][c] * sw;
        }
        for c1 in 0..4 {
            for c2 in 0..4 {
                h_final[c1][c2] += j_eff[row][c1] * j_eff[row][c2];
            }
        }
    }

    let mut h_reg = [[0.0_f64; 4]; 4];
    let mut all_finite = true;
    for i in 0..4 {
        for j in 0..4 {
            let v = 0.5 * (h_final[i][j] + h_final[j][i]) + if i == j { 1e-9 } else { 0.0 };
            if !v.is_finite() {
                all_finite = false;
            }
            h_reg[i][j] = v;
        }
    }

    let cov_4x4 = if !all_finite {
        [
            [1e6, 0.0, 0.0, 0.0],
            [0.0, 1e6, 0.0, 0.0],
            [0.0, 0.0, 1e6, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    } else {
        let raw_cov = invert_4x4(&h_reg).unwrap_or_else(|| pinv_sym_4x4(&h_reg));
        let mut sym = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                sym[i][j] = 0.5 * (raw_cov[i][j] + raw_cov[j][i]);
            }
        }
        sym
    };

    let mut weight_diag = [0.0_f64; MAX_PNPL_RESIDUALS];
    for i in 0..(2 * n_kp) {
        weight_diag[i] = kp_w_diag[i] * w_irls[i];
    }
    if has_lines {
        for (k, &inv_sig) in inv_line_sigs.iter().enumerate().take(n_kl) {
            let kl_w = inv_sig * inv_sig;
            let idx0 = 2 * n_kp + 2 * k;
            weight_diag[idx0] = kl_w * w_irls[idx0];
            weight_diag[idx0 + 1] = kl_w * w_irls[idx0 + 1];
        }
    }

    let raw_count = 2 * n_kp;
    let rms_reproj_px = if raw_count > 0 {
        let mut sum_sq = 0.0;
        for &e in &raw_px[..raw_count] {
            sum_sq += e * e;
        }
        libm::sqrt(sum_sq / (raw_count as f64))
    } else {
        0.0
    };
    let dof = n_res.saturating_sub(4).max(1);

    Ok(PnplSolution {
        pos_ned_m: [x[0], x[1], x[2]],
        yaw_rad: x[3],
        cov_4x4,
        jacobian_obs: j_eff,
        weight_diag,
        obs_len: n_res,
        rms_reproj_px,
        chi2,
        dof,
        converged,
        iterations: iters,
    })
}

/// Alias for [`solve_pnpl_4dof`] matching the Python function name `solve_4dof_map_pnpl`.
#[inline]
pub fn solve_4dof_map_pnpl(
    pts_ned: &[[f64; 3]],
    obs_uv: &[[f64; 2]],
    obs_cov_2x2: &[[[f64; 2]; 2]],
    config: &PnplConfig,
    keyline_pairs: &[(usize, usize)],
    obs_keylines_hesse: &[[f64; 3]],
    keyline_sigmas_px: Option<&[f64]>,
) -> Result<PnplSolution, PnplEkfError> {
    solve_pnpl_4dof(
        pts_ned,
        obs_uv,
        obs_cov_2x2,
        config,
        keyline_pairs,
        obs_keylines_hesse,
        keyline_sigmas_px,
    )
}

/// 5 Hz 11-state Approach EKF `[t_n, t_e, t_d, v_n, v_e, v_d, psi, b_an, b_ae, b_ad, b_gz]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ApproachEkf5Hz {
    x: [f64; Self::STATE_DIM],
    p_cov: [[f64; Self::STATE_DIM]; Self::STATE_DIM],
}

impl ApproachEkf5Hz {
    /// Number of EKF states.
    pub const STATE_DIM: usize = 11;
    /// Default 4-DoF chi-square Mahalanobis gate (`p = 0.01`, `dof = 4`).
    pub const DEFAULT_GATE_CHI2: f64 = 13.277;

    /// Construct a new `ApproachEkf5Hz` with fail-closed validation on all inputs.
    pub fn new(
        init_pos_ned: [f64; 3],
        init_vel_ned: [f64; 3],
        init_yaw_rad: f64,
        init_pos_std_m: f64,
        init_vel_std_mps: f64,
        init_yaw_std_rad: f64,
    ) -> Result<Self, PnplEkfError> {
        if !init_pos_ned.iter().all(|v| v.is_finite())
            || !init_vel_ned.iter().all(|v| v.is_finite())
            || !init_yaw_rad.is_finite()
        {
            return Err(PnplEkfError::NonFiniteInput);
        }
        if !init_pos_std_m.is_finite()
            || init_pos_std_m <= 0.0
            || !init_vel_std_mps.is_finite()
            || init_vel_std_mps <= 0.0
            || !init_yaw_std_rad.is_finite()
            || init_yaw_std_rad <= 0.0
        {
            return Err(PnplEkfError::InvalidInitialStd);
        }

        let mut x = [0.0_f64; Self::STATE_DIM];
        x[0] = init_pos_ned[0];
        x[1] = init_pos_ned[1];
        x[2] = init_pos_ned[2];
        x[3] = init_vel_ned[0];
        x[4] = init_vel_ned[1];
        x[5] = init_vel_ned[2];
        x[6] = wrap_angle_rad(init_yaw_rad);

        let mut p_cov = [[0.0_f64; Self::STATE_DIM]; Self::STATE_DIM];
        let diag = [
            init_pos_std_m * init_pos_std_m,
            init_pos_std_m * init_pos_std_m,
            init_pos_std_m * init_pos_std_m,
            init_vel_std_mps * init_vel_std_mps,
            init_vel_std_mps * init_vel_std_mps,
            init_vel_std_mps * init_vel_std_mps,
            init_yaw_std_rad * init_yaw_std_rad,
            0.05 * 0.05,
            0.05 * 0.05,
            0.05 * 0.05,
            0.005 * 0.005,
        ];
        for (i, &d) in diag.iter().enumerate() {
            p_cov[i][i] = d;
        }
        Ok(Self { x, p_cov })
    }

    /// Construct with default initial standard deviations `(15.0 m, 3.0 m/s, 0.05 rad)`.
    pub fn with_default_stds(
        init_pos_ned: [f64; 3],
        init_vel_ned: [f64; 3],
        init_yaw_rad: f64,
    ) -> Result<Self, PnplEkfError> {
        Self::new(init_pos_ned, init_vel_ned, init_yaw_rad, 15.0, 3.0, 0.05)
    }

    #[must_use]
    pub const fn state(&self) -> &[f64; Self::STATE_DIM] {
        &self.x
    }

    #[must_use]
    pub const fn pos_ned_m(&self) -> [f64; 3] {
        [self.x[0], self.x[1], self.x[2]]
    }

    #[must_use]
    pub const fn vel_ned_mps(&self) -> [f64; 3] {
        [self.x[3], self.x[4], self.x[5]]
    }

    #[must_use]
    pub const fn yaw_rad(&self) -> f64 {
        self.x[6]
    }

    #[must_use]
    pub const fn cov_11x11(&self) -> &[[f64; Self::STATE_DIM]; Self::STATE_DIM] {
        &self.p_cov
    }

    /// Extract the 4-DoF `[N, E, D, psi]` posterior covariance submatrix (`indices [0, 1, 2, 6]`).
    #[must_use]
    pub const fn cov_4x4(&self) -> [[f64; 4]; 4] {
        const IDX: [usize; 4] = [0, 1, 2, 6];
        [
            [
                self.p_cov[IDX[0]][IDX[0]],
                self.p_cov[IDX[0]][IDX[1]],
                self.p_cov[IDX[0]][IDX[2]],
                self.p_cov[IDX[0]][IDX[3]],
            ],
            [
                self.p_cov[IDX[1]][IDX[0]],
                self.p_cov[IDX[1]][IDX[1]],
                self.p_cov[IDX[1]][IDX[2]],
                self.p_cov[IDX[1]][IDX[3]],
            ],
            [
                self.p_cov[IDX[2]][IDX[0]],
                self.p_cov[IDX[2]][IDX[1]],
                self.p_cov[IDX[2]][IDX[2]],
                self.p_cov[IDX[2]][IDX[3]],
            ],
            [
                self.p_cov[IDX[3]][IDX[0]],
                self.p_cov[IDX[3]][IDX[1]],
                self.p_cov[IDX[3]][IDX[2]],
                self.p_cov[IDX[3]][IDX[3]],
            ],
        ]
    }

    /// Propagate 11-state kinematics and covariance over `dt > 0` (default `0.2 s = 5 Hz`).
    pub fn predict(
        &mut self,
        accel_ned_mps2: [f64; 3],
        yaw_rate_rad_s: f64,
        dt: f64,
        sigma_accel: f64,
        sigma_gyro_z: f64,
    ) -> Result<(), PnplEkfError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(PnplEkfError::InvalidTimeOrNoise);
        }
        if !accel_ned_mps2.iter().all(|v| v.is_finite())
            || !yaw_rate_rad_s.is_finite()
            || !sigma_accel.is_finite()
            || sigma_accel < 0.0
            || !sigma_gyro_z.is_finite()
            || sigma_gyro_z < 0.0
        {
            return Err(PnplEkfError::InvalidTimeOrNoise);
        }

        let a_corr = [
            accel_ned_mps2[0] - self.x[7],
            accel_ned_mps2[1] - self.x[8],
            accel_ned_mps2[2] - self.x[9],
        ];
        let wz_corr = yaw_rate_rad_s - self.x[10];
        let half_dt2 = 0.5 * dt * dt;

        for i in 0..3 {
            self.x[i] += self.x[3 + i] * dt + half_dt2 * a_corr[i];
            self.x[3 + i] += a_corr[i] * dt;
        }
        self.x[6] = wrap_angle_rad(self.x[6] + wz_corr * dt);

        // Build exact F matrix (11x11)
        let mut f_mat = [[0.0_f64; Self::STATE_DIM]; Self::STATE_DIM];
        for (i, row) in f_mat.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        for i in 0..3 {
            f_mat[i][3 + i] = dt;
            f_mat[i][7 + i] = -half_dt2;
            f_mat[3 + i][7 + i] = -dt;
        }
        f_mat[6][10] = -dt;

        // FP = F @ P
        let mut fp = [[0.0_f64; Self::STATE_DIM]; Self::STATE_DIM];
        for i in 0..Self::STATE_DIM {
            for j in 0..Self::STATE_DIM {
                let mut sum = 0.0;
                for k in 0..Self::STATE_DIM {
                    if f_mat[i][k] != 0.0 {
                        sum += f_mat[i][k] * self.p_cov[k][j];
                    }
                }
                fp[i][j] = sum;
            }
        }

        // P_next = FP @ F^T + Q
        let q_pos = (0.5 * sigma_accel * dt * dt) * (0.5 * sigma_accel * dt * dt) + 1e-4;
        let q_vel = (sigma_accel * dt) * (sigma_accel * dt);
        let q_yaw = (sigma_gyro_z * dt) * (sigma_gyro_z * dt);
        let q_ba = (1e-3 * 1e-3) * dt;
        let q_bg = (1e-4 * 1e-4) * dt;
        let q_diag = [
            q_pos, q_pos, q_pos, q_vel, q_vel, q_vel, q_yaw, q_ba, q_ba, q_ba, q_bg,
        ];

        let mut p_next = [[0.0_f64; Self::STATE_DIM]; Self::STATE_DIM];
        for i in 0..Self::STATE_DIM {
            for j in 0..Self::STATE_DIM {
                let mut sum = 0.0;
                for k in 0..Self::STATE_DIM {
                    if f_mat[j][k] != 0.0 {
                        sum += fp[i][k] * f_mat[j][k];
                    }
                }
                if i == j {
                    sum += q_diag[i];
                }
                p_next[i][j] = sum;
            }
        }

        for i in 0..Self::STATE_DIM {
            for j in 0..Self::STATE_DIM {
                self.p_cov[i][j] = 0.5 * (p_next[i][j] + p_next[j][i]);
            }
        }
        Ok(())
    }

    /// Mahalanobis-gated 4-DoF PnPL measurement update with Joseph-form PSD covariance update.
    #[must_use]
    pub fn update_pnpl(
        &mut self,
        pos_ned_meas: [f64; 3],
        yaw_meas_rad: f64,
        r_4x4: &[[f64; 4]; 4],
        gate_chi2: f64,
    ) -> EkfUpdateResult {
        let reject = |ekf: &Self, d2: f64| EkfUpdateResult {
            accepted: false,
            mahalanobis_sq: d2,
            gate_chi2,
            pos_ned_m: ekf.pos_ned_m(),
            vel_ned_mps: ekf.vel_ned_mps(),
            yaw_rad: ekf.yaw_rad(),
        };

        let z = [pos_ned_meas[0], pos_ned_meas[1], pos_ned_meas[2], yaw_meas_rad];
        if !z.iter().all(|v| v.is_finite())
            || !r_4x4.iter().all(|row| row.iter().all(|v| v.is_finite()))
            || !gate_chi2.is_finite()
            || gate_chi2 < 0.0
        {
            return reject(self, f64::INFINITY);
        }

        let mut r_sym = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                r_sym[i][j] = 0.5 * (r_4x4[i][j] + r_4x4[j][i]);
            }
        }
        let (r_eigs, _) = sym_eigen_4x4(&r_sym);
        let min_r_eig = r_eigs.iter().copied().fold(f64::INFINITY, f64::min);
        if !min_r_eig.is_finite() || min_r_eig < -1e-9 {
            return reject(self, f64::INFINITY);
        }

        let y_inn = [
            z[0] - self.x[0],
            z[1] - self.x[1],
            z[2] - self.x[2],
            wrap_angle_rad(z[3] - self.x[6]),
        ];

        // S = H @ P @ H^T + R_sym where H selects indices [0, 1, 2, 6]
        const H_IDX: [usize; 4] = [0, 1, 2, 6];
        let mut s_mat = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                s_mat[i][j] = self.p_cov[H_IDX[i]][H_IDX[j]] + r_sym[i][j];
            }
        }
        for i in 0..4 {
            for j in 0..4 {
                let v = 0.5 * (s_mat[i][j] + s_mat[j][i]);
                if !v.is_finite() {
                    return reject(self, f64::INFINITY);
                }
                s_mat[i][j] = v;
            }
        }

        let Some(chol_s) = cholesky_4x4(&s_mat) else {
            return reject(self, f64::INFINITY);
        };
        let Some(w_inn) = solve_lower_4x4(&chol_s, &y_inn) else {
            return reject(self, f64::INFINITY);
        };

        // s_inv = chol_s^{-T} @ chol_s^{-1}
        let mut s_inv = [[0.0_f64; 4]; 4];
        for col in 0..4 {
            let mut e = [0.0_f64; 4];
            e[col] = 1.0;
            let Some(u) = solve_lower_4x4(&chol_s, &e) else {
                return reject(self, f64::INFINITY);
            };
            let Some(v) = solve_upper_lt_4x4(&chol_s, &u) else {
                return reject(self, f64::INFINITY);
            };
            for row in 0..4 {
                s_inv[row][col] = v[row];
            }
        }

        let d2 = w_inn[0] * w_inn[0]
            + w_inn[1] * w_inn[1]
            + w_inn[2] * w_inn[2]
            + w_inn[3] * w_inn[3];
        if !(d2.is_finite() && d2 >= 0.0 && d2 <= gate_chi2) {
            return reject(self, d2);
        }

        // K = P @ H^T @ S^-1  (11 x 4)
        let mut k_gain = [[0.0_f64; 4]; Self::STATE_DIM];
        for i in 0..Self::STATE_DIM {
            for j in 0..4 {
                let mut sum = 0.0;
                for m in 0..4 {
                    sum += self.p_cov[i][H_IDX[m]] * s_inv[m][j];
                }
                k_gain[i][j] = sum;
            }
        }

        for (i, k_row) in k_gain.iter().enumerate() {
            let mut delta_x = 0.0;
            for j in 0..4 {
                delta_x += k_row[j] * y_inn[j];
            }
            self.x[i] += delta_x;
        }
        self.x[6] = wrap_angle_rad(self.x[6]);

        // Joseph-form update: P = (I - K H) P (I - K H)^T + K R_sym K^T
        let mut i_kh = [[0.0_f64; Self::STATE_DIM]; Self::STATE_DIM];
        for i in 0..Self::STATE_DIM {
            i_kh[i][i] = 1.0;
            for m in 0..4 {
                i_kh[i][H_IDX[m]] -= k_gain[i][m];
            }
        }

        let mut tmp_p = [[0.0_f64; Self::STATE_DIM]; Self::STATE_DIM];
        for i in 0..Self::STATE_DIM {
            for j in 0..Self::STATE_DIM {
                let mut sum = 0.0;
                for k in 0..Self::STATE_DIM {
                    sum += i_kh[i][k] * self.p_cov[k][j];
                }
                tmp_p[i][j] = sum;
            }
        }

        let mut kr = [[0.0_f64; 4]; Self::STATE_DIM];
        for i in 0..Self::STATE_DIM {
            for j in 0..4 {
                let mut sum = 0.0;
                for m in 0..4 {
                    sum += k_gain[i][m] * r_sym[m][j];
                }
                kr[i][j] = sum;
            }
        }

        let mut p_new = [[0.0_f64; Self::STATE_DIM]; Self::STATE_DIM];
        for i in 0..Self::STATE_DIM {
            for j in 0..Self::STATE_DIM {
                let mut sum = 0.0;
                for k in 0..Self::STATE_DIM {
                    sum += tmp_p[i][k] * i_kh[j][k];
                }
                for m in 0..4 {
                    sum += kr[i][m] * k_gain[j][m];
                }
                p_new[i][j] = sum;
            }
        }

        for i in 0..Self::STATE_DIM {
            for j in 0..Self::STATE_DIM {
                self.p_cov[i][j] = 0.5 * (p_new[i][j] + p_new[j][i]);
            }
        }

        EkfUpdateResult {
            accepted: true,
            mahalanobis_sq: d2,
            gate_chi2,
            pos_ned_m: self.pos_ned_m(),
            vel_ned_mps: self.vel_ned_mps(),
            yaw_rad: self.yaw_rad(),
        }
    }

    /// Compute Hybrid Range-Conditioned Conformal-RAIM `V-HPL` & `V-VPL` using this EKF's
    /// fused 4-DoF `[N, E, D, psi]` posterior covariance.
    #[must_use]
    pub fn compute_hpl_vpl(
        &self,
        jacobian_obs: &[[f64; 4]],
        range_m: f64,
        conformal_quantile_rad: f64,
    ) -> ConformalRaimResult {
        let cov4 = self.cov_4x4();
        compute_hybrid_conformal_raim_pl(
            jacobian_obs,
            &cov4,
            range_m,
            conformal_quantile_rad,
            5.33,
            5.33,
            CAT1_HAL_M,
            CAT1_VAL_M,
        )
    }
}

/// Compute Hybrid Range-Conditioned Conformal-RAIM `V-HPL` & `V-VPL` (fail-closed on `NaN`/`Inf`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn compute_hybrid_conformal_raim_pl(
    jacobian_obs: &[[f64; 4]],
    cov_4x4: &[[f64; 4]; 4],
    range_m: f64,
    conformal_quantile_rad: f64,
    p_bias_fault_sigma: f64,
    k_ffmd: f64,
    cat1_hal_m: f64,
    cat1_val_m: f64,
) -> ConformalRaimResult {
    let j_finite = jacobian_obs
        .iter()
        .all(|row| row.iter().all(|v| v.is_finite()));
    let c_finite = cov_4x4.iter().all(|row| row.iter().all(|v| v.is_finite()));

    if !(j_finite
        && c_finite
        && range_m.is_finite()
        && range_m >= 0.0
        && conformal_quantile_rad.is_finite()
        && conformal_quantile_rad >= 0.0
        && p_bias_fault_sigma.is_finite()
        && k_ffmd.is_finite())
    {
        return ConformalRaimResult {
            v_hpl_m: f64::INFINITY,
            v_vpl_m: f64::INFINITY,
            cat1_hal_m,
            cat1_val_m,
            hpl_within_limit: false,
            vpl_within_limit: false,
            g_max_h: f64::INFINITY,
            g_max_v: f64::INFINITY,
            range_m: if range_m.is_finite() {
                range_m
            } else {
                f64::INFINITY
            },
        };
    }

    let mut g_max_h = 0.0_f64;
    let mut g_max_v = 0.0_f64;

    for j_row in jacobian_obs {
        let mut s_col = [0.0_f64; 4];
        for r in 0..4 {
            s_col[r] = cov_4x4[r][0] * j_row[0]
                + cov_4x4[r][1] * j_row[1]
                + cov_4x4[r][2] * j_row[2]
                + cov_4x4[r][3] * j_row[3];
        }
        let h_ii = j_row[0] * s_col[0]
            + j_row[1] * s_col[1]
            + j_row[2] * s_col[2]
            + j_row[3] * s_col[3];
        let s_par = (1.0 - h_ii).max(1e-6);
        let inv_sqrt_s_par = 1.0 / libm::sqrt(s_par);

        let gh = libm::hypot(s_col[0], s_col[1]) * inv_sqrt_s_par;
        let gv = s_col[2].abs() * inv_sqrt_s_par;
        if gh > g_max_h {
            g_max_h = gh;
        }
        if gv > g_max_v {
            g_max_v = gv;
        }
    }

    let sigma_h = libm::sqrt((cov_4x4[0][0] + cov_4x4[1][1]).max(0.0));
    let sigma_v = libm::sqrt(cov_4x4[2][2].max(0.0));
    let q_conf_m = range_m * conformal_quantile_rad;

    let k_md = 3.29;
    let hpl_h0 = k_ffmd * sigma_h;
    let hpl_h1 = g_max_h * p_bias_fault_sigma + k_md * sigma_h;
    let vpl_h0 = k_ffmd * sigma_v;
    let vpl_h1 = g_max_v * p_bias_fault_sigma + k_md * sigma_v;

    let v_hpl = hpl_h0.max(hpl_h1) + q_conf_m;
    let v_vpl = vpl_h0.max(vpl_h1) + 0.5 * q_conf_m;

    let hpl_ok = v_hpl.is_finite() && v_hpl <= cat1_hal_m;
    let vpl_ok = v_vpl.is_finite() && v_vpl <= cat1_val_m;

    ConformalRaimResult {
        v_hpl_m: v_hpl,
        v_vpl_m: v_vpl,
        cat1_hal_m,
        cat1_val_m,
        hpl_within_limit: hpl_ok,
        vpl_within_limit: vpl_ok,
        g_max_h,
        g_max_v,
        range_m,
    }
}

/// Anti-misassociation gate rejecting Taxiway C (`22.86 m`) and parallel Runway 28R (`228.6 m`).
#[must_use]
pub fn check_runway_association(
    observed_width_m: f64,
    lateral_offset_m: f64,
    expected_width_m: f64,
    width_rel_tol: f64,
    max_lateral_offset_m: f64,
) -> RunwayAssociationResult {
    if !(observed_width_m.is_finite()
        && lateral_offset_m.is_finite()
        && expected_width_m.is_finite()
        && expected_width_m > 0.0
        && width_rel_tol.is_finite()
        && max_lateral_offset_m.is_finite())
    {
        return RunwayAssociationResult {
            accepted: false,
            width_ok: false,
            lateral_ok: false,
            observed_width_m,
            expected_width_m,
            lateral_offset_m,
            reason: RunwayAssociationReason::NonFiniteRunwayObservation,
        };
    }

    let rel_width_err = (observed_width_m - expected_width_m).abs() / expected_width_m;
    let width_ok = rel_width_err <= width_rel_tol;
    let lateral_ok = lateral_offset_m.abs() <= max_lateral_offset_m;
    let reason = match (width_ok, lateral_ok) {
        (false, false) => RunwayAssociationReason::WidthAndLateralMismatch,
        (false, true) => RunwayAssociationReason::TaxiwayOrWidthMismatch,
        (true, false) => RunwayAssociationReason::ParallelRunwayLateralMismatch,
        (true, true) => RunwayAssociationReason::AssociatedNominal,
    };

    RunwayAssociationResult {
        accepted: width_ok && lateral_ok,
        width_ok,
        lateral_ok,
        observed_width_m,
        expected_width_m,
        lateral_offset_m,
        reason,
    }
}

/// Non-resettable Mandatory Go-Around safety latch during active approach.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MandatoryGoAroundLatch {
    pub cat1_val_m: f64,
    pub cat1_hal_m: f64,
    pub latched: bool,
}

impl Default for MandatoryGoAroundLatch {
    fn default() -> Self {
        Self::new(CAT1_VAL_M, CAT1_HAL_M)
    }
}

impl MandatoryGoAroundLatch {
    #[must_use]
    pub const fn new(cat1_val_m: f64, cat1_hal_m: f64) -> Self {
        Self {
            cat1_val_m,
            cat1_hal_m,
            latched: false,
        }
    }

    /// Update latch fail-closed. `ack_reset` is strictly ignored while `approach_active == true`.
    pub fn step(
        &mut self,
        approach_active: bool,
        v_vpl_m: f64,
        v_hpl_m: f64,
        association_ok: bool,
        ack_reset: bool,
    ) -> bool {
        let vpl_fault = !(v_vpl_m.is_finite() && v_vpl_m <= self.cat1_val_m);
        let hpl_fault = !(v_hpl_m.is_finite() && v_hpl_m <= self.cat1_hal_m);
        let assoc_fault = !association_ok;

        if approach_active {
            if vpl_fault || hpl_fault || assoc_fault {
                self.latched = true;
            }
            return self.latched;
        }
        if ack_reset {
            self.latched = false;
        }
        self.latched
    }
}
