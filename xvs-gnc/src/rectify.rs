//! Horizon-gravity camera rectification strictly in NED / BODY-FRD / CAM-RDF frames.
//!
//! Zero internal ENU coordinates anywhere:
//! - NED: x North, y East, z Down
//! - BODY (FRD): x Forward, y Right wing, z Down
//! - CAM (OpenCV RDF): x Right, y Down, z Forward (optical axis)
//! - Intrinsic Z-Y-X Euler angles: `R_ned_body = Rz(yaw) @ Ry(pitch) @ Rx(roll)`
//! - Strictly guards `w <= 1e-6` (behind-camera / above-horizon singularity), `depression >= 15 deg`
//!   grazing-angle validity mask, and singular `3x3` `K_cam` / `K_rect` fail-closed rejection.

/// Minimum projective denominator `w` accepted before rejecting behind-camera / horizon rays.
pub const MIN_PROJECTIVE_W: f64 = 1e-6;
/// Default minimum downward NED ray depression angle (degrees) for valid rectified pixels.
pub const DEFAULT_MIN_DEPRESSION_DEG: f64 = 15.0;
/// Minimum determinant magnitude for a non-singular `3x3` intrinsic matrix `K`.
pub const MIN_INTRINSIC_DET: f64 = 1e-12;

/// Row-major `3x3` `f64` matrix.
pub type Mat3 = [[f64; 3]; 3];

/// Fail-closed error type for oblique-to-nadir projective rectification.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum RectifyError {
    /// Non-finite scalar or matrix element (`NaN` or `+/-Inf`).
    NonFiniteInput,
    /// Singular or ill-conditioned `3x3` intrinsic matrix (`|det| < 1e-12` or non-finite inverse).
    SingularIntrinsicMatrix,
    /// `min_w` is non-finite or `<= 0.0`.
    InvalidMinW,
    /// `min_depression_deg` is non-finite or outside `[0.0, 90.0)`.
    InvalidMinDepression,
    /// Input or output grid dimensions are zero.
    InvalidDimensions,
    /// Projective ray fell behind camera plane or above horizon (`w <= min_w`).
    BehindCameraOrHorizon { min_w: f64 },
    /// Caller-supplied output slice length does not match input length.
    OutputBufferLengthMismatch,
}

/// Output of [`compute_horizon_rectification_homography`] / [`compute_oblique_homography_ned`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HorizonRectificationHomography {
    /// `(3, 3)` homography mapping `cam -> horizon-rectified` pixel coordinates.
    pub h_rect: Mat3,
    /// `(3, 3)` exact analytical inverse mapping `horizon-rectified -> cam` pixel coordinates.
    pub h_inv: Mat3,
    /// `(3, 3)` `SO(3)` rotation from actual CAM frame to horizon-leveled virtual CAM frame.
    pub r_rect_cam: Mat3,
}

/// Per-pixel inverse-warp and depression-angle evaluation result.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RectifyPixelEval {
    /// Source image `u` coordinate (`-10.0` if `!valid_w`).
    pub src_u: f64,
    /// Source image `v` coordinate (`-10.0` if `!valid_w`).
    pub src_v: f64,
    /// Projective denominator `w`.
    pub w: f64,
    /// Downward NED ray depression angle in degrees (`[-90, +90]`).
    pub depression_deg: f64,
    /// `true` iff warped coordinates are finite and `w > min_w`.
    pub valid_w: bool,
    /// `true` iff `valid_w` and `(src_u, src_v)` lies inside `[0, W_in-1] x [0, H_in-1]`.
    pub in_bounds: bool,
    /// `true` iff `in_bounds` and `depression_deg >= min_depression_deg`.
    pub valid: bool,
}

/// Aggregate validity statistics across a rectified output grid `(H_out, W_out)`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RectifyGridStats {
    pub valid_count: usize,
    pub total_count: usize,
    pub valid_fraction: f64,
    pub actual_min_depression_deg: f64,
}

#[inline]
pub(crate) fn mat3_is_finite(m: &Mat3) -> bool {
    for row in m {
        for &v in row {
            if !v.is_finite() {
                return false;
            }
        }
    }
    true
}

#[inline]
pub(crate) fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
pub(crate) fn mat3_transpose(m: &Mat3) -> Mat3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

#[inline]
pub(crate) fn mat3_vec3(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Intrinsic Z-Y-X rotation `R_ned_body = Rz(yaw) @ Ry(pitch) @ Rx(roll)` (`CONVENTIONS.md` §4).
#[must_use]
pub fn r_ned_body_zyx(yaw_rad: f64, pitch_rad: f64, roll_rad: f64) -> Mat3 {
    let cy = libm::cos(yaw_rad);
    let sy = libm::sin(yaw_rad);
    let cp = libm::cos(pitch_rad);
    let sp = libm::sin(pitch_rad);
    let cr = libm::cos(roll_rad);
    let sr = libm::sin(roll_rad);

    let rz = [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]];
    let ry = [[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]];
    let rx = [[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]];
    mat3_mul(&mat3_mul(&rz, &ry), &rx)
}

/// `R_body_cam` for nominal Forward camera `F`: cam `x -> body +y` (Right), `y -> +z` (Down), `z -> +x` (Fwd).
#[must_use]
pub const fn r_body_cam_forward() -> Mat3 {
    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
}

/// `R_body_cam` for nominal Downward/Nadir camera `D`: cam `x -> body +y` (Right), `y -> -x` (Aft), `z -> +z` (Down).
#[must_use]
pub const fn r_body_cam_nadir() -> Mat3 {
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
}

/// Determinant of a `3x3` matrix.
#[inline]
fn det_3x3(m: &Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Fail-closed `3x3` intrinsic matrix inversion via partial-pivoting Gaussian elimination with
/// `|det| < 1e-12` singularity guard matching `rectify.py:_invert_intrinsic_matrix`.
pub fn invert_3x3_checked(k_mat: &Mat3) -> Result<Mat3, RectifyError> {
    if !mat3_is_finite(k_mat) {
        return Err(RectifyError::NonFiniteInput);
    }
    let det = det_3x3(k_mat);
    if !det.is_finite() || det.abs() < MIN_INTRINSIC_DET {
        return Err(RectifyError::SingularIntrinsicMatrix);
    }

    // Augmented [K | I_3] with partial pivoting for machine-precision parity with LAPACK/NumPy
    let mut aug = [[0.0_f64; 6]; 3];
    for i in 0..3 {
        for j in 0..3 {
            aug[i][j] = k_mat[i][j];
        }
        aug[i][3 + i] = 1.0;
    }

    for col in 0..3 {
        let mut pivot_row = col;
        let mut max_abs = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = r;
            }
        }
        if !max_abs.is_finite() || max_abs == 0.0 {
            return Err(RectifyError::SingularIntrinsicMatrix);
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }
        let diag = aug[col][col];
        for v in &mut aug[col][col..6] {
            *v /= diag;
        }
        for r in 0..3 {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            if factor != 0.0 {
                for c in col..6 {
                    aug[r][c] -= factor * aug[col][c];
                }
            }
        }
    }

    let mut inv = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let val = aug[i][3 + j];
            if !val.is_finite() {
                return Err(RectifyError::SingularIntrinsicMatrix);
            }
            inv[i][j] = val;
        }
    }
    Ok(inv)
}

/// Compute exact yaw-invariant projective homography `H_rect` removing aircraft roll & pitch.
///
/// Maps pixels `u_cam` from an attitude-tilted camera into a horizon-leveled virtual camera.
/// `Rz(yaw)` cancels identically from `R_rect_cam = R_body_cam^T @ Ry(pitch) @ Rx(roll) @ R_body_cam`.
pub fn compute_horizon_rectification_homography(
    k_cam: &Mat3,
    roll_rad: f64,
    pitch_rad: f64,
    r_body_cam: Option<&Mat3>,
    k_rect: Option<&Mat3>,
) -> Result<HorizonRectificationHomography, RectifyError> {
    if !roll_rad.is_finite() || !pitch_rad.is_finite() {
        return Err(RectifyError::NonFiniteInput);
    }
    if !mat3_is_finite(k_cam) {
        return Err(RectifyError::NonFiniteInput);
    }
    let k_dst = k_rect.unwrap_or(k_cam);
    if !mat3_is_finite(k_dst) {
        return Err(RectifyError::NonFiniteInput);
    }
    let default_rbc = r_body_cam_nadir();
    let rbc = r_body_cam.unwrap_or(&default_rbc);
    if !mat3_is_finite(rbc) {
        return Err(RectifyError::NonFiniteInput);
    }

    let r_level_body = r_ned_body_zyx(0.0, pitch_rad, roll_rad);
    let rbc_t = mat3_transpose(rbc);
    let r_rect_cam = mat3_mul(&mat3_mul(&rbc_t, &r_level_body), rbc);

    let k_src_inv = invert_3x3_checked(k_cam)?;
    let k_dst_inv = invert_3x3_checked(k_dst)?;

    let h_rect = mat3_mul(&mat3_mul(k_dst, &r_rect_cam), &k_src_inv);
    let r_rect_cam_t = mat3_transpose(&r_rect_cam);
    let h_inv = mat3_mul(&mat3_mul(k_cam, &r_rect_cam_t), &k_dst_inv);

    Ok(HorizonRectificationHomography {
        h_rect,
        h_inv,
        r_rect_cam,
    })
}

/// Alias for [`compute_horizon_rectification_homography`] using explicit NED naming.
#[inline]
pub fn compute_oblique_homography_ned(
    k_cam: &Mat3,
    roll_rad: f64,
    pitch_rad: f64,
    r_body_cam: Option<&Mat3>,
    k_rect: Option<&Mat3>,
) -> Result<HorizonRectificationHomography, RectifyError> {
    compute_horizon_rectification_homography(k_cam, roll_rad, pitch_rad, r_body_cam, k_rect)
}

/// Apply `3x3` projective homography to a single pixel `(u, v)` with strict `w > min_w` guard.
pub fn apply_homography_point(
    h_mat: &Mat3,
    uv: [f64; 2],
    min_w: f64,
) -> Result<[f64; 2], RectifyError> {
    if !min_w.is_finite() || min_w <= 0.0 {
        return Err(RectifyError::InvalidMinW);
    }
    if !mat3_is_finite(h_mat) || !uv[0].is_finite() || !uv[1].is_finite() {
        return Err(RectifyError::NonFiniteInput);
    }
    let warped = mat3_vec3(h_mat, [uv[0], uv[1], 1.0]);
    let w = warped[2];
    if !w.is_finite() || w <= min_w {
        return Err(RectifyError::BehindCameraOrHorizon { min_w: w });
    }
    Ok([warped[0] / w, warped[1] / w])
}

/// Apply `3x3` projective homography to a slice of pixels with fail-closed `w > min_w` guard.
pub fn apply_homography_points(
    h_mat: &Mat3,
    uv_in: &[[f64; 2]],
    uv_out: &mut [[f64; 2]],
    min_w: f64,
) -> Result<(), RectifyError> {
    if uv_in.len() != uv_out.len() {
        return Err(RectifyError::OutputBufferLengthMismatch);
    }
    if !min_w.is_finite() || min_w <= 0.0 {
        return Err(RectifyError::InvalidMinW);
    }
    if !mat3_is_finite(h_mat) {
        return Err(RectifyError::NonFiniteInput);
    }
    for (src, dst) in uv_in.iter().zip(uv_out.iter_mut()) {
        if !src[0].is_finite() || !src[1].is_finite() {
            return Err(RectifyError::NonFiniteInput);
        }
        let warped = mat3_vec3(h_mat, [src[0], src[1], 1.0]);
        let w = warped[2];
        if !w.is_finite() || w <= min_w {
            return Err(RectifyError::BehindCameraOrHorizon { min_w: w });
        }
        *dst = [warped[0] / w, warped[1] / w];
    }
    Ok(())
}

/// Project an oblique camera pixel `(u, v)` onto the horizon-rectified virtual plane.
pub fn rectify_pixel(
    uv_cam: [f64; 2],
    k_cam: &Mat3,
    roll_rad: f64,
    pitch_rad: f64,
    r_body_cam: Option<&Mat3>,
    k_rect: Option<&Mat3>,
    min_w: f64,
) -> Result<[f64; 2], RectifyError> {
    let hom = compute_horizon_rectification_homography(k_cam, roll_rad, pitch_rad, r_body_cam, k_rect)?;
    apply_homography_point(&hom.h_rect, uv_cam, min_w)
}

/// Invert a horizon-rectified pixel `(u, v)` back onto the tilted camera image plane.
pub fn unrectify_pixel(
    uv_rect: [f64; 2],
    k_cam: &Mat3,
    roll_rad: f64,
    pitch_rad: f64,
    r_body_cam: Option<&Mat3>,
    k_rect: Option<&Mat3>,
    min_w: f64,
) -> Result<[f64; 2], RectifyError> {
    let hom = compute_horizon_rectification_homography(k_cam, roll_rad, pitch_rad, r_body_cam, k_rect)?;
    apply_homography_point(&hom.h_inv, uv_rect, min_w)
}

/// Compute downward NED ray depression angle (degrees) for rectified destination pixel `(u, v)`.
#[must_use]
pub fn ray_depression_deg(u_rect: f64, v_rect: f64, k_rect_inv: &Mat3, r_body_cam: &Mat3) -> f64 {
    let ray = mat3_vec3(k_rect_inv, [u_rect, v_rect, 1.0]);
    let norm = libm::sqrt(ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]).max(1e-15);
    let ru = [ray[0] / norm, ray[1] / norm, ray[2] / norm];
    let down_comp = (r_body_cam[2][0] * ru[0]
        + r_body_cam[2][1] * ru[1]
        + r_body_cam[2][2] * ru[2])
        .clamp(-1.0, 1.0);
    libm::asin(down_comp) * (180.0 / core::f64::consts::PI)
}

/// Evaluate inverse-warp mapping, `w > min_w` guard, bounds check, and `depression >= min_depression_deg`
/// mask for one rectified output pixel `(u_dst, v_dst)`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn evaluate_rectify_pixel(
    h_inv: &Mat3,
    k_rect_inv: &Mat3,
    r_body_cam: &Mat3,
    u_dst: f64,
    v_dst: f64,
    in_hw: (usize, usize),
    min_depression_deg: f64,
    min_w: f64,
) -> RectifyPixelEval {
    let warped = mat3_vec3(h_inv, [u_dst, v_dst, 1.0]);
    let w = warped[2];
    let valid_w = warped[0].is_finite() && warped[1].is_finite() && w.is_finite() && w > min_w;
    let (src_u, src_v) = if valid_w {
        (warped[0] / w, warped[1] / w)
    } else {
        (-10.0, -10.0)
    };
    let max_u = in_hw.1.saturating_sub(1) as f64;
    let max_v = in_hw.0.saturating_sub(1) as f64;
    let in_bounds = valid_w && src_u >= 0.0 && src_u <= max_u && src_v >= 0.0 && src_v <= max_v;
    let depression_deg = ray_depression_deg(u_dst, v_dst, k_rect_inv, r_body_cam);
    let valid = in_bounds && depression_deg >= min_depression_deg;
    RectifyPixelEval {
        src_u,
        src_v,
        w,
        depression_deg,
        valid_w,
        in_bounds,
        valid,
    }
}

/// Evaluate exact `w > min_w` + in-bounds + `depression >= min_depression_deg` validity mask
/// over a rectified output grid `(h_out, w_out)` without heap allocation.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_rectify_grid_mask(
    k_cam: &Mat3,
    roll_rad: f64,
    pitch_rad: f64,
    in_hw: (usize, usize),
    out_hw: (usize, usize),
    r_body_cam: Option<&Mat3>,
    k_rect: Option<&Mat3>,
    min_depression_deg: f64,
    min_w: f64,
    mut mask_out: Option<&mut [bool]>,
) -> Result<RectifyGridStats, RectifyError> {
    if !min_depression_deg.is_finite() || !(0.0..90.0).contains(&min_depression_deg) {
        return Err(RectifyError::InvalidMinDepression);
    }
    if !min_w.is_finite() || min_w <= 0.0 {
        return Err(RectifyError::InvalidMinW);
    }
    if in_hw.0 == 0 || in_hw.1 == 0 || out_hw.0 == 0 || out_hw.1 == 0 {
        return Err(RectifyError::InvalidDimensions);
    }
    let total = out_hw
        .0
        .checked_mul(out_hw.1)
        .ok_or(RectifyError::InvalidDimensions)?;
    if let Some(ref buf) = mask_out {
        if buf.len() != total {
            return Err(RectifyError::OutputBufferLengthMismatch);
        }
    }

    let default_rbc = r_body_cam_nadir();
    let rbc = r_body_cam.unwrap_or(&default_rbc);
    let k_dst = k_rect.unwrap_or(k_cam);
    let hom =
        compute_horizon_rectification_homography(k_cam, roll_rad, pitch_rad, Some(rbc), Some(k_dst))?;
    let k_dst_inv = invert_3x3_checked(k_dst)?;

    let mut valid_count: usize = 0;
    let mut min_dep = f64::INFINITY;
    let mut idx: usize = 0;

    for v in 0..out_hw.0 {
        let vf = v as f64;
        for u in 0..out_hw.1 {
            let uf = u as f64;
            let ev = evaluate_rectify_pixel(
                &hom.h_inv,
                &k_dst_inv,
                rbc,
                uf,
                vf,
                in_hw,
                min_depression_deg,
                min_w,
            );
            if let Some(ref mut buf) = mask_out {
                buf[idx] = ev.valid;
            }
            if ev.valid {
                valid_count += 1;
                if ev.depression_deg < min_dep {
                    min_dep = ev.depression_deg;
                }
            }
            idx += 1;
        }
    }

    let valid_fraction = (valid_count as f64) / (total as f64);
    let actual_min_depression_deg = if valid_count > 0 { min_dep } else { f64::NAN };
    Ok(RectifyGridStats {
        valid_count,
        total_count: total,
        valid_fraction,
        actual_min_depression_deg,
    })
}
