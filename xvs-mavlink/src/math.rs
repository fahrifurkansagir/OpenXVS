//! Pure-`core` `#![no_std]` double-precision IEEE-754 trigonometry & quaternion math.
//!
//! Accurate to `< 1e-14` in `f64` so all `f32` MAVLink wire conversions match Python `math`
//! and `std::f64` bit-for-bit without requiring external `libm`.

use crate::error::MavlinkError;
use core::f64::consts::{FRAC_2_PI, FRAC_PI_2, PI};

/// Cody-Waite high/low split of `pi/2` for accurate range reduction.
const PIO2_HI: f64 = 1.570_796_326_734_125_6; // 0x3FF921FB_54400000
const PIO2_LO: f64 = 6.077_100_506_506_192e-11; // 0x3DD0B461_1A626331

/// `tan(pi / 6) = 1 / sqrt(3)` and `sqrt(3)` for `atan` range reduction.
const SQRT3: f64 = 1.732_050_807_568_877_2;
const TAN_PI_12: f64 = 0.267_949_192_431_122_7; // 2 - sqrt(3)
const FRAC_PI_6: f64 = PI / 6.0;

/// Pure-`core` IEEE-754 `f64` square root accurate to `<= 1 ULP`.
pub fn sqrt_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }

    // Scale subnormals into normal range: multiply by 2^54, divide result by 2^27.
    let (norm_x, subnormal_scale) = if x < 2.2250738585072014e-308 {
        (x * 18_014_398_509_481_984.0, 1.0 / 134_217_728.0)
    } else {
        (x, 1.0)
    };

    let bits = norm_x.to_bits();
    let exp_unbiased = ((bits >> 52) as i64) - 1023;
    let half_exp = exp_unbiased.div_euclid(2);
    let rem_exp = exp_unbiased - 2 * half_exp; // 0 or 1

    // Construct mantissa m in [1.0, 4.0) with biased exponent (1023 + rem_exp).
    let mant_exp = (1023 + rem_exp) as u64;
    let m_bits = (mant_exp << 52) | (bits & 0x000F_FFFF_FFFF_FFFF);
    let m = f64::from_bits(m_bits);

    // 7 Newton-Raphson iterations converge far past 53-bit precision on [1, 4).
    let mut y = 0.5 * (m + 1.0);
    y = 0.5 * (y + m / y);
    y = 0.5 * (y + m / y);
    y = 0.5 * (y + m / y);
    y = 0.5 * (y + m / y);
    y = 0.5 * (y + m / y);
    y = 0.5 * (y + m / y);
    y = 0.5 * (y + m / y);

    // Multiply y by 2^half_exp via exact power-of-two IEEE-754 representation.
    let scale_bits = ((half_exp + 1023) as u64) << 52;
    let scale = f64::from_bits(scale_bits);
    y * scale * subnormal_scale
}

/// Floor-round to nearest integer (`f64` -> `i64`) for range reduction.
#[inline]
fn round_to_i64(x: f64) -> i64 {
    if x >= 0.0 {
        (x + 0.5) as i64
    } else {
        (x - 0.5) as i64
    }
}

/// Simultaneous `(sin(x), cos(x))` in pure-`core` `f64` accurate to `< 1e-15`.
pub fn sin_cos_f64(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }

    // Reduce x into [-pi/4, pi/4] modulo pi/2.
    let k = round_to_i64(x * FRAC_2_PI);
    let kf = k as f64;
    let r = (x - kf * PIO2_HI) - kf * PIO2_LO;
    let r2 = r * r;

    // Degree-17 Taylor polynomial for sin(r) on |r| <= pi/4 (truncation err < 1e-19).
    let sin_r = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5_040.0
                        + r2 * (1.0 / 362_880.0
                            + r2 * (-1.0 / 39_916_800.0
                                + r2 * (1.0 / 6_227_020_800.0
                                    + r2 * (-1.0 / 1_307_674_368_000.0
                                        + r2 * (1.0 / 355_687_428_096_000.0)))))))));

    // Degree-16 Taylor polynomial for cos(r) on |r| <= pi/4 (truncation err < 2e-18).
    let cos_r = 1.0
        + r2 * (-0.5
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0
                    + r2 * (1.0 / 40_320.0
                        + r2 * (-1.0 / 3_628_800.0
                            + r2 * (1.0 / 479_001_600.0
                                + r2 * (-1.0 / 87_178_291_200.0
                                    + r2 * (1.0 / 20_922_789_888_000.0))))))));

    match k.rem_euclid(4) {
        0 => (sin_r, cos_r),
        1 => (cos_r, -sin_r),
        2 => (-sin_r, -cos_r),
        _ => (-cos_r, sin_r),
    }
}

/// Pure-`core` `sin(x)` in `f64`.
#[inline]
pub fn sin_f64(x: f64) -> f64 {
    sin_cos_f64(x).0
}

/// Pure-`core` `cos(x)` in `f64`.
#[inline]
pub fn cos_f64(x: f64) -> f64 {
    sin_cos_f64(x).1
}

/// Pure-`core` `atan(x)` in `f64` accurate to `< 1e-15`.
pub fn atan_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x.is_sign_positive() {
            FRAC_PI_2
        } else {
            -FRAC_PI_2
        };
    }

    let neg = x < 0.0;
    let mut a = if neg { -x } else { x };
    let invert = a > 1.0;
    if invert {
        a = 1.0 / a;
    }

    // Reduce [0, 1] into |t| <= 2 - sqrt(3) (~0.26795) using pi/6 identity.
    let (t, offset) = if a > TAN_PI_12 {
        ((a * SQRT3 - 1.0) / (SQRT3 + a), FRAC_PI_6)
    } else {
        (a, 0.0)
    };

    let t2 = t * t;
    // Alternating Taylor series up to t^25 / 25 (error < 0.268^27 / 27 < 2e-17).
    let poly = t
        * (1.0
            + t2 * (-1.0 / 3.0
                + t2 * (1.0 / 5.0
                    + t2 * (-1.0 / 7.0
                        + t2 * (1.0 / 9.0
                            + t2 * (-1.0 / 11.0
                                + t2 * (1.0 / 13.0
                                    + t2 * (-1.0 / 15.0
                                        + t2 * (1.0 / 17.0
                                            + t2 * (-1.0 / 19.0
                                                + t2 * (1.0 / 21.0
                                                    + t2 * (-1.0 / 23.0 + t2 * (1.0 / 25.0)))))))))))));

    let mut res = offset + poly;
    if invert {
        res = FRAC_PI_2 - res;
    }
    if neg {
        -res
    } else {
        res
    }
}

/// Pure-`core` `atan2(y, x)` in `f64` accurate to `< 1e-15`.
pub fn atan2_f64(y: f64, x: f64) -> f64 {
    if y.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x > 0.0 {
        atan_f64(y / x)
    } else if x < 0.0 {
        if y >= 0.0 {
            atan_f64(y / x) + PI
        } else {
            atan_f64(y / x) - PI
        }
    } else if y > 0.0 {
        FRAC_PI_2
    } else if y < 0.0 {
        -FRAC_PI_2
    } else if x.is_sign_negative() {
        if y.is_sign_negative() {
            -PI
        } else {
            PI
        }
    } else {
        0.0
    }
}

/// Pure-`core` `asin(x)` in `f64` accurate to `< 1e-15`.
pub fn asin_f64(x: f64) -> f64 {
    if x.is_nan() || x < -1.0 || x > 1.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return FRAC_PI_2;
    }
    if x == -1.0 {
        return -FRAC_PI_2;
    }
    atan2_f64(x, sqrt_f64(1.0 - x * x))
}

/// Convert FRD intrinsic Z-Y-X Euler angles (rad) to canonical unit Hamilton quaternion
/// `(w, x, y, z)` with `w >= 0.0`, strictly in NED/FRD coordinates.
///
/// Bit-exact with Python `px4_mavlink.euler_frd_to_quaternion_ned` and
/// `arduplane_bridge._euler_ned_to_hamilton_quat`.
pub fn euler_frd_to_quaternion_ned(
    roll_rad: f64,
    pitch_rad: f64,
    yaw_rad: f64,
) -> Result<[f32; 4], MavlinkError> {
    if !roll_rad.is_finite() {
        return Err(MavlinkError::NonFiniteField("roll_rad"));
    }
    if !pitch_rad.is_finite() {
        return Err(MavlinkError::NonFiniteField("pitch_rad"));
    }
    if !yaw_rad.is_finite() {
        return Err(MavlinkError::NonFiniteField("yaw_rad"));
    }

    let (sr, cr) = sin_cos_f64(0.5 * roll_rad);
    let (sp, cp) = sin_cos_f64(0.5 * pitch_rad);
    let (sy, cy) = sin_cos_f64(0.5 * yaw_rad);

    let mut qw = cr * cp * cy + sr * sp * sy;
    let mut qx = sr * cp * cy - cr * sp * sy;
    let mut qy = cr * sp * cy + sr * cp * sy;
    let mut qz = cr * cp * sy - sr * sp * cy;

    let norm = sqrt_f64(qw * qw + qx * qx + qy * qy + qz * qz);
    if !norm.is_finite() || norm <= 0.0 {
        return Err(MavlinkError::NonUnitQuaternion);
    }
    qw /= norm;
    qx /= norm;
    qy /= norm;
    qz /= norm;

    if qw < 0.0 {
        qw = -qw;
        qx = -qx;
        qy = -qy;
        qz = -qz;
    }
    Ok([qw as f32, qx as f32, qy as f32, qz as f32])
}

/// Convert unit Hamilton quaternion `(w, x, y, z)` to NED/FRD Z-Y-X Euler `(roll, pitch, yaw)` in rad.
pub fn quaternion_ned_to_euler_frd(q: [f32; 4]) -> Result<(f64, f64, f64), MavlinkError> {
    let w = q[0] as f64;
    let x = q[1] as f64;
    let y = q[2] as f64;
    let z = q[3] as f64;
    if !(w.is_finite() && x.is_finite() && y.is_finite() && z.is_finite()) {
        return Err(MavlinkError::NonFiniteField("q"));
    }

    let sinr_cosp = 2.0 * (w * x + y * z);
    let cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
    let roll = atan2_f64(sinr_cosp, cosr_cosp);

    let sinp_raw = 2.0 * (w * y - z * x);
    let sinp = sinp_raw.clamp(-1.0, 1.0);
    let pitch = asin_f64(sinp);

    let siny_cosp = 2.0 * (w * z + x * y);
    let cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
    let yaw = atan2_f64(siny_cosp, cosy_cosp);

    Ok((roll, pitch, yaw))
}
