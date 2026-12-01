//! WGS-84 HAE <-> EGM96/GEOID18 MSL Datum Alignment Guard, EKF3 `42007` Hysteresis Latch,
//! Rate-Bounded Barometer Thermal Drift Guard, and 3D NED Camera-to-CG Lever-Arm / `VISO_DELAY_MS`
//! Compensation.
//!
//! Strictly NED (`[North, East, Down]`) and Body FRD (`[Forward, Right, Down]`). Zero ENU.

use crate::rectify::{mat3_mul, r_ned_body_zyx, Mat3};

/// Maximum physical geoid undulation magnitude on Earth (meters).
pub const MAX_ABS_GEOID_UNDULATION_M: f64 = 110.0;
/// Default pre-switch vertical innovation threshold before `EKF3 42007` visual handoff (meters).
pub const DEFAULT_MAX_PRE_SWITCH_VERT_INNOV_M: f64 = 3.0;
/// KSFO 28L GEOID18 undulation `N` (meters).
pub const KSFO_28L_GEOID18_UNDULATION_M: f64 = -32.63380295376555;
/// KSFO 28L threshold NAVD88/MSL orthometric height `H` (meters).
pub const KSFO_28L_THR_NAVD88_MSL_M: f64 = 3.9624;
/// KSFO 28L threshold WGS-84 ellipsoidal height `h = H + N` (meters).
pub const KSFO_28L_THR_WGS84_HAE_M: f64 = -28.671402953765554;

/// ArduPilot `MAV_CMD_SET_EKF_SOURCE_SET`.
pub const ARDUPILOT_MAV_CMD_SET_EKF_SOURCE_SET: u16 = 42007;
/// EKF3 source set 1: GNSS primary.
pub const EKF3_SOURCE_GNSS: u8 = 1;
/// EKF3 source set 2: Vision / Optical primary.
pub const EKF3_SOURCE_VISION_OPTICAL: u8 = 2;
/// Minimum healthy GNSS dwell time before reverting EKF3 from Vision back to GNSS (seconds).
pub const MIN_EKF3_REVERT_DWELL_S: f64 = 2.0;

/// Maximum allowable camera-to-CG lever-arm norm (meters).
pub const MAX_LEVER_ARM_NORM_M: f64 = 10.0;
/// Maximum allowable visual transport delay `VISO_DELAY_MS` (milliseconds).
pub const MAX_TRANSPORT_DELAY_MS: f64 = 500.0;

/// Locked Siegmund CUSUM decision threshold (`h = 17.619`, union FAR <= 1e-4 / fh).
pub const CUSUM_H_LOCKED: f64 = 17.619;
/// Maximum barometer thermal drift bias slew rate (m/s).
pub const DEFAULT_MAX_BARO_BIAS_RATE_MPS: f64 = 0.02;
/// Maximum absolute barometer thermal drift bias magnitude (m).
pub const DEFAULT_MAX_ABS_BARO_BIAS_M: f64 = 12.0;
/// Barometer thermal drift tracking time constant (s).
pub const DEFAULT_BARO_DRIFT_TAU_S: f64 = 40.0;
/// Barometer residual low-pass filter time constant (s).
pub const DEFAULT_RESIDUAL_LPF_TAU_S: f64 = 15.0;
/// Fraction of vertical CUSUM threshold `h` above which barometer tracking freezes.
pub const DEFAULT_FREEZE_CUSUM_FRAC: f64 = 0.25;
/// Maximum single-epoch vertical innovation allowed before step-jump freeze (m).
pub const DEFAULT_MAX_UPDATE_INNOVATION_M: f64 = 8.0;

/// Fail-closed error type for datum, baro drift, EKF3 latch, and lever-arm operations.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DatumError {
    /// Non-finite scalar (`NaN` or `+/-Inf`) supplied where finite value is required.
    NonFiniteInput,
    /// Geoid undulation `|N_geoid_m| > 110.0 m`.
    GeoidUndulationOutOfRange,
    /// Explicit geoid undulation is required for HAE <-> MSL conversion.
    MissingGeoidUndulation,
    /// Unsupported vertical datum (e.g. ENU or unknown string).
    UnsupportedDatum,
    /// Threshold or positive-only parameter is `<= 0.0`.
    InvalidPositiveParameter,
    /// Barometer config parameter out of allowed safety bounds.
    InvalidBaroConfig,
    /// Initial barometer bias exceeds `max_abs_bias_m`.
    InitBiasExceedsLimit,
    /// Non-monotonic timestamp passed to `Ekf3SourceSwitchLatch`.
    NonMonotonicTimestamp,
    /// Revert dwell duration below `MIN_EKF3_REVERT_DWELL_S` (`2.0 s`).
    RevertDwellTooShort,
    /// Camera lever-arm norm exceeds `MAX_LEVER_ARM_NORM_M` (`10.0 m`).
    LeverArmExceedsLimit,
    /// `transport_delay_ms` outside `[0.0, 500.0] ms`.
    TransportDelayOutOfBounds,
}

/// Supported vertical altitude datums (`0` ENU datums allowed).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VerticalDatum {
    /// WGS-84 ellipsoidal height above ellipsoid (`HAE`).
    Wgs84Hae,
    /// Orthometric Mean Sea Level (`MSL`).
    Msl,
    /// Orthometric Mean Sea Level referenced to EGM96 (`MSL_EGM96`).
    MslEgm96,
    /// Orthometric Mean Sea Level referenced to GEOID18 / NAVD88 (`MSL_GEOID18`).
    MslGeoid18,
    /// Unsupported or prohibited datum (fail-closed).
    Unsupported,
}

impl VerticalDatum {
    /// Parse datum string case-insensitively without heap allocation, matching Python normalization.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("HAE")
            || s.eq_ignore_ascii_case("WGS84")
            || s.eq_ignore_ascii_case("WGS-84")
            || s.eq_ignore_ascii_case("WGS84_ELLIPSOIDAL")
            || s.eq_ignore_ascii_case("WGS84_HAE")
        {
            Self::Wgs84Hae
        } else if s.eq_ignore_ascii_case("MSL") || s.eq_ignore_ascii_case("AMSL") {
            Self::Msl
        } else if s.eq_ignore_ascii_case("EGM96")
            || s.eq_ignore_ascii_case("MSL_EGM96")
            || s.eq_ignore_ascii_case("MSL/EGM96")
        {
            Self::MslEgm96
        } else if s.eq_ignore_ascii_case("GEOID18")
            || s.eq_ignore_ascii_case("NAVD88")
            || s.eq_ignore_ascii_case("MSL_GEOID18")
            || s.eq_ignore_ascii_case("MSL/GEOID18")
        {
            Self::MslGeoid18
        } else {
            Self::Unsupported
        }
    }

    /// Returns `true` if the datum is one of the valid orthometric MSL datums.
    #[must_use]
    pub const fn is_msl(self) -> bool {
        matches!(self, Self::Msl | Self::MslEgm96 | Self::MslGeoid18)
    }

    /// Returns `true` if the datum is valid (non-`Unsupported`).
    #[must_use]
    pub const fn is_valid(self) -> bool {
        !matches!(self, Self::Unsupported)
    }

    /// Canonical string identifier matching `hil_bridge.py`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wgs84Hae => "WGS84_HAE",
            Self::Msl => "MSL",
            Self::MslEgm96 => "MSL_EGM96",
            Self::MslGeoid18 => "MSL_GEOID18",
            Self::Unsupported => "UNSUPPORTED",
        }
    }
}

/// Reason code emitted by [`DatumAlignmentGuard::evaluate_ekf3_switch`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DatumReasonCode {
    /// Vertical datum aligned and innovation within threshold.
    Ok,
    /// Datum mismatch, missing/invalid geoid undulation, unavailable/non-finite altitude, or raw mix.
    DatumMismatchInhibited,
    /// Aligned vertical innovation magnitude exceeds `max_pre_switch_vert_innov_m`.
    PreSwitchVertInnovExceeded,
}

impl DatumReasonCode {
    /// Canonical string matching `hil_bridge.py` constants.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::DatumMismatchInhibited => "DATUM_MISMATCH_INHIBITED",
            Self::PreSwitchVertInnovExceeded => "PRE_SWITCH_VERT_INNOV_EXCEEDED",
        }
    }
}

#[inline]
fn round6(val: f64) -> f64 {
    libm::rint(val * 1_000_000.0) / 1_000_000.0
}

/// Validate explicit geoid undulation `N_geoid_m` fail-closed (`finite` and `|N| <= 110.0 m`).
pub fn validate_geoid_undulation_m(n_geoid_m: f64) -> Result<f64, DatumError> {
    if !n_geoid_m.is_finite() {
        return Err(DatumError::NonFiniteInput);
    }
    if n_geoid_m.abs() > MAX_ABS_GEOID_UNDULATION_M {
        return Err(DatumError::GeoidUndulationOutOfRange);
    }
    Ok(n_geoid_m)
}

/// Convert WGS-84 ellipsoidal height `h` to orthometric MSL `H = h - N_geoid` (fail-closed).
pub fn wgs84_hae_to_msl(alt_hae_m: f64, n_geoid_m: f64) -> Result<f64, DatumError> {
    if !alt_hae_m.is_finite() {
        return Err(DatumError::NonFiniteInput);
    }
    let n_val = validate_geoid_undulation_m(n_geoid_m)?;
    Ok(alt_hae_m - n_val)
}

/// Convert orthometric MSL height `H` to WGS-84 ellipsoidal height `h = H + N_geoid` (fail-closed).
pub fn msl_to_wgs84_hae(alt_msl_m: f64, n_geoid_m: f64) -> Result<f64, DatumError> {
    if !alt_msl_m.is_finite() {
        return Err(DatumError::NonFiniteInput);
    }
    let n_val = validate_geoid_undulation_m(n_geoid_m)?;
    Ok(alt_msl_m + n_val)
}

/// Fail-closed pre-switch vertical datum alignment decision for `EKF3 42007` visual handoff.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DatumSwitchDecision {
    pub allowed: bool,
    pub reason_code: DatumReasonCode,
    pub visual_datum: VerticalDatum,
    pub baro_datum: VerticalDatum,
    pub geoid_undulation_m: Option<f64>,
    pub z_visual_input_m: Option<f64>,
    pub z_visual_msl_m: Option<f64>,
    pub z_baro_msl_m: Option<f64>,
    pub vertical_innovation_m: Option<f64>,
    pub abs_vertical_innovation_m: Option<f64>,
    pub max_pre_switch_vert_innov_m: f64,
    pub ned_down_visual_msl_m: Option<f64>,
    pub ned_down_baro_msl_m: Option<f64>,
    pub datum_conversion_applied: bool,
}

/// State emitted by [`Ekf3SourceSwitchLatch::step`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Ekf3SwitchState {
    pub active_source: u8,
    pub mav_cmd_id: Option<u16>,
    pub commanded_source: Option<u8>,
    pub healthy_dwell_s: f64,
    pub timestamp_s: f64,
}

/// ArduPilot EKF3 `42007` (`EK3_SRC1_POSXY`) source-switch hysteresis latch (`>= 2.0 s` dwell).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Ekf3SourceSwitchLatch {
    min_gnss_revert_dwell_s: f64,
    active_source: u8,
    last_ts: Option<f64>,
    healthy_since_ts: Option<f64>,
}

impl Ekf3SourceSwitchLatch {
    /// Create a new latch starting in `EKF3_SOURCE_GNSS` (`1`) with validated dwell `>= 2.0 s`.
    pub fn new(min_gnss_revert_dwell_s: f64) -> Result<Self, DatumError> {
        if !min_gnss_revert_dwell_s.is_finite() {
            return Err(DatumError::NonFiniteInput);
        }
        if min_gnss_revert_dwell_s < MIN_EKF3_REVERT_DWELL_S {
            return Err(DatumError::RevertDwellTooShort);
        }
        Ok(Self {
            min_gnss_revert_dwell_s,
            active_source: EKF3_SOURCE_GNSS,
            last_ts: None,
            healthy_since_ts: None,
        })
    }

    /// Create a new latch with default `2.0 s` revert dwell.
    #[must_use]
    pub const fn default_latch() -> Self {
        Self {
            min_gnss_revert_dwell_s: MIN_EKF3_REVERT_DWELL_S,
            active_source: EKF3_SOURCE_GNSS,
            last_ts: None,
            healthy_since_ts: None,
        }
    }

    /// Currently active EKF3 source (`1` = GNSS, `2` = Vision/Optical).
    #[must_use]
    pub const fn active_source(&self) -> u8 {
        self.active_source
    }

    /// Configured minimum healthy GNSS dwell time (seconds).
    #[must_use]
    pub const fn min_gnss_revert_dwell_s(&self) -> f64 {
        self.min_gnss_revert_dwell_s
    }

    /// Advance the hysteresis latch at monotonic timestamp `timestamp_s`.
    pub fn step(
        &mut self,
        timestamp_s: f64,
        gnss_healthy: bool,
        spoof_alarm: bool,
    ) -> Result<Ekf3SwitchState, DatumError> {
        if !timestamp_s.is_finite() {
            return Err(DatumError::NonFiniteInput);
        }
        if let Some(prev) = self.last_ts {
            if timestamp_s < prev {
                return Err(DatumError::NonMonotonicTimestamp);
            }
        }
        self.last_ts = Some(timestamp_s);

        let mut cmd_id: Option<u16> = None;
        let mut cmd_src: Option<u8> = None;

        if spoof_alarm || !gnss_healthy {
            self.healthy_since_ts = None;
            if self.active_source != EKF3_SOURCE_VISION_OPTICAL {
                self.active_source = EKF3_SOURCE_VISION_OPTICAL;
                cmd_id = Some(ARDUPILOT_MAV_CMD_SET_EKF_SOURCE_SET);
                cmd_src = Some(EKF3_SOURCE_VISION_OPTICAL);
            }
            return Ok(Ekf3SwitchState {
                active_source: self.active_source,
                mav_cmd_id: cmd_id,
                commanded_source: cmd_src,
                healthy_dwell_s: 0.0,
                timestamp_s,
            });
        }

        if self.active_source == EKF3_SOURCE_VISION_OPTICAL {
            let since = match self.healthy_since_ts {
                Some(t) => t,
                None => {
                    self.healthy_since_ts = Some(timestamp_s);
                    timestamp_s
                }
            };
            let dwell = timestamp_s - since;
            if dwell >= self.min_gnss_revert_dwell_s {
                self.active_source = EKF3_SOURCE_GNSS;
                self.healthy_since_ts = None;
                cmd_id = Some(ARDUPILOT_MAV_CMD_SET_EKF_SOURCE_SET);
                cmd_src = Some(EKF3_SOURCE_GNSS);
            }
            return Ok(Ekf3SwitchState {
                active_source: self.active_source,
                mav_cmd_id: cmd_id,
                commanded_source: cmd_src,
                healthy_dwell_s: dwell,
                timestamp_s,
            });
        }

        Ok(Ekf3SwitchState {
            active_source: self.active_source,
            mav_cmd_id: None,
            commanded_source: None,
            healthy_dwell_s: 0.0,
            timestamp_s,
        })
    }
}

/// Fail-closed `WGS-84 HAE <-> EGM96/GEOID18 MSL` guard gating `EKF3 42007` visual handoffs.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DatumAlignmentGuard {
    geoid_undulation_m: Option<f64>,
    max_pre_switch_vert_innov_m: f64,
    baro_datum: VerticalDatum,
    visual_datum: VerticalDatum,
}

impl DatumAlignmentGuard {
    /// Construct a new `DatumAlignmentGuard`, validating threshold, datums, and optional `N_geoid_m`.
    pub fn new(
        geoid_undulation_m: Option<f64>,
        max_pre_switch_vert_innov_m: f64,
        baro_datum: VerticalDatum,
        visual_datum: VerticalDatum,
    ) -> Result<Self, DatumError> {
        if !max_pre_switch_vert_innov_m.is_finite() {
            return Err(DatumError::NonFiniteInput);
        }
        if max_pre_switch_vert_innov_m <= 0.0 {
            return Err(DatumError::InvalidPositiveParameter);
        }
        if !baro_datum.is_valid() || !visual_datum.is_valid() {
            return Err(DatumError::UnsupportedDatum);
        }
        let validated_n = match geoid_undulation_m {
            Some(n) => Some(validate_geoid_undulation_m(n)?),
            None => None,
        };
        Ok(Self {
            geoid_undulation_m: validated_n,
            max_pre_switch_vert_innov_m,
            baro_datum,
            visual_datum,
        })
    }

    /// Construct with default `max_pre_switch_vert_innov_m = 3.0 m`, `baro_datum = MSL_EGM96`,
    /// `visual_datum = WGS84_HAE`.
    pub fn with_geoid(geoid_undulation_m: Option<f64>) -> Result<Self, DatumError> {
        Self::new(
            geoid_undulation_m,
            DEFAULT_MAX_PRE_SWITCH_VERT_INNOV_M,
            VerticalDatum::MslEgm96,
            VerticalDatum::Wgs84Hae,
        )
    }

    #[must_use]
    pub const fn geoid_undulation_m(&self) -> Option<f64> {
        self.geoid_undulation_m
    }

    #[must_use]
    pub const fn max_pre_switch_vert_innov_m(&self) -> f64 {
        self.max_pre_switch_vert_innov_m
    }

    #[must_use]
    pub const fn baro_datum(&self) -> VerticalDatum {
        self.baro_datum
    }

    #[must_use]
    pub const fn visual_datum(&self) -> VerticalDatum {
        self.visual_datum
    }

    /// Update configured geoid undulation `N_geoid_m` fail-closed.
    pub fn set_geoid_undulation(&mut self, n_geoid_m: f64) -> Result<f64, DatumError> {
        let validated = validate_geoid_undulation_m(n_geoid_m)?;
        self.geoid_undulation_m = Some(validated);
        Ok(validated)
    }

    /// Convert WGS-84 HAE altitude to orthometric MSL using explicit or configured `N_geoid_m`.
    pub fn hae_to_msl(
        &self,
        alt_hae_m: f64,
        geoid_undulation_m: Option<f64>,
    ) -> Result<f64, DatumError> {
        let n_eff = geoid_undulation_m
            .or(self.geoid_undulation_m)
            .ok_or(DatumError::MissingGeoidUndulation)?;
        wgs84_hae_to_msl(alt_hae_m, n_eff)
    }

    /// Convert orthometric MSL altitude to WGS-84 HAE using explicit or configured `N_geoid_m`.
    pub fn msl_to_hae(
        &self,
        alt_msl_m: f64,
        geoid_undulation_m: Option<f64>,
    ) -> Result<f64, DatumError> {
        let n_eff = geoid_undulation_m
            .or(self.geoid_undulation_m)
            .ok_or(DatumError::MissingGeoidUndulation)?;
        msl_to_wgs84_hae(alt_msl_m, n_eff)
    }

    /// Validate vertical datum alignment and pre-switch innovation before `EKF3 42007` switch.
    #[must_use]
    pub fn evaluate_ekf3_switch(
        &self,
        z_visual_m: Option<f64>,
        z_baro_msl_m: f64,
        visual_datum: Option<VerticalDatum>,
        baro_datum: Option<VerticalDatum>,
        geoid_undulation_m: Option<f64>,
        apply_geoid_conversion: bool,
    ) -> DatumSwitchDecision {
        let v_datum = visual_datum.unwrap_or(self.visual_datum);
        let b_datum = baro_datum.unwrap_or(self.baro_datum);

        if !v_datum.is_valid() || !b_datum.is_valid() {
            return DatumSwitchDecision {
                allowed: false,
                reason_code: DatumReasonCode::DatumMismatchInhibited,
                visual_datum: v_datum,
                baro_datum: b_datum,
                geoid_undulation_m: self.geoid_undulation_m,
                z_visual_input_m: None,
                z_visual_msl_m: None,
                z_baro_msl_m: None,
                vertical_innovation_m: None,
                abs_vertical_innovation_m: None,
                max_pre_switch_vert_innov_m: self.max_pre_switch_vert_innov_m,
                ned_down_visual_msl_m: None,
                ned_down_baro_msl_m: None,
                datum_conversion_applied: false,
            };
        }

        let Some(z_vis_raw) = z_visual_m else {
            let baro_ok = if z_baro_msl_m.is_finite() {
                Some(z_baro_msl_m)
            } else {
                None
            };
            let baro_is_msl_local = baro_ok.is_some() && b_datum.is_msl();
            return DatumSwitchDecision {
                allowed: false,
                reason_code: DatumReasonCode::DatumMismatchInhibited,
                visual_datum: v_datum,
                baro_datum: b_datum,
                geoid_undulation_m: self.geoid_undulation_m,
                z_visual_input_m: None,
                z_visual_msl_m: None,
                z_baro_msl_m: if baro_is_msl_local {
                    baro_ok.map(round6)
                } else {
                    None
                },
                vertical_innovation_m: None,
                abs_vertical_innovation_m: None,
                max_pre_switch_vert_innov_m: self.max_pre_switch_vert_innov_m,
                ned_down_visual_msl_m: None,
                ned_down_baro_msl_m: if baro_is_msl_local {
                    baro_ok.map(|b| round6(-b))
                } else {
                    None
                },
                datum_conversion_applied: false,
            };
        };

        if !z_vis_raw.is_finite() || !z_baro_msl_m.is_finite() {
            return DatumSwitchDecision {
                allowed: false,
                reason_code: DatumReasonCode::DatumMismatchInhibited,
                visual_datum: v_datum,
                baro_datum: b_datum,
                geoid_undulation_m: self.geoid_undulation_m,
                z_visual_input_m: None,
                z_visual_msl_m: None,
                z_baro_msl_m: None,
                vertical_innovation_m: None,
                abs_vertical_innovation_m: None,
                max_pre_switch_vert_innov_m: self.max_pre_switch_vert_innov_m,
                ned_down_visual_msl_m: None,
                ned_down_baro_msl_m: None,
                datum_conversion_applied: false,
            };
        }

        let z_vis_in = z_vis_raw;
        let z_baro_in = z_baro_msl_m;

        let n_eff = match geoid_undulation_m {
            Some(n_raw) => match validate_geoid_undulation_m(n_raw) {
                Ok(n_ok) => Some(n_ok),
                Err(_) => {
                    return DatumSwitchDecision {
                        allowed: false,
                        reason_code: DatumReasonCode::DatumMismatchInhibited,
                        visual_datum: v_datum,
                        baro_datum: b_datum,
                        geoid_undulation_m: None,
                        z_visual_input_m: Some(z_vis_in),
                        z_visual_msl_m: None,
                        z_baro_msl_m: if b_datum.is_msl() {
                            Some(z_baro_in)
                        } else {
                            None
                        },
                        vertical_innovation_m: None,
                        abs_vertical_innovation_m: None,
                        max_pre_switch_vert_innov_m: self.max_pre_switch_vert_innov_m,
                        ned_down_visual_msl_m: None,
                        ned_down_baro_msl_m: if b_datum.is_msl() {
                            Some(-z_baro_in)
                        } else {
                            None
                        },
                        datum_conversion_applied: false,
                    };
                }
            },
            None => self.geoid_undulation_m,
        };

        let vis_is_msl = v_datum.is_msl();
        let baro_is_msl = b_datum.is_msl();
        let mut conversion_applied = false;

        let (z_vis_msl, z_baro_msl) = if vis_is_msl && baro_is_msl {
            (z_vis_in, z_baro_in)
        } else if (!vis_is_msl) && baro_is_msl {
            if !apply_geoid_conversion {
                let raw_diff = z_vis_in - z_baro_in;
                return DatumSwitchDecision {
                    allowed: false,
                    reason_code: DatumReasonCode::DatumMismatchInhibited,
                    visual_datum: v_datum,
                    baro_datum: b_datum,
                    geoid_undulation_m: n_eff,
                    z_visual_input_m: Some(z_vis_in),
                    z_visual_msl_m: None,
                    z_baro_msl_m: Some(z_baro_in),
                    vertical_innovation_m: Some(round6(raw_diff)),
                    abs_vertical_innovation_m: Some(round6(raw_diff.abs())),
                    max_pre_switch_vert_innov_m: self.max_pre_switch_vert_innov_m,
                    ned_down_visual_msl_m: None,
                    ned_down_baro_msl_m: Some(round6(-z_baro_in)),
                    datum_conversion_applied: false,
                };
            }
            let Some(n_val) = n_eff else {
                return DatumSwitchDecision {
                    allowed: false,
                    reason_code: DatumReasonCode::DatumMismatchInhibited,
                    visual_datum: v_datum,
                    baro_datum: b_datum,
                    geoid_undulation_m: None,
                    z_visual_input_m: Some(z_vis_in),
                    z_visual_msl_m: None,
                    z_baro_msl_m: Some(z_baro_in),
                    vertical_innovation_m: None,
                    abs_vertical_innovation_m: None,
                    max_pre_switch_vert_innov_m: self.max_pre_switch_vert_innov_m,
                    ned_down_visual_msl_m: None,
                    ned_down_baro_msl_m: Some(round6(-z_baro_in)),
                    datum_conversion_applied: false,
                };
            };
            conversion_applied = true;
            (z_vis_in - n_val, z_baro_in)
        } else if vis_is_msl && (!baro_is_msl) {
            if !apply_geoid_conversion || n_eff.is_none() {
                return DatumSwitchDecision {
                    allowed: false,
                    reason_code: DatumReasonCode::DatumMismatchInhibited,
                    visual_datum: v_datum,
                    baro_datum: b_datum,
                    geoid_undulation_m: n_eff,
                    z_visual_input_m: Some(z_vis_in),
                    z_visual_msl_m: Some(z_vis_in),
                    z_baro_msl_m: None,
                    vertical_innovation_m: None,
                    abs_vertical_innovation_m: None,
                    max_pre_switch_vert_innov_m: self.max_pre_switch_vert_innov_m,
                    ned_down_visual_msl_m: Some(round6(-z_vis_in)),
                    ned_down_baro_msl_m: None,
                    datum_conversion_applied: false,
                };
            }
            let n_val = n_eff.unwrap_or(0.0);
            conversion_applied = true;
            (z_vis_in, z_baro_in - n_val)
        } else if let Some(n_val) = n_eff {
            if apply_geoid_conversion {
                conversion_applied = true;
                (z_vis_in - n_val, z_baro_in - n_val)
            } else {
                (z_vis_in, z_baro_in)
            }
        } else {
            (z_vis_in, z_baro_in)
        };

        let vert_innov = z_vis_msl - z_baro_msl;
        let abs_innov = vert_innov.abs();
        let allowed = abs_innov <= self.max_pre_switch_vert_innov_m;
        let reason_code = if allowed {
            DatumReasonCode::Ok
        } else {
            DatumReasonCode::PreSwitchVertInnovExceeded
        };

        DatumSwitchDecision {
            allowed,
            reason_code,
            visual_datum: v_datum,
            baro_datum: b_datum,
            geoid_undulation_m: n_eff,
            z_visual_input_m: Some(round6(z_vis_in)),
            z_visual_msl_m: Some(round6(z_vis_msl)),
            z_baro_msl_m: Some(round6(z_baro_msl)),
            vertical_innovation_m: Some(round6(vert_innov)),
            abs_vertical_innovation_m: Some(round6(abs_innov)),
            max_pre_switch_vert_innov_m: self.max_pre_switch_vert_innov_m,
            ned_down_visual_msl_m: Some(round6(-z_vis_msl)),
            ned_down_baro_msl_m: Some(round6(-z_baro_msl)),
            datum_conversion_applied: conversion_applied,
        }
    }

    /// Gate `Ekf3SourceSwitchLatch` so `EKF3 42007` visual handoff is blocked on datum fault.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_ekf3_switch_latch(
        &self,
        latch: &mut Ekf3SourceSwitchLatch,
        timestamp_s: f64,
        gnss_healthy: bool,
        spoof_alarm: bool,
        z_visual_m: Option<f64>,
        z_baro_msl_m: f64,
        visual_datum: Option<VerticalDatum>,
        baro_datum: Option<VerticalDatum>,
        geoid_undulation_m: Option<f64>,
        apply_geoid_conversion: bool,
    ) -> Result<(Ekf3SwitchState, DatumSwitchDecision), DatumError> {
        let decision = self.evaluate_ekf3_switch(
            z_visual_m,
            z_baro_msl_m,
            visual_datum,
            baro_datum,
            geoid_undulation_m,
            apply_geoid_conversion,
        );
        let wants_vision_handoff =
            latch.active_source() != EKF3_SOURCE_VISION_OPTICAL && (spoof_alarm || !gnss_healthy);
        if wants_vision_handoff && !decision.allowed {
            let inhibited_state = latch.step(timestamp_s, true, false)?;
            return Ok((inhibited_state, decision));
        }
        let state = latch.step(timestamp_s, gnss_healthy, spoof_alarm)?;
        Ok((state, decision))
    }
}

/// Stateful controller pairing [`DatumAlignmentGuard`] with [`Ekf3SourceSwitchLatch`] while
/// strictly honoring latched `EKF3=2` state without spurious re-evaluation or overwrite on climbs
/// (v1.1.2 BUG-07 parity).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DatumGatedEkf3Controller {
    guard: DatumAlignmentGuard,
    latch: Ekf3SourceSwitchLatch,
    last_decision: Option<DatumSwitchDecision>,
    inhibited_switches: u64,
    gate_evaluations: u64,
}

impl DatumGatedEkf3Controller {
    /// Create a controller wrapping a validated `DatumAlignmentGuard` and `Ekf3SourceSwitchLatch`.
    #[must_use]
    pub const fn new(guard: DatumAlignmentGuard, latch: Ekf3SourceSwitchLatch) -> Self {
        Self {
            guard,
            latch,
            last_decision: None,
            inhibited_switches: 0,
            gate_evaluations: 0,
        }
    }

    #[must_use]
    pub const fn active_source(&self) -> u8 {
        self.latch.active_source()
    }

    #[must_use]
    pub const fn last_decision(&self) -> Option<DatumSwitchDecision> {
        self.last_decision
    }

    #[must_use]
    pub const fn inhibited_switches(&self) -> u64 {
        self.inhibited_switches
    }

    #[must_use]
    pub const fn gate_evaluations(&self) -> u64 {
        self.gate_evaluations
    }

    /// Advance the gated EKF3 controller.
    ///
    /// Evaluates pre-switch vertical datum alignment ONLY on transitions INTO `EKF3=2`.
    /// Once `EKF3=2` is already latched (or during nominal GNSS cruise), advances the latch
    /// dwell timer directly without overwriting `last_decision`.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        timestamp_s: f64,
        gnss_healthy: bool,
        spoof_alarm: bool,
        z_visual_m: Option<f64>,
        z_baro_msl_m: f64,
        visual_datum: Option<VerticalDatum>,
        baro_datum: Option<VerticalDatum>,
        geoid_undulation_m: Option<f64>,
        apply_geoid_conversion: bool,
    ) -> Result<(Ekf3SwitchState, Option<DatumSwitchDecision>), DatumError> {
        let wants_vision = self.latch.active_source() != EKF3_SOURCE_VISION_OPTICAL
            && (spoof_alarm || !gnss_healthy);
        if wants_vision {
            self.gate_evaluations += 1;
            let (state, decision) = self.guard.gate_ekf3_switch_latch(
                &mut self.latch,
                timestamp_s,
                gnss_healthy,
                spoof_alarm,
                z_visual_m,
                z_baro_msl_m,
                visual_datum,
                baro_datum,
                geoid_undulation_m,
                apply_geoid_conversion,
            )?;
            self.last_decision = Some(decision);
            if !decision.allowed {
                self.inhibited_switches += 1;
            }
            Ok((state, Some(decision)))
        } else {
            let state = self.latch.step(timestamp_s, gnss_healthy, spoof_alarm)?;
            Ok((state, self.last_decision))
        }
    }
}

/// Configuration for bounded-rate slow thermal/QNH barometer bias tracking (strictly NED Down).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BaroDriftConfig {
    pub max_bias_rate_mps: f64,
    pub max_abs_bias_m: f64,
    pub time_constant_s: f64,
    pub residual_lpf_tau_s: f64,
    pub freeze_cusum_fraction: f64,
    pub vertical_h_threshold: f64,
    pub max_update_innovation_m: f64,
}

impl Default for BaroDriftConfig {
    fn default() -> Self {
        Self {
            max_bias_rate_mps: DEFAULT_MAX_BARO_BIAS_RATE_MPS,
            max_abs_bias_m: DEFAULT_MAX_ABS_BARO_BIAS_M,
            time_constant_s: DEFAULT_BARO_DRIFT_TAU_S,
            residual_lpf_tau_s: DEFAULT_RESIDUAL_LPF_TAU_S,
            freeze_cusum_fraction: DEFAULT_FREEZE_CUSUM_FRAC,
            vertical_h_threshold: CUSUM_H_LOCKED,
            max_update_innovation_m: DEFAULT_MAX_UPDATE_INNOVATION_M,
        }
    }
}

impl BaroDriftConfig {
    /// Validate all barometer drift configuration bounds fail-closed.
    pub fn validate(&self) -> Result<(), DatumError> {
        let fields = [
            self.max_bias_rate_mps,
            self.max_abs_bias_m,
            self.time_constant_s,
            self.residual_lpf_tau_s,
            self.freeze_cusum_fraction,
            self.vertical_h_threshold,
            self.max_update_innovation_m,
        ];
        if !fields.iter().all(|v| v.is_finite()) {
            return Err(DatumError::NonFiniteInput);
        }
        if !(self.max_bias_rate_mps > 0.0
            && self.max_bias_rate_mps <= DEFAULT_MAX_BARO_BIAS_RATE_MPS + 1e-12)
        {
            return Err(DatumError::InvalidBaroConfig);
        }
        if !(self.max_abs_bias_m > 0.0
            && self.max_abs_bias_m <= DEFAULT_MAX_ABS_BARO_BIAS_M + 1e-12)
        {
            return Err(DatumError::InvalidBaroConfig);
        }
        if self.time_constant_s <= 0.0
            || self.residual_lpf_tau_s <= 0.0
            || !(self.freeze_cusum_fraction > 0.0 && self.freeze_cusum_fraction <= 1.0)
            || self.vertical_h_threshold <= 0.0
            || self.max_update_innovation_m <= 0.0
        {
            return Err(DatumError::InvalidBaroConfig);
        }
        Ok(())
    }
}

/// Freeze reason reported by [`BaroThermalDriftGuard::step`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BaroFreezeReason {
    None,
    NonFiniteBaro,
    SpoofAlarmActive,
    VerticalSpoofAlarmActive,
    GnssUnhealthy,
    GnssDownUnavailable,
    VerticalCusumElevated,
    LargeVerticalInnovationStep,
}

impl BaroFreezeReason {
    /// Canonical string identifier matching `baro_drift_guard.py`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::NonFiniteBaro => "NONFINITE_BARO",
            Self::SpoofAlarmActive => "SPOOF_ALARM_ACTIVE",
            Self::VerticalSpoofAlarmActive => "VERTICAL_SPOOF_ALARM_ACTIVE",
            Self::GnssUnhealthy => "GNSS_UNHEALTHY",
            Self::GnssDownUnavailable => "GNSS_DOWN_UNAVAILABLE",
            Self::VerticalCusumElevated => "VERTICAL_CUSUM_ELEVATED",
            Self::LargeVerticalInnovationStep => "LARGE_VERTICAL_INNOVATION_STEP",
        }
    }
}

/// Single-epoch output from [`BaroThermalDriftGuard::step`] in NED Down meters.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BaroDriftStepResult {
    pub raw_baro_down_m: f64,
    pub corrected_baro_down_m: f64,
    pub bias_down_m: f64,
    pub bias_rate_mps: f64,
    pub frozen: bool,
    pub freeze_reason: BaroFreezeReason,
    pub residual_down_m: Option<f64>,
}

/// Standalone bounded-rate barometer thermal/QNH bias tracker (`|rate| <= 0.02 m/s`, `|bias| <= 12.0 m`).
///
/// Sign convention (strictly NED Down):
/// - `raw_baro_down_m = true_down_m + bias_down_m + noise`
/// - `corrected_baro_down_m = raw_baro_down_m - bias_down_m`
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BaroThermalDriftGuard {
    config: BaroDriftConfig,
    bias_down_m: f64,
    resid_lpf_m: f64,
    last_rate_mps: f64,
    frozen: bool,
}

impl BaroThermalDriftGuard {
    /// Construct a new guard with validated `BaroDriftConfig`.
    pub fn new(config: BaroDriftConfig) -> Result<Self, DatumError> {
        config.validate()?;
        Ok(Self {
            config,
            bias_down_m: 0.0,
            resid_lpf_m: 0.0,
            last_rate_mps: 0.0,
            frozen: false,
        })
    }

    /// Construct a new guard with locked default parameters.
    #[must_use]
    pub fn with_defaults() -> Self {
        Self {
            config: BaroDriftConfig::default(),
            bias_down_m: 0.0,
            resid_lpf_m: 0.0,
            last_rate_mps: 0.0,
            frozen: false,
        }
    }

    #[must_use]
    pub const fn config(&self) -> BaroDriftConfig {
        self.config
    }

    #[must_use]
    pub const fn bias_down_m(&self) -> f64 {
        self.bias_down_m
    }

    #[must_use]
    pub const fn last_bias_rate_mps(&self) -> f64 {
        self.last_rate_mps
    }

    #[must_use]
    pub const fn frozen(&self) -> bool {
        self.frozen
    }

    /// Reset guard state with validated initial bias (`|init_bias_down_m| <= max_abs_bias_m`).
    pub fn reset(&mut self, init_bias_down_m: f64) -> Result<(), DatumError> {
        if !init_bias_down_m.is_finite() {
            return Err(DatumError::NonFiniteInput);
        }
        if init_bias_down_m.abs() > self.config.max_abs_bias_m {
            return Err(DatumError::InitBiasExceedsLimit);
        }
        self.bias_down_m = init_bias_down_m;
        self.resid_lpf_m = 0.0;
        self.last_rate_mps = 0.0;
        self.frozen = false;
        Ok(())
    }

    /// Apply current baro bias correction and update bias ONLY when healthy & un-alarmed.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        baro_down_raw_m: f64,
        gnss_down_m: Option<f64>,
        dt_s: f64,
        gnss_healthy: bool,
        spoof_alarm: bool,
        vertical_spoof_alarm: bool,
        vertical_cusum_stat: f64,
    ) -> Result<BaroDriftStepResult, DatumError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(DatumError::InvalidPositiveParameter);
        }

        if !baro_down_raw_m.is_finite() {
            self.frozen = true;
            self.last_rate_mps = 0.0;
            return Ok(BaroDriftStepResult {
                raw_baro_down_m: baro_down_raw_m,
                corrected_baro_down_m: baro_down_raw_m,
                bias_down_m: self.bias_down_m,
                bias_rate_mps: 0.0,
                frozen: true,
                freeze_reason: BaroFreezeReason::NonFiniteBaro,
                residual_down_m: None,
            });
        }

        let corrected_pre = baro_down_raw_m - self.bias_down_m;
        let cfg = self.config;
        let finite_gnss = gnss_down_m.filter(|v| v.is_finite());

        let freeze_reason = if spoof_alarm {
            Some(BaroFreezeReason::SpoofAlarmActive)
        } else if vertical_spoof_alarm {
            Some(BaroFreezeReason::VerticalSpoofAlarmActive)
        } else if !gnss_healthy {
            Some(BaroFreezeReason::GnssUnhealthy)
        } else if finite_gnss.is_none() {
            Some(BaroFreezeReason::GnssDownUnavailable)
        } else if !vertical_cusum_stat.is_finite()
            || vertical_cusum_stat >= cfg.freeze_cusum_fraction * cfg.vertical_h_threshold
        {
            Some(BaroFreezeReason::VerticalCusumElevated)
        } else {
            None
        };

        if let Some(reason) = freeze_reason {
            self.frozen = true;
            self.last_rate_mps = 0.0;
            return Ok(BaroDriftStepResult {
                raw_baro_down_m: baro_down_raw_m,
                corrected_baro_down_m: corrected_pre,
                bias_down_m: self.bias_down_m,
                bias_rate_mps: 0.0,
                frozen: true,
                freeze_reason: reason,
                residual_down_m: finite_gnss.map(|g| corrected_pre - g),
            });
        }

        let gd = finite_gnss.unwrap_or(0.0);
        let resid = corrected_pre - gd;
        if resid.abs() > cfg.max_update_innovation_m {
            self.frozen = true;
            self.last_rate_mps = 0.0;
            return Ok(BaroDriftStepResult {
                raw_baro_down_m: baro_down_raw_m,
                corrected_baro_down_m: corrected_pre,
                bias_down_m: self.bias_down_m,
                bias_rate_mps: 0.0,
                frozen: true,
                freeze_reason: BaroFreezeReason::LargeVerticalInnovationStep,
                residual_down_m: Some(resid),
            });
        }

        let alpha_lpf = 1.0 - libm::exp(-dt_s / cfg.residual_lpf_tau_s);
        self.resid_lpf_m = (1.0 - alpha_lpf) * self.resid_lpf_m + alpha_lpf * resid;

        let alpha = 1.0 - libm::exp(-dt_s / cfg.time_constant_s);
        let desired_delta = alpha * self.resid_lpf_m;
        let max_delta = cfg.max_bias_rate_mps * dt_s;
        let clamped_delta = desired_delta.clamp(-max_delta, max_delta);

        let lim = cfg.max_abs_bias_m;
        let new_bias = (self.bias_down_m + clamped_delta).clamp(-lim, lim);
        let actual_rate = (new_bias - self.bias_down_m) / dt_s;
        self.resid_lpf_m -= new_bias - self.bias_down_m;

        self.bias_down_m = new_bias;
        self.last_rate_mps = actual_rate;
        self.frozen = false;
        let corrected_post = baro_down_raw_m - self.bias_down_m;

        Ok(BaroDriftStepResult {
            raw_baro_down_m: baro_down_raw_m,
            corrected_baro_down_m: corrected_post,
            bias_down_m: self.bias_down_m,
            bias_rate_mps: self.last_rate_mps,
            frozen: false,
            freeze_reason: BaroFreezeReason::None,
            residual_down_m: Some(corrected_post - gd),
        })
    }
}

/// Strictly NED visual CG position after camera-to-CG lever-arm & `VISO_DELAY_MS` compensation.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CompensatedVisualPoseNed {
    pub p_cg_ned_m: [f64; 3],
    pub p_cg_at_capture_ned_m: [f64; 3],
    pub lever_arm_ned_m: [f64; 3],
    pub delay_shift_ned_m: [f64; 3],
    pub lever_arm_norm_m: f64,
    pub transport_delay_ms: f64,
}

#[inline]
fn so3_exp(omega: [f64; 3]) -> Mat3 {
    let theta = libm::sqrt(omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]);
    let hat = [
        [0.0, -omega[2], omega[1]],
        [omega[2], 0.0, -omega[0]],
        [-omega[1], omega[0], 0.0],
    ];
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    if theta < 1e-12 {
        return [
            [eye[0][0] + hat[0][0], eye[0][1] + hat[0][1], eye[0][2] + hat[0][2]],
            [eye[1][0] + hat[1][0], eye[1][1] + hat[1][1], eye[1][2] + hat[1][2]],
            [eye[2][0] + hat[2][0], eye[2][1] + hat[2][1], eye[2][2] + hat[2][2]],
        ];
    }
    let a = libm::sin(theta) / theta;
    let b = (1.0 - libm::cos(theta)) / (theta * theta);
    let hat2 = mat3_mul(&hat, &hat);
    let mut out = eye;
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] += a * hat[i][j] + b * hat2[i][j];
        }
    }
    out
}

/// Compensate a camera visual NED position for Body-FRD lever arm and `VISO_DELAY_MS` transport delay.
///
/// Strictly NED (`[North, East, Down]`) and Body FRD (`[Forward, Right, Down]`):
/// - `p_cg_at_capture = p_cam_ned - R_ned_body(roll, pitch, yaw) @ lever_arm_body_m`
/// - `p_cg_now = p_cg_at_capture + v_cg_ned_mps * (transport_delay_ms / 1000.0)`
///
/// Fail-closed on non-finite inputs, `||lever_arm|| > 10.0 m`, or `transport_delay_ms not in [0, 500] ms`.
pub fn compensate_visual_pose_ned(
    p_cam_ned_m: [f64; 3],
    v_cg_ned_mps: [f64; 3],
    roll_rad: f64,
    pitch_rad: f64,
    yaw_rad: f64,
    lever_arm_body_m: [f64; 3],
    transport_delay_ms: f64,
) -> Result<CompensatedVisualPoseNed, DatumError> {
    if !p_cam_ned_m.iter().all(|v| v.is_finite())
        || !v_cg_ned_mps.iter().all(|v| v.is_finite())
        || !lever_arm_body_m.iter().all(|v| v.is_finite())
        || !roll_rad.is_finite()
        || !pitch_rad.is_finite()
        || !yaw_rad.is_finite()
        || !transport_delay_ms.is_finite()
    {
        return Err(DatumError::NonFiniteInput);
    }

    let la = lever_arm_body_m;
    let la_norm = libm::sqrt(la[0] * la[0] + la[1] * la[1] + la[2] * la[2]);
    if la_norm > MAX_LEVER_ARM_NORM_M + 1e-12 {
        return Err(DatumError::LeverArmExceedsLimit);
    }
    if !(0.0..=MAX_TRANSPORT_DELAY_MS).contains(&transport_delay_ms) {
        return Err(DatumError::TransportDelayOutOfBounds);
    }

    // Exact intrinsic Z-Y-X DCM: R_ned_body = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    let cy = libm::cos(yaw_rad);
    let sy = libm::sin(yaw_rad);
    let cp = libm::cos(pitch_rad);
    let sp = libm::sin(pitch_rad);
    let cr = libm::cos(roll_rad);
    let sr = libm::sin(roll_rad);

    let r00 = cy * cp;
    let r01 = cy * sp * sr - sy * cr;
    let r02 = cy * sp * cr + sy * sr;
    let r10 = sy * cp;
    let r11 = sy * sp * sr + cy * cr;
    let r12 = sy * sp * cr - cy * sr;
    let r20 = -sp;
    let r21 = cp * sr;
    let r22 = cp * cr;

    let la_n = r00 * la[0] + r01 * la[1] + r02 * la[2];
    let la_e = r10 * la[0] + r11 * la[1] + r12 * la[2];
    let la_d = r20 * la[0] + r21 * la[1] + r22 * la[2];

    let p_cap_n = p_cam_ned_m[0] - la_n;
    let p_cap_e = p_cam_ned_m[1] - la_e;
    let p_cap_d = p_cam_ned_m[2] - la_d;

    let dt_s = transport_delay_ms * 1e-3;
    let sh_n = v_cg_ned_mps[0] * dt_s;
    let sh_e = v_cg_ned_mps[1] * dt_s;
    let sh_d = v_cg_ned_mps[2] * dt_s;

    Ok(CompensatedVisualPoseNed {
        p_cg_ned_m: [p_cap_n + sh_n, p_cap_e + sh_e, p_cap_d + sh_d],
        p_cg_at_capture_ned_m: [p_cap_n, p_cap_e, p_cap_d],
        lever_arm_ned_m: [la_n, la_e, la_d],
        delay_shift_ned_m: [sh_n, sh_e, sh_d],
        lever_arm_norm_m: la_norm,
        transport_delay_ms,
    })
}

/// Compensate camera visual NED position for Body-FRD lever arm, `VISO_DELAY_MS` linear transport
/// delay, AND body angular velocity `omega_body_rad_s` (`[p, q, r]` FRD) over `dt_s`.
///
/// Rewinds current attitude `R_ned_body(t_now)` back to capture epoch via exact `SO(3)` exponential:
/// `R_ned_body(t_cap) = R_ned_body(t_now) @ exp(-omega_body * dt_s)`.
/// Collapses identically to [`compensate_visual_pose_ned`] when `omega_body_rad_s == [0.0, 0.0, 0.0]`.
#[allow(clippy::too_many_arguments)]
pub fn compensate_visual_pose_ned_with_rates(
    p_cam_ned_m: [f64; 3],
    v_cg_ned_mps: [f64; 3],
    roll_rad: f64,
    pitch_rad: f64,
    yaw_rad: f64,
    omega_body_rad_s: [f64; 3],
    lever_arm_body_m: [f64; 3],
    transport_delay_ms: f64,
) -> Result<CompensatedVisualPoseNed, DatumError> {
    if !omega_body_rad_s.iter().all(|v| v.is_finite()) {
        return Err(DatumError::NonFiniteInput);
    }
    if omega_body_rad_s[0] == 0.0 && omega_body_rad_s[1] == 0.0 && omega_body_rad_s[2] == 0.0 {
        return compensate_visual_pose_ned(
            p_cam_ned_m,
            v_cg_ned_mps,
            roll_rad,
            pitch_rad,
            yaw_rad,
            lever_arm_body_m,
            transport_delay_ms,
        );
    }
    if !p_cam_ned_m.iter().all(|v| v.is_finite())
        || !v_cg_ned_mps.iter().all(|v| v.is_finite())
        || !lever_arm_body_m.iter().all(|v| v.is_finite())
        || !roll_rad.is_finite()
        || !pitch_rad.is_finite()
        || !yaw_rad.is_finite()
        || !transport_delay_ms.is_finite()
    {
        return Err(DatumError::NonFiniteInput);
    }

    let la = lever_arm_body_m;
    let la_norm = libm::sqrt(la[0] * la[0] + la[1] * la[1] + la[2] * la[2]);
    if la_norm > MAX_LEVER_ARM_NORM_M + 1e-12 {
        return Err(DatumError::LeverArmExceedsLimit);
    }
    if !(0.0..=MAX_TRANSPORT_DELAY_MS).contains(&transport_delay_ms) {
        return Err(DatumError::TransportDelayOutOfBounds);
    }

    let dt_s = transport_delay_ms * 1e-3;
    let r_now = r_ned_body_zyx(yaw_rad, pitch_rad, roll_rad);
    let r_back = so3_exp([
        -omega_body_rad_s[0] * dt_s,
        -omega_body_rad_s[1] * dt_s,
        -omega_body_rad_s[2] * dt_s,
    ]);
    let r_cap = mat3_mul(&r_now, &r_back);

    let la_n = r_cap[0][0] * la[0] + r_cap[0][1] * la[1] + r_cap[0][2] * la[2];
    let la_e = r_cap[1][0] * la[0] + r_cap[1][1] * la[1] + r_cap[1][2] * la[2];
    let la_d = r_cap[2][0] * la[0] + r_cap[2][1] * la[1] + r_cap[2][2] * la[2];

    let p_cap_n = p_cam_ned_m[0] - la_n;
    let p_cap_e = p_cam_ned_m[1] - la_e;
    let p_cap_d = p_cam_ned_m[2] - la_d;

    let sh_n = v_cg_ned_mps[0] * dt_s;
    let sh_e = v_cg_ned_mps[1] * dt_s;
    let sh_d = v_cg_ned_mps[2] * dt_s;

    Ok(CompensatedVisualPoseNed {
        p_cg_ned_m: [p_cap_n + sh_n, p_cap_e + sh_e, p_cap_d + sh_d],
        p_cg_at_capture_ned_m: [p_cap_n, p_cap_e, p_cap_d],
        lever_arm_ned_m: [la_n, la_e, la_d],
        delay_shift_ned_m: [sh_n, sh_e, sh_d],
        lever_arm_norm_m: la_norm,
        transport_delay_ms,
    })
}
