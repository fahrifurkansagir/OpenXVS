//! Adaptive Full-FOV Zero-Edge-Drop Horizon-Band Tiling Geometry for `XVS-D2` (DO-365B / DO-387).
//!
//! Computes overlapping native-resolution horizontal tiles centered on the IMU-leveled horizon
//! band so `tiles[0].x0 == 0` and `tiles[len - 1].x1 == img_w` (`0` dropped edge pixels on
//! `1920x1080` `4x1`, `2448x2048` `5x1`, `720x540`, etc.), re-projects tile detections back
//! to full-frame pixel coordinates, and deduplicates seam overlaps via greedy centroid/IoU NMS.

use core::ops::Deref;

/// Maximum number of horizontal tiles supported in stack-allocated `no_std` tile plan.
pub const MAX_HORIZON_TILES: usize = 32;
/// Maximum number of detections merged in stack-allocated `no_std` NMS buffer.
pub const MAX_MERGED_DETECTIONS: usize = 128;

/// Fail-closed error type for adaptive horizon tiling and NMS.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HorizonTilingError {
    /// Image or tile dimensions are zero.
    InvalidDimensions,
    /// `overlap_frac` is non-finite (`NaN` / `+/-Inf`).
    NonFiniteOverlap,
    /// Required number of tiles exceeds `MAX_HORIZON_TILES`.
    TooManyTiles,
    /// Detection input slice length does not match tile specs slice length.
    TileCountMismatch,
}

/// Exact native-resolution crop window and re-projection scale for one horizon tile.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HorizonTileSpec {
    pub tile_index: usize,
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
    pub tile_w: usize,
    pub tile_h: usize,
    pub scale_x: f64,
    pub scale_y: f64,
}

impl HorizonTileSpec {
    const EMPTY: Self = Self {
        tile_index: 0,
        x0: 0,
        y0: 0,
        x1: 0,
        y1: 0,
        tile_w: 0,
        tile_h: 0,
        scale_x: 1.0,
        scale_y: 1.0,
    };

    /// Cropped width in source image pixels (`x1 - x0`).
    #[must_use]
    pub const fn crop_w(&self) -> usize {
        self.x1 - self.x0
    }

    /// Cropped height in source image pixels (`y1 - y0`).
    #[must_use]
    pub const fn crop_h(&self) -> usize {
        self.y1 - self.y0
    }
}

/// Fixed-capacity stack container of [`HorizonTileSpec`] values (zero heap allocation).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HorizonTilePlan {
    tiles: [HorizonTileSpec; MAX_HORIZON_TILES],
    len: usize,
}

impl HorizonTilePlan {
    #[must_use]
    pub fn as_slice(&self) -> &[HorizonTileSpec] {
        &self.tiles[..self.len]
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Deref for HorizonTilePlan {
    type Target = [HorizonTileSpec];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// Compute overlapping native-res horizon-band tile windows covering full `[0, img_w]` with zero
/// dropped edges. Exact port of `horizon_tiling.py:compute_horizon_tile_boxes`.
///
/// Uses IEEE-754 round-to-nearest-even (`libm::rint`) for 100% exact integer coordinate parity
/// with Python 3's `int(round(...))`.
pub fn compute_horizon_tiles(
    img_w: usize,
    img_h: usize,
    tile_hw: (usize, usize),
    num_tiles: Option<usize>,
    overlap_frac: f64,
    horizon_y_px: Option<f64>,
    cover_full_width: bool,
) -> Result<HorizonTilePlan, HorizonTilingError> {
    let th = tile_hw.0;
    let tw = tile_hw.1;
    if img_w == 0 || img_h == 0 || tw == 0 || th == 0 {
        return Err(HorizonTilingError::InvalidDimensions);
    }
    if !overlap_frac.is_finite() {
        return Err(HorizonTilingError::NonFiniteOverlap);
    }
    let ov = overlap_frac.clamp(0.0, 0.5);

    let hor_y = match horizon_y_px {
        Some(y) if y.is_finite() => y,
        _ => 0.5 * (img_h as f64),
    };

    let crop_h = img_h.min(th);
    let y0_raw = libm::rint(hor_y - 0.5 * (crop_h as f64)) as isize;
    let max_y0 = (img_h - crop_h) as isize;
    let y0 = y0_raw.clamp(0, max_y0) as usize;
    let y1 = y0 + crop_h;
    let scale_y = (th as f64) / (crop_h as f64);

    let crop_w = img_w.min(tw);
    let scale_x = (tw as f64) / (crop_w as f64);

    let step_ideal = (libm::rint((crop_w as f64) * (1.0 - ov)) as isize).max(1) as usize;
    let n_min_full = if img_w <= crop_w {
        1
    } else {
        1 + (libm::ceil(((img_w - crop_w) as f64) / (step_ideal as f64)) as usize)
    };

    let n_t = match num_tiles {
        None => n_min_full,
        Some(req) => {
            let req_n = req.max(1);
            if cover_full_width {
                req_n.max(n_min_full)
            } else {
                req_n
            }
        }
    };

    let mut tiles = [HorizonTileSpec::EMPTY; MAX_HORIZON_TILES];

    if n_t == 1 || img_w <= crop_w {
        let x0 = (img_w - crop_w) / 2;
        tiles[0] = HorizonTileSpec {
            tile_index: 0,
            x0,
            y0,
            x1: x0 + crop_w,
            y1,
            tile_w: tw,
            tile_h: th,
            scale_x,
            scale_y,
        };
        return Ok(HorizonTilePlan { tiles, len: 1 });
    }

    if n_t > MAX_HORIZON_TILES {
        return Err(HorizonTilingError::TooManyTiles);
    }

    let max_x0 = img_w - crop_w;
    let ideal_span = crop_w + (n_t - 1) * step_ideal;

    if cover_full_width || img_w <= ideal_span {
        let stop = max_x0 as f64;
        let step_f = stop / ((n_t - 1) as f64);
        for (idx, slot) in tiles.iter_mut().enumerate().take(n_t) {
            let x0 = if idx == 0 {
                0
            } else if idx + 1 == n_t {
                max_x0
            } else {
                let raw = libm::rint((idx as f64) * step_f) as isize;
                raw.clamp(0, max_x0 as isize) as usize
            };
            *slot = HorizonTileSpec {
                tile_index: idx,
                x0,
                y0,
                x1: x0 + crop_w,
                y1,
                tile_w: tw,
                tile_h: th,
                scale_x,
                scale_y,
            };
        }
    } else {
        let start_x = (img_w - ideal_span) / 2;
        for (idx, slot) in tiles.iter_mut().enumerate().take(n_t) {
            let x0 = (start_x + idx * step_ideal).min(max_x0);
            *slot = HorizonTileSpec {
                tile_index: idx,
                x0,
                y0,
                x1: x0 + crop_w,
                y1,
                tile_w: tw,
                tile_h: th,
                scale_x,
                scale_y,
            };
        }
    }

    Ok(HorizonTilePlan { tiles, len: n_t })
}

/// Alias for [`compute_horizon_tiles`] matching `horizon_tiling.py:compute_horizon_tile_boxes`.
#[inline]
pub fn compute_horizon_tile_boxes(
    img_w: usize,
    img_h: usize,
    tile_hw: (usize, usize),
    num_tiles: Option<usize>,
    overlap_frac: f64,
    horizon_y_px: Option<f64>,
    cover_full_width: bool,
) -> Result<HorizonTilePlan, HorizonTilingError> {
    compute_horizon_tiles(
        img_w,
        img_h,
        tile_hw,
        num_tiles,
        overlap_frac,
        horizon_y_px,
        cover_full_width,
    )
}

/// Detection record in tile-local or full-frame pixel coordinates.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TileDetection {
    pub u_px: f64,
    pub v_px: f64,
    pub score: f64,
    pub tile_u_px: f64,
    pub tile_v_px: f64,
    pub tile_index: usize,
    pub s_mom_px: Option<f64>,
    pub w: Option<f64>,
    pub h: Option<f64>,
    pub var_u: Option<f64>,
    pub var_v: Option<f64>,
}

impl TileDetection {
    const EMPTY: Self = Self {
        u_px: 0.0,
        v_px: 0.0,
        score: 0.0,
        tile_u_px: 0.0,
        tile_v_px: 0.0,
        tile_index: 0,
        s_mom_px: None,
        w: None,
        h: None,
        var_u: None,
        var_v: None,
    };

    /// Create a minimal tile-local detection with `(u_px, v_px, score)`.
    #[must_use]
    pub const fn new(u_px: f64, v_px: f64, score: f64) -> Self {
        Self {
            u_px,
            v_px,
            score,
            tile_u_px: u_px,
            tile_v_px: v_px,
            tile_index: 0,
            s_mom_px: None,
            w: None,
            h: None,
            var_u: None,
            var_v: None,
        }
    }
}

/// Re-project a single tile-local detection back to full-frame pixel coordinates.
#[must_use]
pub fn reproject_tile_detection(det: &TileDetection, spec: &HorizonTileSpec) -> TileDetection {
    let tile_u = det.u_px;
    let tile_v = det.v_px;
    let full_u = (spec.x0 as f64) + tile_u / spec.scale_x;
    let full_v = (spec.y0 as f64) + tile_v / spec.scale_y;
    let inv_s = 1.0 / libm::sqrt((spec.scale_x * spec.scale_y).max(1e-12));

    TileDetection {
        u_px: full_u,
        v_px: full_v,
        score: det.score,
        tile_u_px: tile_u,
        tile_v_px: tile_v,
        tile_index: spec.tile_index,
        s_mom_px: det.s_mom_px.map(|s| s * inv_s),
        w: det.w.map(|w| w / spec.scale_x),
        h: det.h.map(|h| h / spec.scale_y),
        var_u: det.var_u.map(|vu| vu / (spec.scale_x * spec.scale_x)),
        var_v: det.var_v.map(|vv| vv / (spec.scale_y * spec.scale_y)),
    }
}

fn det_box_xyxy(det: &TileDetection) -> [f64; 4] {
    let (bw, bh) = match (det.w, det.h) {
        (Some(w), Some(h)) => (w.max(2.0), h.max(2.0)),
        _ => match det.s_mom_px {
            Some(s) => {
                let sz = s.max(2.0);
                (sz, sz)
            }
            None => (8.0, 8.0),
        },
    };
    [
        det.u_px - 0.5 * bw,
        det.v_px - 0.5 * bh,
        det.u_px + 0.5 * bw,
        det.v_px + 0.5 * bh,
    ]
}

fn box_iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let denom = area_a + area_b - inter;
    if denom > 1e-12 {
        inter / denom
    } else {
        0.0
    }
}

/// Fixed-capacity stack container for merged full-frame detections.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MergedDetections {
    items: [TileDetection; MAX_MERGED_DETECTIONS],
    len: usize,
}

impl MergedDetections {
    #[must_use]
    pub fn as_slice(&self) -> &[TileDetection] {
        &self.items[..self.len]
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Deref for MergedDetections {
    type Target = [TileDetection];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// Re-project detections from all horizon tiles to full frame and deduplicate via greedy NMS.
pub fn merge_tile_detections(
    tile_detections: &[&[TileDetection]],
    tile_specs: &[HorizonTileSpec],
    nms_radius_px: f64,
    nms_iou_thr: f64,
    max_k: usize,
) -> Result<MergedDetections, HorizonTilingError> {
    if tile_detections.len() != tile_specs.len() {
        return Err(HorizonTilingError::TileCountMismatch);
    }

    let mut projected = [TileDetection::EMPTY; MAX_MERGED_DETECTIONS];
    let mut n_proj = 0usize;
    for (dets, spec) in tile_detections.iter().zip(tile_specs.iter()) {
        for det in *dets {
            if n_proj < MAX_MERGED_DETECTIONS {
                projected[n_proj] = reproject_tile_detection(det, spec);
                n_proj += 1;
            }
        }
    }

    // Stable descending insertion sort by score (matches Python list.sort(reverse=True))
    for i in 1..n_proj {
        let key = projected[i];
        let mut j = i;
        while j > 0 {
            let prev_score = projected[j - 1].score;
            let key_gt = if prev_score.is_nan() {
                !key.score.is_nan()
            } else if key.score.is_nan() {
                false
            } else {
                key.score > prev_score
            };
            if key_gt {
                projected[j] = projected[j - 1];
                j -= 1;
            } else {
                break;
            }
        }
        projected[j] = key;
    }

    let rad_thr = nms_radius_px.max(0.0);
    let iou_thr = nms_iou_thr.max(0.0);
    let cap = max_k.min(MAX_MERGED_DETECTIONS);

    let mut kept = [TileDetection::EMPTY; MAX_MERGED_DETECTIONS];
    let mut kept_boxes = [[0.0_f64; 4]; MAX_MERGED_DETECTIONS];
    let mut n_kept = 0usize;

    for cand in projected.iter().take(n_proj) {
        if n_kept >= cap {
            break;
        }
        let cbox = det_box_xyxy(cand);
        let mut suppressed = false;
        for k in 0..n_kept {
            let dist = libm::hypot(cand.u_px - kept[k].u_px, cand.v_px - kept[k].v_px);
            if dist <= rad_thr || box_iou(cbox, kept_boxes[k]) >= iou_thr {
                suppressed = true;
                break;
            }
        }
        if !suppressed {
            kept[n_kept] = *cand;
            kept_boxes[n_kept] = cbox;
            n_kept += 1;
        }
    }

    Ok(MergedDetections {
        items: kept,
        len: n_kept,
    })
}
