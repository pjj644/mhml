"""Problem 3.1: 3D wall reconstruction, RANSAC plane fitting, and 3D-vs-2D comparison."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .imaging_3d import ImagingResult3D, VoxelGrid3D, configure_matplotlib_chinese


@dataclass(frozen=True)
class PlaneFitResult:
    """3D plane equation `a*x + b*y + c*z + d = 0` (meters, unit normal, `b >= 0`)."""

    label: str
    a: float
    b: float
    c: float
    d_m: float
    tilt_from_vertical_deg: float
    azimuth_deg: float
    slope_dy_dx: float
    y_at_x0_zmid_cm: float
    endpoints_mid_z_cm: tuple[tuple[float, float], tuple[float, float]]
    bbox_cm: dict[str, float]
    inlier_rmse_cm: float
    inlier_mae_cm: float
    inlier_fraction: float
    n_inliers: int
    n_total_points: int
    peak_amp: float
    mean_inlier_amp: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        p0, p1 = self.endpoints_mid_z_cm
        d["x_start_cm"] = p0[0]
        d["y_start_cm"] = p0[1]
        d["x_end_cm"] = p1[0]
        d["y_end_cm"] = p1[1]
        for k, v in self.bbox_cm.items():
            d[f"bbox_{k}"] = v
        d.pop("endpoints_mid_z_cm", None)
        d.pop("bbox_cm", None)
        return d

    def format_equation_cm(self) -> str:
        """Human-readable equation in centimeters: `a*x + b*y + c*z + d_cm = 0`."""
        d_cm = self.d_m * 100.0
        return f"{self.a:+.4f}*x {self.b:+.4f}*y {self.c:+.4f}*z {d_cm:+.2f} = 0 (cm)"


@dataclass
class WallAnalysisResult:
    """Complete quantitative and diagnostic output for Problem 3.1 (Wall 3D)."""

    front_wall: PlaneFitResult
    back_wall: PlaneFitResult
    front_points_m: np.ndarray
    front_weights: np.ndarray
    back_points_m: np.ndarray
    back_weights: np.ndarray
    shadow_metrics: dict[str, float]
    comparison_3d_vs_2d: dict[str, float] | None = None
    ablation_nyquist: dict[str, float] | None = None


def _parabolic_subvoxel_offset(vals: np.ndarray, idx: int) -> float:
    """Quadratic 3-point sub-voxel peak offset in `[-0.5, 0.5]`."""
    if idx <= 0 or idx >= vals.size - 1:
        return 0.0
    v_m = float(vals[idx - 1])
    v_0 = float(vals[idx])
    v_p = float(vals[idx + 1])
    denom = v_m - 2.0 * v_0 + v_p
    if abs(denom) < 1e-18 or denom > 0:
        return 0.0
    offset = 0.5 * (v_m - v_p) / denom
    return float(np.clip(offset, -0.5, 0.5))


def extract_wall_ridge_points(
    volume: np.ndarray,
    grid: VoxelGrid3D,
    y_bounds_cm: tuple[float, float],
    x_bounds_cm: tuple[float, float] | None = None,
    z_bounds_cm: tuple[float, float] | None = None,
    amp_rel_thresh: float = 0.25,
    first_peak_frac: float = 0.80,
    weight_volume: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract sub-voxel range-ridge 3D surface points `(N, 3)` (m) and confidence weights `(N,)`.

    Peak locations are extracted strictly from unbiased `volume` (e.g. pure de-gained `|V_BP|/G(y)`),
    while optional `weight_volume` (e.g. `|V_BP|/G(y) * sqrt(CF)`) supplies coherence-weighted
    RANSAC/SVD confidence without shifting peak positions (V2-C3).
    """
    x_cm = grid.x_cm
    y_cm = grid.y_cm
    z_cm = grid.z_cm

    ix_mask = (
        np.ones(x_cm.size, dtype=bool)
        if x_bounds_cm is None
        else (x_cm >= x_bounds_cm[0]) & (x_cm <= x_bounds_cm[1])
    )
    iy_mask = (y_cm >= y_bounds_cm[0]) & (y_cm <= y_bounds_cm[1])
    iz_mask = (
        np.ones(z_cm.size, dtype=bool)
        if z_bounds_cm is None
        else (z_cm >= z_bounds_cm[0]) & (z_cm <= z_bounds_cm[1])
    )

    ix_idx = np.flatnonzero(ix_mask)
    iy_idx = np.flatnonzero(iy_mask)
    iz_idx = np.flatnonzero(iz_mask)
    if ix_idx.size == 0 or iy_idx.size < 3 or iz_idx.size == 0:
        raise ValueError("Empty ROI encountered in extract_wall_ridge_points")

    sub_vol = volume[np.ix_(ix_idx, iy_idx, iz_idx)]
    roi_max = float(np.max(sub_vol))
    if roi_max <= 0.0:
        raise ValueError("Zero-energy ROI in extract_wall_ridge_points")
    min_amp = amp_rel_thresh * roi_max

    dy_cm = float(y_cm[1] - y_cm[0]) if y_cm.size > 1 else 1.0
    pts_list: list[list[float]] = []
    amps_list: list[float] = []

    for a_i, ix in enumerate(ix_idx):
        for c_i, iz in enumerate(iz_idx):
            prof = sub_vol[a_i, :, c_i]
            col_max = float(np.max(prof))
            if col_max < min_amp:
                continue

            # Find local maxima along y
            peaks = [
                k
                for k in range(1, prof.size - 1)
                if prof[k] >= prof[k - 1] and prof[k] >= prof[k + 1] and prof[k] >= min_amp
            ]
            if not peaks:
                k_best = int(np.argmax(prof))
                # Reject boundary artifacts unless truly isolated peak
                if k_best == 0 or k_best == prof.size - 1:
                    continue
            else:
                # Select earliest significant local peak to lock onto front wall surface
                sig_thresh = max(min_amp, first_peak_frac * col_max)
                sig_peaks = [k for k in peaks if prof[k] >= sig_thresh]
                k_best = sig_peaks[0] if sig_peaks else max(peaks, key=lambda k: prof[k])

            offset = _parabolic_subvoxel_offset(prof, k_best)
            y_val_cm = float(y_cm[iy_idx[k_best]]) + offset * dy_cm
            pts_list.append([float(grid.x_m[ix]), y_val_cm / 100.0, float(grid.z_m[iz])])
            w_val = (
                float(weight_volume[ix, iy_idx[k_best], iz])
                if weight_volume is not None
                else float(prof[k_best])
            )
            amps_list.append(w_val)

    if len(pts_list) < 3:
        raise ValueError(f"Insufficient wall ridge points extracted: {len(pts_list)}")

    return np.asarray(pts_list, dtype=np.float64), np.asarray(amps_list, dtype=np.float64)


def fit_plane_ransac_svd(
    points_m: np.ndarray,
    weights: np.ndarray,
    label: str,
    inlier_thresh_m: float = 0.04,
    n_iters: int = 2000,
    z_mid_m: float = 0.545,
    seed: int = 42,
) -> PlaneFitResult:
    """Fit 3D plane `a*x + b*y + c*z + d = 0` via MSAC-RANSAC + weighted SVD refinement."""
    pts = np.asarray(points_m, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    n_pts = pts.shape[0]
    if n_pts < 3:
        raise ValueError(f"Need >= 3 points for plane fit, got {n_pts}")

    w_norm = np.maximum(w, 0.0)
    if float(np.sum(w_norm)) <= 0.0:
        w_norm = np.ones(n_pts, dtype=np.float64)
    probs = w_norm / float(np.sum(w_norm))

    rng = np.random.default_rng(seed)
    best_score = -1.0
    best_normal = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    best_d = 0.0

    for _ in range(n_iters):
        idx = rng.choice(n_pts, size=3, replace=False, p=probs)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        cross = np.cross(p1 - p0, p2 - p0)
        norm_c = float(np.linalg.norm(cross))
        if norm_c < 1e-5:
            continue
        normal = cross / norm_c
        if normal[1] < 0.0:
            normal = -normal
        d_cand = -float(np.dot(normal, p0))
        dist = np.abs(pts @ normal + d_cand)
        inliers = dist <= inlier_thresh_m
        if np.count_nonzero(inliers) < 3:
            continue
        # MSAC weighted truncated quadratic score
        score = float(np.sum(w_norm[inliers] * (1.0 - (dist[inliers] / inlier_thresh_m) ** 2)))
        if score > best_score:
            best_score = score
            best_normal = normal
            best_d = d_cand

    dist_init = np.abs(pts @ best_normal + best_d)
    inlier_mask = dist_init <= inlier_thresh_m
    if np.count_nonzero(inlier_mask) < 3:
        order = np.argsort(dist_init)
        inlier_mask = np.zeros(n_pts, dtype=bool)
        inlier_mask[order[: max(3, n_pts // 2)]] = True

    pts_in = pts[inlier_mask]
    w_in = w_norm[inlier_mask]
    w_sum = float(np.sum(w_in))
    centroid = np.sum(pts_in * w_in[:, None], axis=0) / w_sum
    centered = pts_in - centroid[None, :]
    cov = (centered * w_in[:, None]).T @ centered
    _, _, vt = np.linalg.svd(cov)
    normal = vt[-1]
    normal = normal / (float(np.linalg.norm(normal)) + 1e-18)
    if normal[1] < 0.0:
        normal = -normal
    d_final = -float(np.dot(normal, centroid))

    # Re-evaluate residuals on refined plane
    dist_final = np.abs(pts @ normal + d_final)
    inlier_mask = dist_final <= inlier_thresh_m
    if np.count_nonzero(inlier_mask) < 3:
        inlier_mask = dist_init <= inlier_thresh_m

    res_in = dist_final[inlier_mask]
    pts_in = pts[inlier_mask]
    w_in = w[inlier_mask]

    a, b, c = float(normal[0]), float(normal[1]), float(normal[2])
    b_safe = b if abs(b) > 1e-6 else (1e-6 if b >= 0 else -1e-6)
    tilt_deg = float(np.rad2deg(np.arcsin(np.clip(abs(c), 0.0, 1.0))))
    azimuth_deg = float(np.rad2deg(np.arctan2(-a, b_safe)))
    slope_dy_dx = -a / b_safe

    x_min_cm = float(np.min(pts_in[:, 0]) * 100.0)
    x_max_cm = float(np.max(pts_in[:, 0]) * 100.0)
    y_min_cm = float(np.min(pts_in[:, 1]) * 100.0)
    y_max_cm = float(np.max(pts_in[:, 1]) * 100.0)
    z_min_cm = float(np.min(pts_in[:, 2]) * 100.0)
    z_max_cm = float(np.max(pts_in[:, 2]) * 100.0)

    def _y_cm_at(x_cm_val: float) -> float:
        x_m_val = x_cm_val / 100.0
        y_m_val = -(a * x_m_val + c * z_mid_m + d_final) / b_safe
        return float(y_m_val * 100.0)

    return PlaneFitResult(
        label=label,
        a=a,
        b=b,
        c=c,
        d_m=d_final,
        tilt_from_vertical_deg=tilt_deg,
        azimuth_deg=azimuth_deg,
        slope_dy_dx=slope_dy_dx,
        y_at_x0_zmid_cm=_y_cm_at(0.0),
        endpoints_mid_z_cm=((x_min_cm, _y_cm_at(x_min_cm)), (x_max_cm, _y_cm_at(x_max_cm))),
        bbox_cm={
            "x_min_cm": x_min_cm,
            "x_max_cm": x_max_cm,
            "y_min_cm": y_min_cm,
            "y_max_cm": y_max_cm,
            "z_min_cm": z_min_cm,
            "z_max_cm": z_max_cm,
        },
        inlier_rmse_cm=float(np.sqrt(np.mean(res_in**2)) * 100.0),
        inlier_mae_cm=float(np.mean(res_in) * 100.0),
        inlier_fraction=float(np.count_nonzero(inlier_mask) / n_pts),
        n_inliers=int(np.count_nonzero(inlier_mask)),
        n_total_points=int(n_pts),
        peak_amp=float(np.max(w_in)),
        mean_inlier_amp=float(np.mean(w_in)),
    )


def analyze_through_wall_shadow_3d(
    volume: np.ndarray,
    grid: VoxelGrid3D,
    front_wall: PlaneFitResult,
    back_wall: PlaneFitResult | None = None,
    back_y_bounds_cm: tuple[float, float] = (188.0, 238.0),
) -> dict[str, Any]:
    """Compare Back Wall B amplitude and apparent y-position behind vs outside Front Wall A.

    Aligned with Problem 2's full-shadow and left/right spatial-heterogeneity diagnostics
    so 2D and 3D dielectric/diffraction conclusions are mutually consistent.
    """
    x_cm = grid.x_cm
    y_cm = grid.y_cm
    if back_wall is not None:
        # Evaluate back wall y at scene center x=60 cm
        y_center = -(back_wall.a * 0.60 + back_wall.c * 0.545 + back_wall.d_m) / back_wall.b * 100.0
        lo = max(float(y_cm[0]), min(188.0, y_center - 16.0))
        hi = min(float(y_cm[-1]), max(238.0, y_center + 30.0))
    else:
        lo, hi = back_y_bounds_cm
    iy_mask = (y_cm >= lo) & (y_cm <= hi)
    iy_idx = np.flatnonzero(iy_mask)
    y_sub = y_cm[iy_idx]
    dy_cm = float(y_cm[1] - y_cm[0]) if y_cm.size > 1 else 1.0

    # Restrict z to mid array heights [33.5, 68.5] cm for stable shadow statistics
    iz_mask = (grid.z_cm >= 33.0) & (grid.z_cm <= 69.0)
    sub_b = volume[:, iy_idx, :][:, :, iz_mask]  # (Nx, Ny_sub, Nz_mid)
    max_xz = np.max(sub_b, axis=2)  # (Nx, Ny_sub)
    peak_idx = np.argmax(max_xz, axis=1)
    peak_amp_x = np.max(max_xz, axis=1)
    y_peak_x = np.array(
        [y_sub[k] + _parabolic_subvoxel_offset(max_xz[i], int(k)) * dy_cm for i, k in enumerate(peak_idx)]
    )

    x_occ_lo = front_wall.bbox_cm["x_min_cm"] + 5.0
    x_occ_hi = front_wall.bbox_cm["x_max_cm"] - 5.0
    occ_mask = (x_cm >= x_occ_lo) & (x_cm <= x_occ_hi)
    unocc_mask = (x_cm <= x_occ_lo - 10.0) | (x_cm >= x_occ_hi + 10.0)

    if not np.any(occ_mask) or not np.any(unocc_mask):
        return {
            "unocc_amp_mean": float(np.mean(peak_amp_x)),
            "occ_amp_mean": float(np.mean(peak_amp_x)),
            "shadow_atten_db": 0.0,
            "unocc_y_mean_cm": float(np.mean(y_peak_x)),
            "occ_y_mean_cm": float(np.mean(y_peak_x)),
            "occ_y_iqr_cm": 0.0,
            "apparent_delay_cm": 0.0,
            "est_wall_eps_r": 1.0,
            "dielectric_identifiable_full_zone": False,
        }

    unocc_amp = float(np.mean(peak_amp_x[unocc_mask]))
    occ_amp = float(np.mean(peak_amp_x[occ_mask]))
    atten_db = float(20.0 * np.log10(max(occ_amp, 1e-12) / max(unocc_amp, 1e-12)))

    unocc_y = float(np.median(y_peak_x[unocc_mask]))
    occ_y_vals = y_peak_x[occ_mask]
    occ_y = float(np.median(occ_y_vals))
    occ_y_iqr = float(np.percentile(occ_y_vals, 75) - np.percentile(occ_y_vals, 25))
    delay_cm = float(occ_y - unocc_y)

    # Left-half vs right-half shadow diagnostics matching Problem 2
    x_mid = 0.5 * (x_occ_lo + x_occ_hi)
    left_mask = (x_cm >= x_occ_lo) & (x_cm <= x_mid)
    right_mask = (x_cm > x_mid) & (x_cm <= x_occ_hi)
    left_delay = float(np.median(y_peak_x[left_mask]) - unocc_y) if np.any(left_mask) else delay_cm
    right_delay = float(np.median(y_peak_x[right_mask]) - unocc_y) if np.any(right_mask) else delay_cm
    left_atten_db = (
        float(20.0 * np.log10(max(float(np.mean(peak_amp_x[left_mask])), 1e-12) / max(unocc_amp, 1e-12)))
        if np.any(left_mask)
        else atten_db
    )
    right_atten_db = (
        float(20.0 * np.log10(max(float(np.mean(peak_amp_x[right_mask])), 1e-12) / max(unocc_amp, 1e-12)))
        if np.any(right_mask)
        else atten_db
    )

    # Snell exact permittivity estimate for full zone and left sub-zone
    d_wall_a_cm = 10.5
    alpha = np.deg2rad(front_wall.azimuth_deg)
    cos_a, sin_a = float(np.cos(alpha)), float(np.sin(alpha))
    eps_r = float(((max(0.0, delay_cm) / d_wall_a_cm) + cos_a) ** 2 + sin_a**2)
    left_eps_r = float(((max(0.0, left_delay) / d_wall_a_cm) + cos_a) ** 2 + sin_a**2)
    identifiable = bool((delay_cm > 2.0) and (occ_y_iqr < 12.0))

    return {
        "occluded_x_range_cm": [float(x_occ_lo), float(x_occ_hi)],
        "y_search_cm": [float(lo), float(hi)],
        "unocc_amp_mean": unocc_amp,
        "occ_amp_mean": occ_amp,
        "shadow_atten_db": atten_db,
        "unocc_y_mean_cm": unocc_y,
        "occ_y_mean_cm": occ_y,
        "occ_y_iqr_cm": occ_y_iqr,
        "apparent_delay_cm": delay_cm,
        "est_wall_eps_r": eps_r,
        "left_half_delay_cm": left_delay,
        "right_half_delay_cm": right_delay,
        "left_half_atten_db": left_atten_db,
        "right_half_atten_db": right_atten_db,
        "left_half_eps_r": left_eps_r,
        "dielectric_identifiable_full_zone": identifiable,
    }


def _compute_wall_slice_metrics(
    slice_xy: np.ndarray,
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    gain_y: np.ndarray | None = None,
    wall_a_y: tuple[float, float] = (25.0, 85.0),
    wall_b_y: tuple[float, float] = (186.0, 238.0),
    clutter_a_y: tuple[float, float] = (90.0, 130.0),
    clutter_b_y: tuple[float, float] = (95.0, 175.0),
    clutter_x_span: tuple[float, float] = (-15.0, 135.0),
) -> dict[str, float]:
    """Compute Front Wall A SCR, Back Wall B SCR, and unified Problem-2-parity CNR_B (V2-H2).

    Uses the EXACT same Back Wall B ROI (`y in [186, 238] cm`), cavity clutter ROI
    (`x in [-15, 135] cm, y in [95, 175] cm`), and top-10% ridge mean `CNR_B` definition as
    `problem2/gain_compensation.py:evaluate_wall_image_metrics`, eliminating cross-problem drift.
    """
    mask_a = (y_cm >= wall_a_y[0]) & (y_cm <= wall_a_y[1])
    mask_b = (y_cm >= wall_b_y[0]) & (y_cm <= wall_b_y[1])
    mask_ca = (y_cm >= clutter_a_y[0]) & (y_cm <= clutter_a_y[1])
    mask_cb = (y_cm >= clutter_b_y[0]) & (y_cm <= clutter_b_y[1])
    mask_cx = (x_cm >= clutter_x_span[0]) & (x_cm <= clutter_x_span[1])
    if not np.any(mask_cx):
        mask_cx = np.ones(x_cm.size, dtype=bool)

    # De-gain for Wall A SCR so far-range amplification doesn't distort near-range clutter ratio
    slice_degain = slice_xy if gain_y is None else (slice_xy / np.maximum(gain_y[None, :], 1e-6))

    reg_a = slice_degain[:, mask_a]
    reg_ca = slice_degain[:, mask_ca]
    peak_a = float(np.max(reg_a))
    clutter_a_rms = float(np.sqrt(np.mean(reg_ca**2))) + 1e-18

    reg_b = slice_xy[:, mask_b]
    reg_cb = slice_xy[np.ix_(mask_cx, mask_cb)]
    peak_b = float(np.max(reg_b))
    clutter_b_rms = float(np.sqrt(np.mean(reg_cb**2))) + 1e-18
    clutter_b_mean = float(np.mean(reg_cb))
    clutter_b_std = float(np.std(reg_cb)) + 1e-18

    # Unified Problem-2 parity CNR_B: top-10% ridge mean vs cavity clutter
    b_vals = reg_b.ravel()
    q90 = float(np.quantile(b_vals, 0.90)) if b_vals.size else 0.0
    top10_sel = b_vals[b_vals >= q90]
    top10_b = float(np.mean(top10_sel)) if top10_sel.size else float(np.mean(b_vals))
    b_ridge_mean = float(np.mean(np.max(reg_b, axis=1)))
    scr_a_db = float(20.0 * np.log10(peak_a / clutter_a_rms))
    scr_b_db = float(20.0 * np.log10(peak_b / clutter_b_rms))
    cnr_b = float(max((top10_b - clutter_b_mean) / clutter_b_std, 1e-6))
    cnr_b_ridge_mean = float(max((b_ridge_mean - clutter_b_mean) / clutter_b_std, 1e-6))
    b_to_a_ratio = float(peak_b / max(float(np.max(slice_xy[:, mask_a])), 1e-18))

    return {
        "peak_a": peak_a,
        "peak_b": peak_b,
        "clutter_rms": clutter_b_rms,
        "scr_a_db": scr_a_db,
        "scr_b_db": scr_b_db,
        "cnr_b": cnr_b,
        "cnr_b_ridge_mean": cnr_b_ridge_mean,
        "b_to_a_ratio": b_to_a_ratio,
        "n_x": float(x_cm.size),
    }


def compare_3d_vs_2d_wall(
    result_3d: ImagingResult3D,
    result_2d_row: ImagingResult3D,
    z_slice_cm: float = 54.5,
) -> dict[str, float]:
    """Compare 3D full-array imaging (at `z_slice_cm`) against 2D single-row imaging."""
    iz = int(np.argmin(np.abs(result_3d.grid.z_cm - z_slice_cm)))
    slice_3d = result_3d.v_cf[:, :, iz]
    slice_2d = result_2d_row.v_cf[:, :, 0]
    g_y = (
        result_3d.gain_config.evaluate_numpy(result_3d.grid.y_m)
        if result_3d.gain_config.enabled
        else None
    )

    m3d = _compute_wall_slice_metrics(slice_3d, result_3d.grid.x_cm, result_3d.grid.y_cm, gain_y=g_y)
    m2d = _compute_wall_slice_metrics(slice_2d, result_2d_row.grid.x_cm, result_2d_row.grid.y_cm, gain_y=g_y)

    # Also compare raw BP (without CF) to isolate array spatial filtering gain
    m3d_bp = _compute_wall_slice_metrics(
        result_3d.v_bp_abs[:, :, iz], result_3d.grid.x_cm, result_3d.grid.y_cm, gain_y=g_y
    )
    m2d_bp = _compute_wall_slice_metrics(
        result_2d_row.v_bp_abs[:, :, 0], result_2d_row.grid.x_cm, result_2d_row.grid.y_cm, gain_y=g_y
    )

    return {
        "slice_z_cm": float(result_3d.grid.z_cm[iz]),
        "cf_scr_a_3d_db": m3d["scr_a_db"],
        "cf_scr_a_2d_db": m2d["scr_a_db"],
        "cf_scr_a_gain_db": m3d["scr_a_db"] - m2d["scr_a_db"],
        "cf_scr_b_3d_db": m3d["scr_b_db"],
        "cf_scr_b_2d_db": m2d["scr_b_db"],
        "cf_scr_b_gain_db": m3d["scr_b_db"] - m2d["scr_b_db"],
        "cf_cnr_b_3d": m3d["cnr_b"],
        "cf_cnr_b_2d": m2d["cnr_b"],
        "cf_cnr_b_3d_db": float(20.0 * np.log10(max(m3d["cnr_b"], 1e-6))),
        "cf_cnr_b_2d_db": float(20.0 * np.log10(max(m2d["cnr_b"], 1e-6))),
        "bp_scr_b_3d_db": m3d_bp["scr_b_db"],
        "bp_scr_b_2d_db": m2d_bp["scr_b_db"],
        "bp_scr_b_gain_db": m3d_bp["scr_b_db"] - m2d_bp["scr_b_db"],
    }


def analyze_wall_3d(
    result_3d: ImagingResult3D,
    result_2d_row: ImagingResult3D | None = None,
    result_3d_1st_nyq: ImagingResult3D | None = None,
    front_y_bounds_cm: tuple[float, float] = (22.0, 90.0),
    back_y_bounds_cm: tuple[float, float] = (175.0, 240.0),
    z_fit_bounds_cm: tuple[float, float] = (24.0, 76.0),
    ransac_thresh_cm: float = 4.0,
) -> WallAnalysisResult:
    """Run Problem 3.1 3D wall extraction, RANSAC plane fitting, shadow & 2D/3D analysis."""
    vol_cf = result_3d.v_cf
    grid = result_3d.grid
    # V2-C3: Pure de-gained |V_BP|/G(y) locates unbiased sub-voxel ridge positions AND weights
    # across the full vertical aperture z in [24.5, 74.5] cm (avoiding CF concentration around
    # z_t=54.5 cm which collapses the vertical lever arm and induces artificial tilt).
    if result_3d.gain_config.enabled:
        g_y_1d = result_3d.gain_config.evaluate_numpy(grid.y_m)
        g_y = g_y_1d[None, :, None]
        vol_ridge = result_3d.v_bp_abs / np.maximum(g_y, 1e-6)
    else:
        g_y_1d = None
        vol_ridge = result_3d.v_bp_abs

    pts_a, w_a = extract_wall_ridge_points(
        vol_ridge,
        grid,
        y_bounds_cm=front_y_bounds_cm,
        z_bounds_cm=z_fit_bounds_cm,
        amp_rel_thresh=0.25,
        first_peak_frac=0.80,
    )
    plane_a = fit_plane_ransac_svd(
        pts_a,
        w_a,
        label="Front Wall A (前墙 A)",
        inlier_thresh_m=ransac_thresh_cm / 100.0,
        seed=42,
    )

    pts_b, w_b = extract_wall_ridge_points(
        vol_ridge,
        grid,
        y_bounds_cm=back_y_bounds_cm,
        z_bounds_cm=z_fit_bounds_cm,
        amp_rel_thresh=0.35,
        first_peak_frac=0.80,
    )
    plane_b = fit_plane_ransac_svd(
        pts_b,
        w_b,
        label="Back Wall B (后墙 B)",
        inlier_thresh_m=ransac_thresh_cm / 100.0,
        seed=43,
    )

    shadow = analyze_through_wall_shadow_3d(
        vol_cf, grid, plane_a, back_wall=plane_b, back_y_bounds_cm=back_y_bounds_cm
    )
    comp_3d_2d = (
        compare_3d_vs_2d_wall(result_3d, result_2d_row) if result_2d_row is not None else None
    )

    ablation_nyq: dict[str, float] | None = None
    if result_3d_1st_nyq is not None:
        iz = int(np.argmin(np.abs(grid.z_cm - 54.5)))
        z_eval_m = float(grid.z_m[iz])
        # V2-H2: pass identical `gain_y=g_y_1d` so `scr_a_2nd_db` matches `cf_scr_a_3d_db` exactly,
        # and evaluate Wall A peak tightly along the fitted Wall A strip (|y - y_A(x)| <= 6 cm)
        # so defocused sidelobe blobs drifting to box corners do not mask true Wall A collapse.
        m_2nd = _compute_wall_slice_metrics(result_3d.v_cf[:, :, iz], grid.x_cm, grid.y_cm, gain_y=g_y_1d)
        m_1st = _compute_wall_slice_metrics(result_3d_1st_nyq.v_cf[:, :, iz], grid.x_cm, grid.y_cm, gain_y=g_y_1d)

        xx_sl, yy_sl = np.meshgrid(grid.x_cm, grid.y_cm, indexing="ij")
        y_a_line = -(plane_a.a * (xx_sl / 100.0) + plane_a.c * z_eval_m + plane_a.d_m) / plane_a.b * 100.0
        on_wall_a = (
            (xx_sl >= plane_a.bbox_cm["x_min_cm"])
            & (xx_sl <= plane_a.bbox_cm["x_max_cm"])
            & (np.abs(yy_sl - y_a_line) <= 6.0)
        )
        s2_sl = result_3d.v_cf[:, :, iz]
        s1_sl = result_3d_1st_nyq.v_cf[:, :, iz]
        pk2_on = float(np.max(s2_sl[on_wall_a])) if np.any(on_wall_a) else float(np.max(s2_sl))
        pk1_on = float(np.max(s1_sl[on_wall_a])) if np.any(on_wall_a) else float(np.max(s1_sl))

        # V3-H2: Compute true on-wall de-gained SCR_A for 1st-Nyq (distinguishing from wide-region
        # defocused corner blob at x=140.5, y=43.5 cm outside fitted Wall A).
        s2_dg = s2_sl if g_y_1d is None else (s2_sl / np.maximum(g_y_1d[None, :], 1e-6))
        s1_dg = s1_sl if g_y_1d is None else (s1_sl / np.maximum(g_y_1d[None, :], 1e-6))
        mask_ca_nyq = (grid.y_cm >= 90.0) & (grid.y_cm <= 130.0)
        clut_a_2nd = float(np.sqrt(np.mean(s2_dg[:, mask_ca_nyq] ** 2))) + 1e-18
        clut_a_1st = float(np.sqrt(np.mean(s1_dg[:, mask_ca_nyq] ** 2))) + 1e-18
        pk2_dg_on = float(np.max(s2_dg[on_wall_a])) if np.any(on_wall_a) else float(np.max(s2_dg))
        pk1_dg_on = float(np.max(s1_dg[on_wall_a])) if np.any(on_wall_a) else float(np.max(s1_dg))
        scr_a_2nd_on_wall = float(20.0 * np.log10(max(pk2_dg_on, 1e-12) / clut_a_2nd))
        scr_a_1st_on_wall = float(20.0 * np.log10(max(pk1_dg_on, 1e-12) / clut_a_1st))
        scr_a_1st_on_wall_fixed = float(20.0 * np.log10(max(pk1_dg_on, 1e-12) / clut_a_2nd))

        mask_a_wide = (grid.y_cm >= 25.0) & (grid.y_cm <= 85.0)
        ix_w1, iy_w1_sub = np.unravel_index(
            int(np.argmax(s1_dg[:, mask_a_wide])), s1_dg[:, mask_a_wide].shape
        )
        pk1_wide_xy = [float(grid.x_cm[ix_w1]), float(grid.y_cm[mask_a_wide][iy_w1_sub])]

        x_a_mask = (grid.x_cm >= 25.0) & (grid.x_cm <= 106.0)
        y_a_mask = (grid.y_cm >= 34.0) & (grid.y_cm <= 68.0)
        pk2_box = float(np.max(s2_sl[np.ix_(x_a_mask, y_a_mask)]))
        pk1_box = float(np.max(s1_sl[np.ix_(x_a_mask, y_a_mask)]))

        ablation_nyq = {
            "slice_z_cm": float(grid.z_cm[iz]),
            "peak_a_2nd_nyq": pk2_on,
            "peak_a_1st_nyq_on_wall": pk1_on,
            "peak_a_on_wall_drop_db": float(20.0 * np.log10(max(pk1_on, 1e-12) / max(pk2_on, 1e-18))),
            "peak_a_1st_nyq_box": pk1_box,
            "peak_a_drop_db": float(20.0 * np.log10(max(pk1_box, 1e-12) / max(pk2_box, 1e-18))),
            "peak_a_1st_wide_xy_cm": pk1_wide_xy,
            "peak_b_2nd_nyq": m_2nd["peak_b"],
            "peak_b_1st_nyq": m_1st["peak_b"],
            "peak_b_change_db": float(20.0 * np.log10(max(m_1st["peak_b"], 1e-12) / max(m_2nd["peak_b"], 1e-18))),
            "scr_a_2nd_db": m_2nd["scr_a_db"],
            "scr_a_2nd_on_wall_db": scr_a_2nd_on_wall,
            "scr_a_1st_on_wall_db": scr_a_1st_on_wall,
            "scr_a_1st_on_wall_fixed_clutter_db": scr_a_1st_on_wall_fixed,
            "scr_a_1st_db": m_1st["scr_a_db"],
            "scr_b_2nd_db": m_2nd["scr_b_db"],
            "scr_b_1st_db": m_1st["scr_b_db"],
            "scr_b_1st_minus_2nd_db": float(m_1st["scr_b_db"] - m_2nd["scr_b_db"]),
        }

    return WallAnalysisResult(
        front_wall=plane_a,
        back_wall=plane_b,
        front_points_m=pts_a,
        front_weights=w_a,
        back_points_m=pts_b,
        back_weights=w_b,
        shadow_metrics=shadow,
        comparison_3d_vs_2d=comp_3d_2d,
        ablation_nyquist=ablation_nyq,
    )


def plot_wall_3d_results(
    result_3d: ImagingResult3D,
    analysis: WallAnalysisResult,
    output_dir: str | Path,
    result_2d_row: ImagingResult3D | None = None,
    result_3d_1st_nyq: ImagingResult3D | None = None,
) -> list[Path]:
    """Generate multi-view, 3D scatter/plane, and 3D-vs-2D comparison figures for Wall 3D."""
    configure_matplotlib_chinese()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    grid = result_3d.grid
    vol = result_3d.v_cf
    x_cm, y_cm, z_cm = grid.x_cm, grid.y_cm, grid.z_cm
    # V3-O3: Match Problem 2 display convention — normalize on target region y >= 20 cm
    # and mute near-field antenna coupling dead zone y < 15 cm.
    y_norm_mask = y_cm >= 20.0
    y_mute_mask = y_cm < 15.0
    vol_ref = float(np.max(vol[:, y_norm_mask, :])) if np.any(y_norm_mask) else float(np.max(vol))
    vol_db = 20.0 * np.log10(np.maximum(vol, 1e-12) / (vol_ref + 1e-18))
    if np.any(y_mute_mask):
        vol_db[:, y_mute_mask, :] = -60.0

    # 1. Multi-view slices figure (dedicated 4th colorbar column prevents subgridspec overlap)
    fig = plt.figure(figsize=(13.6, 8.4), dpi=200)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 1.0, 1.0, 0.042], wspace=0.28, hspace=0.30)
    leg_kw = dict(facecolor="#1a1a1a", edgecolor="#cccccc", labelcolor="white", framealpha=0.80)
    z_targets = [34.5, 54.5, 74.5]
    for idx_col, z_t in enumerate(z_targets):
        iz = int(np.argmin(np.abs(z_cm - z_t)))
        ax = fig.add_subplot(gs[0, idx_col])
        im = ax.imshow(
            vol_db[:, :, iz].T,
            origin="lower",
            aspect="auto",
            extent=[x_cm[0], x_cm[-1], y_cm[0], y_cm[-1]],
            cmap="inferno",
            vmin=-30,
            vmax=0,
        )
        for wall, color, lbl in (
            (analysis.front_wall, "cyan", "拟合前墙A"),
            (analysis.back_wall, "lime", "拟合后墙B"),
        ):
            xs = np.linspace(wall.bbox_cm["x_min_cm"], wall.bbox_cm["x_max_cm"], 50)
            ys = -(wall.a * (xs / 100.0) + wall.c * (z_cm[iz] / 100.0) + wall.d_m) / wall.b * 100.0
            ax.plot(xs, ys, color=color, lw=2.2, label=lbl)
        ax.plot([25, 106], [37, 56], "w--", lw=1.4, alpha=0.88, label="题图5(b)标称")
        ax.plot([-20, 140], [200, 200], "w--", lw=1.4, alpha=0.88)
        ax.set_title(f"水平切片 xOy (z = {z_cm[iz]:.1f} cm)", fontsize=11.0)
        ax.set_xlabel("x (cm)", fontsize=10.5)
        ax.set_ylabel("y (cm)", fontsize=10.5)
        ax.tick_params(labelsize=9.5)
        if idx_col == 0:
            ax.legend(loc="upper right", fontsize=9.0, **leg_kw)

    # Bottom-left: xOy MIP over z
    ax = fig.add_subplot(gs[1, 0])
    mip_xy = np.max(vol_db, axis=2)
    ax.imshow(
        mip_xy.T,
        origin="lower",
        aspect="auto",
        extent=[x_cm[0], x_cm[-1], y_cm[0], y_cm[-1]],
        cmap="inferno",
        vmin=-30,
        vmax=0,
    )
    ax.plot([25, 106], [37, 56], "w--", lw=1.4, label="题图 5(b) 参考")
    ax.plot([-20, 140], [200, 200], "w--", lw=1.4)
    ax.set_title("xOy 最大值投影 (MIP over z)", fontsize=11.0)
    ax.set_xlabel("x (cm)", fontsize=10.5)
    ax.set_ylabel("y (cm)", fontsize=10.5)
    ax.tick_params(labelsize=9.5)
    ax.legend(loc="upper right", fontsize=9.0, **leg_kw)

    # Bottom-middle: Stacked dual yOz slices
    sub_gs = gs[1, 1].subgridspec(2, 1, hspace=0.52)
    ax_yoz_wing = fig.add_subplot(sub_gs[0, 0])
    ax_yoz_mid = fig.add_subplot(sub_gs[1, 0])

    ix_wing = int(np.argmin(np.abs(x_cm - 0.0)))
    ax_yoz_wing.imshow(
        vol_db[ix_wing, :, :].T,
        origin="lower",
        aspect="auto",
        extent=[y_cm[0], y_cm[-1], z_cm[0], z_cm[-1]],
        cmap="inferno",
        vmin=-30,
        vmax=0,
    )
    yb_wing = -(analysis.back_wall.a * (float(x_cm[ix_wing]) / 100.0) + analysis.back_wall.c * 0.545 + analysis.back_wall.d_m) / analysis.back_wall.b * 100.0
    ax_yoz_wing.axvline(yb_wing, color="lime", ls="--", lw=1.6, label=f"后墙B ({yb_wing:.0f} cm)")
    ax_yoz_wing.axhline(40.5, color="w", ls=":", lw=1.1, alpha=0.85)
    ax_yoz_wing.axhline(65.0, color="w", ls=":", lw=1.1, alpha=0.85, label="SIMO镜面带")
    ax_yoz_wing.set_title(f"无遮挡翼区 yOz (x={x_cm[ix_wing]:.1f} cm)", fontsize=10.8)
    ax_yoz_wing.set_ylabel("z (cm)", fontsize=10.0)
    ax_yoz_wing.tick_params(labelsize=9.0)
    ax_yoz_wing.legend(loc="lower left", fontsize=8.8, **leg_kw)

    ix_mid = int(np.argmin(np.abs(x_cm - 35.5)))
    ax_yoz_mid.imshow(
        vol_db[ix_mid, :, :].T,
        origin="lower",
        aspect="auto",
        extent=[y_cm[0], y_cm[-1], z_cm[0], z_cm[-1]],
        cmap="inferno",
        vmin=-30,
        vmax=0,
    )
    x_sel_m = float(x_cm[ix_mid]) / 100.0
    ya_at_x = -(analysis.front_wall.a * x_sel_m + analysis.front_wall.c * 0.545 + analysis.front_wall.d_m) / analysis.front_wall.b * 100.0
    yb_at_x = -(analysis.back_wall.a * x_sel_m + analysis.back_wall.c * 0.545 + analysis.back_wall.d_m) / analysis.back_wall.b * 100.0
    ax_yoz_mid.axvline(ya_at_x, color="cyan", ls="--", lw=1.6, label=f"前墙A ({ya_at_x:.0f} cm)")
    ax_yoz_mid.axvline(yb_at_x, color="lime", ls="--", lw=1.6, label=f"后墙B ({yb_at_x:.0f} cm)")
    ax_yoz_mid.axvspan(150.0, 174.0, color="yellow", alpha=0.18, label="+114cm馈线虚像")
    ax_yoz_mid.axhline(40.5, color="w", ls=":", lw=1.1, alpha=0.85)
    ax_yoz_mid.axhline(65.0, color="w", ls=":", lw=1.1, alpha=0.85)
    ax_yoz_mid.set_title(f"遮挡区纵剖面 yOz (x={x_cm[ix_mid]:.1f} cm)", fontsize=10.8)
    ax_yoz_mid.set_xlabel("y (cm)", fontsize=10.5)
    ax_yoz_mid.set_ylabel("z (cm)", fontsize=10.0)
    ax_yoz_mid.tick_params(labelsize=9.0)
    ax_yoz_mid.legend(loc="lower left", fontsize=8.6, **leg_kw)

    # Bottom-right: xOz front MIP over Wall A zone (y in [25, 85] cm)
    ax = fig.add_subplot(gs[1, 2])
    iy_a = (y_cm >= 25.0) & (y_cm <= 85.0)
    mip_xz = np.max(vol_db[:, iy_a, :], axis=1)
    im_last = ax.imshow(
        mip_xz.T,
        origin="lower",
        aspect="auto",
        extent=[x_cm[0], x_cm[-1], z_cm[0], z_cm[-1]],
        cmap="inferno",
        vmin=-30,
        vmax=0,
    )
    ax.axhline(40.5, color="cyan", ls=":", lw=1.3, alpha=0.90)
    ax.axhline(65.0, color="cyan", ls=":", lw=1.3, alpha=0.90, label="SIMO镜面带")
    ax.set_title("正视投影 xOz (y∈[25, 85] cm)", fontsize=11.0)
    ax.set_xlabel("x (cm)", fontsize=10.5)
    ax.set_ylabel("z (cm)", fontsize=10.5)
    ax.tick_params(labelsize=9.5)
    ax.legend(loc="lower right", fontsize=9.0, **leg_kw)
    cax = fig.add_subplot(gs[:, 3])
    cbar = fig.colorbar(im_last, cax=cax)
    cbar.set_label("归一化三维相干幅度 (dB)", fontsize=10.5)
    cbar.ax.tick_params(labelsize=9.5)
    fig.suptitle("墙体全阵列 3D CF-BP 多视角切片与平面拟合", fontsize=13.0, fontweight="bold", y=0.97)
    p1 = out_path / "wall_3d_multiview.png"
    fig.savefig(p1, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    saved.append(p1)

    # 2. 3D Scatter + Fitted Planes Figure
    fig = plt.figure(figsize=(8.6, 6.2), dpi=200)
    ax3d = fig.add_subplot(111, projection="3d")
    pts_a = analysis.front_points_m * 100.0
    pts_b = analysis.back_points_m * 100.0
    ax3d.scatter(
        pts_a[:, 0], pts_a[:, 1], pts_a[:, 2],
        c=analysis.front_weights / (np.max(analysis.front_weights) + 1e-18),
        cmap="Blues", s=16, alpha=0.78,
    )
    ax3d.scatter(
        pts_b[:, 0], pts_b[:, 1], pts_b[:, 2],
        c=analysis.back_weights / (np.max(analysis.back_weights) + 1e-18),
        cmap="Oranges", s=16, alpha=0.78,
    )
    ax3d.scatter([], [], [], c="#1f77b4", s=32, alpha=0.92, label="前墙 A 局部脊点云")
    ax3d.scatter([], [], [], c="#e6550d", s=32, alpha=0.92, label="后墙 B 局部脊点云")

    for wall, color in ((analysis.front_wall, "#1f77b4"), (analysis.back_wall, "#d62728")):
        xg = np.linspace(wall.bbox_cm["x_min_cm"], wall.bbox_cm["x_max_cm"], 12)
        zg = np.linspace(wall.bbox_cm["z_min_cm"], wall.bbox_cm["z_max_cm"], 8)
        xx, zz = np.meshgrid(xg, zg)
        yy = -(wall.a * (xx / 100.0) + wall.c * (zz / 100.0) + wall.d_m) / wall.b * 100.0
        ax3d.plot_surface(xx, yy, zz, color=color, alpha=0.28, edgecolor=color, linewidth=0.5)

    ax3d.plot([-20, 140], [0, 0], [54.5, 54.5], "k-o", markersize=2.5, lw=2.0, label="发射阵元轨迹 (y=0)")
    ax3d.set_xlim(x_cm[0], x_cm[-1])
    ax3d.set_ylim(0, y_cm[-1])
    ax3d.set_zlim(z_cm[0], z_cm[-1])
    ax3d.set_xlabel("x (cm)", fontsize=10.5, labelpad=8)
    ax3d.set_ylabel("y (cm)", fontsize=10.5, labelpad=8)
    ax3d.set_zlabel("z (cm)", fontsize=10.5, labelpad=6)
    ax3d.tick_params(labelsize=9.5)
    ax3d.view_init(elev=24, azim=-58)
    ax3d.set_title("墙体三维点云提取与 RANSAC 空间平面重建", fontsize=12.0, pad=10)
    ax3d.legend(loc="upper left", fontsize=9.5, framealpha=0.90)
    p2 = out_path / "wall_3d_scatter_planes.png"
    fig.savefig(p2, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    saved.append(p2)

    # 3. 3D vs 2D Comparison (plus optional 1st vs 2nd Nyquist ablation)
    if result_2d_row is not None:
        iz = int(np.argmin(np.abs(z_cm - 54.5)))
        n_panels = 3 if result_3d_1st_nyq is not None else 2
        fig, axes = plt.subplots(1, n_panels, figsize=(13.2 if n_panels == 3 else 9.6, 4.5), dpi=200, constrained_layout=True)
        s2d = result_2d_row.v_cf[:, :, 0]
        s2d_ref = float(np.max(s2d[:, y_norm_mask])) if np.any(y_norm_mask) else float(np.max(s2d))
        s2d_db = 20.0 * np.log10(np.maximum(s2d, 1e-12) / (s2d_ref + 1e-18))
        if np.any(y_mute_mask):
            s2d_db[:, y_mute_mask] = -60.0
        s3d_db = vol_db[:, :, iz]

        panels = [
            (s2d_db, "2D 单行 (第4行, z=54.5 cm)"),
            (s3d_db, f"3D 全阵列 (63通道 z={z_cm[iz]:.1f} cm)"),
        ]
        if result_3d_1st_nyq is not None:
            v1 = result_3d_1st_nyq.v_cf[:, :, iz]
            v1_db = 20.0 * np.log10(np.maximum(v1, 1e-12) / (vol_ref + 1e-18))
            if np.any(y_mute_mask):
                v1_db[:, y_mute_mask] = -60.0
            panels.append((v1_db, "3D 消融：一区相位假设"))

        for ax, (img, title) in zip(axes, panels):
            im = ax.imshow(
                img.T,
                origin="lower",
                aspect="auto",
                extent=[x_cm[0], x_cm[-1], y_cm[0], y_cm[-1]],
                cmap="inferno",
                vmin=-35,
                vmax=0,
            )
            ax.plot([25, 106], [37, 56], "w--", lw=1.3, alpha=0.85)
            ax.plot([-20, 140], [200, 200], "w--", lw=1.3, alpha=0.85)
            ax.set_title(title, fontsize=11.0)
            ax.set_xlabel("x (cm)", fontsize=10.5)
            ax.set_ylabel("y (cm)", fontsize=10.5)
            ax.tick_params(labelsize=9.5)
        cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88)
        cb.set_label("归一化幅度 (dB)", fontsize=10.5)
        cb.ax.tick_params(labelsize=9.5)
        fig.suptitle("3D 全阵列 vs 2D 单行成像杂波抑制与聚焦性能对比", fontsize=12.5, fontweight="bold")
        p3 = out_path / "wall_3d_vs_2d_comparison.png"
        fig.savefig(p3, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
        saved.append(p3)

    return saved
